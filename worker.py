"""Background worker.   Run:  celery -A worker.celery_app worker --loglevel=info   (add --pool=solo on Windows)"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from celery.signals import worker_init, worker_process_init

from engine import db
from engine.asr import recogniser
from engine.audio import AudioError
from engine.config import settings
from engine.embed import embedder
from engine.pipeline import Busy, ingest, mark_failed
from engine.queue import INGEST, celery_app
from engine.sound import tagger
from engine.sources import PermanentError, download_youtube

log = logging.getLogger("engine.worker")


@worker_init.connect
def prepare(**_) -> None:
    db.migrate()


@worker_process_init.connect
def warm(**_) -> None:
    """Load the models before the first job arrives, inside the process that will use them."""
    for load in (recogniser, embedder, tagger):
        load()


@celery_app.task(name=INGEST, bind=True, max_retries=3)
def ingest_task(self, video_id: str, url: str | None, title: str, path: str | None, force: bool = False,
                language: str | None = None) -> dict:
    def progress(stage: str, percent: float, **more) -> None:
        self.update_state(state="PROGRESS", meta={"stage": stage, "percent": round(percent), **more})

    upload = Path(path).resolve() if path else None
    if upload and upload.parent != settings().data_dir.resolve():       # never read or delete anything else
        raise PermanentError("file is outside the upload folder")
    keep_upload = False
    try:
        with tempfile.TemporaryDirectory(prefix="ave-") as tmp:
            if upload is None:
                progress("downloading", 0, video_id=video_id)
                got = download_youtube(video_id, Path(tmp))
                title, source = got.title, got.path
            else:
                source = upload
            return ingest(video_id, source, url=url, title=title, force=force, language=language,
                          progress=progress)
    except (PermanentError, AudioError) as e:
        mark_failed(video_id, str(e))
        raise                                     # Celery records FAILURE, so callers can see it
    except Exception as e:
        if self.request.retries < self.max_retries:
            keep_upload = True
            wait = 30 if isinstance(e, Busy) else 5 * 4 ** self.request.retries
            log.warning("attempt %d for %s failed (%r), retrying in %ds", self.request.retries + 1, video_id, e, wait)
            raise self.retry(exc=e, countdown=wait) from e
        mark_failed(video_id, str(e))
        raise
    finally:
        if upload and not keep_upload:
            upload.unlink(missing_ok=True)

"""The Celery app, shared by the API (which only sends jobs) and the worker (which runs them)."""
from celery import Celery
from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from .config import settings

INGEST = "engine.ingest"

celery_app = Celery("anomaly_engine", broker=settings().redis_url, backend=settings().redis_url)
celery_app.conf.update(
    task_track_started=True,
    task_acks_late=True,                 # a job survives a worker crash ...
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,        # ... and a long job never holds others hostage
    worker_concurrency=1,                # one recording at a time; the models use every core already
    result_expires=7 * 24 * 3600,
    broker_transport_options={"visibility_timeout": 12 * 3600},   # default 1 h re-runs long jobs
    broker_connection_retry_on_startup=True,
    task_serializer="json", result_serializer="json", accept_content=["json"],
)


def connect(url: str) -> Redis:
    return Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2, retry=Retry(NoBackoff(), 0))


_redis = connect(settings().redis_url)


def check_queue() -> None:
    """Raise at once if Redis is down. Without this, Celery retries for about 20 seconds first."""
    _redis.ping()

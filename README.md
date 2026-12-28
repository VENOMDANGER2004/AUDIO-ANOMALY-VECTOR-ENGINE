# Audio Anomaly Vector Engine

Index a YouTube video or your own recording, then:

- **search what was said**, by meaning and by exact words, and jump to the sentence;
- **search what was heard**: "glass breaking", "siren", "crowd laughing";
- **see what does not belong**: unexpected sounds, audio faults and off-topic passages, flagged at a false-alarm rate you choose;
- **ask questions** and get answers that cite the exact moment.

Everything except the final written answer runs locally on a CPU. No PyTorch, no GPU.

**Author:** Vaibhav Sharma (B.E. ECE, CS Minor, Thapar Institute of Engineering & Technology)

---

## Results

Measured on 2 CPU cores (Intel Xeon 2.8 GHz). "Version 1" is this project before the rewrite.

| | Version 1 | This version |
|---|---|---|
| Right passage ranked first, transcripts with 23% word errors | 39.0% | **70.7%** |
| Right passage in the top 5 | 65.3% | **86.5%** |
| Right passage ranked first, transcripts with 54% word errors | 20.7% | **50.1%** |
| Word error rate, clean speech from 58 speakers | 6.2% | **1.0%** |
| Word error rate, speech with loud background noise (0 dB) | 19.4% | **4.6%** |
| 10-minute recording: first text searchable after | 112 s | **8 s** |
| 10-minute recording: fully processed after | 112 s | **71 s**, with sounds and anomalies |
| Search over 48,000 passages, median | 120 ms | **15 ms** fast mode, 167 ms best mode |
| Anomaly detection | none | see below |

**Anomaly detection**, on 20 held-out recordings with 120 planted anomalies and one hour of clean audio:

| Method | Sounds found | Faults found | Flags that were right | False alarms per clean hour |
|---|---|---|---|---|
| **This engine**, asked for at most 10% false alarms | **65 / 80** | **33 / 40** | **89%** | 3 |
| This engine, asked for at most 5% | 58 / 80 | 30 / 40 | 97% | 1 |
| Distance to neighbours, same audio model, 10% | 8 / 80 | 2 / 40 | 50% | 5 |
| Loudness threshold | 8 / 80 | 28 / 40 | 13% | 212 |

Off-topic passages: 129 of 160 planted ones found, 86% of flagged passages right.

How to read these numbers:

- "Fast mode" is `"rerank": false`. It ranks the right passage first 59.3% of the time.
- The anomalies were planted: real speech, real room noise and real sound events, mixed by script. Read speech from one person is easier than a noisy podcast. **Calibrate on your own audio before trusting the rate** (below).
- The achieved false-alarm share was 11% when asked for 10%, and 3% when asked for 5%: close to the target, not exactly on it.
- Settings were chosen on separate development recordings. The test set was scored twice: after the first look, the fault channel was simplified using development data only, which moved it from 92 to 98 of 120 found.
- The off-topic test uses encyclopedia articles, which stay on topic better than conversation does.
- Both speech models may have seen the VCTK voices used here during training. NVIDIA reports 5.91% average word errors for the same Parakeet model across eight public test sets.
- Version 1's Whisper ran on the same ONNX runtime as everything else, not on PyTorch.

Every table comes from a script in [`bench/`](bench).

---

## How it works

```
POST /process-youtube ─► FastAPI ─► Redis ─► Celery worker
POST /process-file                             │
                                               ├─ yt-dlp / upload ─► ffmpeg ─► 16 kHz audio
                                               ├─ SAID   Silero VAD ─► Parakeet 0.6B ─► timed sentences
                                               │         ─► Granite embeddings + BM25 terms   (stored as it goes)
                                               ├─ HEARD  CED audio tagger ─► 527 sound classes per second
                                               └─ ODD    self-reference score ─► conformal p-values ─► FDR control
                                                                    │
                                               PostgreSQL + pgvector ◄┘
                                                       ▲
POST /search-video ── vectors + BM25, fused in one SQL query ─► cross-encoder reranker
POST /search-sound ── description ─► sound classes ─► moments
POST /ask-video ───── search ─► LLM with numbered sources (streaming)
GET  /videos/{id}/anomalies
```

### The anomaly detector

1. **Each recording is its own reference.** Usual detectors measure how *different* a moment is, so they also fire on pauses and breaths. This one scores only what is *present here and absent everywhere else in the same recording*: each sound class is compared with its fifth-highest value outside the neighbourhood. With the same audio model and the same statistics, this change alone took the sound channel from 8 to 68 of 80 planted sounds.
2. **Scores become probabilities.** A bank of scores from normal recordings turns each score into a conformal p-value, with a Pareto tail for scores beyond the bank.
3. **You choose the error rate, not a threshold.** Sound, signal and topic p-values go through one Benjamini-Hochberg step, so `FDR=0.10` aims for one false alarm in ten flags.
4. **Every flag explains itself**: which sound, which kind of fault, or which passage.

Conformal p-values and FDR control are established statistics; the "absent elsewhere" score and joining the three channels in one searchable index are this project's own design.

### Search

- BM25 is written in plain SQL (`engine/schema.sql`), so it needs no extra extension and updates in the same transaction as the vectors.
- Vectors are stored as `halfvec` with an HNSW index. Searching inside one video uses pgvector's iterative scans, so filters do not lose results.
- Passages are committed while transcription is still running.
- `/ask-video` with a `video_id` notices when no single passage matches the question ("what is it about?", "how does it end?"). It then reads passages spread over the whole recording, plus the sounds heard in it, within about 3,500 tokens.

---

## Getting started

Needs Python 3.11+, FFmpeg, and Docker (for PostgreSQL and Redis).

```bash
git clone https://github.com/VENOMDANGER2004/AUDIO-ANOMALY-VECTOR-ENGINE.git
cd AUDIO-ANOMALY-VECTOR-ENGINE
pip install -r requirements.txt
cp .env.example .env              # add an LLM key if you want written answers
docker compose up -d              # PostgreSQL + pgvector, Redis
python -m engine.models           # downloads and verifies the models, about 750 MB
```

Then, in two terminals:

```bash
celery -A worker.celery_app worker --loglevel=info      # add --pool=solo on Windows
python main.py                                          # http://localhost:8000/docs
```

Tables are created automatically. To run everything in containers instead: `docker compose --profile app up --build`.

### Try it

```bash
J="Content-Type: application/json"
curl -X POST localhost:8000/process-youtube -H "$J" -d '{"url": "https://www.youtube.com/watch?v=<id>"}'
curl -X POST localhost:8000/process-file -F file=@meeting.mp3
curl localhost:8000/tasks/<task_id>
curl -X POST localhost:8000/search-video -H "$J" -d '{"query": "what did they decide about pricing?"}'
curl -X POST localhost:8000/search-sound -H "$J" -d '{"query": "door slamming"}'
curl localhost:8000/videos/<video_id>/anomalies
curl -N -X POST localhost:8000/ask-video -H "$J" -d '{"query": "What does the speaker recommend?", "stream": true}'
```

---

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/process-youtube` | `url`, `force` | 202 with `task_id`, or `ready` if already indexed |
| POST | `/process-file` | file upload | same |
| GET | `/tasks/{task_id}` | | state, stage, percent, or the error |
| GET | `/videos` | | everything indexed |
| DELETE | `/videos/{id}` | | 204 |
| POST | `/search-video` | `query`, `video_id`, `top_k`, `rerank` | passages with score, exact moment and link |
| POST | `/search-sound` | `query`, `video_id`, `top_k` | moments that contain the sound |
| GET | `/videos/{id}/anomalies` | | flagged moments with label, p-value and q-value |
| POST | `/ask-video` | as search, plus `stream` | answer with numbered sources |
| GET | `/health`, `/stats` | | status and counts |

The API has no login. It listens on this computer only; put a gateway with authentication in front before exposing it.

---

## Configuration

All settings are environment variables or lines in `.env`; see [`.env.example`](.env.example).

- **Language model:** any OpenAI-compatible server. Default: Groq, `openai/gpt-oss-20b`. Without a key, `/ask-video` returns the matching passages.
- **Languages:** English by default. `ASR_MODEL=parakeet-eu` transcribes 25 European languages, but search and embeddings stay tuned for English. Hindi is not supported.
- **Your own "normal":** the shipped calibration comes from read speech over room, street and machine noise. For music, comedy, calls or machines, make your own from an hour or more of ordinary recordings:

```bash
python -m engine.calibrate normal/*.mp3 --out my_calibration.npz
CALIBRATION_FILE=my_calibration.npz celery -A worker.celery_app worker
```

---

## Tests and benchmarks

```bash
pip install -r requirements-dev.txt
pytest                                                  # fast tests
TEST_DATABASE_URL=postgresql://admin:rootpassword@localhost:5432/anomaly_test pytest      # everything; empties that database

bench/get_data.sh bench_data                            # public data, about 7 GB
python -m bench.retrieval bench_data <MiniLM folder>
python -m bench.anomaly bench_data
python -m bench.asr bench_data <whisper-base folder>
python -m bench.latency bench_data <MiniLM folder> <whisper-base folder> <recording>
```

## Limits

- It misses anomalies that sound ordinary: a different speaker cut in (1 of 3 found) and pitch-shifted speech (0 of 5).
- Recordings under about 45 seconds get no anomaly check: there is too little context to know what is normal.
- A sound that occurs in five or more separate places counts as normal for that recording.
- The first start downloads the models; later starts work offline.

**Tried and dropped, because they did not help:** phonetic matching for mis-heard names, a voice-identity channel, brightness and pitch as fault signals, and a smaller TinyBERT reranker.

## Upgrading from version 1

Version 1 kept no timestamps, so old videos must be indexed again. The new database uses its own Docker volume (`pgdata_v2`) and leaves the old one untouched. `YOUR_API_KEY` still works as the key name.

## License

BSD 2-Clause, see [`LICENSE`](LICENSE). The models keep their own licences: Parakeet (NVIDIA Open Model License), Granite, CED, Silero VAD and MiniLM; check them before commercial use.

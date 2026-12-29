# Audio Anomaly Vector Engine

Find the sound that doesn’t belong: a search engine for what is said and heard in a recording, which also points at the odd moment.

**Live website: [audio-anomaly-engine.vercel.app](https://audio-anomaly-engine.vercel.app)**

[Try the demo](https://audio-anomaly-engine.vercel.app/#demo) · [Ask real YouTube videos](https://audio-anomaly-engine.vercel.app/#tube) · [Phone version](https://audio-anomaly-engine-phone.vercel.app) · [Results](#results) · [How it works](#how-it-works) · [Run it yourself](#getting-started)

<a href="https://audio-anomaly-engine.vercel.app"><img src="docs/website.webp" alt="The website on a computer and on a phone: “Find the sound that doesn’t belong”, above a field of bars with one red bar standing out"></a>

Index a YouTube video or your own recording, then:

- **search what was said**, by meaning and by exact words, and jump to the sentence;
- **search what was heard**: "glass breaking", "siren", "crowd laughing";
- **see what does not belong**: unexpected sounds, audio faults and off-topic passages, flagged at a false-alarm rate you choose;
- **ask questions** and get answers that cite the exact moment;
- do all of this **in 53 languages**, and ask in one language about a recording in another.

Everything except written answers and English translation runs locally on a CPU. No PyTorch, no GPU.

**Author:** Vaibhav Sharma (B.E. ECE, CS Minor, Thapar Institute of Engineering & Technology)

---

## See it work

<a href="https://audio-anomaly-engine.vercel.app/#demo"><img src="docs/demo.gif" width="800" alt="The demo playing a Hindi story: words appear as they are spoken with English subtitles, the sounds heard are named, and a rooster is flagged as the moment that does not belong"></a>

A Hindi story from the website: the words as they are spoken, English subtitles, the sounds it hears, and the rooster that does not belong. On the right, a question in Hindi with its answer and the second it came from. [Play it with sound](https://audio-anomaly-engine.vercel.app/#demo).

**One odd sound was hidden in each of these four recordings.** Red is what the engine flagged at its strictest setting. Real output, the same as on the website:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/odd-one-out-dark.svg">
  <img src="docs/odd-one-out-light.svg" width="720" alt="Loudness of four recordings over 50 seconds with the flagged part in red. English: dog, 0:31 to 0:37. Hindi: rooster, 0:41 to 0:46. Spanish: chainsaw, 0:32 to 0:39. Japanese: sneeze, 0:37 to 0:41.">
</picture>

---

## Results

Measured on 2 CPU cores (Intel Xeon 2.8 GHz). "Version 1" is this project before the rewrite. The two passage charts use transcripts with 23% word errors.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/before-after-dark.svg">
  <img src="docs/before-after-light.svg" width="720" alt="Version 1 against this version. Right passage ranked first: 39.0% to 71.4%. Right passage in the top 5: 65.3% to 87.8%. Wrong words in clean speech: 6.2% to 1.0%, in loud noise: 19.4% to 4.6%. Wait until a 10-minute file is searchable: 94 to 8 seconds. One search: 119 to 15 milliseconds.">
</picture>

The passage results use best mode, which takes 155 ms per search. Fast mode takes 15 ms and ranks the right passage first 65.1% of the time.

<details>
<summary>All numbers</summary>

| | Version 1 | This version |
|---|---|---|
| Right passage ranked first, transcripts with 23% word errors | 39.0% | **71.4%** |
| Right passage in the top 5 | 65.3% | **87.8%** |
| Right passage ranked first, transcripts with 54% word errors | 20.7% | **50.3%** |
| Word error rate, clean speech from 58 speakers | 6.2% | **1.0%** |
| Word error rate, speech with loud background noise (0 dB) | 19.4% | **4.6%** |
| 10-minute recording: first text searchable after | 94 s | **8 s** |
| 10-minute recording: fully processed after | 94 s | **60 s**, with sounds and anomalies |
| Search over 48,000 passages, median | 119 ms | **15 ms** fast mode, 155 ms best mode |
| Anomaly detection | none | see below |

</details>

### Anomaly detection

On 20 held-out recordings with 120 planted anomalies, and one hour of clean audio. "10% limit" means that at most 10% false alarms were asked for.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/anomalies-dark.svg">
  <img src="docs/anomalies-light.svg" width="720" alt="Planted anomalies found out of 120, and false alarms per clean hour. This engine with a 10% limit: 98 and 3. With a 5% limit: 88 and 1. Distance to neighbours: 10 and 5. Loudness threshold: 36 and 212.">
</picture>

<details>
<summary>Sounds and faults separately</summary>

| Method | Sounds found | Faults found | Flags that were right | False alarms per clean hour |
|---|---|---|---|---|
| **This engine**, asked for at most 10% false alarms | **65 / 80** | **33 / 40** | **89%** | 3 |
| This engine, asked for at most 5% | 58 / 80 | 30 / 40 | 97% | 1 |
| Distance to neighbours, same audio model, 10% | 8 / 80 | 2 / 40 | 50% | 5 |
| Loudness threshold | 8 / 80 | 28 / 40 | 13% | 212 |

</details>

Off-topic passages: 117 of 160 planted ones found, 91% of flagged passages right.

### Languages

How often the right passage is in the top 5, in a library where half the articles are in English:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/languages-dark.svg">
  <img src="docs/languages-light.svg" width="720" alt="Share of questions with the right passage in the top 5 for eleven languages. Same language: 94 to 99%. English question about a passage in the language: 74 to 96%. Question in the language about an English passage: 68 to 96%, and 47% for Chinese.">
</picture>

<details>
<summary>The same as a table</summary>

| Language | Question and passage in it | English question, passage in it | Question in it, English passage |
|---|---|---|---|
| Hindi | 99% | 92% | 87% |
| Spanish | 97% | 96% | 94% |
| German | 97% | 93% | 96% |
| Romanian | 98% | 93% | 94% |
| Russian | 98% | 93% | 91% |
| Arabic | 97% | 88% | 80% |
| Turkish | 94% | 85% | 89% |
| Vietnamese | 97% | 83% | 82% |
| Thai | 95% | 78% | 85% |
| Chinese | 99% | 88% | **47%** |
| Greek | 95% | 74% | 68% |

</details>

English questions about the English half stayed at 99.5% or better. This is clean written text (XQuAD), so real transcripts will
score lower. About 180 to 215 questions per cell: differences of a few points mean nothing.

### How to read these numbers

- "Fast mode" is `"rerank": false`; best mode is the default.
- The anomalies were planted: real speech, real room noise and real sound events, mixed by script. Read speech from one person is easier than a noisy podcast. **Calibrate on your own audio before trusting the rate** (below).
- The achieved false-alarm share was 11% when asked for 10%, and 3% when asked for 5%: close to the target, not exactly on it.
- Settings were chosen on separate development recordings. The test set was scored twice: after the first look, the fault channel was simplified using development data only, which moved it from 92 to 98 of 120 found.
- The off-topic test uses encyclopedia articles, which stay on topic better than conversation does.
- Both speech models may have seen the VCTK voices used here during training. NVIDIA reports 5.91% average word errors for the same Parakeet model across eight public test sets.
- Version 1's Whisper ran on the same ONNX runtime as everything else, not on PyTorch.

Every number comes from a script in [`bench/`](bench). [`docs/figures.py`](docs/figures.py) draws the charts.

---

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg">
  <img src="docs/how-it-works-light.svg" width="720" alt="A YouTube link or your own file becomes 16 kHz sound. Said finds the speech and writes down each word with its time. Heard scores 527 kinds of sound every second. Odd marks what is present here and absent in the rest of the same recording. All of it goes into one PostgreSQL database, which you can use to find words, find a sound, see what is odd, or ask anything.">
</picture>

<details>
<summary>The same with every part and endpoint</summary>

```
POST /process-youtube ─► FastAPI ─► Redis ─► Celery worker
POST /process-file                             │
                                               ├─ yt-dlp / upload ─► ffmpeg ─► 16 kHz audio
                                               ├─ SAID   Silero VAD ─► language ─► speech model ─► timed sentences
                                               │         ─► E5 embeddings + BM25 terms   (stored as it goes)
                                               ├─ HEARD  CED audio tagger ─► 527 sound classes per second
                                               └─ ODD    self-reference score ─► conformal p-values ─► FDR control
                                                                    │
                                               PostgreSQL + pgvector ◄┘
                                                       ▲
POST /search-video ── vectors + BM25, combined in one SQL query ─► cross-encoder reranker (English)
POST /search-sound ── description ─► sound classes ─► moments
POST /ask-video ───── search ─► LLM with numbered sources (streaming)
GET  /videos/{id}/anomalies
```

</details>

### The anomaly detector

1. **Each recording is its own reference.** Usual detectors measure how *different* a moment is, so they also fire on pauses and breaths. This one scores only what is *present here and absent everywhere else in the same recording*: each sound class is compared with its fifth-highest value outside the neighbourhood. With the same audio model and the same statistics, this change alone took the sound channel from 8 to 68 of 80 planted sounds.
2. **Scores become probabilities.** A bank of scores from normal recordings turns each score into a conformal p-value, with a Pareto tail for scores beyond the bank.
3. **You choose the error rate, not a threshold.** Sound, signal and topic p-values go through one Benjamini-Hochberg step, so `FDR=0.10` aims for one false alarm in ten flags.
4. **Every flag explains itself**: which sound, which kind of fault, or which passage.

Conformal p-values and FDR control are established statistics; the "absent elsewhere" score and joining the three channels in one searchable index are this project's own design.

### Languages

- The spoken language is recognised from the first stretches of speech, or set with `language`. Each one goes to the model that did best in a small test: Parakeet for English, Parakeet v3 for 24 other European languages, Nemotron 3.5 for Hindi, Whisper turbo for the rest.
- Questions and passages of all languages share one vector space. On its own, the embedding model prefers passages in the language of the question over better ones in another. That preference is mostly one fixed offset per language, so it is measured on the Universal Declaration of Human Rights, which exists in every language, and removed before a passage is stored.
- Answers come in the language of the question. Transcript lines can be translated into English one for one, so subtitles keep their times.
- Sound descriptions in other languages are translated by the language model first. Without a key they are matched directly, which works less well: 58% of Hindi descriptions had a right first match, against 83% for English ones.

### Search

- BM25 is written in plain SQL (`engine/schema.sql`), so it needs no extra extension and updates in the same transaction as the vectors.
- Vector and keyword scores are added, not merged by rank. Rank fusion gave stray shared words a full vote: Hindi questions found the right English passage in the top 5 only 36% of the time, now 87%.
- Vectors are stored as `halfvec` with an HNSW index. Searching inside one video uses pgvector's iterative scans, so filters do not lose results.
- The exact sentence is picked by shared words. Without any, as in an English question about a Hindi video, it is picked by meaning.
- Passages are committed while transcription is still running.
- `/ask-video` with a `video_id` notices when no single passage clearly matches the question ("what is it about?", "how does it end?"), and always assumes so for other languages than English. It then reads passages spread over the whole recording, plus the sounds heard in it, within about 4,500 tokens: half of them the closest matches, the rest spread evenly.

---

## Getting started

Needs Python 3.11+, FFmpeg, and Docker (for PostgreSQL and Redis).

```bash
git clone https://github.com/VENOMDANGER2004/AUDIO-ANOMALY-VECTOR-ENGINE.git
cd AUDIO-ANOMALY-VECTOR-ENGINE
pip install -r requirements.txt
cp .env.example .env              # add an LLM key if you want written answers
docker compose up -d              # PostgreSQL + pgvector, Redis
python -m engine.models           # downloads and verifies the models, about 950 MB
```

Then, in two terminals:

```bash
celery -A worker.celery_app worker --loglevel=info      # add --pool=solo on Windows
python main.py                                          # http://localhost:8000
```

Open http://localhost:8000 for the website: a short intro, a demo with four stories, and a form for your own videos. The API
is described at http://localhost:8000/docs. Tables are created automatically. To run everything in containers instead: `docker compose --profile app up --build`.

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
| POST | `/process-youtube` | `url`, `force`, `language` | 202 with `task_id`, or `ready` if already indexed |
| POST | `/process-file` | file upload; `?force=`, `?language=` | same |
| GET | `/tasks/{task_id}` | | state, stage, percent, or the error |
| GET | `/videos` | | everything indexed |
| DELETE | `/videos/{id}` | | 204 |
| POST | `/search-video` | `query`, `video_id`, `top_k`, `rerank` | passages with score, exact moment and link |
| POST | `/search-sound` | `query`, `video_id`, `top_k` | moments that contain the sound |
| GET | `/videos/{id}/anomalies` | | flagged moments with label, p-value and q-value |
| POST | `/ask-video` | as search, plus `stream` | answer with numbered sources |
| POST | `/translate` | `lines` | the same lines in English, one for one |
| GET | `/health`, `/stats` | | status and counts |

The API has no login. It listens on this computer only; put a gateway with authentication in front before exposing it.

---

## Configuration

All settings are environment variables or lines in `.env`; see [`.env.example`](.env.example).

- **Language model:** any OpenAI-compatible server. Default: Groq, `openai/gpt-oss-20b` for answers and the larger `openai/gpt-oss-120b` for English translation. Without a key, `/ask-video` returns the matching passages.
- **Languages:** detected automatically. Send `"language": "pa"` if a recording is recognised wrongly. The speech model for a language downloads when it is first needed: 0.5 GB for European languages and Hindi, 0.6 GB for the others. Codes are in [`engine/lang.py`](engine/lang.py).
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
python -m bench.languages bench_data
python -m bench.anomaly bench_data
python -m bench.asr bench_data <whisper-base folder>
python -m bench.latency bench_data <MiniLM folder> <whisper-base folder> <recording>
```

## Limits

- One recording is treated as one language. Mixed speech such as Hinglish is transcribed with the model of the main language, and this has not been measured.
- Languages outside English, the 24 European ones and Hindi use Whisper turbo. It needs about 3.5 GB of memory and runs at about the speed of the recording on 2 cores.
- The speech models were compared on synthetic voices reading 6 paragraphs per language, for Hindi, Spanish, German, Russian, Arabic, Chinese and Turkish. The other languages, Punjabi included, rest on the model makers' word.
- The reranker reads English only, so other languages get the order from the first search.
- It misses anomalies that sound ordinary: a different speaker cut in (1 of 3 found) and pitch-shifted speech (0 of 5).
- Recordings under about 45 seconds get no anomaly check: there is too little context to know what is normal.
- A sound that occurs in five or more separate places counts as normal for that recording.
- The first start downloads the models; later starts work offline.

**Tried and dropped, because they did not help:** phonetic matching for mis-heard names, a voice-identity channel, brightness and pitch as fault signals, and a smaller TinyBERT reranker.

## Upgrading

After an update that changes the embedding model, stored passages are converted at the next start. Nothing is transcribed again.

From version 1: it kept no timestamps, so old videos must be indexed again. The new database uses its own Docker volume (`pgdata_v2`) and leaves the old one untouched. `YOUR_API_KEY` still works as the key name.

## The website

| Address | What it shows |
|---|---|
| **https://audio-anomaly-engine.vercel.app** | The PC version on computers, the phone version on phones and tablets |
| https://audio-anomaly-engine-phone.vercel.app | Always the phone version |

No installation needed. Both replay recorded output of the app: four stories, and questions about four YouTube videos that play from
YouTube. A new video needs the app on your computer; the page passes the link on to it.

Vercel deploys both from `web/` on every push to `main`. The second one has a build command in its Vercel settings that switches the
page to the phone version.

`web/` is plain HTML, CSS and JavaScript without a build step, served by the app itself. There are two designs: PCs get the files in
`web/`, phones and tablets the ones in `web/phone/`. Both share the text, the stories and the sounds. Add `#pc` or `#phone` to the address
to see either one on any device. When the app serves the page, the form for your own videos works. Opened anywhere else, the page
replays recorded output of the engine (`web/data.js`) instead. Three.js, GSAP and Lenis load from a CDN; without them the page still works.

The story voices are Kokoro (Apache 2.0). The odd sounds are CC0 recordings from Freesound, by way of ESC-50: a dog by Jace, a
rooster by jsbarrett, a chainsaw by UncleSigmund and a sneeze by Electron John.

## License

BSD 2-Clause, see [`LICENSE`](LICENSE). The models keep their own licences: Parakeet and Nemotron (NVIDIA Open Model License), Whisper, multilingual E5, CED, Silero VAD and MiniLM; check them before commercial use.

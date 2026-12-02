# Audio Anomaly Vector Engine – YouTube Audio Ingestion and Semantic Search Pipeline

An asynchronous data pipeline that ingests YouTube videos, turns their speech into text, and stores vector embeddings in **PostgreSQL with pgvector**. A **FastAPI** service then lets you search the transcripts by meaning and ask questions answered only from the video content.

**Author:** Vaibhav Sharma (B.E. ECE, CS Minor, Thapar Institute of Engineering & Technology)

---

## Highlights

- **Asynchronous ingestion:** the API accepts a YouTube URL and returns at once with a task ID; the heavy work runs in a background **Celery** worker through a **Redis** queue.
- **End-to-end ETL:** download audio (yt-dlp + FFmpeg) → transcribe (OpenAI Whisper) → split into chunks → embed (all-MiniLM-L6-v2, 384 dimensions) → load into PostgreSQL/pgvector.
- **Semantic search** with cosine similarity inside the database (`<=>` operator).
- **Grounded Q&A:** retrieved chunks are passed to **Llama 3.1 8B (Groq)**, which answers only from the transcripts.
- **Containerised infrastructure:** PostgreSQL + pgvector and Redis run with **Docker Compose**.
- Async database access through an **asyncpg connection pool**.

---

## Architecture

```
Client ── POST /process-youtube ──► FastAPI (main.py)
                                        │  queues a task, returns a task ID
                                        ▼
                                  Redis (broker + result backend)
                                        │
                                        ▼
                         Celery worker (worker.py)
                           1. yt-dlp      – download audio as m4a (FFmpeg)
                           2. Whisper     – transcribe speech to text ("base" model)
                           3. Text split  – 500-character chunks, 50 overlap
                           4. Embeddings  – all-MiniLM-L6-v2 (384-dim vectors)
                           5. psycopg2    – insert rows into youtube_chunks
                                        │
                                        ▼
                          PostgreSQL + pgvector (Docker)
                                        ▲
Client ── POST /search-video ──► FastAPI ─┤  cosine-similarity search
Client ── POST /ask-video ─────► FastAPI ─┘  search + Llama 3.1 8B answer (Groq)
```

---

## API Endpoints

| Method | Endpoint | Body | Purpose |
|--------|----------|------|---------|
| GET | `/health` | – | Service health check |
| GET | `/stats` | – | Number of text chunks stored in pgvector |
| POST | `/process-youtube` | `{"url": "<YouTube URL>"}` | Queue a video for ingestion |
| POST | `/search-video` | `{"query": "...", "top_k": 3}` | Return the most similar transcript chunks with scores |
| POST | `/ask-video` | `{"query": "...", "top_k": 3}` | Answer a question using only the retrieved chunks |

Interactive API docs are available at `http://localhost:8000/docs` once the server is running.

---

## Tech Stack

| Area | Tools |
|------|-------|
| API | FastAPI, Pydantic, Uvicorn |
| Task queue | Celery, Redis |
| Database | PostgreSQL, pgvector, asyncpg, psycopg2 |
| Infrastructure | Docker Compose |
| Ingestion | yt-dlp, FFmpeg |
| AI models | OpenAI Whisper, sentence-transformers (all-MiniLM-L6-v2), LangChain text splitters, Groq (Llama 3.1 8B Instant) |
| Configuration | python-dotenv |

---

## Repository Structure

| File | Purpose |
|------|---------|
| `main.py` | FastAPI app: health, stats, ingestion, semantic search and Q&A endpoints |
| `worker.py` | Celery worker: download, transcribe, chunk, embed and store |
| `docker-compose.yml` | PostgreSQL + pgvector and Redis services |
| `requirements.txt` | Python dependencies |

---

## Getting Started

### Prerequisites

- Python 3.10+
- Docker and Docker Compose
- FFmpeg (needed by yt-dlp and Whisper)
- A Groq API key

### 1. Install dependencies

```bash
git clone https://github.com/VENOMDANGER2004/AUDIO-ANOMALY-VECTOR-ENGINE.git
cd AUDIO-ANOMALY-VECTOR-ENGINE
pip install -r requirements.txt
```

### 2. Start PostgreSQL and Redis

```bash
docker compose up -d
```

### 3. Create the vector table (first run only)

```bash
docker compose exec db psql -U admin -d anomaly_engine -c "CREATE EXTENSION IF NOT EXISTS vector; CREATE TABLE IF NOT EXISTS youtube_chunks (id SERIAL PRIMARY KEY, video_id TEXT, text_content TEXT, embedding vector(384));"
```

### 4. Add your environment variables

Create a `.env` file in the project folder:

```env
YOUR_API_KEY=your_groq_api_key
# Optional: defaults to the Docker Compose database
DATABASE_URL=postgresql://<user>:<password>@localhost:5432/anomaly_engine
```

### 5. Start the worker and the API (two terminals)

```bash
celery -A worker.celery_app worker --loglevel=info    # add --pool=solo on Windows
python main.py                                       # or: uvicorn main:app --reload
```

### 6. Try it

```bash
curl -X POST http://localhost:8000/process-youtube -H "Content-Type: application/json" -d '{"url": "https://www.youtube.com/watch?v=<id>"}'
curl http://localhost:8000/stats
curl -X POST http://localhost:8000/search-video -H "Content-Type: application/json" -d '{"query": "main topic of the video", "top_k": 3}'
curl -X POST http://localhost:8000/ask-video -H "Content-Type: application/json" -d '{"query": "What does the speaker recommend?"}'
```

---

## Notes

- The `youtube_chunks` table is created manually in step 3; the app does not create it on start-up.
- Search currently runs across all ingested videos.

---

## License

BSD 2-Clause License. See [`LICENSE`](LICENSE).

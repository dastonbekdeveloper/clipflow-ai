# ClipFlow AI — Automated Video-to-Clip Pipeline & n8n Orchestration Engine

> **Portfolio Project #2** — Production-grade media automation engine built with **Python 3.12, FastAPI, FFmpeg (`imageio-ffmpeg`), SQLAlchemy 2.0 (SQLite WAL / PostgreSQL), OpenAI Whisper & GPT / Anthropic Claude, Tailwind CSS, n8n, Docker, and GitHub Actions CI.**

ClipFlow AI turns raw long-form broadcasts, podcasts, and webinars into **scored, vertical 9:16 social clips** with synced `.srt` subtitles, cover `.jpg` thumbnails, viral captions, hashtags, Slack/Telegram approval alerts, and full enterprise fault tolerance — **zero external API keys or manual FFmpeg installation required to demo locally.**

---

## Key Capabilities

- **Unified Ingestion API (`POST /webhook/video-ingest`)**: Accepts both `multipart/form-data` direct video uploads (`.mp4`, `.mov`, `.mkv`, `.webm`) and `application/json` webhook payloads from n8n, Zapier, or Make.
- **Multi-Provider AI Engine (`AI_PROVIDER=auto|openai|groq|anthropic|local_whisper|mock`)**:
  - **Free Cloud AI — Groq (`GROQ_API_KEY`)**: Whisper `whisper-large-v3-turbo` + Llama 3.3 70B JSON mode (no credit card required, ideal for Render Free Tier).
  - **Free Offline AI — Local Whisper (`faster-whisper`)**: Install via `pip install -r requirements-local-whisper.txt` for \$0 CPU transcription + smart transcript-driven highlight analysis with zero API keys.
  - **Paid Cloud AI — OpenAI / Anthropic**: OpenAI Whisper + GPT Structured Outputs or Anthropic Claude tool-use JSON schema validated with Pydantic v2.
  - **Zero-Key Mock Mode**: Deterministic duration-aware highlight analyzer producing non-overlapping clips, `virality_score` (1–100), `content_pillar`, hooks, captions, hashtags, and synced subtitle cues.
- **Real FFmpeg Video-to-Clip Rendering**: Cuts exact highlight windows, center-crops & scales cleanly into `9:16` (`540x960`), `1:1` (`720x720`), or `16:9` (`960x540`) H.264/AAC `+faststart` MP4s, extracts crisp `.jpg` cover thumbnails, and writes clip-relative `.srt` subtitles starting at `00:00:00,000`.
- **Enterprise Reliability**:
  - **4-Tier Idempotency Guard**: `X-Idempotency-Key` header → payload key → `source:external_id` → SHA-256 content hash.
  - **Jittered Exponential Backoff**: Distinguishes transient retryable failures from permanent codec/validation errors.
  - **Dead-Letter Queue (DLQ)**: Database table + append-only `data/dlq/dead_letter_queue.jsonl` mirror + 1-click **Replay & Resolve**.
  - **Immutable Audit Trail**: Step-by-step event log per job (`INGEST_RECEIVED`, `MEDIA_PROBED`, `AI_HIGHLIGHTS`, `RETRY_SCHEDULED`, `CLIP_RENDERED`, `DLQ_ROUTED`, etc.).
- **Importable n8n Workflow (`n8n/clipflow_n8n_workflow.json`)**: Webhook trigger → HTTP ingest with `X-Idempotency-Key` + retry → Split Out Clips → Quality Gate IF (`virality_score >= 75`) → Slack + Telegram + Google Sheets logging + dedicated Error Trigger ops alert branch.
- **Live Media Ops Dashboard (`/dashboard`)**: Dark enterprise Tailwind CSS SPA with live KPIs, ROI metrics, **in-browser playable 9:16 HTML5 `<video>` gallery**, 1-click caption copy, MP4/SRT downloads, DLQ replay, Slack/Telegram dispatch stream, Audit Trail inspector, and interactive demo presets.

---

## System Architecture

```mermaid
flowchart LR
    A["n8n / Zapier / Browser Upload"] -->|"POST /webhook/video-ingest"| B["FastAPI Ingestion Gateway"]
    B --> C{"Optional X-API-Key Auth"}
    C --> D["4-Tier Idempotency Guard"]
    D -->|"Duplicate Key"| R["Instant Replay Response"]
    D -->|"New Job"| E["Retry Engine (Jittered Backoff)"]
    E --> F["FFmpeg Media Probe"]
    F --> G["AI Engine (Whisper + GPT / Claude / Mock)"]
    G --> H["FFmpeg Clip Renderer (9:16 / 1:1 / 16:9)"]
    H --> I["MP4 + JPG Thumbnail + SRT Subtitles"]
    I --> J[("SQLAlchemy 2.0\nSQLite WAL / PostgreSQL")]
    I --> K["Slack Block Kit & Telegram Alerts"]
    E -->|"Permanent Error / Max Retries"| L[("Dead-Letter Queue\nDB + JSONL Mirror")]
    L -->|"1-Click Replay"| B
    J --> M["Live Media Ops Dashboard (/dashboard)"]
```

## Processing Sequence

```mermaid
sequenceDiagram
    participant Client as n8n / Client
    participant API as FastAPI
    participant Idem as Idempotency Guard
    participant AI as AI Engine
    participant FFmpeg as FFmpeg Engine
    participant DB as SQLite / Postgres
    participant Alerts as Slack / Telegram

    Client->>API: POST /webhook/video-ingest (X-Idempotency-Key)
    API->>Idem: Resolve 4-tier key
    alt Already exists
        Idem-->>API: Existing VideoJob
        API-->>Client: 200 OK (idempotent_replay=true)
    else New job
        API->>DB: Insert VideoJob (PENDING) + AuditLog
        API->>FFmpeg: Probe duration, resolution, audio
        API->>AI: Transcribe (if needed) & detect highlights
        loop For each highlight clip
            API->>FFmpeg: Cut, crop/scale MP4 (+faststart)
            API->>FFmpeg: Extract JPG thumbnail & write .srt
            API->>DB: Persist GeneratedClip + AuditLog
        end
        API->>DB: Mark VideoJob SUCCESS
        API->>Alerts: Dispatch Slack Block Kit & Telegram HTML
        API-->>Client: 200 OK (clips + stream/download/srt URLs)
    end
```

---

## Business Value & ROI (Per 100 Episodes / Month)

| Metric | Manual Clipping Team | ClipFlow AI Pipeline | Monthly Impact |
| :--- | :--- | :--- | :--- |
| Clips produced (3 per episode) | 300 clips | 300 clips | Same output volume |
| Editing time per clip (`0.75 hr`) | 225 hrs | ~12 hrs QA review | **213 hrs saved (94%)** |
| Labor cost (`$45/hr` editor rate) | **$10,125 / mo** | **~$540 / mo** QA + compute | **~$9,585 saved / mo** |
| Turnaround time per episode | 24–48 hours | < 30 seconds | **Instant publishing** |
| Duplicate render protection | Manual tracking | 4-tier Idempotency | **Zero wasted LLM cost** |

*(ROI figures shown live inside `/dashboard` dynamically scale using `MANUAL_EDIT_HOURS_PER_CLIP` and `EDITOR_HOURLY_RATE_USD`.)*

---

## Quickstart (Local — Zero API Keys Required)

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\generate_sample_video.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
python scripts/generate_sample_video.py
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000/dashboard** — the idempotent startup seeder automatically creates 3 real playable `9:16` clips and 1 DLQ demo item on first launch!

Run the automated test suite or live end-to-end verification script:

```bash
pytest -v
python scripts/run_demo.py --base-url http://127.0.0.1:8000
```

---

## API Reference & `curl` Examples

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | DB, FFmpeg binary, active AI provider, alert mode & uptime |
| `POST` | `/webhook/video-ingest` | Unified ingestion (`multipart/form-data` OR `application/json`) |
| `GET` | `/api/jobs` | List jobs with rendered clips |
| `GET` | `/api/jobs/{job_id}` | Full job detail, audit trail & notifications |
| `POST` | `/api/jobs/{job_id}/reprocess` | Manual replay for failed/DLQ jobs |
| `GET` | `/api/clips/{clip_id}/stream` | Inline `video/mp4` streaming for HTML5 `<video>` |
| `GET` | `/api/clips/{clip_id}/download` | Download rendered `.mp4` attachment |
| `GET` | `/api/clips/{clip_id}/srt` | Download clip-relative `.srt` subtitles (`00:00:00,000`) |
| `GET` | `/api/clips/{clip_id}/thumbnail` | Serve extracted `.jpg` thumbnail |
| `GET` | `/api/n8n/workflow` | Download importable `clipflow_n8n_workflow.json` |
| `GET` | `/api/dlq` | List Dead-Letter Queue items |
| `POST` | `/api/dlq/{dlq_id}/resolve` | Resolve DLQ item (`{"reprocess": true}` replays job) |
| `GET` | `/api/metrics` | Live KPIs, status/pillar breakdown & ROI |
| `GET` | `/api/notifications` | Slack Block Kit, Telegram HTML & callback dispatch logs |

### 1. JSON Webhook Ingestion (n8n / Zapier / Make)

```bash
curl -X POST http://127.0.0.1:8000/webhook/video-ingest \
  -H "Content-Type: application/json" \
  -H "X-Idempotency-Key: broadcast-ep-101" \
  -d '{
    "source": "n8n",
    "title": "Evening AI Tech Desk",
    "video_source": "sample_news_broadcast.mp4",
    "target_aspect_ratio": "9:16",
    "max_clips": 3
  }'
```

### 2. Direct Multipart Video Upload

```bash
curl -X POST http://127.0.0.1:8000/webhook/video-ingest \
  -F "file=@sample_data/sample_news_broadcast.mp4" \
  -F "source=studio_upload" \
  -F "title=Studio Master Upload" \
  -F "target_aspect_ratio=9:16" \
  -F "max_clips=3"
```

### 3. Simulate Transient Backoff Recovery

```bash
curl -X POST http://127.0.0.1:8000/webhook/video-ingest \
  -H "Content-Type: application/json" \
  -d '{
    "source": "reliability_demo",
    "title": "Retry Recovery Test",
    "video_source": "sample_news_broadcast.mp4",
    "simulate_transient_failures": 2
  }'
```

### 4. Simulate DLQ Failure & Replay

```bash
# Triggers permanent failure -> routed to Dead-Letter Queue
curl -X POST http://127.0.0.1:8000/webhook/video-ingest \
  -H "Content-Type: application/json" \
  -d '{
    "source": "reliability_demo",
    "title": "Corrupted Feed Demo",
    "video_source": "sample_news_broadcast.mp4",
    "simulate_failure": true
  }'

# Replay & resolve the returned dlq_id
curl -X POST http://127.0.0.1:8000/api/dlq/<DLQ_ID>/resolve \
  -H "Content-Type: application/json" \
  -d '{"resolution_note": "Codec fixed upstream", "reprocess": true}'
```

---

## Importing the n8n Workflow

1. Download `n8n/clipflow_n8n_workflow.json` directly from the dashboard (**Download n8n JSON** button) or via `GET /api/n8n/workflow`.
2. In your n8n instance, go to **Workflows → Import from File** and select `clipflow_n8n_workflow.json`.
3. Set environment variables in n8n (optional for local testing):
   - `CLIPFLOW_API_URL` (e.g., `https://your-clipflow.onrender.com` or `http://host.docker.internal:8000`)
   - `CLIPFLOW_WEBHOOK_API_KEY` (only if `WEBHOOK_API_KEY` is enabled on ClipFlow AI)
   - `TELEGRAM_CHAT_ID`
4. Connect your Slack, Telegram, and Google Sheets credentials on the alert nodes and replace `REPLACE_WITH_GOOGLE_SHEET_ID`.
5. Activate the workflow and POST sample events to the Webhook node URL.

---

## Docker Compose (PostgreSQL 16 + ClipFlow AI)

```bash
docker compose up --build
```

- Dashboard: **http://localhost:8000/dashboard**
- Swagger Docs: **http://localhost:8000/docs**
- PostgreSQL 16: `localhost:5432`

---

## One-Click Render.com Deployment (Free Tier)

This repository includes a ready-to-deploy [`render.yaml`](render.yaml) Blueprint configured with:
- `runtime: docker`, `plan: free`
- `AI_PROVIDER=mock` (zero API keys required)
- `AUTO_SEED_DEMO_DATA=true` (automatically renders 3 real playable 9:16 clips + 1 DLQ item on boot)
- `WEB_CONCURRENCY=1` (memory-safe for Render Free Tier)
- `healthCheckPath: /health`

Steps:
1. Push this repository to GitHub.
2. Go to [Render Dashboard](https://dashboard.render.com/) → **New → Blueprint** and connect the repository.
3. Click **Apply** — Render builds the Docker image, launches ClipFlow AI, and auto-seeds playable clips.
4. Visit `https://<your-service>.onrender.com/dashboard`.

---

## Repository Structure

```text
clipflow-ai/
├── app/
│   ├── api/
│   │   ├── dashboard.py          # / and /dashboard HTML route
│   │   ├── deps.py               # Optional X-API-Key authentication
│   │   └── routes.py             # All REST & webhook endpoints
│   ├── services/
│   │   ├── ai_engine.py          # Whisper + GPT/Claude + Zero-Key Mock AI
│   │   ├── idempotency.py        # 4-tier idempotency guard
│   │   ├── media_engine.py       # imageio-ffmpeg probe, cut, crop, thumbnail, SRT
│   │   ├── notifier.py           # Slack Block Kit, Telegram HTML & simulator
│   │   ├── pipeline.py           # Orchestrator, DLQ routing & replay
│   │   ├── retry_engine.py       # Jittered exponential backoff engine
│   │   └── seeder.py             # Idempotent startup auto-seeder
│   ├── templates/
│   │   └── dashboard.html        # Dark enterprise Tailwind CSS SPA
│   ├── config.py                 # Pydantic Settings v2
│   ├── database.py               # SQLAlchemy 2.0 (SQLite WAL & PostgreSQL)
│   ├── main.py                   # FastAPI app & lifespan
│   ├── models.py                 # ORM models
│   └── schemas.py                # Strict Pydantic v2 schemas
├── n8n/
│   └── clipflow_n8n_workflow.json
├── sample_data/                  # Generated sample broadcast MP4 & transcript JSON
├── scripts/
│   ├── generate_sample_video.py  # Offline lavfi sample video generator
│   └── run_demo.py               # End-to-end live verification client
├── tests/                        # Comprehensive pytest suite
├── .github/workflows/ci.yml      # Python 3.11/3.12 pytest + Docker build CI
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
└── LICENSE
```

## License

MIT — see [LICENSE](LICENSE).

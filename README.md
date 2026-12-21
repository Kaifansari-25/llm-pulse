# LLM Pulse

An **LLM Observability & Inference platform** built with **FastAPI**, **Google Gemini API (`google-genai`)**, **Firebase Firestore**, and **OpenTelemetry (OTLP HTTP)** exporting distributed traces to **Grafana Tempo**, metrics to **Prometheus**, and `trace_id`-correlated structured JSON logs for **Grafana Loki**.

Ships with a responsive, dark/light-mode **Observability & Chat Console** served directly at `/` featuring live Server-Sent Events (SSE) token streaming, TTFT tracking, live circuit-breaker visibility, and one-click `trace_id` inspection.

---

## Architecture

```mermaid
flowchart LR
    UI["Web Console (/) &amp; Swagger (/docs)"] -->|"POST /chat or /chat/stream"| API["FastAPI Backend (main.py)"]
    API -->|"1. firestore.read (300s write-through TTL cache)"| FS[("Firebase Firestore")]
    API -->|"2. gemini.generate_content (Circuit Breaker + Failover Chain)"| GEM["Gemini API (helium -&gt; hydrogen -&gt; 3.8-flash -&gt; 3.5-flash-lite)"]
    API -.->|"3. firestore.write (async BackgroundTasks + OTel context)"| FS
    API -.->|"OTLP HTTP /v1/traces"| TEMPO["Grafana Tempo"]
    API -.->|"OTLP HTTP /v1/metrics"| PROM["Prometheus / Mimir"]
    API -.->|"Structured JSON stdout (trace_id)"| LOKI["Grafana Loki"]
```

---

## Key Performance & Reliability Optimizations

1. **Thread-Safe Write-Through TTL Read Cache (`RecentHistoryCache`):**
   - Caches the last `3` chat messages in memory with a `300 s` TTL, dropping warm `firestore.read` latency from ~`300–500 ms` to **`< 1 ms`** (`firestore.cache_hit=true`).
   - Updates immediately on every successful `/chat` or `/chat/stream` response while ignoring simulated error responses.
2. **Non-Blocking Startup Warm-Up & Explicit Firestore Timeouts:**
   - Pre-warms the Firestore gRPC channel, OAuth2 service-account token, and 3-message history cache in a background daemon thread during FastAPI `lifespan` startup—eliminating ~`2–3 s` cold-start read latency on the first user request without delaying server boot.
   - Enforces explicit RPC timeouts (`5 s` read, `10 s` background write).
3. **Async `BackgroundTasks` Firestore Writes with OpenTelemetry Trace-Context Propagation:**
   - Pre-generates Firestore document IDs locally (`db.collection(...).document()` — zero network roundtrip) and offloads `doc_ref.set(...)` to FastAPI `BackgroundTasks`, cutting ~`150 ms–1 s` off user-perceived latency.
   - Propagates the active parent OTel trace context into `persist_chat_log_background` so `firestore.write` (`firestore.background=true`) stays linked under the exact same `trace_id` and parent span in Grafana Tempo.
4. **Prompt Bloat Guard & Thinking-Token Accounting:**
   - Caps injected conversation history to the last `3` messages truncated to `200` characters each, emitting `context.messages_loaded` and `context.chars_injected` span attributes.
   - Minimizes thinking latency in `normal` mode (`budget:0` / `level:MINIMAL` / `level:LOW`), preserves default reasoning in `heavy` mode, and records `llm.thoughts_tokens` on every `gemini.generate_content` span.
5. **Multi-Model Failover, Per-Model Circuit Breaker & Fallback Logging:**
   - Automatically fails over across `gemini-4-helium` → `gemini-4-hydrogen` → `gemini-3.8-flash` → `gemini-3.5-flash-lite` on `429` quota exhaustion, `503` high-demand spikes, timeouts (`10 s` per non-final attempt, `20 s` final, `60 s` heavy), or `404`s.
   - Opens per-model cooldown circuits (`60 s` on `503`/timeout, `300 s` on `429` quota) so subsequent requests skip unhealthy models immediately and automatically re-probe after cooldown.
   - Logs structured `model_fallback` and `circuit_breaker_skip` events to stdout JSON, records `model_fallback` / `circuit_breaker_skip` Tempo span events, and increments `llm_fallbacks_total`.
6. **Live Token Streaming (`POST /chat/stream`) with TTFT Telemetry:**
   - Streams Gemini chunks over Server-Sent Events (SSE) with cross-context-safe OTel spans (avoiding `ContextVar` detach errors in Starlette's threadpool iterator) and records Time-To-First-Token via `llm.ttft_seconds` and `llm_ttft_seconds`.

---

## Exported OpenTelemetry Signals

### Trace Spans (Grafana Tempo)
Every request creates a parent span (`POST /chat` or `POST /chat/stream`) with **3 sibling child spans**:
- `firestore.read` (`firestore.cache_hit`, `firestore.documents_read`, `context.messages_loaded`, `context.chars_injected`)
- `gemini.generate_content` (`gen_ai.request.model`, `gen_ai.response.model`, `llm.fallback_used`, `llm.thinking_config`, `llm.thoughts_tokens`, `llm.ttft_seconds`, `llm.circuit_skipped_models`)
- `firestore.write` (`firestore.background=true`, `firestore.document_id`, `firestore.write_duration_seconds`)

### Prometheus Metrics (OTLP HTTP)
| Metric | Type | Labels / Purpose |
| --- | --- | --- |
| `llm_prompt_tokens_total` | Counter | Prompt tokens consumed (`model`, `mode`) |
| `llm_completion_tokens_total` | Counter | Completion tokens generated (`model`, `mode`) |
| `llm_request_duration_seconds` | Histogram | End-to-end response latency (`model`, `mode`, `status`) |
| `llm_ttft_seconds` | Histogram | Time-To-First-Token on streaming calls (`model`, `mode`) |
| `llm_errors_total` | Counter | Errors by `model`, `mode`, `error_type`, `status_code` |
| `llm_fallbacks_total` | Counter | Model failovers by `from_model`, `to_model`, `reason`, `mode` |

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Built-in LLM Pulse Observability & Chat Console |
| `POST` | `/chat` | JSON chat completion (`prompt`, `mode`: `normal` \| `heavy` \| `error`) |
| `POST` | `/chat/stream` | SSE streaming chat completion with live `ttft_seconds` |
| `GET` | `/health` | Service status, fallback chain, cache warmth, and live circuit-breaker state |
| `GET` | `/history` | Recent chat & telemetry records from Firestore (`?limit=10`) |
| `GET` | `/docs` | Interactive FastAPI Swagger UI |

---

## Local Setup & Running with Uvicorn

### 1. Clone & Create Virtual Environment
```powershell
git clone https://github.com/Kaifansari-25/llm-pulse.git
cd llm-pulse
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment & Credentials
Copy `.env.example` to `.env` and fill in your credentials:
```powershell
Copy-Item .env.example .env
```

Update `.env` with:
- `GEMINI_API_KEY` — your Google Gemini API key
- `GOOGLE_APPLICATION_CREDENTIALS` — path to your Firebase Admin service account JSON (default: `firebase-key.json` in the project root)
- `OTEL_EXPORTER_OTLP_ENDPOINT` & `OTEL_EXPORTER_OTLP_HEADERS` — your Grafana Cloud OTLP gateway URL and Base64 `Basic` auth header
- `CORS_ALLOW_ORIGINS` *(optional)* — comma-separated list of allowed CORS origins (defaults to `*` for local development)

> **Security:** `.env`, `.env.*`, `*firebase*.json`, `*serviceAccount*.json`, `*service_account*.json`, `credentials.json`, `*.pem`, and `*.key` are strictly excluded in `.gitignore`. Never commit credentials to Git.

### 3. Start the Server
```powershell
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

- **Web Console:** http://127.0.0.1:8000/
- **Swagger UI:** http://127.0.0.1:8000/docs
- **Health & Circuit Breaker Status:** http://127.0.0.1:8000/health

### 4. Run Unit Tests
Tests mock Firebase and OTLP exporters so they run fast and offline without requiring secrets:
```powershell
python -m unittest discover -s tests -v
```

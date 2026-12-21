import json
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv

# Load environment variables before initializing OpenTelemetry and SDK clients
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

import firebase_admin
import httpx
import requests
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query as FastAPIQuery
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from firebase_admin import credentials, firestore
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from opentelemetry import context as otel_context, metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import SpanKind, Status, StatusCode
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SERVICE = os.getenv("OTEL_SERVICE_NAME", "llm-pulse-backend")
GEMINI_MODEL = "gemini-4-helium"
MODEL_FALLBACK_CHAIN: list[str] = [
    GEMINI_MODEL,
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]
FALLBACK_GEMINI_MODEL = MODEL_FALLBACK_CHAIN[1]
_raw_firebase_key = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "firebase-key.json")
FIREBASE_KEY_PATH = (
    Path(_raw_firebase_key)
    if Path(_raw_firebase_key).is_absolute()
    else BASE_DIR / _raw_firebase_key
)
FIRESTORE_COLLECTION = "chat_logs"


def parse_cors_origins(raw_origins: str | None) -> list[str]:
    if not raw_origins:
        return ["*"]
    origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    return origins or ["*"]


CORS_ALLOW_ORIGINS = parse_cors_origins(os.getenv("CORS_ALLOW_ORIGINS"))

MAX_HISTORY_MESSAGES = 3
MAX_HISTORY_CHAR_LENGTH = 200
HISTORY_CACHE_TTL_SECONDS = 300.0
FIRESTORE_READ_TIMEOUT_SECONDS = 5.0
FIRESTORE_WRITE_TIMEOUT_SECONDS = 10.0

NORMAL_TIMEOUT_SECONDS = 20
NORMAL_FALLBACK_ATTEMPT_TIMEOUT_SECONDS = 10
HEAVY_TIMEOUT_SECONDS = 60
MODEL_CIRCUIT_COOLDOWN_SECONDS = 60.0
MODEL_QUOTA_COOLDOWN_SECONDS = 300.0

NORMAL_THINKING_PROFILES: list[tuple[str, genai_types.ThinkingConfig | None]] = [
    ("budget:0", genai_types.ThinkingConfig(thinking_budget=0)),
    (
        "level:MINIMAL",
        genai_types.ThinkingConfig(thinking_level=genai_types.ThinkingLevel.MINIMAL),
    ),
    (
        "level:LOW",
        genai_types.ThinkingConfig(thinking_level=genai_types.ThinkingLevel.LOW),
    ),
    ("default", None),
]
_thinking_profile_lock = threading.Lock()
_normal_thinking_profile_by_model: dict[str, int] = {
    "gemini-3.5-flash-lite": 1,  # level:MINIMAL (supported: minimal, low, medium, high)
    "gemini-3.8-flash": 2,  # level:LOW (minimal is unsupported on gemini-3.8-flash)
}


# ---------------------------------------------------------------------------
# Structured JSON Logging with trace_id
# ---------------------------------------------------------------------------
class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON including OpenTelemetry trace_id."""

    def format(self, record: logging.LogRecord) -> str:
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        active_trace_id = (
            format(span_ctx.trace_id, "032x")
            if span_ctx and span_ctx.is_valid
            else None
        )
        active_span_id = (
            format(span_ctx.span_id, "016x")
            if span_ctx and span_ctx.is_valid
            else None
        )

        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "service": SERVICE,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": getattr(record, "trace_id", None) or active_trace_id,
            "span_id": getattr(record, "span_id", None) or active_span_id,
        }

        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def setup_logging() -> logging.Logger:
    log = logging.getLogger("llm_pulse")
    log.setLevel(logging.INFO)
    log.propagate = False
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        log.addHandler(handler)
    return log


logger = setup_logging()


def log_json(
    level: int,
    message: str,
    trace_id: str | None = None,
    span_id: str | None = None,
    **fields: Any,
) -> None:
    logger.log(
        level,
        message,
        extra={"trace_id": trace_id, "span_id": span_id, "extra_fields": fields},
    )


# ---------------------------------------------------------------------------
# OpenTelemetry Setup (OTLP HTTP -> Grafana Tempo & Prometheus)
# ---------------------------------------------------------------------------
resource = Resource.create({SERVICE_NAME: SERVICE})

# Traces (Grafana Tempo)
tracer_provider = TracerProvider(resource=resource)
span_exporter = OTLPSpanExporter()
tracer_provider.add_span_processor(BatchSpanProcessor(span_exporter))
trace.set_tracer_provider(tracer_provider)
tracer = trace.get_tracer("llm_pulse.backend")

# Metrics (Prometheus)
metric_exporter = OTLPMetricExporter()
metric_reader = PeriodicExportingMetricReader(
    exporter=metric_exporter,
    export_interval_millis=15000,
)
meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
metrics.set_meter_provider(meter_provider)
meter = metrics.get_meter("llm_pulse.backend")

llm_prompt_tokens_total = meter.create_counter(
    name="llm_prompt_tokens_total",
    unit="1",
    description="Total number of prompt tokens sent to the LLM",
)
llm_completion_tokens_total = meter.create_counter(
    name="llm_completion_tokens_total",
    unit="1",
    description="Total number of completion tokens generated by the LLM",
)
llm_request_duration_seconds = meter.create_histogram(
    name="llm_request_duration_seconds",
    unit="s",
    description="End-to-end duration of LLM chat requests in seconds",
)
llm_ttft_seconds = meter.create_histogram(
    name="llm_ttft_seconds",
    unit="s",
    description="Time to first token for streaming LLM chat requests in seconds",
)
llm_errors_total = meter.create_counter(
    name="llm_errors_total",
    unit="1",
    description="Total number of failed LLM chat requests",
)
llm_fallbacks_total = meter.create_counter(
    name="llm_fallbacks_total",
    unit="1",
    description="Total number of model fallback transitions triggered",
)


# ---------------------------------------------------------------------------
# Firebase Firestore & Google GenAI Clients
# ---------------------------------------------------------------------------
def init_firestore():
    if not FIREBASE_KEY_PATH.exists():
        log_json(
            logging.WARNING,
            "Firebase service account key not found; Firestore features will remain unavailable until configured",
            event="firestore_init_skipped",
            firebase_key_path=str(FIREBASE_KEY_PATH),
        )
        return None
    try:
        if not firebase_admin._apps:
            cred = credentials.Certificate(str(FIREBASE_KEY_PATH))
            firebase_admin.initialize_app(cred)
        return firestore.client()
    except Exception as exc:
        log_json(
            logging.ERROR,
            "Failed to initialize Firebase Firestore client",
            event="firestore_init_error",
            firebase_key_path=str(FIREBASE_KEY_PATH),
            error=str(exc),
        )
        return None


def init_genai_client() -> genai.Client | None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        log_json(
            logging.WARNING,
            "GEMINI_API_KEY is not set; Gemini requests will fail until configured",
        )
        return None
    return genai.Client(api_key=api_key)


db: Any = None
gemini_client = init_genai_client()


# ---------------------------------------------------------------------------
# Thread-Safe History Cache & Per-Model Circuit Breaker
# ---------------------------------------------------------------------------
class RecentHistoryCache:
    """Thread-safe write-through TTL cache for the most recent chat messages."""

    def __init__(self, max_items: int, ttl_seconds: float) -> None:
        self._max_items = max_items
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []
        self._expires_at: float = 0.0
        self._populated: bool = False

    def get(self) -> list[dict[str, Any]] | None:
        with self._lock:
            if not self._populated or time.monotonic() >= self._expires_at:
                return None
            return list(self._entries)

    def set(self, entries: list[dict[str, Any]]) -> None:
        with self._lock:
            self._entries = list(entries[: self._max_items])
            self._populated = True
            self._expires_at = time.monotonic() + self._ttl_seconds

    def prepend(self, entry: dict[str, Any]) -> None:
        with self._lock:
            if not self._populated:
                return
            self._entries = [entry, *self._entries][: self._max_items]
            self._expires_at = time.monotonic() + self._ttl_seconds

    def is_warm(self) -> bool:
        with self._lock:
            return self._populated and time.monotonic() < self._expires_at

    def clear(self) -> None:
        with self._lock:
            self._entries = []
            self._populated = False
            self._expires_at = 0.0


class ModelCircuitBreaker:
    """Thread-safe per-model cooldown breaker to skip repeatedly failing models."""

    def __init__(self, cooldown_seconds: float) -> None:
        self._cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._open_until: dict[str, float] = {}
        self._last_reason: dict[str, str] = {}

    def get_candidate_models(self, chain: list[str]) -> tuple[list[str], list[str]]:
        """Return (models_to_try, skipped_models).

        If every model in `chain` is currently in cooldown, returns the full
        chain ordered by soonest cooldown expiry so requests still proceed.
        """
        now = time.monotonic()
        healthy: list[str] = []
        skipped: list[str] = []
        with self._lock:
            for model in chain:
                if now < self._open_until.get(model, 0.0):
                    skipped.append(model)
                else:
                    healthy.append(model)
            if healthy:
                return healthy, skipped
            # All circuits open: probe in order of earliest expiry
            ordered = sorted(chain, key=lambda m: self._open_until.get(m, 0.0))
            return ordered, []

    def record_failure(
        self,
        model: str,
        reason: str,
        cooldown_override_seconds: float | None = None,
    ) -> None:
        cooldown = (
            cooldown_override_seconds
            if cooldown_override_seconds is not None
            else self._cooldown_seconds
        )
        with self._lock:
            self._open_until[model] = time.monotonic() + cooldown
            self._last_reason[model] = reason

    def record_success(self, model: str) -> None:
        with self._lock:
            self._open_until.pop(model, None)
            self._last_reason.pop(model, None)

    def snapshot(self, chain: list[str]) -> dict[str, dict[str, Any]]:
        now = time.monotonic()
        result: dict[str, dict[str, Any]] = {}
        with self._lock:
            for model in chain:
                remaining = max(0.0, self._open_until.get(model, 0.0) - now)
                if remaining > 0:
                    result[model] = {
                        "state": "open",
                        "cooldown_remaining_seconds": round(remaining, 1),
                        "last_reason": self._last_reason.get(model),
                    }
                else:
                    result[model] = {"state": "closed"}
        return result

    def clear(self) -> None:
        with self._lock:
            self._open_until.clear()
            self._last_reason.clear()


history_cache = RecentHistoryCache(
    max_items=MAX_HISTORY_MESSAGES,
    ttl_seconds=HISTORY_CACHE_TTL_SECONDS,
)
model_circuit_breaker = ModelCircuitBreaker(
    cooldown_seconds=MODEL_CIRCUIT_COOLDOWN_SECONDS,
)


def fetch_recent_history_from_firestore(limit: int) -> list[dict[str, Any]]:
    if db is None:
        raise RuntimeError("Firestore client is not initialized")
    docs = (
        db.collection(FIRESTORE_COLLECTION)
        .order_by("timestamp", direction=firestore.Query.DESCENDING)
        .limit(limit)
        .stream(timeout=FIRESTORE_READ_TIMEOUT_SECONDS)
    )
    return [doc.to_dict() for doc in docs if doc.exists]


def warmup_firestore_cache() -> None:
    """Pre-warm the Firestore gRPC channel, OAuth token, and recent history cache."""
    if db is None:
        log_json(
            logging.WARNING,
            "Firestore client is not initialized; skipping warmup",
            event="firestore_warmup_skipped",
        )
        return
    warmup_start = time.perf_counter()
    try:
        history = fetch_recent_history_from_firestore(MAX_HISTORY_MESSAGES)
        history_cache.set(history)
        log_json(
            logging.INFO,
            "Firestore warmup completed",
            event="firestore_warmup_success",
            documents_cached=len(history),
            duration_seconds=round(time.perf_counter() - warmup_start, 4),
        )
    except Exception as exc:
        log_json(
            logging.WARNING,
            "Firestore warmup failed; first request will query Firestore directly",
            event="firestore_warmup_error",
            duration_seconds=round(time.perf_counter() - warmup_start, 4),
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# FastAPI App & Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    global db
    log_json(logging.INFO, "Starting LLM Pulse backend", model=GEMINI_MODEL)
    if db is None:
        db = init_firestore()
    if db is not None:
        # Run warm-up asynchronously so slow Firestore handshakes never delay startup
        threading.Thread(
            target=warmup_firestore_cache,
            name="firestore-warmup",
            daemon=True,
        ).start()
    else:
        log_json(
            logging.WARNING,
            "Skipping Firestore warmup because Firestore client is not initialized",
            event="firestore_warmup_skipped",
        )
    yield
    log_json(logging.INFO, "Shutting down LLM Pulse backend; flushing telemetry")
    tracer_provider.shutdown()
    meter_provider.shutdown()


app = FastAPI(title="LLM Pulse Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Schemas & Errors
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User prompt to send to Gemini")
    mode: Literal["normal", "heavy", "error"] = Field(
        default="normal",
        description="Execution mode: normal, heavy, or error (simulates HTTP 429)",
    )


class SimulatedRateLimitError(Exception):
    """Raised in error mode to simulate an upstream HTTP 429 rate-limit error."""


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def truncate_text(text: str, max_chars: int = MAX_HISTORY_CHAR_LENGTH) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def format_history_context(
    history: list[dict[str, Any]],
    max_chars: int = MAX_HISTORY_CHAR_LENGTH,
) -> tuple[str, int, int]:
    """Build a bounded context block from recent Firestore chat logs.

    Returns (context_block, messages_loaded, chars_injected).
    """
    context_lines: list[str] = []
    for item in reversed(history):
        prev_prompt = item.get("prompt")
        prev_response = item.get("response")
        if prev_prompt and prev_response:
            truncated_prompt = truncate_text(str(prev_prompt), max_chars)
            truncated_response = truncate_text(str(prev_response), max_chars)
            context_lines.append(
                f"User: {truncated_prompt}\nAssistant: {truncated_response}"
            )

    if not context_lines:
        return "", 0, 0

    context_block = (
        "Recent conversation history:\n"
        + "\n---\n".join(context_lines)
        + "\n\n"
    )
    return context_block, len(context_lines), len(context_block)


def build_prompt_with_context(
    prompt: str,
    context_block: str,
    mode: Literal["normal", "heavy", "error"],
) -> str:
    if mode == "heavy":
        return (
            f"{context_block}"
            "Provide an exhaustive, deeply structured technical analysis with "
            "concrete examples, edge cases, architecture tradeoffs, and a concise summary.\n\n"
            f"User prompt: {prompt}"
        )

    return f"{context_block}User prompt: {prompt}"


def get_thinking_profile_idx(model: str) -> int:
    with _thinking_profile_lock:
        return _normal_thinking_profile_by_model.get(model, 0)


def set_thinking_profile_idx(model: str, idx: int) -> None:
    with _thinking_profile_lock:
        _normal_thinking_profile_by_model[model] = idx


def build_generate_config(
    mode: Literal["normal", "heavy", "error"],
    timeout_seconds: int,
    thinking_profile_idx: int = 0,
) -> tuple[genai_types.GenerateContentConfig, str]:
    """Create per-mode Gemini config with thinking controls and fail-fast timeout."""
    http_options = genai_types.HttpOptions(
        timeout=timeout_seconds * 1000,  # HttpOptions.timeout is in milliseconds
        retry_options=genai_types.HttpRetryOptions(attempts=1),
    )

    if mode == "heavy":
        return (
            genai_types.GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=2048,
                http_options=http_options,
            ),
            "default",
        )

    idx = min(max(thinking_profile_idx, 0), len(NORMAL_THINKING_PROFILES) - 1)
    thinking_label, thinking_cfg = NORMAL_THINKING_PROFILES[idx]

    return (
        genai_types.GenerateContentConfig(
            thinking_config=thinking_cfg,
            http_options=http_options,
        ),
        thinking_label,
    )


def is_timeout_exception(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            TimeoutError,
            httpx.TimeoutException,
            requests.exceptions.Timeout,
        ),
    ):
        return True
    if isinstance(exc, genai_errors.APIError) and (
        exc.code in (408, 504) or "DEADLINE_EXCEEDED" in str(exc).upper()
    ):
        return True
    msg = str(exc).lower()
    return "timed out" in msg or "deadline_exceeded" in msg


def is_service_unavailable_error(exc: Exception) -> bool:
    if isinstance(exc, genai_errors.APIError) and exc.code == 503:
        return True
    msg = str(exc).upper()
    return "503" in msg or "UNAVAILABLE" in msg


def is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, SimulatedRateLimitError):
        return False
    if isinstance(exc, genai_errors.APIError) and exc.code == 429:
        return True
    msg = str(exc).upper()
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def get_fallback_reason(exc: Exception) -> str | None:
    if is_rate_limit_error(exc):
        return "429_quota_exceeded"
    if is_service_unavailable_error(exc):
        return "503_unavailable"
    if is_timeout_exception(exc):
        return "timeout"
    if isinstance(exc, genai_errors.APIError) and exc.code == 404:
        return "model_not_found"
    return None


def is_invalid_thinking_argument_error(exc: Exception) -> bool:
    if not (isinstance(exc, genai_errors.ClientError) and exc.code == 400):
        return False
    msg = str(exc).lower()
    if "deadline" in msg or "timeout" in msg:
        return False
    return any(
        tok in msg
        for tok in (
            "thinking",
            "budget",
            "level",
            "invalid argument",
            "invalid_argument",
        )
    )


def classify_llm_error(
    exc: Exception,
    timeout_seconds: int,
    stream: bool = False,
) -> tuple[int, str, str, bool]:
    """Return (status_code, error_type, log_message, timed_out)."""
    prefix = "Gemini stream" if stream else "Gemini generate_content"
    if is_timeout_exception(exc):
        return 504, "timeout", f"{prefix} timed out after {timeout_seconds}s", True
    if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
        return 429, "rate_limit_exceeded", f"{prefix} rate limited", False
    if is_service_unavailable_error(exc):
        return 503, "service_unavailable", f"{prefix} temporarily unavailable (503)", False
    return 502, "gemini_api_error", f"{prefix} failed", False


def extract_token_usage(usage: Any) -> tuple[int, int, int, int]:
    """Extract (prompt_tokens, completion_tokens, thoughts_tokens, total_tokens)."""
    if usage is None:
        return 0, 0, 0, 0
    prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
    completion_tokens = getattr(usage, "candidates_token_count", 0) or 0
    thoughts_tokens = getattr(usage, "thoughts_token_count", 0) or 0
    total_tokens = getattr(usage, "total_token_count", None) or (
        prompt_tokens + completion_tokens + thoughts_tokens
    )
    return prompt_tokens, completion_tokens, thoughts_tokens, total_tokens


def read_chat_context(
    *,
    parent_context: otel_context.Context,
    root_span: Any,
    trace_id: str,
    mode: Literal["normal", "heavy", "error"],
    start_time: float,
    end_root_on_error: bool = False,
) -> tuple[str, int, int, bool]:
    """Execute Child Span 1 (`firestore.read`) with write-through cache support.

    Returns (context_block, messages_loaded, chars_injected, cache_hit).
    """
    with tracer.start_as_current_span(
        "firestore.read",
        context=parent_context,
        kind=SpanKind.CLIENT,
        attributes={
            "db.system": "firestore",
            "db.operation": "read",
            "db.collection": FIRESTORE_COLLECTION,
            "firestore.limit": MAX_HISTORY_MESSAGES,
        },
    ) as read_span:
        try:
            cached_history = history_cache.get()
            if cached_history is not None:
                history = cached_history
                cache_hit = True
            else:
                history = fetch_recent_history_from_firestore(MAX_HISTORY_MESSAGES)
                history_cache.set(history)
                cache_hit = False

            context_block, messages_loaded, chars_injected = format_history_context(
                history, max_chars=MAX_HISTORY_CHAR_LENGTH
            )
            read_span.set_attribute("firestore.cache_hit", cache_hit)
            read_span.set_attribute(
                "firestore.documents_read", 0 if cache_hit else len(history)
            )
            read_span.set_attribute("context.messages_loaded", messages_loaded)
            read_span.set_attribute("context.chars_injected", chars_injected)
            read_span.set_status(Status(StatusCode.OK))
            return context_block, messages_loaded, chars_injected, cache_hit
        except Exception as exc:
            read_span.record_exception(exc)
            read_span.set_status(Status(StatusCode.ERROR, str(exc)))
            root_span.record_exception(exc)
            root_span.set_attribute("http.status_code", 500)
            root_span.set_status(Status(StatusCode.ERROR, str(exc)))
            if end_root_on_error:
                root_span.end()
            duration = time.perf_counter() - start_time
            llm_errors_total.add(
                1,
                {
                    "model": GEMINI_MODEL,
                    "mode": mode,
                    "error_type": "firestore_read_error",
                    "status_code": 500,
                },
            )
            llm_request_duration_seconds.record(
                duration,
                {"model": GEMINI_MODEL, "mode": mode, "status": "error"},
            )
            log_json(
                logging.ERROR,
                "Firestore read failed",
                trace_id=trace_id,
                mode=mode,
                model=GEMINI_MODEL,
                status_code=500,
                duration_seconds=round(duration, 4),
                error=str(exc),
            )
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "Failed to read context from Firestore",
                    "trace_id": trace_id,
                },
            ) from exc


def persist_chat_log_background(
    doc_ref: Any,
    doc_payload: dict[str, Any],
    parent_context: otel_context.Context,
    trace_id: str,
    mode: Literal["normal", "heavy", "error"],
) -> None:
    """Persist chat log to Firestore asynchronously under the parent trace context."""
    write_start = time.perf_counter()
    served_model = doc_payload.get("model", GEMINI_MODEL)
    with tracer.start_as_current_span(
        "firestore.write",
        context=parent_context,
        kind=SpanKind.CLIENT,
        attributes={
            "db.system": "firestore",
            "db.operation": "write",
            "db.collection": FIRESTORE_COLLECTION,
            "firestore.document_id": doc_ref.id,
            "firestore.background": True,
            "llm.status": doc_payload["status"],
        },
    ) as write_span:
        try:
            doc_ref.set(doc_payload, timeout=FIRESTORE_WRITE_TIMEOUT_SECONDS)
            write_duration = time.perf_counter() - write_start
            write_span.set_attribute(
                "firestore.write_duration_seconds", round(write_duration, 4)
            )
            write_span.set_status(Status(StatusCode.OK))
            log_json(
                logging.INFO,
                "Background Firestore write completed",
                trace_id=trace_id,
                event="firestore_write_success",
                mode=mode,
                model=served_model,
                document_id=doc_ref.id,
                duration_seconds=round(write_duration, 4),
            )
        except Exception as exc:
            write_duration = time.perf_counter() - write_start
            write_span.record_exception(exc)
            write_span.set_status(Status(StatusCode.ERROR, str(exc)))
            llm_errors_total.add(
                1,
                {
                    "model": served_model,
                    "mode": mode,
                    "error_type": "firestore_write_error",
                    "status_code": 500,
                },
            )
            log_json(
                logging.ERROR,
                "Background Firestore write failed",
                trace_id=trace_id,
                event="firestore_write_error",
                mode=mode,
                model=served_model,
                status_code=500,
                document_id=doc_ref.id,
                duration_seconds=round(write_duration, 4),
                error=str(exc),
            )


def handle_simulated_429(
    *,
    request: ChatRequest,
    background_tasks: BackgroundTasks,
    root_span: Any,
    parent_context: otel_context.Context,
    trace_id: str,
    start_time: float,
    timeout_seconds: int,
    stream: bool,
    end_root_span: bool = False,
) -> JSONResponse:
    """Record simulated HTTP 429 across spans, metrics, logs, and background write."""
    exc = SimulatedRateLimitError(
        "Simulated HTTP 429 Too Many Requests: Gemini API quota exceeded"
    )
    span_attrs: dict[str, Any] = {
        "gen_ai.system": "google_genai",
        "gen_ai.request.model": GEMINI_MODEL,
        "llm.mode": request.mode,
        "llm.prompt_length": len(request.prompt),
        "llm.timeout_seconds": timeout_seconds,
    }
    if stream:
        span_attrs["llm.stream"] = True

    with tracer.start_as_current_span(
        "gemini.generate_content",
        context=parent_context,
        kind=SpanKind.CLIENT,
        attributes=span_attrs,
    ) as llm_span:
        llm_span.record_exception(exc)
        llm_span.set_attribute("http.status_code", 429)
        llm_span.set_attribute("error.type", "rate_limit_exceeded")
        llm_span.set_status(Status(StatusCode.ERROR, str(exc)))

    total_duration = time.perf_counter() - start_time
    root_span.record_exception(exc)
    root_span.set_attribute("http.status_code", 429)
    root_span.set_status(Status(StatusCode.ERROR, str(exc)))
    if end_root_span:
        root_span.end()

    doc_ref = db.collection(FIRESTORE_COLLECTION).document() if db is not None else None
    doc_id = doc_ref.id if doc_ref is not None else None
    if doc_ref is not None:
        doc_payload = {
            "prompt": request.prompt,
            "mode": request.mode,
            "model": GEMINI_MODEL,
            "requested_model": GEMINI_MODEL,
            "fallback_used": False,
            "response": None,
            "status": "error",
            "status_code": 429,
            "error": str(exc),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "thoughts_tokens": 0,
            "total_tokens": 0,
            "duration_seconds": round(total_duration, 4),
            "trace_id": trace_id,
            "timestamp": firestore.SERVER_TIMESTAMP,
        }
        background_tasks.add_task(
            persist_chat_log_background,
            doc_ref=doc_ref,
            doc_payload=doc_payload,
            parent_context=parent_context,
            trace_id=trace_id,
            mode=request.mode,
        )

    llm_errors_total.add(
        1,
        {
            "model": GEMINI_MODEL,
            "mode": request.mode,
            "error_type": "simulated_rate_limit",
            "status_code": 429,
        },
    )
    llm_request_duration_seconds.record(
        total_duration,
        {"model": GEMINI_MODEL, "mode": request.mode, "status": "error"},
    )
    log_json(
        logging.ERROR,
        "Simulated HTTP 429 rate limit error",
        trace_id=trace_id,
        span_id=format(root_span.get_span_context().span_id, "016x"),
        event="chat_error",
        mode=request.mode,
        model=GEMINI_MODEL,
        stream=stream,
        status_code=429,
        duration_seconds=round(total_duration, 4),
        document_id=doc_id,
        error=str(exc),
    )
    return JSONResponse(
        status_code=429,
        content={
            "error": str(exc),
            "status_code": 429,
            "mode": request.mode,
            "model": GEMINI_MODEL,
            "trace_id": trace_id,
            "document_id": doc_id,
        },
        headers={"X-Trace-Id": trace_id},
    )


def record_llm_failure(
    *,
    exc: Exception,
    llm_span: Any,
    root_span: Any,
    trace_id: str,
    span_id: str,
    mode: Literal["normal", "heavy", "error"],
    active_model: str,
    fallback_used: bool,
    timeout_seconds: int,
    start_time: float,
    stream: bool,
) -> tuple[int, str]:
    """Record LLM failure telemetry on spans, metrics, and logs.

    Returns (status_code, public_error_message).
    """
    status_code, error_type, log_message, timed_out = classify_llm_error(
        exc, timeout_seconds, stream=stream
    )
    for span in (llm_span, root_span):
        span.record_exception(exc)
        span.set_attribute("gen_ai.response.model", active_model)
        span.set_attribute("llm.fallback_used", fallback_used)
        span.set_attribute("http.status_code", status_code)
        span.set_attribute("error.type", error_type)
        span.set_status(Status(StatusCode.ERROR, str(exc)))

    duration = time.perf_counter() - start_time
    llm_errors_total.add(
        1,
        {
            "model": active_model,
            "mode": mode,
            "error_type": error_type,
            "status_code": status_code,
        },
    )
    llm_request_duration_seconds.record(
        duration,
        {"model": active_model, "mode": mode, "status": "error"},
    )
    log_json(
        logging.ERROR,
        log_message,
        trace_id=trace_id,
        span_id=span_id,
        event="chat_timeout" if timed_out else "chat_error",
        mode=mode,
        model=active_model,
        requested_model=GEMINI_MODEL,
        fallback_used=fallback_used,
        stream=stream,
        status_code=status_code,
        timeout_seconds=timeout_seconds,
        duration_seconds=round(duration, 4),
        error=str(exc),
    )
    if timed_out:
        public_error = f"Gemini request timed out after {timeout_seconds}s"
    elif error_type == "rate_limit_exceeded":
        public_error = "Upstream LLM rate limit exceeded. Please try again later."
    elif error_type == "service_unavailable":
        public_error = (
            "Upstream LLM service is temporarily unavailable. Please try again later."
        )
    else:
        public_error = "Upstream LLM request failed. Please try again later."
    return status_code, public_error


def _prepare_candidate_models(
    llm_span: Any,
    trace_id: str,
    span_id: str,
    mode: Literal["normal", "heavy", "error"],
    stream: bool,
) -> tuple[list[str], bool]:
    """Consult the circuit breaker and annotate span when unhealthy models are skipped."""
    candidates, skipped = model_circuit_breaker.get_candidate_models(
        MODEL_FALLBACK_CHAIN
    )
    fallback_used = candidates[0] != GEMINI_MODEL
    if skipped:
        llm_span.set_attribute("llm.circuit_skipped_models", ",".join(skipped))
        llm_span.add_event(
            "circuit_breaker_skip",
            {
                "skipped_models": ",".join(skipped),
                "selected_model": candidates[0],
            },
        )
        log_json(
            logging.INFO,
            f"Circuit breaker skipped {', '.join(skipped)}; routing directly to {candidates[0]}",
            trace_id=trace_id,
            span_id=span_id,
            event="circuit_breaker_skip",
            mode=mode,
            stream=stream,
            skipped_models=skipped,
            selected_model=candidates[0],
        )
    return candidates, fallback_used


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def serve_frontend():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend UI not found")
    return FileResponse(str(index_path))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": SERVICE,
        "model": GEMINI_MODEL,
        "fallback_models": MODEL_FALLBACK_CHAIN[1:],
        "firestore_connected": db is not None,
        "cache_warm": history_cache.is_warm(),
        "circuit_breaker": model_circuit_breaker.snapshot(MODEL_FALLBACK_CHAIN),
    }


@app.get("/history")
def get_history(limit: int = FastAPIQuery(default=10, ge=1, le=25)) -> dict[str, Any]:
    """Return recent chat & telemetry records from Firestore for the console UI."""
    if db is None:
        log_json(
            logging.WARNING,
            "History requested while Firestore is unavailable",
            event="history_firestore_unavailable",
        )
        return {
            "items": [],
            "count": 0,
            "error": "Chat history is currently unavailable",
        }
    try:
        docs = (
            db.collection(FIRESTORE_COLLECTION)
            .order_by("timestamp", direction=firestore.Query.DESCENDING)
            .limit(limit)
            .stream(timeout=FIRESTORE_READ_TIMEOUT_SECONDS)
        )
        items: list[dict[str, Any]] = []
        for doc in docs:
            if not doc.exists:
                continue
            data = doc.to_dict() or {}
            ts = data.get("timestamp")
            items.append(
                {
                    "document_id": doc.id,
                    "prompt": data.get("prompt"),
                    "response": data.get("response"),
                    "mode": data.get("mode", "normal"),
                    "model": data.get("model", GEMINI_MODEL),
                    "requested_model": data.get("requested_model", data.get("model", GEMINI_MODEL)),
                    "fallback_used": bool(data.get("fallback_used", False)),
                    "status": data.get("status", "success"),
                    "status_code": data.get("status_code", 200),
                    "error": data.get("error"),
                    "prompt_tokens": data.get("prompt_tokens", 0) or 0,
                    "completion_tokens": data.get("completion_tokens", 0) or 0,
                    "thoughts_tokens": data.get("thoughts_tokens", 0) or 0,
                    "total_tokens": data.get("total_tokens", 0) or 0,
                    "duration_seconds": data.get("duration_seconds"),
                    "ttft_seconds": data.get("ttft_seconds"),
                    "trace_id": data.get("trace_id"),
                    "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else None,
                }
            )
        return {"items": items, "count": len(items)}
    except Exception as exc:
        log_json(
            logging.WARNING,
            "Failed to load history from Firestore",
            event="history_read_error",
            error=str(exc),
        )
        return {
            "items": [],
            "count": 0,
            "error": "Failed to load chat history. Please try again later.",
        }


@app.post("/chat")
def chat(request: ChatRequest, background_tasks: BackgroundTasks):
    start_time = time.perf_counter()

    with tracer.start_as_current_span(
        "POST /chat",
        kind=SpanKind.SERVER,
        attributes={
            "http.method": "POST",
            "http.route": "/chat",
            "llm.mode": request.mode,
            "gen_ai.request.model": GEMINI_MODEL,
        },
    ) as root_span:
        root_ctx = otel_context.get_current()
        trace_id = format(root_span.get_span_context().trace_id, "032x")
        timeout_seconds = (
            HEAVY_TIMEOUT_SECONDS
            if request.mode == "heavy"
            else NORMAL_TIMEOUT_SECONDS
        )

        # Child Span 1: firestore.read
        context_block, messages_loaded, chars_injected, cache_hit = read_chat_context(
            parent_context=root_ctx,
            root_span=root_span,
            trace_id=trace_id,
            mode=request.mode,
            start_time=start_time,
        )

        # Simulated HTTP 429 error mode (Child Spans 2 & 3)
        if request.mode == "error":
            return handle_simulated_429(
                request=request,
                background_tasks=background_tasks,
                root_span=root_span,
                parent_context=root_ctx,
                trace_id=trace_id,
                start_time=start_time,
                timeout_seconds=timeout_seconds,
                stream=False,
            )

        # Child Span 2: gemini.generate_content
        response_text = ""
        prompt_tokens = 0
        completion_tokens = 0
        thoughts_tokens = 0
        total_tokens = 0
        active_model = GEMINI_MODEL
        fallback_used = False

        with tracer.start_as_current_span(
            "gemini.generate_content",
            kind=SpanKind.CLIENT,
            attributes={
                "gen_ai.system": "google_genai",
                "gen_ai.request.model": GEMINI_MODEL,
                "llm.mode": request.mode,
                "llm.prompt_length": len(request.prompt),
                "llm.timeout_seconds": timeout_seconds,
            },
        ) as llm_span:
            llm_span_id = format(llm_span.get_span_context().span_id, "016x")
            try:
                if gemini_client is None:
                    raise RuntimeError("GEMINI_API_KEY is not configured")

                full_prompt = build_prompt_with_context(
                    request.prompt, context_block, request.mode
                )
                candidates, fallback_used = _prepare_candidate_models(
                    llm_span, trace_id, llm_span_id, request.mode, stream=False
                )

                model_idx = 0
                while True:
                    active_model = candidates[model_idx]
                    has_more_fallbacks = model_idx + 1 < len(candidates)
                    attempt_timeout = (
                        NORMAL_FALLBACK_ATTEMPT_TIMEOUT_SECONDS
                        if request.mode == "normal" and has_more_fallbacks
                        else timeout_seconds
                    )
                    current_profile_idx = get_thinking_profile_idx(active_model)
                    gen_config, thinking_label = build_generate_config(
                        request.mode,
                        attempt_timeout,
                        thinking_profile_idx=current_profile_idx,
                    )
                    llm_span.set_attribute("llm.thinking_config", thinking_label)
                    llm_span.set_attribute("gen_ai.response.model", active_model)
                    llm_span.set_attribute("llm.fallback_used", fallback_used)

                    try:
                        gemini_response = gemini_client.models.generate_content(
                            model=active_model,
                            contents=full_prompt,
                            config=gen_config,
                        )
                        model_circuit_breaker.record_success(active_model)
                        break
                    except Exception as exc:
                        if (
                            request.mode == "normal"
                            and current_profile_idx + 1 < len(NORMAL_THINKING_PROFILES)
                            and is_invalid_thinking_argument_error(exc)
                        ):
                            next_idx = current_profile_idx + 1
                            set_thinking_profile_idx(active_model, next_idx)
                            next_label = NORMAL_THINKING_PROFILES[next_idx][0]
                            log_json(
                                logging.WARNING,
                                f"Model rejected {thinking_label}; falling back to {next_label}",
                                trace_id=trace_id,
                                span_id=llm_span_id,
                                model=active_model,
                                error=str(exc),
                            )
                            continue

                        fallback_reason = get_fallback_reason(exc)
                        if fallback_reason is not None:
                            cooldown = (
                                MODEL_QUOTA_COOLDOWN_SECONDS
                                if fallback_reason == "429_quota_exceeded"
                                else None
                            )
                            model_circuit_breaker.record_failure(
                                active_model,
                                fallback_reason,
                                cooldown_override_seconds=cooldown,
                            )
                        if has_more_fallbacks and fallback_reason is not None:
                            prev_model = active_model
                            model_idx += 1
                            active_model = candidates[model_idx]
                            fallback_used = True
                            llm_fallbacks_total.add(
                                1,
                                {
                                    "from_model": prev_model,
                                    "to_model": active_model,
                                    "reason": fallback_reason,
                                    "mode": request.mode,
                                },
                            )
                            llm_span.add_event(
                                "model_fallback",
                                {
                                    "from_model": prev_model,
                                    "to_model": active_model,
                                    "reason": fallback_reason,
                                },
                            )
                            log_json(
                                logging.WARNING,
                                f"{prev_model} failed ({fallback_reason}); falling back to {active_model}",
                                trace_id=trace_id,
                                span_id=llm_span_id,
                                event="model_fallback",
                                mode=request.mode,
                                from_model=prev_model,
                                to_model=active_model,
                                reason=fallback_reason,
                                error=str(exc),
                            )
                            continue
                        raise

                response_text = gemini_response.text or ""
                (
                    prompt_tokens,
                    completion_tokens,
                    thoughts_tokens,
                    total_tokens,
                ) = extract_token_usage(getattr(gemini_response, "usage_metadata", None))

                llm_span.set_attribute("gen_ai.response.model", active_model)
                llm_span.set_attribute("llm.fallback_used", fallback_used)
                llm_span.set_attribute("gen_ai.usage.input_tokens", prompt_tokens)
                llm_span.set_attribute("gen_ai.usage.output_tokens", completion_tokens)
                llm_span.set_attribute("llm.thoughts_tokens", thoughts_tokens)
                llm_span.set_attribute("llm.total_tokens", total_tokens)
                llm_span.set_status(Status(StatusCode.OK))

                token_attrs = {"model": active_model, "mode": request.mode}
                llm_prompt_tokens_total.add(prompt_tokens, token_attrs)
                llm_completion_tokens_total.add(completion_tokens, token_attrs)

            except Exception as exc:
                status_code, public_error = record_llm_failure(
                    exc=exc,
                    llm_span=llm_span,
                    root_span=root_span,
                    trace_id=trace_id,
                    span_id=llm_span_id,
                    mode=request.mode,
                    active_model=active_model,
                    fallback_used=fallback_used,
                    timeout_seconds=timeout_seconds,
                    start_time=start_time,
                    stream=False,
                )
                return JSONResponse(
                    status_code=status_code,
                    content={
                        "error": public_error,
                        "status_code": status_code,
                        "mode": request.mode,
                        "model": active_model,
                        "requested_model": GEMINI_MODEL,
                        "fallback_used": fallback_used,
                        "trace_id": trace_id,
                    },
                    headers={"X-Trace-Id": trace_id},
                )

        # Child Span 3: firestore.write (off critical path via BackgroundTasks)
        total_duration = time.perf_counter() - start_time
        doc_ref = db.collection(FIRESTORE_COLLECTION).document() if db is not None else None
        doc_id = doc_ref.id if doc_ref is not None else None
        history_cache.prepend({"prompt": request.prompt, "response": response_text})
        if doc_ref is not None:
            doc_payload = {
                "prompt": request.prompt,
                "mode": request.mode,
                "model": active_model,
                "requested_model": GEMINI_MODEL,
                "fallback_used": fallback_used,
                "response": response_text,
                "status": "success",
                "status_code": 200,
                "error": None,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "thoughts_tokens": thoughts_tokens,
                "total_tokens": total_tokens,
                "duration_seconds": round(total_duration, 4),
                "trace_id": trace_id,
                "timestamp": firestore.SERVER_TIMESTAMP,
            }
            background_tasks.add_task(
                persist_chat_log_background,
                doc_ref=doc_ref,
                doc_payload=doc_payload,
                parent_context=root_ctx,
                trace_id=trace_id,
                mode=request.mode,
            )

        root_span.set_attribute("gen_ai.response.model", active_model)
        root_span.set_attribute("llm.fallback_used", fallback_used)
        root_span.set_attribute("http.status_code", 200)
        root_span.set_status(Status(StatusCode.OK))
        llm_request_duration_seconds.record(
            total_duration,
            {"model": active_model, "mode": request.mode, "status": "success"},
        )
        log_json(
            logging.INFO,
            "Chat request completed successfully",
            trace_id=trace_id,
            event="chat_success",
            mode=request.mode,
            model=active_model,
            requested_model=GEMINI_MODEL,
            fallback_used=fallback_used,
            status_code=200,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thoughts_tokens=thoughts_tokens,
            total_tokens=total_tokens,
            duration_seconds=round(total_duration, 4),
            context_messages_loaded=messages_loaded,
            context_chars_injected=chars_injected,
            firestore_cache_hit=cache_hit,
            document_id=doc_id,
        )

        return JSONResponse(
            status_code=200,
            content={
                "response": response_text,
                "mode": request.mode,
                "model": active_model,
                "requested_model": GEMINI_MODEL,
                "fallback_used": fallback_used,
                "firestore_cache_hit": cache_hit,
                "trace_id": trace_id,
                "document_id": doc_id,
                "duration_seconds": round(total_duration, 4),
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "thoughts_tokens": thoughts_tokens,
                    "total_tokens": total_tokens,
                },
            },
            headers={"X-Trace-Id": trace_id},
        )


@app.post("/chat/stream")
def chat_stream(request: ChatRequest, background_tasks: BackgroundTasks):
    """Stream Gemini tokens over Server-Sent Events (SSE) with TTFT & OTel telemetry."""
    start_time = time.perf_counter()

    root_span = tracer.start_span(
        "POST /chat/stream",
        kind=SpanKind.SERVER,
        attributes={
            "http.method": "POST",
            "http.route": "/chat/stream",
            "llm.mode": request.mode,
            "llm.stream": True,
            "gen_ai.request.model": GEMINI_MODEL,
        },
    )
    root_ctx = trace.set_span_in_context(root_span)
    trace_id = format(root_span.get_span_context().trace_id, "032x")
    timeout_seconds = (
        HEAVY_TIMEOUT_SECONDS
        if request.mode == "heavy"
        else NORMAL_TIMEOUT_SECONDS
    )

    # Child Span 1: firestore.read
    context_block, messages_loaded, chars_injected, cache_hit = read_chat_context(
        parent_context=root_ctx,
        root_span=root_span,
        trace_id=trace_id,
        mode=request.mode,
        start_time=start_time,
        end_root_on_error=True,
    )

    # Simulated HTTP 429 before opening an SSE stream so HTTP status is 429
    if request.mode == "error":
        return handle_simulated_429(
            request=request,
            background_tasks=background_tasks,
            root_span=root_span,
            parent_context=root_ctx,
            trace_id=trace_id,
            start_time=start_time,
            timeout_seconds=timeout_seconds,
            stream=True,
            end_root_span=True,
        )

    doc_ref = db.collection(FIRESTORE_COLLECTION).document() if db is not None else None
    doc_id = doc_ref.id if doc_ref is not None else None
    full_prompt = build_prompt_with_context(
        request.prompt, context_block, request.mode
    )

    def event_stream():
        response_chunks: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        thoughts_tokens = 0
        total_tokens = 0
        ttft_seconds: float | None = None
        active_model = GEMINI_MODEL
        fallback_used = False
        root_span_id = format(root_span.get_span_context().span_id, "016x")

        # Do NOT attach spans to ContextVar across `yield` boundaries: Starlette's
        # iterate_in_threadpool resumes each `next()` call in a fresh Context copy.
        try:
            yield format_sse(
                "start",
                {
                    "trace_id": trace_id,
                    "document_id": doc_id,
                    "mode": request.mode,
                    "model": GEMINI_MODEL,
                },
            )

            # Child Span 2: gemini.generate_content (streaming + TTFT)
            llm_start = time.perf_counter()
            llm_span = tracer.start_span(
                "gemini.generate_content",
                context=root_ctx,
                kind=SpanKind.CLIENT,
                attributes={
                    "gen_ai.system": "google_genai",
                    "gen_ai.request.model": GEMINI_MODEL,
                    "llm.mode": request.mode,
                    "llm.stream": True,
                    "llm.prompt_length": len(request.prompt),
                    "llm.timeout_seconds": timeout_seconds,
                },
            )
            llm_span_id = format(llm_span.get_span_context().span_id, "016x")
            stream_failed = False
            try:
                if gemini_client is None:
                    raise RuntimeError("GEMINI_API_KEY is not configured")

                candidates, fallback_used = _prepare_candidate_models(
                    llm_span, trace_id, llm_span_id, request.mode, stream=True
                )

                last_usage = None
                model_idx = 0
                while True:
                    active_model = candidates[model_idx]
                    has_more_fallbacks = model_idx + 1 < len(candidates)
                    attempt_timeout = (
                        NORMAL_FALLBACK_ATTEMPT_TIMEOUT_SECONDS
                        if request.mode == "normal" and has_more_fallbacks
                        else timeout_seconds
                    )
                    current_profile_idx = get_thinking_profile_idx(active_model)
                    gen_config, thinking_label = build_generate_config(
                        request.mode,
                        attempt_timeout,
                        thinking_profile_idx=current_profile_idx,
                    )
                    llm_span.set_attribute("llm.thinking_config", thinking_label)
                    llm_span.set_attribute("gen_ai.response.model", active_model)
                    llm_span.set_attribute("llm.fallback_used", fallback_used)

                    try:
                        stream_iter = gemini_client.models.generate_content_stream(
                            model=active_model,
                            contents=full_prompt,
                            config=gen_config,
                        )
                        for chunk in stream_iter:
                            chunk_usage = getattr(chunk, "usage_metadata", None)
                            if chunk_usage is not None:
                                last_usage = chunk_usage

                            chunk_text = getattr(chunk, "text", None) or ""
                            if chunk_text:
                                if ttft_seconds is None:
                                    ttft_seconds = time.perf_counter() - llm_start
                                    llm_span.set_attribute(
                                        "llm.ttft_seconds",
                                        round(ttft_seconds, 4),
                                    )
                                    llm_ttft_seconds.record(
                                        ttft_seconds,
                                        {
                                            "model": active_model,
                                            "mode": request.mode,
                                        },
                                    )
                                response_chunks.append(chunk_text)
                                yield format_sse("token", {"text": chunk_text})
                        model_circuit_breaker.record_success(active_model)
                        break
                    except Exception as exc:
                        if (
                            request.mode == "normal"
                            and not response_chunks
                            and current_profile_idx + 1 < len(NORMAL_THINKING_PROFILES)
                            and is_invalid_thinking_argument_error(exc)
                        ):
                            next_idx = current_profile_idx + 1
                            set_thinking_profile_idx(active_model, next_idx)
                            next_label = NORMAL_THINKING_PROFILES[next_idx][0]
                            log_json(
                                logging.WARNING,
                                f"Model rejected {thinking_label}; falling back to {next_label}",
                                trace_id=trace_id,
                                span_id=llm_span_id,
                                model=active_model,
                                stream=True,
                                error=str(exc),
                            )
                            continue

                        fallback_reason = get_fallback_reason(exc)
                        if fallback_reason is not None:
                            cooldown = (
                                MODEL_QUOTA_COOLDOWN_SECONDS
                                if fallback_reason == "429_quota_exceeded"
                                else None
                            )
                            model_circuit_breaker.record_failure(
                                active_model,
                                fallback_reason,
                                cooldown_override_seconds=cooldown,
                            )
                        if (
                            has_more_fallbacks
                            and not response_chunks
                            and fallback_reason is not None
                        ):
                            prev_model = active_model
                            model_idx += 1
                            active_model = candidates[model_idx]
                            fallback_used = True
                            llm_fallbacks_total.add(
                                1,
                                {
                                    "from_model": prev_model,
                                    "to_model": active_model,
                                    "reason": fallback_reason,
                                    "mode": request.mode,
                                },
                            )
                            llm_span.add_event(
                                "model_fallback",
                                {
                                    "from_model": prev_model,
                                    "to_model": active_model,
                                    "reason": fallback_reason,
                                },
                            )
                            log_json(
                                logging.WARNING,
                                f"{prev_model} failed ({fallback_reason}); falling back to {active_model}",
                                trace_id=trace_id,
                                span_id=llm_span_id,
                                event="model_fallback",
                                mode=request.mode,
                                from_model=prev_model,
                                to_model=active_model,
                                reason=fallback_reason,
                                stream=True,
                                error=str(exc),
                            )
                            continue
                        raise

                (
                    prompt_tokens,
                    completion_tokens,
                    thoughts_tokens,
                    total_tokens,
                ) = extract_token_usage(last_usage)

                llm_span.set_attribute("gen_ai.response.model", active_model)
                llm_span.set_attribute("llm.fallback_used", fallback_used)
                llm_span.set_attribute("gen_ai.usage.input_tokens", prompt_tokens)
                llm_span.set_attribute(
                    "gen_ai.usage.output_tokens", completion_tokens
                )
                llm_span.set_attribute("llm.thoughts_tokens", thoughts_tokens)
                llm_span.set_attribute("llm.total_tokens", total_tokens)
                llm_span.set_status(Status(StatusCode.OK))

                token_attrs = {"model": active_model, "mode": request.mode}
                llm_prompt_tokens_total.add(prompt_tokens, token_attrs)
                llm_completion_tokens_total.add(completion_tokens, token_attrs)

            except Exception as exc:
                stream_failed = True
                status_code, public_error = record_llm_failure(
                    exc=exc,
                    llm_span=llm_span,
                    root_span=root_span,
                    trace_id=trace_id,
                    span_id=llm_span_id,
                    mode=request.mode,
                    active_model=active_model,
                    fallback_used=fallback_used,
                    timeout_seconds=timeout_seconds,
                    start_time=start_time,
                    stream=True,
                )
                yield format_sse(
                    "error",
                    {
                        "error": public_error,
                        "status_code": status_code,
                        "mode": request.mode,
                        "model": active_model,
                        "requested_model": GEMINI_MODEL,
                        "fallback_used": fallback_used,
                        "trace_id": trace_id,
                    },
                )
            finally:
                llm_span.end()

            if stream_failed:
                return

            # Child Span 3: firestore.write (async background after stream ends)
            full_response = "".join(response_chunks)
            total_duration = time.perf_counter() - start_time
            history_cache.prepend(
                {"prompt": request.prompt, "response": full_response}
            )
            if doc_ref is not None:
                doc_payload = {
                    "prompt": request.prompt,
                    "mode": request.mode,
                    "model": active_model,
                    "requested_model": GEMINI_MODEL,
                    "fallback_used": fallback_used,
                    "response": full_response,
                    "status": "success",
                    "status_code": 200,
                    "error": None,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "thoughts_tokens": thoughts_tokens,
                    "total_tokens": total_tokens,
                    "ttft_seconds": (
                        round(ttft_seconds, 4) if ttft_seconds is not None else None
                    ),
                    "duration_seconds": round(total_duration, 4),
                    "trace_id": trace_id,
                    "timestamp": firestore.SERVER_TIMESTAMP,
                }
                background_tasks.add_task(
                    persist_chat_log_background,
                    doc_ref=doc_ref,
                    doc_payload=doc_payload,
                    parent_context=root_ctx,
                    trace_id=trace_id,
                    mode=request.mode,
                )

            root_span.set_attribute("gen_ai.response.model", active_model)
            root_span.set_attribute("llm.fallback_used", fallback_used)
            root_span.set_attribute("http.status_code", 200)
            root_span.set_status(Status(StatusCode.OK))
            llm_request_duration_seconds.record(
                total_duration,
                {"model": active_model, "mode": request.mode, "status": "success"},
            )
            log_json(
                logging.INFO,
                "Streaming chat request completed successfully",
                trace_id=trace_id,
                span_id=root_span_id,
                event="chat_stream_success",
                mode=request.mode,
                model=active_model,
                requested_model=GEMINI_MODEL,
                fallback_used=fallback_used,
                stream=True,
                status_code=200,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                thoughts_tokens=thoughts_tokens,
                total_tokens=total_tokens,
                ttft_seconds=(
                    round(ttft_seconds, 4) if ttft_seconds is not None else None
                ),
                duration_seconds=round(total_duration, 4),
                context_messages_loaded=messages_loaded,
                context_chars_injected=chars_injected,
                firestore_cache_hit=cache_hit,
                document_id=doc_id,
            )
            yield format_sse(
                "done",
                {
                    "trace_id": trace_id,
                    "document_id": doc_id,
                    "mode": request.mode,
                    "model": active_model,
                    "requested_model": GEMINI_MODEL,
                    "fallback_used": fallback_used,
                    "firestore_cache_hit": cache_hit,
                    "ttft_seconds": (
                        round(ttft_seconds, 4) if ttft_seconds is not None else None
                    ),
                    "duration_seconds": round(total_duration, 4),
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "thoughts_tokens": thoughts_tokens,
                        "total_tokens": total_tokens,
                    },
                },
            )
        finally:
            root_span.end()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Trace-Id": trace_id,
        },
    )

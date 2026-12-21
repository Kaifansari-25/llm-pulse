import contextvars
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
from fastapi import BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from google.genai import errors as genai_errors
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, MetricExportResult
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode


class _NoOpSpanExporter:
    def export(self, _spans):
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis: int = 30000):
        return True


class _NoOpMetricExporter:
    _preferred_temporality = {}
    _preferred_aggregation = {}

    def export(self, _metrics_data, timeout_millis: float = 10_000, **_kwargs):
        return MetricExportResult.SUCCESS

    def force_flush(self, timeout_millis: float = 10_000):
        return True

    def shutdown(self, timeout_millis: float = 30_000, **_kwargs):
        pass


# Patch external OTLP exporters before importing main so tests run fast and
# cleanly in CI/offline environments without requiring Firebase or OTLP secrets.
with (
    patch(
        "opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter",
        return_value=_NoOpSpanExporter(),
    ),
    patch(
        "opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter",
        return_value=_NoOpMetricExporter(),
    ),
):
    import main


def _make_doc(prompt: str, response: str):
    snap = MagicMock()
    snap.exists = True
    snap.to_dict.return_value = {"prompt": prompt, "response": response}
    return snap


def _run_bg_tasks(bg: BackgroundTasks) -> None:
    for task in bg.tasks:
        task.func(*task.args, **task.kwargs)


def _consume_across_contexts(iterator) -> list[str]:
    """Mimic Starlette iterate_in_threadpool executing each next() in a new ContextVar copy."""
    out: list[str] = []
    while True:
        ctx = contextvars.copy_context()
        try:
            out.append(ctx.run(next, iterator))
        except StopIteration:
            break
    return out


def _parse_sse(raw_chunks: list[str]) -> list[tuple[str | None, dict]]:
    events = []
    for raw in raw_chunks:
        ev_name = None
        ev_data = {}
        for line in raw.strip().splitlines():
            if line.startswith("event: "):
                ev_name = line[len("event: ") :]
            elif line.startswith("data: "):
                ev_data = json.loads(line[len("data: ") :])
        events.append((ev_name, ev_data))
    return events


class LLMPulseBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mem_span_exporter = InMemorySpanExporter()
        main.tracer_provider.add_span_processor(
            SimpleSpanProcessor(cls.mem_span_exporter)
        )

        cls.mem_metric_reader = InMemoryMetricReader()
        cls.test_meter_provider = MeterProvider(
            resource=main.resource, metric_readers=[cls.mem_metric_reader]
        )
        test_meter = cls.test_meter_provider.get_meter("llm_pulse.tests")
        main.llm_prompt_tokens_total = test_meter.create_counter(
            "llm_prompt_tokens_total", unit="1"
        )
        main.llm_completion_tokens_total = test_meter.create_counter(
            "llm_completion_tokens_total", unit="1"
        )
        main.llm_request_duration_seconds = test_meter.create_histogram(
            "llm_request_duration_seconds", unit="s"
        )
        main.llm_ttft_seconds = test_meter.create_histogram(
            "llm_ttft_seconds", unit="s"
        )
        main.llm_errors_total = test_meter.create_counter("llm_errors_total", unit="1")
        main.llm_fallbacks_total = test_meter.create_counter(
            "llm_fallbacks_total", unit="1"
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.test_meter_provider.shutdown()
        main.tracer_provider.shutdown()
        main.meter_provider.shutdown()

    def setUp(self) -> None:
        self.mem_span_exporter.clear()
        main.history_cache.clear()
        main.model_circuit_breaker.clear()

        self.fake_doc_ref = MagicMock()
        self.fake_doc_ref.id = "test-doc-001"
        self.fake_collection = MagicMock()
        self.fake_collection.order_by.return_value.limit.return_value.stream.side_effect = (
            lambda **kw: [_make_doc("P" * 300, "R" * 500)]
        )
        self.fake_collection.document.return_value = self.fake_doc_ref
        self.fake_db = MagicMock()
        self.fake_db.collection.return_value = self.fake_collection
        main.db = self.fake_db

        self.fake_gemini = MagicMock()
        main.gemini_client = self.fake_gemini
        main.warmup_firestore_cache()

    def test_frontend_and_health_routes(self) -> None:
        resp = main.serve_frontend()
        self.assertIsInstance(resp, FileResponse)
        self.assertTrue(resp.path.endswith("index.html"))

        h = main.health()
        self.assertEqual(h["status"], "ok")
        self.assertTrue(h["cache_warm"])
        self.assertEqual(h["model"], main.GEMINI_MODEL)

    def test_prompt_truncation_async_write_and_3_sibling_spans(self) -> None:
        self.fake_gemini.models.generate_content.return_value = SimpleNamespace(
            text="Concise answer",
            usage_metadata=SimpleNamespace(
                prompt_token_count=40,
                candidates_token_count=12,
                thoughts_token_count=0,
                total_token_count=52,
            ),
        )
        bg = BackgroundTasks()
        res = main.chat(main.ChatRequest(prompt="Hello", mode="normal"), bg)
        self.assertEqual(res.status_code, 200)
        body = json.loads(res.body.decode())
        self.assertTrue(body["firestore_cache_hit"])
        self.assertEqual(self.fake_doc_ref.set.call_count, 0)

        sent_prompt = self.fake_gemini.models.generate_content.call_args.kwargs[
            "contents"
        ]
        self.assertNotIn("P" * 201, sent_prompt)
        self.assertNotIn("R" * 201, sent_prompt)

        _run_bg_tasks(bg)
        self.assertEqual(self.fake_doc_ref.set.call_count, 1)

        spans = self.mem_span_exporter.get_finished_spans()
        names = {s.name for s in spans}
        self.assertEqual(
            names,
            {"POST /chat", "firestore.read", "gemini.generate_content", "firestore.write"},
        )
        root = next(s for s in spans if s.name == "POST /chat")
        for child_name in ("firestore.read", "gemini.generate_content", "firestore.write"):
            child = next(s for s in spans if s.name == child_name)
            self.assertEqual(child.context.trace_id, root.context.trace_id)
            self.assertEqual(child.parent.span_id, root.context.span_id)

    def test_circuit_breaker_and_429_503_failover(self) -> None:
        err_429 = genai_errors.ClientError(
            429,
            {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
        )
        err_503 = genai_errors.ServerError(
            503,
            {"error": {"code": 503, "message": "High demand", "status": "UNAVAILABLE"}},
        )
        calls_1: list[str] = []

        def fake_gen(**kwargs):
            calls_1.append(kwargs["model"])
            if kwargs["model"] == "gemini-4-helium":
                raise err_429
            if kwargs["model"] == "gemini-4-hydrogen":
                raise err_503
            if kwargs["model"] == "gemini-3.8-flash":
                raise httpx.ReadTimeout("timed out")
            return SimpleNamespace(
                text="Served by flash-lite",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=30,
                    candidates_token_count=8,
                    thoughts_token_count=0,
                    total_token_count=38,
                ),
            )

        self.fake_gemini.models.generate_content.side_effect = fake_gen
        bg1 = BackgroundTasks()
        r1 = main.chat(main.ChatRequest(prompt="Req 1", mode="normal"), bg1)
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(calls_1, main.MODEL_FALLBACK_CHAIN)

        # Second call skips all 3 open-circuit models directly
        calls_2: list[str] = []
        self.fake_gemini.models.generate_content.side_effect = lambda **kw: (
            calls_2.append(kw["model"])
            or SimpleNamespace(
                text="Direct flash-lite",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=30,
                    candidates_token_count=8,
                    thoughts_token_count=0,
                    total_token_count=38,
                ),
            )
        )
        bg2 = BackgroundTasks()
        r2 = main.chat(main.ChatRequest(prompt="Req 2", mode="normal"), bg2)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(calls_2, ["gemini-3.5-flash-lite"])

    def test_streaming_sse_cross_context_and_simulated_429(self) -> None:
        def fake_stream(**_kwargs):
            yield SimpleNamespace(text="Hello ", usage_metadata=None)
            yield SimpleNamespace(
                text="stream!",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=25,
                    candidates_token_count=5,
                    thoughts_token_count=0,
                    total_token_count=30,
                ),
            )

        self.fake_gemini.models.generate_content_stream.side_effect = fake_stream
        bg = BackgroundTasks()
        res = main.chat_stream(main.ChatRequest(prompt="Stream hi", mode="normal"), bg)
        frames = _consume_across_contexts(res.body_iterator.ag_frame.f_locals["iterator"])
        events = _parse_sse(frames)
        self.assertEqual([e[0] for e in events], ["start", "token", "token", "done"])
        self.assertIsNotNone(events[-1][1]["ttft_seconds"])
        _run_bg_tasks(bg)

        # Simulated 429 error mode
        bg_err = BackgroundTasks()
        r_err = main.chat(main.ChatRequest(prompt="Trigger 429", mode="error"), bg_err)
        self.assertEqual(r_err.status_code, 429)
        _run_bg_tasks(bg_err)
        spans = self.mem_span_exporter.get_finished_spans()
        self.assertTrue(
            any(
                s.name == "gemini.generate_content"
                and s.status.status_code == StatusCode.ERROR
                for s in spans
            )
        )
        err_body = json.loads(r_err.body.decode())
        self.assertIn("Simulated HTTP 429", err_body["error"])

    def test_error_responses_are_sanitized(self) -> None:
        # /chat failure must not leak raw internal exception details
        self.fake_gemini.models.generate_content.side_effect = RuntimeError(
            "INTERNAL_SECRET_KEY_12345 on host 10.0.0.42"
        )
        bg = BackgroundTasks()
        res = main.chat(main.ChatRequest(prompt="Fail safely", mode="normal"), bg)
        self.assertEqual(res.status_code, 502)
        body = json.loads(res.body.decode())
        self.assertNotIn("detail", body)
        self.assertNotIn("INTERNAL_SECRET_KEY_12345", body["error"])
        self.assertNotIn("10.0.0.42", body["error"])

        # /chat/stream failure must not leak raw internal exception details
        self.fake_gemini.models.generate_content_stream.side_effect = RuntimeError(
            "INTERNAL_STREAM_SECRET_999"
        )
        bg_stream = BackgroundTasks()
        stream_res = main.chat_stream(
            main.ChatRequest(prompt="Stream fail safely", mode="normal"), bg_stream
        )
        frames = _consume_across_contexts(
            stream_res.body_iterator.ag_frame.f_locals["iterator"]
        )
        events = _parse_sse(frames)
        self.assertEqual([e[0] for e in events], ["start", "error"])
        self.assertNotIn("detail", events[-1][1])
        self.assertNotIn("INTERNAL_STREAM_SECRET_999", events[-1][1]["error"])

        # /history failure must not leak raw Firestore exception text
        self.fake_collection.order_by.return_value.limit.return_value.stream.side_effect = (
            RuntimeError("INTERNAL_FIRESTORE_PATH=/secret/key.json")
        )
        hist = main.get_history(limit=5)
        self.assertEqual(hist["items"], [])
        self.assertEqual(hist["count"], 0)
        self.assertNotIn("INTERNAL_FIRESTORE_PATH", hist["error"])

    def test_missing_firestore_key_and_uninitialized_db_are_graceful(self) -> None:
        with patch.object(
            main, "FIREBASE_KEY_PATH", PROJECT_ROOT / "nonexistent-firebase-key.json"
        ):
            self.assertIsNone(main.init_firestore())

        main.db = None
        main.history_cache.clear()
        h = main.health()
        self.assertEqual(h["status"], "ok")
        self.assertFalse(h["firestore_connected"])

        hist = main.get_history(limit=5)
        self.assertEqual(hist["items"], [])
        self.assertEqual(hist["count"], 0)
        self.assertIn("error", hist)

        with self.assertRaises(HTTPException) as ctx:
            main.chat(main.ChatRequest(prompt="No DB", mode="normal"), BackgroundTasks())
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(
            ctx.exception.detail["error"], "Failed to read context from Firestore"
        )

    def test_cors_origins_parsing_and_timeout_detection(self) -> None:
        self.assertEqual(main.parse_cors_origins(None), ["*"])
        self.assertEqual(main.parse_cors_origins("   "), ["*"])
        self.assertEqual(
            main.parse_cors_origins(" https://app.example.com , http://localhost:3000 , "),
            ["https://app.example.com", "http://localhost:3000"],
        )
        self.assertTrue(main.is_timeout_exception(TimeoutError("timeout")))
        self.assertTrue(main.is_timeout_exception(httpx.ReadTimeout("read timeout")))
        self.assertFalse(main.is_timeout_exception(ValueError("unrelated error")))


if __name__ == "__main__":
    unittest.main()

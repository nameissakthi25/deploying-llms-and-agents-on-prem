"""Tracing. Every request becomes a tree you can open afterwards.

Spans are written by hand rather than by auto-instrumenting LangChain, because
the point of the demo is to SEE supervisor -> worker -> tool, and an
auto-instrumented graph buries that under framework internals.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

# Only spans we actually asked for. Installing guardrails-ai pulls in
# traceloop-sdk, which pulls in 39 opentelemetry-instrumentation-* packages --
# including FastAPI. The result is that Chainlit's own web server starts
# tracing every avatar fetch and /user poll into the same project, and the
# agent trees you came to look at are buried under hundreds of
# `fastapi.endpoint` and `GET /avatars/{id}` spans.
#
# Nothing asked for that. It arrived as a transitive dependency of a PII
# validator.
KEEP_SCOPES = ("spotify-dj", "openinference")


class OurSpansOnly(SimpleSpanProcessor):
    def on_end(self, span) -> None:
        scope = getattr(span, "instrumentation_scope", None)
        name = getattr(scope, "name", "") or ""
        if name.startswith(KEEP_SCOPES):
            super().on_end(span)

PROJECT = os.environ.get("PHOENIX_PROJECT_NAME", "spotify-dj")

_tracer = None


def setup_tracing():
    """Wire the exporter once, auto-instrument the OpenAI client, return a tracer.

    Deliberately plain OTel rather than phoenix.otel's register(): that helper
    pins an older opentelemetry and blows up with
    `'HTTPSpanExporter' object has no attribute '_headers'` against current
    versions. Phoenix only needs OTLP spans and a project name in the resource,
    which is all this is.
    """
    global _tracer
    if _tracer is None:
        provider = TracerProvider(
            resource=Resource.create({"openinference.project.name": PROJECT})
        )
        provider.add_span_processor(
            # Simple, not batching: spans show up in the UI the moment they end.
            # In production you want batching; in a demo you want the room to
            # watch it land while you are still talking.
            OurSpansOnly(
                OTLPSpanExporter(
                    endpoint=os.environ.get(
                        "PHOENIX_COLLECTOR_ENDPOINT",
                        "http://127.0.0.1:6006/v1/traces",
                    )
                )
            )
        )
        trace.set_tracer_provider(provider)
        OpenAIInstrumentor().instrument(tracer_provider=provider)
        _tracer = trace.get_tracer("spotify-dj")
    return _tracer


def tracer():
    return setup_tracing()


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    if ctx and ctx.trace_id:
        return format(ctx.trace_id, "032x")
    return None


@contextmanager
def guard_span(name: str, backend: str = "hand"):
    """A span per guard decision, so a refusal is visible in the trace.

    A guard that silently returns None leaves nothing behind. This is what
    turns "it refused" into "it refused, here, for this reason".
    """
    from agents.guards import GuardRejection

    with tracer().start_as_current_span(name) as span:
        span.set_attribute("guardrail.name", name)
        span.set_attribute("guardrail.backend", backend)
        try:
            yield span
        except GuardRejection as e:
            span.set_attribute("guardrail.passed", False)
            span.set_attribute("guardrail.reason", e.reason)
            raise
        else:
            span.set_attribute("guardrail.passed", True)


@contextmanager
def tool_span(agent: str, tool: str, args: dict):
    with tracer().start_as_current_span(f"tool:{tool}") as span:
        span.set_attribute("tool.name", tool)
        span.set_attribute("tool.agent", agent)
        for k, v in list(args.items())[:6]:
            span.set_attribute(f"tool.arg.{k}", str(v)[:200])
        yield span

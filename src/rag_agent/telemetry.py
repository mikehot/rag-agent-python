"""Minimal, privacy-bounded OpenTelemetry tracing.

Code paths use only the OpenTelemetry *API*, which does nothing until a provider is configured, so
tracing costs nothing while it is off (the default). ``RAG_AGENT_TRACING=console`` prints spans to
standard output; ``RAG_AGENT_TRACING=otlp`` exports spans over OTLP/HTTP (compatible with Langfuse,
Arize Phoenix, Jaeger, and standard OTel collectors).

What a span may carry is decided here, once. Spans describe *behaviour* using both the service's
existing keys and standard OpenTelemetry GenAI semantic conventions (``gen_ai.*``): durations,
counts, outcomes, model name, finish reason, and token counts. They never carry the question, the
answer, tool arguments, retrieved text, a bearer token, a username, or a session id: each of those
is user data or a secret, and a trace backend is rarely held to the same access rules as the
knowledge base.
"""

from __future__ import annotations

import sys
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Tracer

_NAME = "rag_agent"
_tracer: Tracer = trace.get_tracer(_NAME)
_managed_provider: Any | None = None

# The only attribute keys any span in this package sets. Tests assert that nothing else appears.
# GenAI content attributes (gen_ai.prompt, gen_ai.input.messages, gen_ai.tool.call.arguments, etc.)
# are intentionally excluded.
ALLOWED_ATTRIBUTES = frozenset(
    {
        "agent.engine",
        "agent.policy",
        "agent.streaming",
        "agent.has_history",
        "agent.stop_reason",
        "agent.turns",
        "agent.tool_calls",
        "agent.retrieved",
        "agent.cited_documents",
        "gen_ai.operation.name",
        "gen_ai.agent.name",
        "gen_ai.request.model",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.response.finish_reasons",
        "gen_ai.tool.name",
        "llm.model",
        "llm.streaming",
        "llm.finish_reason",
        "llm.completion_tokens",
        "llm.tool_calls",
        "tool.name",
        "tool.outcome",
        "tool.is_error",
    }
)


def tracer() -> Tracer:
    return _tracer


def _shutdown_managed_provider() -> None:
    global _managed_provider
    if _managed_provider is not None:
        provider = _managed_provider
        _managed_provider = None
        provider.shutdown()


def use_provider(provider: Any) -> None:
    """Route this package's spans to ``provider`` (used by setup and by tests)."""
    global _tracer
    _tracer = provider.get_tracer(_NAME)


def reset() -> None:
    global _tracer
    _shutdown_managed_provider()
    _tracer = trace.get_tracer(_NAME)


def configure(mode: str, *, otlp_endpoint: str = "") -> None:
    """Configure tracing: ``off`` (inert), ``console`` (stdout), or ``otlp`` (OTLP/HTTP)."""
    global _managed_provider
    if mode == "off":
        return
    if mode not in ("console", "otlp"):
        raise ValueError(f"unknown tracing mode {mode!r}; expected 'off', 'console', or 'otlp'")
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider

    _shutdown_managed_provider()
    provider = TracerProvider(resource=Resource.create({"service.name": "rag-agent-python"}))
    if mode == "console":
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stdout)))
    else:
        endpoint = otlp_endpoint.strip()
        if endpoint and not endpoint.startswith(("http://", "https://")):
            raise ValueError("otlp_endpoint must start with http:// or https://")
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        exporter = OTLPSpanExporter(endpoint=endpoint) if endpoint else OTLPSpanExporter()
        provider.add_span_processor(BatchSpanProcessor(exporter))
    _managed_provider = provider
    use_provider(provider)


def set_attributes(span: Any, **attributes: Any) -> None:
    for key, value in attributes.items():
        name = key.replace("__", ".")
        if name not in ALLOWED_ATTRIBUTES:
            raise ValueError(f"span attribute {name!r} is not on the allow-list")
        span.set_attribute(name, value)

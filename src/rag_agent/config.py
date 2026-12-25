from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from RAG_AGENT_* environment variables.

    The service holds no knowledge-base credentials: every request carries the caller's own bearer
    token, which is forwarded to the knowledge base unchanged. Only the model server's key (if any)
    is configured here, and it never appears in responses or logs.
    """

    model_config = SettingsConfigDict(env_prefix="RAG_AGENT_", extra="ignore")

    kb_base_url: str = "http://localhost:8080"
    request_timeout_seconds: float = 30.0

    llm_base_url: str = "http://localhost:1234/v1"
    llm_model: str = "google/gemma-4-26b-a4b-qat"
    llm_api_key: str = ""
    llm_reasoning_effort: str = ""
    llm_timeout_seconds: float = 120.0

    # "loop" is the reference implementation; "graph" is the same agent as a LangGraph StateGraph.
    engine: Literal["loop", "graph"] = "loop"

    # "single" is what every evaluation before the cross-document one measured; "decompose" adds
    # one prompt paragraph asking the model to split multi-part questions (see the cross-document
    # report).
    policy: Literal["single", "decompose"] = "single"

    # "off" (default), "console" (stdout), or "otlp" (OTLP/HTTP exporter, e.g. Langfuse/Phoenix).
    # Spans carry allow-listed operational/gen_ai.* attributes only, never user text or secrets.
    tracing: Literal["off", "console", "otlp"] = "off"
    # Optional OTLP/HTTP trace endpoint (e.g. http://127.0.0.1:4318/v1/traces). When empty in
    # "otlp" mode, the OpenTelemetry SDK falls back to OTEL_EXPORTER_OTLP_TRACES_ENDPOINT /
    # OTEL_EXPORTER_OTLP_ENDPOINT (and reads headers from OTEL_EXPORTER_OTLP_HEADERS).
    otlp_endpoint: str = ""

    # Largest request body accepted. A question is at most 2000 characters (12 KB even when every
    # one is escaped as \\uXXXX), so this only stops bodies that are meant to exhaust memory.
    max_body_bytes: int = 65536

    session_ttl_seconds: float = 1800.0
    max_sessions: int = 1000
    # Most sessions one token may hold; at the limit its own oldest is dropped, never another
    # owner's. 0 = no per-owner limit.
    max_sessions_per_owner: int = Field(default=20, ge=0)
    # Optional SQLite file path to persist sessions across restarts / workers; empty = in-memory.
    session_db_path: str = ""

    # Most /ask and /ask/stream requests running at once; the rest get 429 + Retry-After.
    # 0 (default) = unlimited, i.e. the behaviour of every earlier version.
    max_concurrent_asks: int = Field(default=0, ge=0)

    max_turns: int = 4
    max_tool_calls: int = 3

    # In a remembered conversation a final reply is accepted only after a successful retrieval in
    # the current turn (see the revocation report). Off exists for comparison only.
    enforce_retrieval: bool = True


def unknown_settings(environ: dict[str, str]) -> list[str]:
    """Names of RAG_AGENT_* variables that this version does not know.

    Settings ignore extras on purpose (a shared environment may carry unrelated variables), but a
    misspelled or unsupported RAG_AGENT_* name would otherwise be dropped silently and the service
    would run with a default the operator did not intend.
    """
    known = {f"RAG_AGENT_{name}".upper() for name in Settings.model_fields}
    return sorted(
        k for k in environ if k.upper().startswith("RAG_AGENT_") and k.upper() not in known
    )

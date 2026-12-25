# rag-agent-python

A small Python service that sits **in front of** an existing Java RAG knowledge base and gives it an
agent: it decides which knowledge-base tool to call, calls it over [MCP](https://modelcontextprotocol.io/)
with the caller's identity, and answers from what comes back.

It deliberately does **not** re-implement chunking, embeddings, or vector search. Those live in the Java
service ([`mikehot/rag-knowledge-base`](https://github.com/mikehot/rag-knowledge-base)), which also owns
access control, citations, and the safety checks. This repository owns the part that is naturally Python:
orchestration, tool selection, and evaluating whether the agent calls tools correctly.

## Status

A working service with small, pre-registered evaluations. It runs locally against a local model (Gemma 4 26B, Thinking off) or an OpenAI-compatible cloud model (`GLM-5.3-Flash-Event` with `RAG_AGENT_LLM_REASONING_EFFORT=none`); there is no hosted deployment, and every number below comes from datasets of 5 to 27 cases written by one person and scored by literal string matching.

| Piece | State |
|---|---|
| FastAPI app, `GET /health` | done |
| `POST /ask`, `POST /ask/stream` | done: bounded agent loop with the caller's own bearer token; SSE streaming; opt-in conversation memory |
| MCP client for the Java service | done: offline contract tests + 12 live tests (skipped without a knowledge base) |
| Bounded tool-calling loop | done: turn and tool-call limits, local argument validation, hidden scope arguments |
| LangGraph version of the same agent | done: `RAG_AGENT_ENGINE=graph`; identical to the loop on scripted scenarios (including remembered conversations); same pass counts on 5 live sets; see [the report](evaluation/reports/langgraph-local-2026-10-14.md) |
| Tool-call evaluation | done: 26 dev + 27 held-out cases, one run per cell; see [the report](evaluation/reports/tool-calls-v1-local-2026-10-14.md) |
| Cross-document questions | done, **opt-in**: `RAG_AGENT_POLICY=decompose`. On 12 compound questions the Java single retrieval passed 6, the agent 9, decomposition 12, with the held-out control unchanged (26/27); an observation on twelve questions, not an established effect ([report](evaluation/reports/cross-document-decomposition-local-2026-10-14.md)) |
| Conversation memory | done, opt-in (in-memory by default, optional SQLite WAL via `RAG_AGENT_SESSION_DB_PATH`); follow-ups 5/8 with a session vs 2/8 without on local Gemma 4 26B ([report](evaluation/reports/multi-turn-local-2026-10-14.md)), and 6/8 × 3 runs on cloud `GLM-5.3-Flash-Event` ([report](evaluation/reports/glm-5.3-flash-eval-2026-11-07.md)) |
| Retrieval enforced on every remembered turn | done: revoked-document repeat 3/3 off, 0/3 on, three valid cases ([report](evaluation/reports/enforce-retrieval-local-2026-10-15.md)) |
| Cloud model evaluation (`GLM-5.3-Flash-Event`) | done (Pre-flight `8/8` + Cell C `multi_turn_v2` × 3 runs): Turn 2 session accuracy 6/8 (`enforced=off`) and 5.33/8 (`enforced=on`), 95.8% spontaneous Turn-2 re-retrieval even with `enforced=off`, 0 ACL leaks across all 6 runs ([report](evaluation/reports/glm-5.3-flash-eval-2026-11-07.md)) |
| OpenTelemetry tracing | done: allow-listed operational + `gen_ai.*` semantic attributes only; `console` and `otlp` (OTLP/HTTP for Langfuse/Phoenix/Jaeger) |
| Docker / compose | done: non-root, read-only filesystem, health check; one-command stack with the Java repository |
| CI | `uv sync --locked`, `ruff check`, `ruff format --check`, `mypy src`, `pytest` on pushes to `main` and on every pull request |
| Demo | scripted drivers (`scripts/demo.py`, `scripts/demo_admin.py`) and a silent 3 min 47 s terminal recording in the Java repository ([notes](docs/DEMO_VIDEO.md)) |

**Not done:** a multi-node shared session store (SQLite WAL persists across single-node restarts, but multi-replica deployments are untested); per-client rate limiting and any load test (a global concurrency cap and per-owner session quota exist, both described below); Cells B (`cross_document_v1`) and D (`revocation_v1`) on a second/third model; a larger or independently written test set; and the fixed refusal after a failed retry has never
been triggered by a live model.

## Try it

The caller's knowledge-base token is forwarded unchanged; this service stores no credentials.

```bash
RAG_AGENT_KB_BASE_URL=http://localhost:8080 \
  uv run uvicorn rag_agent.main:app --port 8090

curl -s -X POST localhost:8090/ask \
  -H "Authorization: Bearer $KB_TOKEN" -H 'Content-Type: application/json' \
  -d '{"question": "Pod 的重启策略有哪些？默认是哪个？"}'
```

| Field | Meaning |
|---|---|
| `answered` | `false` when a limit was reached or the model gave nothing; read `stop_reason` |
| `tool_calls` | every tool the agent tried and how it ended (`ok`, `tool_error`, `rejected_arguments`, ...) |
| `retrieved` | candidates the knowledge base returned; **not citations** |
| `cited_documents` | the subset of `retrieved` whose filename the answer text actually names |

`401` for a missing or rejected token, `502` when the knowledge base or the model server is unreachable.
A model that fails never produces an invented answer.

## Streaming and conversations

```bash
# server-sent events: session, tool_call, delta..., answer, done
curl -N -X POST localhost:8090/ask/stream \
  -H "Authorization: Bearer $KB_TOKEN" -H 'Content-Type: application/json' \
  -d '{"question": "Pod 的重启策略有哪些？", "remember": true}'

# a follow-up that only makes sense with the earlier turn
curl -s -X POST localhost:8090/ask \
  -H "Authorization: Bearer $KB_TOKEN" -H 'Content-Type: application/json' \
  -d '{"question": "那默认值是哪个？", "session_id": "<id from the first call>"}'

curl -s -X DELETE localhost:8090/sessions/<id> -H "Authorization: Bearer $KB_TOKEN"
```

- `delta` events are a preview. The `answer` event is authoritative: it has control markers removed and is
  what `cited_documents` is computed from.
- **Nothing is remembered unless asked.** A session holds earlier questions and final answers only (never
  tool output), is bound to the token that created it, and expires (default 30 minutes, 6 turns, in memory).
  Set `RAG_AGENT_SESSION_DB_PATH` (e.g. `/tmp/rag_agent_sessions.db`) to persist sessions and the owner-hash
  salt in SQLite (WAL mode) across process restarts. Retrieval runs again every turn with the caller's current permissions, and now it is **enforced**: in a
  conversation with earlier turns a final reply is accepted only after a successful retrieval in the
  current turn (one changed retry, then a fixed refusal with `stop_reason="no_retrieval"`; no text is
  streamed before the first retrieval). With enforcement off, a model asked to repeat a document that
  had just been revoked did so verbatim in 3 of 3 valid runs, twice; with it on, 0 of 3, twice, and every
  turn retrieved ([report](evaluation/reports/enforce-retrieval-local-2026-10-15.md)). Three valid cases,
  one model, one revocation path; the stored earlier answer is not erased on revocation, and the
  fixed-refusal path was never exercised by a live model.
  `RAG_AGENT_ENFORCE_RETRIEVAL=false` turns it off, for comparison only.
- Measured on 10 two-turn conversations: memory turned 2/8 follow-ups into 5/8 and retrieval was repeated
  wherever the fact was new, but restated follow-up queries retrieve less reliably than a user's own
  wording ([report](evaluation/reports/multi-turn-local-2026-10-14.md)).

## Tracing

OpenTelemetry spans for every request: `agent.ask` (root) with a child `llm.chat` per model call and a
`tool.call` per tool call. Off by default:

- `RAG_AGENT_TRACING=console` prints finished spans to standard output.
- `RAG_AGENT_TRACING=otlp` exports spans via OTLP/HTTP (compatible with self-hosted **Langfuse**,
  **Arize Phoenix**, **Jaeger**, or any OTel Collector). Set `RAG_AGENT_OTLP_ENDPOINT` (or standard
  `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`) and pass any collector auth headers via standard
  `OTEL_EXPORTER_OTLP_HEADERS`.

Spans carry behaviour only — both the service's keys and OpenTelemetry GenAI semantic conventions
(`gen_ai.operation.name`, `gen_ai.agent.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`,
`gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`, `gen_ai.tool.name`) — plus durations,
counts, and outcomes. **They never carry the question, the answer, tool arguments, retrieved text, a
bearer token, a username or a session id.** The allow-list of attribute names lives in
`src/rag_agent/telemetry.py` and setting any other name (including `gen_ai.prompt` or
`gen_ai.tool.call.arguments`) raises; tests assert that no span in a real request contains any of
those values.

## Run with Docker

The image is built from `uv.lock` only (`uv sync --locked`), runs as an unprivileged user with a read-only
filesystem and no capabilities, and has a health check.

```bash
# the agent alone, pointed at a knowledge base and a model server on the host
docker compose up --build
```

```bash
# database + Java backend + agent from one command (the two repositories must be siblings)
export AI_EMBEDDING_MODEL_ID=text-embedding-bge-m3 AI_TEMPERATURE=0
docker compose -p ragdemo \
  -f ../rag-knowledge-base/docker-compose.yml -f docker-compose.yml -f docker-compose.with-kb.yml \
  up -d --build
```

The model server (LM Studio) still runs on the host, with **Enable Thinking off**. Verified on 2026-10-14:
the whole stack came up in 11 seconds with a warm build cache and answered real questions through the
agent container. Things to know:

- **The first build of the Java image took 16 minutes** on the machine used here: Maven Central answered
  at about 0.7 MB/s from this network and the build prints nothing under `-q`. Later builds hit the cache.
- Relative paths in a layered `-f` command resolve against the *first* file's directory, which is why
  `docker-compose.with-kb.yml` restates the build context.
- The Java compose file pins `container_name`s, so it collides with containers left from an earlier run of
  the same file. Remove those, or give the stack different names with an extra override file.
- A `RAG_AGENT_*` setting this version does not know is ignored on purpose, but a warning is logged at
  startup (it caught a real case where an image predated a setting).

## What was learned so far

A small local model needed four changes before it used the knowledge base correctly through MCP, and one of
them was on the Java side (tool output was cut at 360 characters, hiding evidence that had been retrieved).
The full account, including what the numbers do not show, is in the
[tool-call report](evaluation/reports/tool-calls-v1-local-2026-10-14.md).

## Plan

1. ~~MCP client with contract tests~~, ~~bounded agent loop~~, ~~tool-call evaluation~~, ~~held-out set~~.
2. ~~`POST /ask`, LangGraph version, streaming, opt-in memory, tracing, Docker, demo recording~~.
3. ~~Cloud model evaluation on `multi_turn_v2` and tool-call pre-flight (`GLM-5.3-Flash-Event`)~~.
4. Open: repeats that include a model-server restart; the wrong "not in the knowledge base" answers
   (H2-05); Cells B (`cross_document_v1`) and D (`revocation_v1`) on a second/third model; a session store that survives more than one process.

Everything runs locally against a local model or a configured OpenAI-compatible endpoint. No hosted deployment of this service is assumed.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run uvicorn rag_agent.main:app --reload
```

Live contract tests and the evaluation need a running knowledge base and a model server:

```bash
export RAG_AGENT_LIVE_KB_URL=http://localhost:8080
export RAG_AGENT_LIVE_CREDENTIALS=/path/to/credentials.json   # {actor: {username, password}}
uv run pytest tests/test_live_contract.py
uv run python evaluation/run_tool_eval.py --dataset evaluation/datasets/tool_calls_v1.jsonl \
  --credentials "$RAG_AGENT_LIVE_CREDENTIALS" --label local --out-dir /tmp/tool-eval
```

Configuration comes from `RAG_AGENT_*` environment variables (see `src/rag_agent/config.py`).
The limits and reasoning-related ones:

| Variable | Default | Meaning |
|---|---|---|
| `RAG_AGENT_LLM_REASONING_EFFORT` | `""` | Sent as `reasoning_effort` in chat-completion requests when non-empty (e.g. `"none"` to disable thinking per request on LM Studio or `GLM-5.3-Flash-Event`) |
| `RAG_AGENT_MAX_SESSIONS` | `1000` | Sessions held in memory in total; the oldest is dropped when full |
| `RAG_AGENT_MAX_SESSIONS_PER_OWNER` | `20` | Sessions one token may hold; at the limit that token's **own** least recently used session is dropped, never another user's. `0` = no per-owner limit |
| `RAG_AGENT_MAX_CONCURRENT_ASKS` | `0` | Most `/ask` and `/ask/stream` requests running at once; extra ones get `429` with `Retry-After`. `0` = unlimited (the previous behaviour). `/health` is never counted. Keep it below 40, the size of the server's worker pool |
| `RAG_AGENT_MAX_BODY_BYTES` | `65536` | Largest request body |

Limits that remain: there is no per-client **rate** limit (put one at the gateway); the caps are per
process; a client that disconnects from `/ask/stream` stops the work at the next model or tool call, but a
call already in flight is not interrupted; the non-streaming `/ask` cannot notice a disconnect. Session
quotas are per token, so many distinct tokens still each get their own allowance. Defaults leave the
evaluated behaviour unchanged: the agent loop is untouched and the cap is off.
See [the review](docs/REVIEW-2026-11.md) (M2, M4).
Credentials for the knowledge base are never stored in the repository.

## License

MIT

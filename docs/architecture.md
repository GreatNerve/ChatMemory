# ChatMemory — Architecture

Technical design: local monorepo, Next.js UI, FastAPI + LangGraph backend, a hosted LLM of your choice, Chroma + local embeddings.

## Overview

```
┌──────────────────┐     REST + SSE      ┌─────────────────────────────┐
│  Next.js :3000   │ ──────────────────► │  FastAPI :8000              │
│  (browser UI)    │                     │  LangGraph · services       │
└──────────────────┘                     └───────────┬─────────────────┘
                                                   │
                     ┌─────────────────────────────┼─────────────────────────────┐
                     │                             │                             │
                     ▼                             ▼                             ▼
            ┌────────────────┐           ┌────────────────┐           ┌────────────────┐
            │  ./data/       │           │  Chroma        │           │  Your chosen AI│
            │  workspaces    │           │  per workspace │           │  (API)         │
            └────────────────┘           └────────────────┘           └────────────────┘
                                                   │
                                                   ▼
                                          ┌────────────────┐
                                          │  CUDA / CPU    │
                                          │  e5-large embed│
                                          └────────────────┘
```

**Operator model:** single human on one machine. No accounts. Chat exports stay on disk; only calls to the chosen AI provider leave the machine (Q&A, persona build analysis, persona chat, summarization).

## Process layout

| Process | Port | Role |
|---------|------|------|
| Next.js dev server | 3000 | UI only |
| FastAPI (uvicorn) | 8000 | API, LangGraph, embed, job orchestration |

Two terminals in development. Browser talks only to Next.js and (via fetch) FastAPI.

## Monorepo structure

```
ChatMemory/
├── AGENTS.md
├── CONTEXT.md
├── COMMANDS.md
├── .pre-commit-config.yaml    # ruff on backend/; install from repo root
├── docs/
├── backend/
│   ├── pyproject.toml
│   └── app/
│       ├── main.py
│       ├── api/routes/
│       ├── graphs/            # ingest, qa, persona_train, persona_chat
│       ├── prompts/           # centralised LLM prompt strings (qa, persona_build, persona_chat, routing, validation)
│       ├── services/          # parser, chroma, embed, llm/, evidence, rag_chain, jobs, analytics
│       └── core/              # config, gpu_lock, schemas
├── frontend/
└── data/                      # gitignored runtime root
```

**Git:** single monorepo at repo root (not `backend/.git` only). `.agents/` and `no-push/` are gitignored.

## Layer responsibilities

### Frontend (`frontend/`)

- Neo-brutalism dark UI per [ui-design.md](./ui-design.md)
- TanStack Query for FastAPI; SSE for ingest/persona jobs and persona chat stream
- **Does not** call an LLM, Chroma, or read `data/` directly

### LangGraph (`backend/app/graphs/`)

| Graph | Trigger | Sync/async |
|-------|---------|------------|
| `ingest` | Workspace create + file upload | Async job + SSE |
| `qa` | POST ask | Sync (seconds) |
| `persona_train` | POST train (persona activation) | Async job + SSE |
| `persona_chat` | POST chat / chat/stream | Sync (seconds) |

Persona **summarize** remains a direct route on the `persona_chat` service (no graph).

### Prompts (`backend/app/prompts/`)

Centralised LLM prompt strings — no inline prompt text in services or graphs. See [prompts.md](./prompts.md) for the full function reference.

| Module | Domain |
|--------|--------|
| `qa.py` | Q&A grounded answer |
| `persona_build.py` | Personality, writing style, chat analysis, listening style extraction |
| `persona_chat.py` | System prompt assembly, conversation summarization |
| `validation.py` | Fact-check and rewrite notes |

### Services (`backend/app/services/`)

| Service | Responsibility |
|---------|----------------|
| `parser` + `preprocess` | WhatsApp `.txt` → cleaned messages + speakers |
| `embed` | `multilingual-e5-large` via sentence-transformers (CUDA or CPU) |
| `chroma` | LangChain Chroma collection per workspace |
| `bm25` | Keyword index for hybrid retrieval (cached per workspace; cleared on ingest) |
| `retrieval` | Rank fusion of vector and keyword hits, recency |
| `evidence` | Query plan + shared evidence step for Q&A and persona chat |
| `rerank` | Local `bge-reranker-v2-m3` |
| `guardrails` | Rule checks: evidence exists, names and numbers match, no dodging |
| `history_router` | Spots obvious small talk so it skips planning |
| `rag_chain` | Q&A: plan, evidence, checked answer with citations |
| `llm/` | The only place that calls an AI provider: Gemini, OpenAI, Claude, Grok, Groq (ADR-028) |
| `persona_chat` | System prompt, SSE stream, history window, summarization |
| `workspace` | CRUD meta, paths, build-time LLM extraction (personality, style, chat analysis) |
| `analytics` | Turn-based response times, weekly/monthly growth series, heatmap |
| `rate_limit` | RPM/TPM guard for build-time analysis calls |
| `jobs` | Job registry, SSE progress |

## Data flow

### Ingest

```
upload .txt → preprocess → parse → upsert people → chunk messages
  → multilingual-e5-large embed → Chroma upsert (+ BM25 corpus)
  → compute analytics → save analytics.json
  → update workspace stats
```

### Q&A (strict RAG)

```
question → plan searches (fast model)
  → evidence: Chroma + BM25 → rank fusion → local reranker → top 8
  → no evidence: not_found + nearMisses
  → answer (main model) → guardrails → one rewrite at most → citations
```

### Persona activation

```
train + consent → persona_train_graph
  → refresh samples (recency-biased monthly spread)
  → style profile (deterministic metrics)
  → chat analysis (~55%, LLM, rate-limited, non-fatal on fail)
  → personality notes (~65%, recency-weighted sample)
  → writing style notes (~75%, recency-weighted sample)
  → activate → personaStatus ready_model
```

Build-time LLM calls share one limiter (`rate_limit.py`, `LLM_MAX_RPM` / `LLM_MAX_TPM`).

### Persona chat

One LangGraph graph: plan → retrieve → generate → check, with at most one rewrite, then a plain "don't know" in the person's own words. Detail: [langgraph/persona-chat.md](./langgraph/persona-chat.md).

When UI history exceeds **24 turns**, client calls `/chat/summarize`, keeps last **10** verbatim, passes `conversationSummary` on subsequent chats.

### Workspace analytics

Computed at end of ingest and cached in `analytics.json`. `GET .../analytics?refresh=true` recomputes from export.

- **Turn-based** reply stats: consecutive same-sender messages merged into one turn before measuring gaps.
- **Median** (not mean) for typical reply time — robust to burst outliers.
- Same-minute replies (0s gap, WhatsApp minute precision) count in `<1m` bucket.
- `weeklySeries` for conversation growth; UI toggles weekly (last 52 weeks, capped at today) vs monthly (all time, aggregated from weeks).
- `isGroup` on workspace: `speakerCount > 2` — UI shows "Group rhythm" vs "Conversation rhythm".

## GPU strategy

| Workload | Device | Notes |
|----------|--------|-------|
| Embedding at ingest | CUDA if available | Mutex via `gpu_lock` |
| Q&A embed query | CUDA if available | Same mutex |
| Reranking | CUDA if available | fp16, about 1 GB |
| LLM (Q&A, persona build, persona chat) | Provider API | No local GPU |

## Models

| Purpose | Model |
|---------|-------|
| Embeddings | `intfloat/multilingual-e5-large` (local, Hinglish-friendly) |
| Reranker | `BAAI/bge-reranker-v2-m3` (local) |
| Q&A + persona LLM | A main and a fast model per provider, see `backend/.env.example` |
| Vector store | Chroma per workspace |

## Configuration

| Variable | Default | Where |
|----------|---------|-------|
| `DATA_ROOT` | `../data` | backend `.env` |
| `LLM_PROVIDER` | `gemini` | backend `.env` or Settings page |
| `<PROVIDER>_API_KEY` | — | backend `.env` (required for the chosen provider) |
| `<PROVIDER>_MODEL`, `_FAST_MODEL` | see `.env.example` | backend `.env` or Settings page |
| `EMBED_MODEL` | `intfloat/multilingual-e5-large` | backend `.env` |
| `VECTOR_STORE` | `chroma` | backend `.env` |
| `persona_memory_inject_min_score` | `0.35` | backend config |
| `persona_retrieve_top_k` | `8` | backend config |
| `persona_memory_window_before` / `after` | `3` / `2` | backend config |
| `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000/api/v1` | frontend `.env.local` |

## Pre-commit

From repo root (via backend venv):

```bash
cd backend && uv sync
uv run pre-commit install -c ../.pre-commit-config.yaml
```

Hooks: trailing whitespace, EOF, YAML, large files; **ruff** lint + format on `backend/` only. Frontend ESLint is manual (`pnpm lint`).

## Related docs

- [api.md](./api.md) — HTTP contract
- [data-layout.md](./data-layout.md) — disk schema
- [langgraph/](./langgraph/) — node-level flows
- [decisions.md](./decisions.md) — ADR log

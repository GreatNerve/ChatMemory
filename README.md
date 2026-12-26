# ChatMemory

**Persona chat from WhatsApp exports** — local-first RAG over group chat history, grounded Q&A with citations, and per-speaker style mimic with optional memory recall. Hinglish and English.

## Architecture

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

| Layer | Choice |
|-------|--------|
| Frontend | Next.js (App Router), pnpm, TanStack Query, Zod |
| Backend | FastAPI, uv, LangGraph |
| Reads / Q&A | Chroma + `multilingual-e5-large` + hybrid BM25 + local reranker + your chosen AI |
| Persona | Style learned from real messages + checked recall at chat time |
| AI provider | Gemini, OpenAI, Claude, Grok (xAI) or Groq — switch in Settings or `LLM_PROVIDER` |
| Embeddings | `intfloat/multilingual-e5-large` via sentence-transformers (CUDA or CPU) |
| Data | `./data/` at repo root (gitignored) |
| UI | Neo-brutalism, dark mode only |

Four LangGraph pipelines: **ingest**, **qa**, **persona_train**, **persona_chat**. Full detail: [docs/architecture.md](./docs/architecture.md).

## Quick start

**Prerequisites:** [uv](https://docs.astral.sh/uv/) (Python 3.12+), [Node.js](https://nodejs.org/) 20+, [pnpm](https://pnpm.io/), and an API key for one AI provider: [Gemini](https://aistudio.google.com/apikey), [OpenAI](https://platform.openai.com/api-keys), [Claude](https://platform.claude.com/settings/keys), [Grok](https://console.x.ai) or [Groq](https://console.groq.com/keys).

**Terminal 1 — backend**

```bash
cd backend
cp .env.example .env
# Set LLM_PROVIDER and its API key in .env (Gemini, OpenAI, Claude, Grok or Groq)
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

**Terminal 2 — frontend**

```bash
cd frontend
cp .env.local.example .env.local
pnpm install
pnpm dev
```

Open [http://localhost:3000](http://localhost:3000). API base: `http://127.0.0.1:8000/api/v1`.

Set `NEXT_PUBLIC_API_URL=http://127.0.0.1:8000/api/v1` in `frontend/.env.local`.

Full setup (CUDA, Windows ML policy, pre-commit, troubleshooting): [COMMANDS.md](./COMMANDS.md).

## Persona chat flow

One graph in `backend/app/graphs/persona_chat.py`. Every factual reply is checked against real messages before you see it.

```mermaid
flowchart LR
    M[message] --> P[plan searches]
    P -->|small talk| G[write reply]
    P --> R[retrieve evidence — local] --> G --> C[check facts]
    C -->|ok| O[reply]
    C -->|first draft fails| G
    C -->|second draft fails| D[plain don't know, in their words] --> O
```

- Small talk takes 1 model call, a factual reply 2-3, and a rewrite adds 1-2.
- The thinking panel shows each stage live. `debugMeta` on the last event says whether the reply was grounded.

Detail: [docs/langgraph/persona-chat.md](./docs/langgraph/persona-chat.md).

## Persona training pipeline

WhatsApp export is ingested first (parse → embed → Chroma). Training builds a style profile from indexed messages. It works with every AI provider, so switching needs no retraining.

```mermaid
flowchart LR
    EXP[WhatsApp .txt export] --> ING[ingest graph]
    ING --> CH[(Chroma + BM25)]
    TR[POST /train + consent] --> PT[persona_train job]

    subgraph PT["persona_train — SSE steps"]
        direction TB
        V[validating]
        RS[refreshing_samples]
        SP[style_profile]
        CA[chat_analysis]
        PE[personality]
        WS[writing_style]
        LS[listening_style]
        RE[relationship_emotional]
        TF[typing_fingerprint]
        RP[response_patterns]
        VS[voice_samples]
        AC[activating → ready_model]
    end

    CH --> PT
    V --> RS --> SP --> CA --> PE --> WS --> LS --> RE --> TF --> RP --> VS --> AC
```

LLM extraction steps (`chat_analysis` through `voice_samples`) are **non-fatal** — failures log a warning and activation continues. Build-time calls stay under `LLM_MAX_RPM` / `LLM_MAX_TPM`. Detail: [docs/langgraph/persona-train.md](./docs/langgraph/persona-train.md).

## Retrieval

Q&A and persona chat share `backend/app/services/evidence.py`. It runs locally.

```mermaid
flowchart LR
    Q[planned queries] --> V[Chroma: messages, conversation chunks, facts]
    Q --> B[BM25 keywords]
    V --> F[rank fusion] 
    B --> F --> K[bge reranker] --> T[top 8 excerpts with dates]
```

Speaker and date filters apply before ranking. Tuning values are the `evidence_*` settings in `backend/app/core/config.py`.

## Testing

| Command (from `backend/`) | Checks | Cost |
|---|---|---|
| `uv run pytest` | Everything, including upload to grounded reply, and each provider's real SDK against a local server | Free, offline |
| `uv run python -m evals.retrieval <workspace_id>` | Whether search finds the right messages in your chat | Free, local |
| `uv run python -m evals.smoke --yes` | Your key and model names | 2 small calls |
| `uv run python -m evals.run <workspace_id> <label> --yes` | Correctness, stalling, invented facts, speed | About 5 calls per question |

## Project layout

| Path | Role |
|------|------|
| `backend/app/` | FastAPI routes, LangGraph graphs, services, prompts |
| `frontend/src/` | Next.js App Router, neo-brutalism UI, TanStack Query |
| `docs/` | Architecture, API, LangGraph flows, design system |
| `data/` | Runtime workspaces, Chroma, exports — **gitignored** |
| `graphify-out/` | Local codebase knowledge graph — **gitignored** |

Package-level notes: [backend/README.md](./backend/README.md), [frontend/README.md](./frontend/README.md).

## Codebase exploration (graphify)

Build a local knowledge graph for architecture navigation:

```bash
uv tool install graphifyy   # one-time
/graphify .                 # from repo root
graphify query "How does persona chat retrieval work?"
```

Setup and commands: [docs/graphify.md](./docs/graphify.md). Agent rule: [.cursor/rules/graphify.mdc](./.cursor/rules/graphify.mdc).

## Documentation

| Doc | Contents |
|-----|----------|
| [docs/README.md](./docs/README.md) | Documentation index and build order |
| [CONTEXT.md](./CONTEXT.md) | Domain terms, locked decisions, stack |
| [AGENTS.md](./AGENTS.md) | Agent workflow, layout, dev commands |
| [docs/architecture.md](./docs/architecture.md) | System overview, data flows, GPU strategy |
| [docs/api.md](./docs/api.md) | REST + SSE contract |
| [docs/ui-design.md](./docs/ui-design.md) | Neo-brutalism design system |
| [docs/data-layout.md](./docs/data-layout.md) | On-disk schema under `./data/` |
| [docs/langgraph/](./docs/langgraph/) | Ingest, Q&A, persona train, persona chat |
| [docs/graphify.md](./docs/graphify.md) | Knowledge graph setup |

## License & disclaimer

ChatMemory is for **personal, local use** on your own machine. Chat exports stay on disk; only calls to the AI provider you choose leave the machine (Q&A, persona build, persona chat).

No warranty. You are responsible for consent when building personas from real conversations. Examples in this repo use fictional workspace and speaker names only.

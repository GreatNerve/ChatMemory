# LangGraph: Persona chat

`backend/app/graphs/persona_chat.py`, called by `services/persona_chat.py`.

```mermaid
flowchart LR
    P[plan] -->|small talk| G[generate]
    P --> R[retrieve] --> G --> C[check]
    C -->|ok| E([END])
    C -->|issues, first draft| G
    C -->|issues, second draft| D[decline] --> E
```

| Node | Role | Gemini calls |
|------|------|--------------|
| `plan` | Typed `QueryPlan`: intent, searches, sub-questions, dates. Obvious reactions skip it | 0-1 (fast model) |
| `retrieve` | `services/evidence.py`: messages + chunks + facts, fused, reranked locally | 0 |
| `generate` | Typed `PersonaAnswer`: answerability, evidence ids, messages | 1 |
| `check` | `services/guardrails.py` rules, then a model fact check | 0-1 (fast model) |
| `decline` | "Don't know" in the person's own words after two failed drafts | 0 |

- Evidence lines have labels (`E2.4`) that map to message ids. Unknown labels are dropped.
- Rules reject numbers and member names that are not in the evidence, and dodging when evidence exists.
- Style comes from measured habits and real replies to similar messages (`services/style.py`).
- `operatorPersonId` on the workspace says who is typing. In a group nothing is guessed.

Paid extras: `MODEL_FACT_CHECK_ENABLED` (default on), `FACT_EXTRACTION_ENABLED` (default off).

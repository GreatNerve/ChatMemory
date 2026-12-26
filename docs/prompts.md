# Prompts

One module per domain in `backend/app/prompts/`. No inline prompt text in services or graphs.

| Module | Used for | Called by |
|--------|----------|-----------|
| `evidence.py` | Query plan, shared by Q&A and persona chat | `services/evidence.py` |
| `qa.py` | Answer from numbered evidence | `services/rag_chain.py` |
| `persona_chat.py` | Persona system and turn prompts, conversation summary | `services/persona_chat.py`, `graphs/persona_chat.py` |
| `validation.py` | Fact check of a drafted reply | `services/rag_chain.py`, `graphs/persona_chat.py` |
| `facts.py` | Fact cards at index time (opt-in) | `services/facts.py` |
| `persona_build.py` | Persona analysis at train time | `services/workspace.py` |

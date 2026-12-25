# Q&A

`POST /workspaces/{id}/ask` -> `graphs/qa.py` -> `services/rag_chain.py`.

plan -> gather evidence (shared with [persona chat](./persona-chat.md)) -> typed answer -> checks
-> one rewrite at most.

- `answered`, `partial` or `not_found`. One strong source is enough.
- Citations are only the messages the answer used. `not_found` returns near misses.
- 2-3 Gemini calls. Embedding, search and reranking are local.
- Free retrieval check: `python -m evals.retrieval <workspace_id>`.
- Judged eval (paid, asks for `--yes`): `python -m evals.run <workspace_id> <label>`.

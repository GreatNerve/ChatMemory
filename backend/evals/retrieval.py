"""Free retrieval check: does the evidence step surface the gold messages? No Gemini calls.

Usage: python -m evals.retrieval <workspace_id>
"""

from __future__ import annotations

from app.services import evidence
from app.services.workspace import load_export_timeline
from evals.common import FACTUAL, load_corpus, load_eval_set
import statistics
import sys
import time


def main(workspace_id: str) -> None:
    corpus = load_corpus(workspace_id)
    questions = load_eval_set(workspace_id).questions
    known = {m.id for m in load_export_timeline(workspace_id)}
    if any(row["messageId"] not in known for row in corpus):
        raise SystemExit("The index is out of date; rebuild it first")

    recalls: list[float] = []
    first_hits: list[bool] = []
    seconds: list[float] = []
    top_scores: dict[bool, list[float]] = {True: [], False: []}
    for question in questions:
        if question.kind not in FACTUAL and question.kind != "unanswerable":
            continue
        plan = evidence.QueryPlan(
            intent="summary" if question.kind == "summary" else "fact",
            standalone_question=question.question,
            queries=[question.persona_question],
        )
        started = time.perf_counter()
        found = evidence.gather(workspace_id, plan)
        seconds.append(time.perf_counter() - started)
        top_scores[bool(question.evidence)].append(max((e.score for e in found), default=0.0))
        if not question.evidence:
            continue
        shown = {line.message_id for item in found for line in item.lines}
        gold = {corpus[row]["messageId"] for row in question.evidence}
        recalls.append(len(gold & shown) / len(gold))
        first_hits.append(bool(gold & shown))
        print(f"{question.id:14} {len(gold & shown)}/{len(gold)} of {len(found)} items")

    print(
        f"\nquestions {len(recalls)} | at least one right message "
        f"{statistics.mean(first_hits):.0%} | recall of all right messages "
        f"{statistics.mean(recalls):.0%} | median {statistics.median(seconds):.2f}s"
    )
    print(
        f"median top score: answerable {statistics.median(top_scores[True]):.2f}, "
        f"unanswerable {statistics.median(top_scores[False]):.2f}"
    )


if __name__ == "__main__":
    main(sys.argv[1])

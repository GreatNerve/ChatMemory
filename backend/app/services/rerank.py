"""Local multilingual cross-encoder reranker (GPU fp16 when available)."""

from __future__ import annotations

from app.core.config import get_settings
from app.services.embed import resolve_embed_device
from functools import lru_cache
import logging
from typing import Any

logger = logging.getLogger("chatmemory.rerank")


@lru_cache(maxsize=1)
def _model() -> Any:
    from sentence_transformers import CrossEncoder
    import torch

    device = resolve_embed_device()
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    logger.info("Loading reranker on %s", device)
    return CrossEncoder(
        get_settings().rerank_model,
        device=device,
        max_length=512,
        model_kwargs={"torch_dtype": dtype},
    )


def score_pairs(question: str, texts: list[str]) -> list[float]:
    """Relevance of each text to the question, 0-1."""
    if not texts:
        return []
    import torch

    scores = _model().predict(
        [(question, text) for text in texts],
        batch_size=16,
        activation_fn=torch.nn.Sigmoid(),
        show_progress_bar=False,
    )
    return [float(s) for s in scores]

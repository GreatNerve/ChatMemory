from app.core.schemas import AskResponse
from app.graphs import qa as qa_graph
from app.services import llm as llm_service
import pytest
from unittest.mock import patch


@pytest.mark.asyncio
async def test_run_qa_passes_filters_through():
    expected = AskResponse(status="answered", answer="ok")
    with patch("app.graphs.qa.rag_chain.run_qa_pipeline", return_value=expected) as pipeline:
        assert await qa_graph.run_qa("ws-1", "q?", speaker="Asha") == expected
    assert pipeline.call_args.kwargs["speaker"] == "Asha"


@pytest.mark.asyncio
async def test_run_qa_requires_a_key():
    with pytest.raises(llm_service.LLMNotConfiguredError):
        await qa_graph.run_qa("ws-1", "When was Goa trip planned?")

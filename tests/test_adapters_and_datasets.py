import httpx
import pytest

from eval_harness.adapters import FastAPIAdapter
from eval_harness.schemas import EvalCase


def test_fastapi_adapter_from_url_parses_path_and_query() -> None:
    def mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/eval/run"
        assert request.url.query == b"mode=fast"
        return httpx.Response(200, json={"final_answer": "ok"})

    with FastAPIAdapter.from_url(
        "http://testserver/api/v1/eval/run?mode=fast",
        transport=httpx.MockTransport(mock_handler),
    ) as adapter:
        trace = adapter.run(EvalCase(case_id="u1", query="Ping", system_type="rag"))

    assert trace.error is None
    assert trace.final_answer == "ok"


def test_fastapi_adapter_from_url_rejects_invalid_url() -> None:
    with pytest.raises(ValueError, match="Invalid target URL"):
        FastAPIAdapter.from_url("not-a-valid-url")

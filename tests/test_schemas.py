from pathlib import Path

import httpx
import pytest

from eval_harness.adapters import FastAPIAdapter, StubAdapter, SystemAdapter
from eval_harness.datasets import load_dataset
from eval_harness.schemas import AgentSpan, EvalCase, EvalTrace, RetrievedChunk


def test_stub_adapter_conforms_to_protocol() -> None:
    adapter = StubAdapter()
    assert isinstance(adapter, SystemAdapter)

    case = EvalCase(
        case_id="rag-001",
        query="What is the refund window?",
        system_type="hybrid",
        tags=["single-hop"],
        expected_chunk_ids=["doc-1#c2", "doc-1#c5"],
        expected_tools=["search_docs"],
        reference_answer="Refunds are available within 30 days.",
    )
    trace = adapter.run(case)

    assert trace.retrieved_chunk_ids == ["doc-1#c2", "doc-1#c5"]
    assert trace.tool_sequence == ["search_docs"]
    assert trace.usage.total_tokens == 165


def test_trace_orders_chunks_and_spans_regardless_of_insertion_order() -> None:
    trace = EvalTrace(
        case_id="agent-001",
        query="Compare Q3 and Q4 revenue",
        final_answer="Q4 grew 12% over Q3.",
        retrieved_chunks=[
            RetrievedChunk(chunk_id="c-second", text="b", rank=2),
            RetrievedChunk(chunk_id="c-first", text="a", rank=1),
        ],
        spans=[
            AgentSpan(step_index=2, span_type="tool_call", target_name="calculator"),
            AgentSpan(step_index=0, span_type="handoff", target_name="finance_agent"),
            AgentSpan(step_index=1, span_type="tool_call", target_name="sql_query"),
        ],
    )

    assert trace.retrieved_chunk_ids == ["c-first", "c-second"]
    assert trace.handoff_sequence == ["finance_agent"]
    assert trace.tool_sequence == ["sql_query", "calculator"]

    # Round-trip JSON check (critical for baseline snapshots in CI)
    restored = EvalTrace.model_validate_json(trace.model_dump_json())
    assert restored == trace


def test_load_dataset_and_filter_slices() -> None:
    dataset = Path(__file__).resolve().parents[1] / "datasets" / "starter_golden.jsonl"
    all_cases = load_dataset(dataset)
    assert len(all_cases) == 5

    smoke_cases = load_dataset(dataset, tags=["smoke"])
    assert [c.case_id for c in smoke_cases] == ["rag-001", "rag-003", "agent-001"]

    agent_only = load_dataset(dataset, system_type="agent")
    assert [c.case_id for c in agent_only] == ["agent-001"]


def test_load_dataset_rejects_duplicate_ids(tmp_path) -> None:
    bad_file = tmp_path / "dup.jsonl"
    row = '{"case_id": "dup-1", "query": "hi", "system_type": "rag"}\n'
    bad_file.write_text(row + row, encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_dataset(bad_file)


def test_fastapi_adapter_parses_trace_payload() -> None:
    def mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/eval/run"
        return httpx.Response(
            200,
            json={
                "final_answer": "Refunds are allowed within 30 days.",
                "retrieved_chunks": [
                    {"chunk_id": "policy-returns#c1", "text": "30 day policy", "rank": 1}
                ],
                "spans": [
                    {
                        "step_index": 0,
                        "span_type": "tool_call",
                        "agent_name": "rag_agent",
                        "target_name": "search_docs",
                        "arguments": {"q": "refund window"},
                    }
                ],
                "usage": {
                    "prompt_tokens": 200,
                    "completion_tokens": 30,
                    "estimated_cost_usd": 0.001,
                },
            },
        )

    adapter = FastAPIAdapter(
        name="my-rag-api",
        base_url="http://testserver",
        transport=httpx.MockTransport(mock_handler),
    )
    case = EvalCase(case_id="rag-001", query="Refund window?", system_type="rag")
    trace = adapter.run(case)
    adapter.close()

    assert trace.error is None
    assert trace.retrieved_chunk_ids == ["policy-returns#c1"]
    assert trace.tool_sequence == ["search_docs"]
    assert trace.usage.total_tokens == 230
    assert trace.total_latency_ms > 0


def test_fastapi_adapter_captures_http_error_without_crashing() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    adapter = FastAPIAdapter(
        name="broken-api",
        base_url="http://testserver",
        transport=httpx.MockTransport(failing_handler),
    )
    case = EvalCase(case_id="rag-001", query="Refund window?", system_type="rag")
    trace = adapter.run(case)
    adapter.close()

    assert trace.error is not None
    assert "HTTPStatusError" in trace.error
    assert trace.final_answer == ""

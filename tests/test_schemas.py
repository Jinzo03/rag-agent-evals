from eval_harness.adapters import StubAdapter, SystemAdapter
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
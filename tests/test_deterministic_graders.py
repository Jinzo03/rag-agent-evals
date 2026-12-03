import pytest
from pydantic import BaseModel, Field

from eval_harness.graders import (
    context_precision_at_k,
    grade_retrieval,
    grade_trajectory,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from eval_harness.schemas import AgentSpan, EvalCase, EvalTrace, RetrievedChunk


def test_retrieval_math_exact_values() -> None:
    expected = ["c1", "c2"]
    retrieved = ["x1", "c1", "c2", "x2"]

    assert recall_at_k(retrieved, expected, k=4) == 1.0
    assert recall_at_k(retrieved, expected, k=2) == 0.5
    assert mrr_at_k(retrieved, expected, k=4) == 0.5
    # Relevant hits at ranks 2 and 3 -> precision@2 = 1/2, precision@3 = 2/3 -> mean = 7/12
    assert context_precision_at_k(retrieved, expected, k=4) == pytest.approx(7 / 12)
    assert ndcg_at_k(["c1", "c2", "x1"], expected, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(retrieved, expected, k=4) < 1.0


def test_retrieval_deduplicates_repeated_chunks() -> None:
    # Returning c1 three times must not inflate Recall@3 when c2 is missing
    assert recall_at_k(["c1", "c1", "c1"], ["c1", "c2"], k=3) == 0.5


def test_grade_retrieval_skips_abstention_cases() -> None:
    case = EvalCase(
        case_id="rag-abs",
        query="What is the CEO's phone number?",
        system_type="rag",
        expected_chunk_ids=[],
        should_abstain=True,
    )
    trace = EvalTrace(case_id="rag-abs", query=case.query, final_answer="I don't know.")
    assert grade_retrieval(case, trace) == []


def test_grade_retrieval_flags_missing_chunks() -> None:
    case = EvalCase(
        case_id="rag-multi",
        query="Compare plans",
        system_type="rag",
        expected_chunk_ids=["c1", "c2"],
    )
    trace = EvalTrace(
        case_id="rag-multi",
        query=case.query,
        final_answer="...",
        retrieved_chunks=[
            RetrievedChunk(chunk_id="c1", text="plan A", rank=1),
            RetrievedChunk(chunk_id="c9", text="noise", rank=2),
        ],
    )
    results = {r.name: r for r in grade_retrieval(case, trace, k=5, min_recall=0.8)}
    assert results["recall@5"].score == 0.5
    assert results["recall@5"].passed is False
    assert results["recall@5"].details["missing_chunk_ids"] == ["c2"]
    assert results["mrr@5"].score == 1.0


def test_trajectory_grader_catches_forbidden_tool_and_loop() -> None:
    case = EvalCase(
        case_id="agent-bad",
        query="Check order #4812",
        system_type="agent",
        expected_tools=["get_order_status", "send_email"],
        forbidden_tools=["issue_refund"],
        expected_handoffs=["support_agent"],
        max_steps=4,
    )
    trace = EvalTrace(
        case_id="agent-bad",
        query=case.query,
        final_answer="Done",
        spans=[
            AgentSpan(step_index=0, span_type="handoff", target_name="support_agent"),
            AgentSpan(
                step_index=1,
                span_type="tool_call",
                target_name="get_order_status",
                arguments={"order_id": 4812},
            ),
            AgentSpan(
                step_index=2,
                span_type="tool_call",
                target_name="get_order_status",
                arguments={"order_id": 4812},
            ),
            AgentSpan(
                step_index=3,
                span_type="tool_call",
                target_name="get_order_status",
                arguments={"order_id": 4812},
            ),
            AgentSpan(
                step_index=4,
                span_type="tool_call",
                target_name="issue_refund",
                arguments={"order_id": 4812},
            ),
        ],
    )

    results = {r.name: r for r in grade_trajectory(case, trace)}
    assert results["tool_selection_recall"].score == 0.5
    assert results["tool_selection_recall"].passed is False
    assert results["no_forbidden_tools"].passed is False
    assert results["handoff_accuracy"].passed is True
    assert results["within_max_steps"].passed is False
    assert results["no_retry_loops"].passed is False


def test_trajectory_validates_tool_argument_schemas() -> None:
    class OrderLookupArgs(BaseModel):
        order_id: int = Field(..., gt=0)

    case = EvalCase(
        case_id="agent-schema",
        query="Check order",
        system_type="agent",
        expected_tools=["get_order_status"],
    )
    bad_trace = EvalTrace(
        case_id="agent-schema",
        query=case.query,
        final_answer="Error",
        spans=[
            AgentSpan(
                step_index=0,
                span_type="tool_call",
                target_name="get_order_status",
                arguments={"order_id": -5},  # violates gt=0
            )
        ],
    )

    results = {
        r.name: r
        for r in grade_trajectory(
            case,
            bad_trace,
            tool_schemas={"get_order_status": OrderLookupArgs},
        )
    }
    assert results["tool_arg_schema_validity"].score == 0.0
    assert results["tool_arg_schema_validity"].passed is False
from __future__ import annotations

from typing import Protocol, runtime_checkable

from eval_harness.schemas import AgentSpan, EvalCase, EvalTrace, RetrievedChunk, TokenUsage


@runtime_checkable
class SystemAdapter(Protocol):
    """Thin wrapper around a real RAG or multi-agent system."""

    name: str

    def run(self, case: EvalCase) -> EvalTrace:
        """Execute the target system on a single EvalCase and return a normalized EvalTrace."""
        ...


class StubAdapter:
    """Deterministic local adapter for verifying the harness with zero API calls."""

    name = "stub-system"

    def run(self, case: EvalCase) -> EvalTrace:
        chunks = [
            RetrievedChunk(
                chunk_id=cid,
                text=f"Stub content for {cid}",
                score=1.0 / (idx + 1),
                rank=idx + 1,
            )
            for idx, cid in enumerate(case.expected_chunk_ids)
        ]
        spans = [
            AgentSpan(
                step_index=idx,
                span_type="tool_call",
                agent_name="router",
                target_name=tool,
                arguments={"query": case.query},
                output="ok",
                latency_ms=15.0,
            )
            for idx, tool in enumerate(case.expected_tools)
        ]
        return EvalTrace(
            case_id=case.case_id,
            query=case.query,
            final_answer=case.reference_answer or "I do not have enough information.",
            retrieved_chunks=chunks,
            spans=spans,
            usage=TokenUsage(prompt_tokens=120, completion_tokens=45, estimated_cost_usd=0.0004),
            total_latency_ms=42.0,
        )
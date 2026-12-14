from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """A single document chunk returned by a retriever."""

    chunk_id: str = Field(..., min_length=1)
    text: str
    score: float | None = None
    rank: int = Field(..., ge=1, description="1-based position in retrieval results")
    source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentSpan(BaseModel):
    """An ordered execution step inside a single-agent or multi-agent run."""

    step_index: int = Field(..., ge=0)
    span_type: Literal["tool_call", "handoff", "retrieval", "llm"]
    agent_name: str = "default"
    target_name: str = Field(
        ...,
        description="Tool name, target sub-agent name, or retriever identifier",
    )
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class TokenUsage(BaseModel):
    """Token and cost telemetry for operational budget gates."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class EvalTrace(BaseModel):
    """Unified output emitted by any RAG or multi-agent adapter for one query."""

    case_id: str
    query: str
    final_answer: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    spans: list[AgentSpan] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def retrieved_chunk_ids(self) -> list[str]:
        """Chunk IDs sorted strictly by retrieval rank."""
        ordered = sorted(self.retrieved_chunks, key=lambda c: c.rank)
        return [c.chunk_id for c in ordered]

    @property
    def tool_sequence(self) -> list[str]:
        """Ordered tool names called during execution."""
        ordered = sorted(self.spans, key=lambda s: s.step_index)
        return [s.target_name for s in ordered if s.span_type == "tool_call"]

    @property
    def handoff_sequence(self) -> list[str]:
        """Ordered sub-agent handoffs during multi-agent execution."""
        ordered = sorted(self.spans, key=lambda s: s.step_index)
        return [s.target_name for s in ordered if s.span_type == "handoff"]

    @property
    def latency_ms(self) -> float:
        return self.total_latency_ms

    @property
    def cost_usd(self) -> float:
        return self.usage.estimated_cost_usd

class EvalCase(BaseModel):
    """A single versioned benchmark case stored in datasets/*.jsonl."""

    case_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    system_type: Literal["rag", "agent", "hybrid"]
    tags: list[str] = Field(
        default_factory=list,
        description="Slices like 'single-hop', 'multi-hop', 'abstention', 'tool-error'",
    )

    # Retrieval ground truth
    expected_chunk_ids: list[str] = Field(default_factory=list)

    # Agent trajectory expectations
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_handoffs: list[str] = Field(default_factory=list)
    max_steps: int | None = Field(default=None, ge=1)

    # Generation expectations
    reference_answer: str | None = None
    should_abstain: bool = False
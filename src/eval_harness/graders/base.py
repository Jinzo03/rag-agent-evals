from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ScoringPlane = Literal["retrieval", "trajectory", "generation", "ops","operational"]


class MetricResult(BaseModel):
    """Unified output emitted by any deterministic or LLM-based grader."""

    name: str
    plane: ScoringPlane
    score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
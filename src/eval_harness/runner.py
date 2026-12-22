from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from eval_harness.adapters import SystemAdapter
from eval_harness.graders import (
    JudgeClient,
    MetricResult,
    grade_generation,
    grade_retrieval,
    grade_trajectory,
)
from eval_harness.schemas import AgentSpan, EvalCase, EvalTrace, RetrievedChunk

FailureMode = Literal[
    "passed",
    "system_error",
    "retrieval_failure",
    "trajectory_failure",
    "abstention_failure",
    "generation_hallucination",
    "generation_incorrect",
    "operational_budget_exceeded",
]

TargetFn = Callable[[EvalCase], EvalTrace] | SystemAdapter


class TraceEvidence(BaseModel):
    """Bounded trace snapshot stored on failed cases for debugging and HTML reports."""

    query: str
    final_answer: str
    reference_answer: str | None = None
    expected_chunk_ids: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    expected_handoffs: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    spans: list[AgentSpan] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class CaseResult(BaseModel):
    """Graded outcome, root-cause attribution, and optional trace evidence for one case."""

    case_id: str
    system_type: str
    tags: list[str] = Field(default_factory=list)
    passed: bool
    failure_mode: FailureMode
    metrics: list[MetricResult] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    error: str | None = None
    evidence: TraceEvidence | None = None


class MetricSummary(BaseModel):
    """Aggregated score and pass rate for one metric across an evaluation run."""

    count: int
    mean_score: float
    pass_rate: float


class EvalRunReport(BaseModel):
    """Serializable report persisted as a baseline or candidate artifact."""

    run_id: str
    timestamp_utc: str
    dataset_path: str = ""
    total_cases: int
    passed_cases: int
    overall_pass_rate: float
    p50_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    total_cost_usd: float = 0.0
    metric_summaries: dict[str, MetricSummary] = Field(default_factory=dict)
    failure_attribution: dict[str, int] = Field(default_factory=dict)
    results: list[CaseResult] = Field(default_factory=list)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> EvalRunReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * frac, 2)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [truncated]"


def _build_evidence(
    case: EvalCase,
    trace: EvalTrace,
    *,
    max_chars: int = 600,
) -> TraceEvidence:
    chunks = [
        c.model_copy(update={"text": _truncate(c.text, max_chars)})
        for c in sorted(trace.retrieved_chunks, key=lambda item: item.rank)
    ]
    spans: list[AgentSpan] = []
    for span in sorted(trace.spans, key=lambda item: item.step_index):
        if span.output is not None:
            raw_output = span.output if isinstance(span.output, str) else str(span.output)
            if len(raw_output) > max_chars:
                span = span.model_copy(update={"output": _truncate(raw_output, max_chars)})
        spans.append(span)

    return TraceEvidence(
        query=case.query,
        final_answer=_truncate(trace.final_answer, max_chars * 4),
        reference_answer=case.reference_answer,
        expected_chunk_ids=list(case.expected_chunk_ids),
        expected_tools=list(case.expected_tools),
        expected_handoffs=list(case.expected_handoffs),
        retrieved_chunks=chunks,
        spans=spans,
        prompt_tokens=trace.usage.prompt_tokens,
        completion_tokens=trace.usage.completion_tokens,
    )


def grade_operational(
    trace: EvalTrace,
    *,
    max_latency_ms: float | None = None,
    max_cost_usd: float | None = None,
) -> list[MetricResult]:
    """Enforce operational latency and per-query cost budgets."""
    results: list[MetricResult] = []
    latency_ms = trace.total_latency_ms
    cost_usd = trace.usage.estimated_cost_usd

    if max_latency_ms is not None:
        passed = latency_ms <= max_latency_ms
        score = 1.0 if passed else round(max(0.0, max_latency_ms / latency_ms), 4)
        results.append(
            MetricResult(
                name="latency_budget",
                plane="operational",
                score=score,
                passed=passed,
                reason=None if passed else f"{latency_ms:.1f}ms > {max_latency_ms:.1f}ms budget",
                details={"total_latency_ms": latency_ms, "max_latency_ms": max_latency_ms},
            )
        )

    if max_cost_usd is not None:
        passed = cost_usd <= max_cost_usd
        score = 1.0 if passed else round(max(0.0, max_cost_usd / cost_usd), 4)
        results.append(
            MetricResult(
                name="cost_budget",
                plane="operational",
                score=score,
                passed=passed,
                reason=None if passed else f"${cost_usd:.4f} > ${max_cost_usd:.4f} budget",
                details={"estimated_cost_usd": cost_usd, "max_cost_usd": max_cost_usd},
            )
        )

    return results


def classify_failure_mode(
    metrics: list[MetricResult],
    error: str | None = None,
) -> FailureMode:
    """Attribute a case outcome to its primary upstream root cause."""
    if error:
        return "system_error"

    failed = [m for m in metrics if not m.passed]
    if not failed:
        return "passed"

    failed_planes = {m.plane for m in failed}
    failed_names = {m.name for m in failed}

    if "retrieval" in failed_planes:
        return "retrieval_failure"
    if "trajectory" in failed_planes:
        return "trajectory_failure"
    if "abstention_accuracy" in failed_names:
        return "abstention_failure"
    if "faithfulness" in failed_names:
        return "generation_hallucination"
    if "generation" in failed_planes:
        return "generation_incorrect"
    return "operational_budget_exceeded"


class EvalRunner:
    """Concurrent multi-plane evaluation runner for RAG and agent systems."""

    def __init__(
        self,
        target: TargetFn,
        *,
        judge_client: JudgeClient | None = None,
        tool_schemas: dict[str, type[BaseModel]] | None = None,
        max_latency_ms: float | None = 5000.0,
        max_cost_usd: float | None = 0.05,
        min_faithfulness: float = 0.9,
        max_workers: int = 4,
        include_passing_evidence: bool = False,
        max_evidence_chars: int = 600,
    ) -> None:
        self._target = target
        self._judge_client = judge_client
        self._tool_schemas = tool_schemas
        self._max_latency_ms = max_latency_ms
        self._max_cost_usd = max_cost_usd
        self._min_faithfulness = min_faithfulness
        self._max_workers = max(1, max_workers)
        self._include_passing_evidence = include_passing_evidence
        self._max_evidence_chars = max_evidence_chars

    def _invoke_target(self, case: EvalCase) -> EvalTrace:
        try:
            if isinstance(self._target, SystemAdapter):
                return self._target.run(case)
            return self._target(case)
        except Exception as exc:  # noqa: BLE001
            return EvalTrace(
                case_id=case.case_id,
                query=case.query,
                final_answer="",
                error=f"{type(exc).__name__}: {exc}",
            )

    def evaluate_case(self, case: EvalCase) -> CaseResult:
        trace = self._invoke_target(case)
        metrics: list[MetricResult] = []

        if not trace.error:
            metrics.extend(grade_retrieval(case, trace))
            metrics.extend(grade_trajectory(case, trace, tool_schemas=self._tool_schemas))
            if self._judge_client is not None:
                metrics.extend(
                    grade_generation(
                        case,
                        trace,
                        self._judge_client,
                        min_faithfulness=self._min_faithfulness,
                    )
                )
            metrics.extend(
                grade_operational(
                    trace,
                    max_latency_ms=self._max_latency_ms,
                    max_cost_usd=self._max_cost_usd,
                )
            )

        failure_mode = classify_failure_mode(metrics, error=trace.error)
        passed = failure_mode == "passed"
        evidence = (
            _build_evidence(case, trace, max_chars=self._max_evidence_chars)
            if (not passed or self._include_passing_evidence)
            else None
        )

        return CaseResult(
            case_id=case.case_id,
            system_type=case.system_type,
            tags=list(case.tags),
            passed=passed,
            failure_mode=failure_mode,
            metrics=metrics,
            total_latency_ms=trace.total_latency_ms,
            estimated_cost_usd=trace.usage.estimated_cost_usd,
            error=trace.error,
            evidence=evidence,
        )

    def run(self, cases: list[EvalCase], *, dataset_path: str = "") -> EvalRunReport:
        if self._max_workers == 1 or len(cases) <= 1:
            results = [self.evaluate_case(case) for case in cases]
        else:
            with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
                results = list(pool.map(self.evaluate_case, cases))

        total = len(results)
        passed_count = sum(1 for r in results if r.passed)
        overall_pass_rate = round(passed_count / total, 4) if total else 1.0

        latencies = [
            r.total_latency_ms for r in results if r.error is None or r.total_latency_ms > 0
        ]
        total_cost = round(sum(r.estimated_cost_usd for r in results), 6)

        by_metric: dict[str, list[MetricResult]] = defaultdict(list)
        for res in results:
            for m in res.metrics:
                by_metric[m.name].append(m)

        metric_summaries = {
            name: MetricSummary(
                count=len(items),
                mean_score=round(sum(m.score for m in items) / len(items), 4),
                pass_rate=round(sum(1 for m in items if m.passed) / len(items), 4),
            )
            for name, items in sorted(by_metric.items())
        }

        attribution = dict(
            Counter(r.failure_mode for r in results if r.failure_mode != "passed")
        )

        return EvalRunReport(
            run_id=uuid4().hex[:12],
            timestamp_utc=datetime.now(UTC).isoformat(),
            dataset_path=dataset_path,
            total_cases=total,
            passed_cases=passed_count,
            overall_pass_rate=overall_pass_rate,
            p50_latency_ms=_percentile(latencies, 50),
            p95_latency_ms=_percentile(latencies, 95),
            total_cost_usd=total_cost,
            metric_summaries=metric_summaries,
            failure_attribution=attribution,
            results=results,
        )
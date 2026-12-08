from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel, Field

from eval_harness.graders import (
    JudgeClient,
    MetricResult,
    grade_generation,
    grade_retrieval,
    grade_trajectory,
)
from eval_harness.schemas import EvalCase, EvalTrace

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


@runtime_checkable
class TargetAdapter(Protocol):
    """Protocol for any system-under-test adapter exposing .run(case) -> EvalTrace."""

    def run(self, case: EvalCase) -> EvalTrace: ...


TargetFn = Callable[[EvalCase], EvalTrace] | TargetAdapter


class CaseResult(BaseModel):
    """Graded outcome and root-cause attribution for a single EvalCase."""

    case_id: str
    system_type: str
    tags: list[str] = Field(default_factory=list)
    passed: bool
    failure_mode: FailureMode
    metrics: list[MetricResult] = Field(default_factory=list)
    latency_ms: float | None = None
    cost_usd: float | None = None
    error: str | None = None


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


def grade_operational(
    trace: EvalTrace,
    *,
    max_latency_ms: float | None = None,
    max_cost_usd: float | None = None,
) -> list[MetricResult]:
    """Enforce operational latency and per-query cost budgets."""
    results: list[MetricResult] = []
    latency_ms = getattr(trace, "latency_ms", None)
    cost_usd = getattr(trace, "cost_usd", None)

    if max_latency_ms is not None and latency_ms is not None:
        passed = latency_ms <= max_latency_ms
        score = 1.0 if passed else round(max(0.0, max_latency_ms / latency_ms), 4)
        results.append(
            MetricResult(
                name="latency_budget",
                plane="operational",
                score=score,
                passed=passed,
                reason=None if passed else f"{latency_ms:.1f}ms > {max_latency_ms:.1f}ms budget",
                details={"latency_ms": latency_ms, "max_latency_ms": max_latency_ms},
            )
        )

    if max_cost_usd is not None and cost_usd is not None:
        passed = cost_usd <= max_cost_usd
        score = 1.0 if passed else round(max(0.0, max_cost_usd / cost_usd), 4)
        results.append(
            MetricResult(
                name="cost_budget",
                plane="operational",
                score=score,
                passed=passed,
                reason=None if passed else f"${cost_usd:.4f} > ${max_cost_usd:.4f} budget",
                details={"cost_usd": cost_usd, "max_cost_usd": max_cost_usd},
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


def load_eval_cases(path: str | Path, *, tag: str | None = None) -> list[EvalCase]:
    """Load EvalCase records from JSONL with optional tag/slice filtering."""
    cases: list[EvalCase] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            case = EvalCase.model_validate_json(stripped)
            case_tags = list(getattr(case, "tags", []))
            if tag is None or tag in case_tags:
                cases.append(case)
    return cases


class EvalRunner:
    """Concurrent multi-plane evaluation runner for RAG and agent systems."""

    def __init__(
        self,
        target: TargetFn,
        *,
        judge_client: JudgeClient | None = None,
        max_latency_ms: float | None = 5000.0,
        max_cost_usd: float | None = 0.05,
        min_faithfulness: float = 0.9,
        max_workers: int = 4,
    ) -> None:
        self._target = target
        self._judge_client = judge_client
        self._max_latency_ms = max_latency_ms
        self._max_cost_usd = max_cost_usd
        self._min_faithfulness = min_faithfulness
        self._max_workers = max(1, max_workers)

    def _invoke_target(self, case: EvalCase) -> EvalTrace:
        try:
            if isinstance(self._target, TargetAdapter):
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
            metrics.extend(grade_trajectory(case, trace))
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
        return CaseResult(
            case_id=case.case_id,
            system_type=case.system_type,
            tags=list(getattr(case, "tags", [])),
            passed=(failure_mode == "passed"),
            failure_mode=failure_mode,
            metrics=metrics,
            latency_ms=getattr(trace, "latency_ms", None),
            cost_usd=getattr(trace, "cost_usd", None),
            error=trace.error,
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

        latencies = [r.latency_ms for r in results if r.latency_ms is not None]
        total_cost = round(sum(r.cost_usd for r in results if r.cost_usd is not None), 6)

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
from __future__ import annotations

from pydantic import BaseModel, Field

from eval_harness.runner import EvalRunReport


class RegressionThresholds(BaseModel):
    """Guardrail limits that decide whether a candidate run fails CI."""

    max_pass_rate_drop: float = 0.02
    max_metric_drop: float = 0.03
    max_p95_latency_ratio: float = 1.25
    max_cost_ratio: float = 1.25
    fail_on_new_case_regressions: bool = False


class MetricDelta(BaseModel):
    """Mean-score comparison for one metric between baseline and candidate."""

    metric: str
    baseline: float
    candidate: float
    delta: float
    regressed: bool


class RegressionDiff(BaseModel):
    """Structured regression verdict comparing candidate against baseline."""

    passed: bool
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    metric_deltas: list[MetricDelta] = Field(default_factory=list)
    regressed_case_ids: list[str] = Field(default_factory=list)
    fixed_case_ids: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    candidate_failure_attribution: dict[str, int] = Field(default_factory=dict)


def compare_reports(
    baseline: EvalRunReport,
    candidate: EvalRunReport,
    thresholds: RegressionThresholds | None = None,
) -> RegressionDiff:
    """Compare a candidate EvalRunReport against a baseline and check regression gates."""
    limits = thresholds or RegressionThresholds()
    failure_reasons: list[str] = []

    pass_rate_delta = round(candidate.overall_pass_rate - baseline.overall_pass_rate, 4)
    if pass_rate_delta < -limits.max_pass_rate_drop:
        failure_reasons.append(
            f"Overall pass rate dropped by {abs(pass_rate_delta):.2%} "
            f"(limit: {limits.max_pass_rate_drop:.2%})"
        )

    metric_deltas: list[MetricDelta] = []
    for name, base_summary in sorted(baseline.metric_summaries.items()):
        cand_summary = candidate.metric_summaries.get(name)
        if cand_summary is None:
            continue
        delta = round(cand_summary.mean_score - base_summary.mean_score, 4)
        regressed = delta < -limits.max_metric_drop
        metric_deltas.append(
            MetricDelta(
                metric=name,
                baseline=base_summary.mean_score,
                candidate=cand_summary.mean_score,
                delta=delta,
                regressed=regressed,
            )
        )
        if regressed:
            failure_reasons.append(
                f"Metric '{name}' dropped from {base_summary.mean_score:.4f} to "
                f"{cand_summary.mean_score:.4f} ({delta:+.4f})"
            )

    if (
        baseline.p95_latency_ms
        and candidate.p95_latency_ms
        and baseline.p95_latency_ms > 0
    ):
        ratio = candidate.p95_latency_ms / baseline.p95_latency_ms
        if ratio > limits.max_p95_latency_ratio:
            failure_reasons.append(
                f"p95 latency regressed by {(ratio - 1):.1%} "
                f"({baseline.p95_latency_ms:.1f}ms -> {candidate.p95_latency_ms:.1f}ms)"
            )

    if baseline.total_cost_usd > 0 and candidate.total_cost_usd > 0:
        cost_ratio = candidate.total_cost_usd / baseline.total_cost_usd
        if cost_ratio > limits.max_cost_ratio:
            failure_reasons.append(
                f"Total cost regressed by {(cost_ratio - 1):.1%} "
                f"(${baseline.total_cost_usd:.4f} -> ${candidate.total_cost_usd:.4f})"
            )

    base_by_id = {r.case_id: r.passed for r in baseline.results}
    cand_by_id = {r.case_id: r.passed for r in candidate.results}

    regressed_cases = sorted(
        cid for cid, was_ok in base_by_id.items() if was_ok and cand_by_id.get(cid) is False
    )
    fixed_cases = sorted(
        cid for cid, was_ok in base_by_id.items() if not was_ok and cand_by_id.get(cid) is True
    )

    if limits.fail_on_new_case_regressions and regressed_cases:
        failure_reasons.append(f"Newly failing cases: {', '.join(regressed_cases)}")

    return RegressionDiff(
        passed=(len(failure_reasons) == 0),
        baseline_pass_rate=baseline.overall_pass_rate,
        candidate_pass_rate=candidate.overall_pass_rate,
        pass_rate_delta=pass_rate_delta,
        metric_deltas=metric_deltas,
        regressed_case_ids=regressed_cases,
        fixed_case_ids=fixed_cases,
        failure_reasons=failure_reasons,
        candidate_failure_attribution=candidate.failure_attribution,
    )


def render_markdown_summary(
    diff: RegressionDiff,
    candidate: EvalRunReport,
    *,
    max_evidence_cases: int = 3,
) -> str:
    """Format a regression diff as Markdown for GitHub Actions summaries or PR comments."""
    status = "PASSED" if diff.passed else "FAILED"
    lines = [
        f"## Eval Gate: {status}",
        "",
        f"- **Pass Rate:** {diff.candidate_pass_rate:.1%} "
        f"(baseline {diff.baseline_pass_rate:.1%}, delta `{diff.pass_rate_delta:+.1%}`)",
        f"- **Cases:** {candidate.passed_cases}/{candidate.total_cases} passed",
    ]
    if candidate.p95_latency_ms is not None:
        lines.append(
            f"- **Latency:** p50 `{candidate.p50_latency_ms:.1f}ms` / "
            f"p95 `{candidate.p95_latency_ms:.1f}ms`"
        )
    if candidate.total_cost_usd > 0:
        lines.append(f"- **Total Cost:** `${candidate.total_cost_usd:.4f}`")

    if diff.metric_deltas:
        lines.extend(
            [
                "",
                "| Metric | Baseline | Candidate | Delta | Status |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for m in diff.metric_deltas:
            flag = "REGRESSED" if m.regressed else "OK"
            lines.append(
                f"| `{m.metric}` | {m.baseline:.4f} | {m.candidate:.4f} | "
                f"`{m.delta:+.4f}` | {flag} |"
            )

    if diff.candidate_failure_attribution:
        lines.extend(["", "### Failure Attribution"])
        for mode, count in sorted(
            diff.candidate_failure_attribution.items(),
            key=lambda kv: (-kv[1], kv[0]),
        ):
            lines.append(f"- `{mode}`: {count}")

    if diff.regressed_case_ids:
        lines.extend(["", f"**Regressed cases:** `{', '.join(diff.regressed_case_ids)}`"])
    if diff.fixed_case_ids:
        lines.extend(["", f"**Fixed cases:** `{', '.join(diff.fixed_case_ids)}`"])

    if diff.failure_reasons:
        lines.extend(["", "### Gate Failures"])
        for reason in diff.failure_reasons:
            lines.append(f"- {reason}")

    regressed_set = set(diff.regressed_case_ids)
    failing_with_evidence = [
        r for r in candidate.results if not r.passed and r.evidence is not None
    ]
    failing_with_evidence.sort(key=lambda r: (r.case_id not in regressed_set, r.case_id))

    if failing_with_evidence and max_evidence_cases > 0:
        lines.extend(["", "### Top Failing Evidence"])
        for res in failing_with_evidence[:max_evidence_cases]:
            ev = res.evidence
            assert ev is not None
            lines.append(
                f"<details><summary><code>{res.case_id}</code> ({res.failure_mode})</summary>"
            )
            lines.append("")
            lines.append(f"- **Query:** {ev.query}")
            if res.error:
                lines.append(f"- **Error:** `{res.error}`")
            failed_reasons = [
                f"`{m.name}` ({m.score:.2f}): {m.reason}"
                for m in res.metrics
                if not m.passed and m.reason
            ]
            if failed_reasons:
                lines.append(f"- **Failures:** {'; '.join(failed_reasons)}")
            if ev.expected_chunk_ids or ev.retrieved_chunks:
                got_ids = [c.chunk_id for c in ev.retrieved_chunks]
                lines.append(f"- **Chunks:** expected `{ev.expected_chunk_ids}` / got `{got_ids}`")
            if ev.spans:
                tools = [s.target_name for s in ev.spans if s.span_type == "tool_call"]
                handoffs = [s.target_name for s in ev.spans if s.span_type == "handoff"]
                lines.append(f"- **Trajectory:** tools `{tools}`, handoffs `{handoffs}`")
            lines.append("")
            lines.append("</details>")

    return "\n".join(lines) + "\n"

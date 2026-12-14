from pathlib import Path

from eval_harness.cli import main as cli_main
from eval_harness.graders import (
    BinaryVerdict,
    ClaimVerdict,
    FaithfulnessVerdict,
    MetricResult,
)
from eval_harness.regression import (
    RegressionThresholds,
    compare_reports,
    render_markdown_summary,
)
from eval_harness.runner import (
    EvalRunner,
    classify_failure_mode,
)
from eval_harness.schemas import EvalCase, EvalTrace, RetrievedChunk


class QueueJudgeClient:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)

    def judge_structured(self, *, system_prompt, user_prompt, response_model):
        item = self._responses.pop(0)
        assert isinstance(item, response_model)
        return item


def test_failure_attribution_prioritizes_upstream_root_cause() -> None:
    retrieval_and_gen_fail = [
        MetricResult(name="recall_at_k", plane="retrieval", score=0.0, passed=False),
        MetricResult(name="faithfulness", plane="generation", score=0.4, passed=False),
    ]
    assert classify_failure_mode(retrieval_and_gen_fail) == "retrieval_failure"

    hallucination_only = [
        MetricResult(name="recall_at_k", plane="retrieval", score=1.0, passed=True),
        MetricResult(name="faithfulness", plane="generation", score=0.5, passed=False),
    ]
    assert classify_failure_mode(hallucination_only) == "generation_hallucination"

    latency_only = [
        MetricResult(name="faithfulness", plane="generation", score=1.0, passed=True),
        MetricResult(name="latency_budget", plane="operational", score=0.5, passed=False),
    ]
    assert classify_failure_mode(latency_only) == "operational_budget_exceeded"
    assert classify_failure_mode([], error="TimeoutError") == "system_error"


def test_runner_aggregates_metrics_and_attribution() -> None:
    cases = [
        EvalCase(
            case_id="c-pass",
            query="What is the refund window?",
            system_type="rag",
            reference_answer="30 days.",
        ),
        EvalCase(
            case_id="c-hallucinate",
            query="What is the shipping fee?",
            system_type="rag",
            reference_answer="$5 flat rate.",
        ),
    ]

    def fake_target(case: EvalCase) -> EvalTrace:
        return EvalTrace(
            case_id=case.case_id,
            query=case.query,
            final_answer="Answer text",
            retrieved_chunks=[RetrievedChunk(chunk_id="d1", text="Context", rank=1)],
            total_latency_ms=120.0 if case.case_id == "c-pass" else 340.0,
            usage={"estimated_cost_usd": 0.002},
        )

    judge = QueueJudgeClient(
        [
            FaithfulnessVerdict(claims=[ClaimVerdict(claim="30 days", supported=True)]),
            BinaryVerdict(passed=True, reason="Correct"),
            FaithfulnessVerdict(claims=[ClaimVerdict(claim="Free shipping", supported=False)]),
            BinaryVerdict(passed=False, reason="Wrong fee"),
        ]
    )

    runner = EvalRunner(fake_target, judge_client=judge, max_workers=1)
    report = runner.run(cases, dataset_path="inline")

    assert report.total_cases == 2
    assert report.passed_cases == 1
    assert report.overall_pass_rate == 0.5
    assert report.failure_attribution == {"generation_hallucination": 1}
    assert report.metric_summaries["faithfulness"].mean_score == 0.5
    assert report.p50_latency_ms == 230.0
    assert report.total_cost_usd == 0.004


def test_regression_diff_and_cli_exit_codes(tmp_path: Path) -> None:
    case = EvalCase(
        case_id="c-1",
        query="Refund policy?",
        system_type="rag",
        reference_answer="30 days",
    )

    def good_target(c: EvalCase) -> EvalTrace:
        return EvalTrace(
            case_id=c.case_id,
            query=c.query,
            final_answer="30 days",
            retrieved_chunks=[RetrievedChunk(chunk_id="d1", text="30 days", rank=1)],
            total_latency_ms=100.0,
            usage={"estimated_cost_usd": 0.001},
        )

    def slow_bad_target(c: EvalCase) -> EvalTrace:
        return EvalTrace(
            case_id=c.case_id,
            query=c.query,
            final_answer="90 days",
            retrieved_chunks=[RetrievedChunk(chunk_id="d1", text="30 days", rank=1)],
            total_latency_ms=400.0,
            usage={"estimated_cost_usd": 0.001},
        )

    base_judge = QueueJudgeClient(
        [
            FaithfulnessVerdict(claims=[ClaimVerdict(claim="30 days", supported=True)]),
            BinaryVerdict(passed=True, reason="Matches"),
        ]
    )
    cand_judge = QueueJudgeClient(
        [
            FaithfulnessVerdict(claims=[ClaimVerdict(claim="90 days", supported=False)]),
            BinaryVerdict(passed=False, reason="Contradicts"),
        ]
    )

    baseline = EvalRunner(good_target, judge_client=base_judge, max_workers=1).run([case])
    candidate = EvalRunner(slow_bad_target, judge_client=cand_judge, max_workers=1).run([case])

    diff = compare_reports(baseline, candidate, RegressionThresholds())
    assert diff.passed is False
    assert diff.regressed_case_ids == ["c-1"]
    assert any("faithfulness" in r for r in diff.failure_reasons)
    assert any("p95 latency" in r for r in diff.failure_reasons)

    markdown = render_markdown_summary(diff, candidate)
    assert "## Eval Gate: FAILED" in markdown
    assert "`generation_hallucination`: 1" in markdown

    base_path = tmp_path / "baseline.json"
    cand_path = tmp_path / "candidate.json"
    summary_path = tmp_path / "summary.md"
    baseline.save_json(base_path)
    candidate.save_json(cand_path)

    assert cli_main(["diff", "--baseline", str(base_path), "--candidate", str(base_path)]) == 0
    assert (
        cli_main(
            [
                "diff",
                "--baseline",
                str(base_path),
                "--candidate",
                str(cand_path),
                "--summary-out",
                str(summary_path),
            ]
        )
        == 1
    )
    assert summary_path.exists()

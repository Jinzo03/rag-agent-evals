from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from eval_harness.adapters import FastAPIAdapter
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
from eval_harness.report import render_html_report, write_html_report
from eval_harness.runner import EvalRunner, classify_failure_mode
from eval_harness.schemas import AgentSpan, EvalCase, EvalTrace, RetrievedChunk, TokenUsage


class QueueJudgeClient:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)

    def judge_structured(self, *, system_prompt, user_prompt, response_model):
        item = self._responses.pop(0)
        assert isinstance(item, response_model)
        return item


def test_failure_attribution_prioritizes_upstream_root_cause() -> None:
    retrieval_and_gen_fail = [
        MetricResult(name="recall@5", plane="retrieval", score=0.0, passed=False),
        MetricResult(name="faithfulness", plane="generation", score=0.4, passed=False),
    ]
    assert classify_failure_mode(retrieval_and_gen_fail) == "retrieval_failure"

    hallucination_only = [
        MetricResult(name="recall@5", plane="retrieval", score=1.0, passed=True),
        MetricResult(name="faithfulness", plane="generation", score=0.5, passed=False),
    ]
    assert classify_failure_mode(hallucination_only) == "generation_hallucination"

    latency_only = [
        MetricResult(name="faithfulness", plane="generation", score=1.0, passed=True),
        MetricResult(name="latency_budget", plane="operational", score=0.5, passed=False),
    ]
    assert classify_failure_mode(latency_only) == "operational_budget_exceeded"
    assert classify_failure_mode([], error="TimeoutError") == "system_error"


def test_runner_aligns_trace_fields_and_captures_only_failing_evidence() -> None:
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
            expected_chunk_ids=["d1", "d-missing"],
            reference_answer="$5 flat rate.",
        ),
    ]

    def fake_target(case: EvalCase) -> EvalTrace:
        return EvalTrace(
            case_id=case.case_id,
            query=case.query,
            final_answer="<script>alert(1)</script> Free shipping!",
            retrieved_chunks=[
                RetrievedChunk(chunk_id="d1", text="Context " * 120, rank=1),
            ],
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20, estimated_cost_usd=0.002),
            total_latency_ms=120.0 if case.case_id == "c-pass" else 340.0,
        )

    judge = QueueJudgeClient(
        [
            FaithfulnessVerdict(claims=[ClaimVerdict(claim="30 days", supported=True)]),
            BinaryVerdict(passed=True, reason="Correct"),
            FaithfulnessVerdict(claims=[ClaimVerdict(claim="Free shipping", supported=False)]),
            BinaryVerdict(passed=False, reason="Wrong fee"),
        ]
    )

    runner = EvalRunner(
        fake_target,
        judge_client=judge,
        max_workers=1,
        max_evidence_chars=50,
    )
    report = runner.run(cases, dataset_path="inline")

    assert report.total_cases == 2
    assert report.passed_cases == 1
    assert report.overall_pass_rate == 0.5
    assert report.p50_latency_ms == 230.0
    assert report.total_cost_usd == 0.004
    assert report.failure_attribution == {"retrieval_failure": 1}

    by_id = {r.case_id: r for r in report.results}
    assert by_id["c-pass"].evidence is None
    assert by_id["c-pass"].total_latency_ms == 120.0
    assert by_id["c-pass"].estimated_cost_usd == 0.002

    fail_ev = by_id["c-hallucinate"].evidence
    assert fail_ev is not None
    assert fail_ev.retrieved_chunks[0].text.endswith("[truncated]")
    assert fail_ev.expected_chunk_ids == ["d1", "d-missing"]

    html_doc = render_html_report(report)
    assert "<script>alert(1)</script>" not in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "d-missing" in html_doc


def test_runner_forwards_tool_schemas_to_trajectory_grader() -> None:
    class OrderArgs(BaseModel):
        order_id: int = Field(..., gt=0)

    case = EvalCase(
        case_id="agent-schema",
        query="Lookup order",
        system_type="agent",
        expected_tools=["get_order"],
    )

    def bad_tool_target(c: EvalCase) -> EvalTrace:
        return EvalTrace(
            case_id=c.case_id,
            query=c.query,
            final_answer="err",
            spans=[
                AgentSpan(
                    step_index=0,
                    span_type="tool_call",
                    target_name="get_order",
                    arguments={"order_id": -7},
                )
            ],
            total_latency_ms=80.0,
        )

    runner = EvalRunner(
        bad_tool_target,
        tool_schemas={"get_order": OrderArgs},
        include_passing_evidence=False,
    )
    report = runner.run([case])

    assert report.passed_cases == 0
    assert report.failure_attribution == {"trajectory_failure": 1}
    assert any(
        m.name == "tool_arg_schema_validity" and not m.passed
        for m in report.results[0].metrics
    )


def test_regression_diff_markdown_evidence_and_html_report(tmp_path: Path) -> None:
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
            usage=TokenUsage(estimated_cost_usd=0.001),
            total_latency_ms=100.0,
        )

    def slow_bad_target(c: EvalCase) -> EvalTrace:
        return EvalTrace(
            case_id=c.case_id,
            query=c.query,
            final_answer="90 days",
            retrieved_chunks=[RetrievedChunk(chunk_id="d1", text="30 days", rank=1)],
            usage=TokenUsage(estimated_cost_usd=0.001),
            total_latency_ms=400.0,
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
    assert "### Top Failing Evidence" in markdown
    assert "`generation_hallucination`: 1" in markdown

    base_path = tmp_path / "baseline.json"
    cand_path = tmp_path / "candidate.json"
    summary_path = tmp_path / "summary.md"
    diff_html_path = tmp_path / "diff.html"
    report_html_path = tmp_path / "report.html"

    baseline.save_json(base_path)
    candidate.save_json(cand_path)
    write_html_report(candidate, report_html_path)
    assert report_html_path.exists()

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
                "--html-out",
                str(diff_html_path),
            ]
        )
        == 1
    )
    assert summary_path.exists()
    assert "Regression Diff vs Baseline" in diff_html_path.read_text(encoding="utf-8")

    standalone_html = tmp_path / "standalone.html"
    assert (
        cli_main(
            [
                "report",
                "--input",
                str(cand_path),
                "--baseline",
                str(base_path),
                "--out",
                str(standalone_html),
            ]
        )
        == 0
    )
    assert "GATE FAILED" in standalone_html.read_text(encoding="utf-8")


def test_cli_run_reuses_fastapi_adapter_and_emits_html(monkeypatch, tmp_path: Path) -> None:
    def mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/eval/run"
        return httpx.Response(
            200,
            json={
                "final_answer": "Refunds are available within 30 days.",
                "retrieved_chunks": [
                    {"chunk_id": "policy-returns#c1", "text": "30-day policy", "rank": 1}
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 10,
                    "estimated_cost_usd": 0.001,
                },
                "total_latency_ms": 55.0,
            },
        )

    orig_from_url = FastAPIAdapter.from_url

    def patched_from_url(url: str, **kwargs):
        return orig_from_url(url, transport=httpx.MockTransport(mock_handler), **kwargs)

    monkeypatch.setattr(FastAPIAdapter, "from_url", patched_from_url)

    out_json = tmp_path / "run.json"
    out_html = tmp_path / "run.html"
    code = cli_main(
        [
            "run",
            "--dataset",
            "datasets/starter_golden.jsonl",
            "--system-type",
            "rag",
            "--tag",
            "smoke",
            "--target-url",
            "http://testserver/eval/run",
            "--out",
            str(out_json),
            "--html-out",
            str(out_html),
        ]
    )
    assert code == 0
    assert out_json.exists()
    assert out_html.exists()

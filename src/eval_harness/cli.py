from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from eval_harness.adapters import FastAPIAdapter
from eval_harness.datasets import load_dataset
from eval_harness.graders import (
    OpenAICompatibleJudgeClient,
    load_calibration_set,
    run_judge_calibration,
)
from eval_harness.regression import (
    RegressionThresholds,
    compare_reports,
    render_markdown_summary,
)
from eval_harness.report import write_html_report
from eval_harness.runner import EvalRunner, EvalRunReport


def _load_attr_from_module(spec: str) -> Any:
    if ":" not in spec:
        raise ValueError("Module spec must look like 'package.module:attribute_name'")
    module_name, attr_name = spec.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def _load_tool_schemas(spec: str) -> dict[str, type[BaseModel]]:
    raw = _load_attr_from_module(spec)
    if not isinstance(raw, dict):
        raise ValueError(f"Tool schemas target {spec!r} must be a dict[str, type[BaseModel]]")
    for name, schema in raw.items():
        if not isinstance(name, str) or not (
            isinstance(schema, type) and issubclass(schema, BaseModel)
        ):
            raise ValueError(
                f"Invalid tool schema entry {name!r}: expected Pydantic BaseModel subclass"
            )
    return raw


def _cmd_run(args: argparse.Namespace) -> int:
    system_type: Literal["rag", "agent", "hybrid"] | None = args.system_type
    cases = load_dataset(args.dataset, tags=args.tag, system_type=system_type)
    if not cases:
        print("No evaluation cases matched.", file=sys.stderr)
        return 1

    target = (
        _load_attr_from_module(args.target_module)
        if args.target_module
        else FastAPIAdapter.from_url(args.target_url, timeout_s=args.timeout_s)
    )
    tool_schemas = _load_tool_schemas(args.tool_schemas) if args.tool_schemas else None

    judge_client = None
    if args.judge_model:
        judge_client = OpenAICompatibleJudgeClient(
            model=args.judge_model,
            base_url=args.judge_base_url,
        )

    try:
        runner = EvalRunner(
            target,
            judge_client=judge_client,
            tool_schemas=tool_schemas,
            max_latency_ms=args.max_latency_ms,
            max_cost_usd=args.max_cost_usd,
            max_workers=args.workers,
            include_passing_evidence=args.include_passing_evidence,
        )
        report = runner.run(cases, dataset_path=str(args.dataset))
    finally:
        if judge_client is not None:
            judge_client.close()
        if isinstance(target, FastAPIAdapter):
            target.close()

    report.save_json(args.out)
    print(
        f"Run {report.run_id}: {report.passed_cases}/{report.total_cases} passed "
        f"({report.overall_pass_rate:.1%}) -> {args.out}"
    )
    if args.html_out:
        write_html_report(report, args.html_out)
        print(f"HTML report -> {args.html_out}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    baseline = EvalRunReport.load_json(args.baseline)
    candidate = EvalRunReport.load_json(args.candidate)
    thresholds = RegressionThresholds(
        max_pass_rate_drop=args.max_pass_rate_drop,
        max_metric_drop=args.max_metric_drop,
        max_p95_latency_ratio=args.max_p95_latency_ratio,
        max_cost_ratio=args.max_cost_ratio,
        fail_on_new_case_regressions=args.strict_cases,
    )
    diff = compare_reports(baseline, candidate, thresholds)
    summary = render_markdown_summary(diff, candidate)
    print(summary)

    if args.summary_out:
        out_path = Path(args.summary_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(summary)

    if args.html_out:
        write_html_report(candidate, args.html_out, diff=diff)
        print(f"HTML diff report -> {args.html_out}")

    return 0 if diff.passed else 1


def _cmd_report(args: argparse.Namespace) -> int:
    report = EvalRunReport.load_json(args.input)
    diff = None
    if args.baseline:
        baseline = EvalRunReport.load_json(args.baseline)
        diff = compare_reports(baseline, report, RegressionThresholds())
    write_html_report(report, args.out, diff=diff)
    print(f"HTML report -> {args.out}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    examples = load_calibration_set(args.dataset)
    client = OpenAICompatibleJudgeClient(
        model=args.judge_model,
        base_url=args.judge_base_url,
    )
    try:
        report = run_judge_calibration(examples, client)
    finally:
        client.close()

    print(
        f"Calibration ({report.total} examples): "
        f"accuracy={report.accuracy:.4f} precision={report.precision:.4f} "
        f"recall={report.recall:.4f} kappa={report.cohens_kappa:.4f}"
    )
    if report.mismatched_ids:
        print(f"Mismatched IDs: {', '.join(report.mismatched_ids)}")

    if report.cohens_kappa < args.min_kappa:
        print(
            f"FAILED: Cohen's kappa {report.cohens_kappa:.4f} < {args.min_kappa:.4f}",
            file=sys.stderr,
        )
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval-harness",
        description="Automated evaluation runner, regression gate, and judge calibrator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute an evaluation dataset and save a JSON report.")
    run_p.add_argument("--dataset", required=True, help="Path to JSONL dataset.")
    target_group = run_p.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--target-url", help="Full FastAPI URL (e.g. http://host/eval/run).")
    target_group.add_argument(
        "--target-module",
        help="Python target callable or SystemAdapter in 'pkg.module:attr' format.",
    )
    run_p.add_argument("--out", required=True, help="Output path for EvalRunReport JSON.")
    run_p.add_argument("--html-out", default=None, help="Optional static HTML report output path.")
    run_p.add_argument(
        "--tag",
        action="append",
        default=None,
        help="Filter cases by tag (repeatable, e.g. --tag smoke --tag multi-hop).",
    )
    run_p.add_argument(
        "--system-type",
        choices=["rag", "agent", "hybrid"],
        default=None,
        help="Filter cases by system_type.",
    )
    run_p.add_argument(
        "--tool-schemas",
        default=None,
        help="Optional Pydantic tool schemas dict in 'pkg.module:DICT_NAME' format.",
    )
    run_p.add_argument("--judge-model", default=None, help="Enable LLM-as-judge with this model.")
    run_p.add_argument(
        "--judge-base-url",
        default=os.environ.get("EVAL_JUDGE_BASE_URL", "https://api.openai.com/v1"),
    )
    run_p.add_argument("--timeout-s", type=float, default=60.0)
    run_p.add_argument("--max-latency-ms", type=float, default=5000.0)
    run_p.add_argument("--max-cost-usd", type=float, default=0.05)
    run_p.add_argument("--workers", type=int, default=4)
    run_p.add_argument(
        "--include-passing-evidence",
        action="store_true",
        help="Also store trace evidence for passing cases.",
    )
    run_p.set_defaults(func=_cmd_run)

    diff_p = sub.add_parser("diff", help="Compare candidate report against a baseline.")
    diff_p.add_argument("--baseline", required=True)
    diff_p.add_argument("--candidate", required=True)
    diff_p.add_argument("--max-pass-rate-drop", type=float, default=0.02)
    diff_p.add_argument("--max-metric-drop", type=float, default=0.03)
    diff_p.add_argument("--max-p95-latency-ratio", type=float, default=1.25)
    diff_p.add_argument("--max-cost-ratio", type=float, default=1.25)
    diff_p.add_argument("--strict-cases", action="store_true")
    diff_p.add_argument("--summary-out", default=None, help="Append Markdown summary to file.")
    diff_p.add_argument("--html-out", default=None, help="Optional HTML diff report output path.")
    diff_p.set_defaults(func=_cmd_diff)

    rep_p = sub.add_parser("report", help="Render a static HTML report from saved JSON.")
    rep_p.add_argument("--input", required=True, help="Path to EvalRunReport JSON.")
    rep_p.add_argument("--out", required=True, help="Output HTML file path.")
    rep_p.add_argument("--baseline", default=None, help="Optional baseline JSON for diff section.")
    rep_p.set_defaults(func=_cmd_report)

    cal_p = sub.add_parser("calibrate", help="Verify LLM judge agreement against human labels.")
    cal_p.add_argument("--dataset", default="datasets/judge_calibration.jsonl")
    cal_p.add_argument("--judge-model", required=True)
    cal_p.add_argument(
        "--judge-base-url",
        default=os.environ.get("EVAL_JUDGE_BASE_URL", "https://api.openai.com/v1"),
    )
    cal_p.add_argument("--min-kappa", type=float, default=0.80)
    cal_p.set_defaults(func=_cmd_calibrate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
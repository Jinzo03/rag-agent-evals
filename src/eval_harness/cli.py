from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from eval_harness.graders import (
    FallbackJudgeClient,
    load_calibration_set,
    run_judge_calibration,
)
from eval_harness.llm_config import (
    GEMINI_OPENAI_BASE_URL,
    configured_fallback_models,
    configured_judge_model,
    configured_timeout_s,
    parse_model_list,
)
from eval_harness.regression import (
    RegressionThresholds,
    compare_reports,
    render_markdown_summary,
)
from eval_harness.runner import EvalRunner, EvalRunReport, TargetFn, load_eval_cases
from eval_harness.schemas import EvalCase, EvalTrace


def _load_target_from_module(spec: str) -> TargetFn:
    if ":" not in spec:
        raise ValueError("Target module spec must look like 'package.module:callable_name'")
    module_name, attr_name = spec.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)


def _make_http_target(url: str, timeout_s: float = 60.0) -> TargetFn:
    def _call(case: EvalCase) -> EvalTrace:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(url, json=case.model_dump(mode="json"))
            resp.raise_for_status()
            payload: dict[str, Any] = resp.json()
            payload.setdefault("case_id", case.case_id)
            payload.setdefault("query", case.query)
            return EvalTrace.model_validate(payload)

    return _call


def _cmd_run(args: argparse.Namespace) -> int:
    cases = load_eval_cases(args.dataset, tag=args.tag)
    if not cases:
        print("No evaluation cases matched.", file=sys.stderr)
        return 1

    target = (
        _load_target_from_module(args.target_module)
        if args.target_module
        else _make_http_target(args.target_url)
    )

    judge_client = None
    if args.judge_model:
        judge_client = FallbackJudgeClient(
            model=args.judge_model,
            fallback_models=parse_model_list(args.judge_fallback_models),
            base_url=args.judge_base_url,
            timeout_s=args.judge_timeout_s,
        )

    try:
        runner = EvalRunner(
            target,
            judge_client=judge_client,
            max_latency_ms=args.max_latency_ms,
            max_cost_usd=args.max_cost_usd,
            max_workers=args.workers,
        )
        report = runner.run(cases, dataset_path=str(args.dataset))
    finally:
        if judge_client is not None:
            judge_client.close()

    report.save_json(args.out)
    print(
        f"Run {report.run_id}: {report.passed_cases}/{report.total_cases} passed "
        f"({report.overall_pass_rate:.1%}) -> {args.out}"
    )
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

    return 0 if diff.passed else 1


def _cmd_calibrate(args: argparse.Namespace) -> int:
    examples = load_calibration_set(args.dataset)
    client = FallbackJudgeClient(
        model=args.judge_model,
        fallback_models=parse_model_list(args.judge_fallback_models),
        base_url=args.judge_base_url,
        timeout_s=args.judge_timeout_s,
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
    target_group.add_argument("--target-url", help="HTTP endpoint accepting EvalCase JSON.")
    target_group.add_argument(
        "--target-module",
        help="Python target callable in 'pkg.module:func' format.",
    )
    run_p.add_argument("--out", required=True, help="Output path for EvalRunReport JSON.")
    run_p.add_argument("--tag", default=None, help="Optional slice tag filter (e.g. smoke).")
    run_p.add_argument(
        "--judge-model",
        default=configured_judge_model(),
        help="Primary LLM-as-judge model (default: Gemini 4 Hydrogen).",
    )
    run_p.add_argument(
        "--judge-fallback-models",
        default=configured_fallback_models(),
        help="Comma-separated fallback judge models; empty string disables fallbacks.",
    )
    run_p.add_argument(
        "--judge-base-url",
        default=os.environ.get("EVAL_JUDGE_BASE_URL", GEMINI_OPENAI_BASE_URL),
    )
    run_p.add_argument(
        "--judge-timeout-s",
        type=float,
        default=configured_timeout_s(),
        help="Timeout per judge request in seconds (default: 180; EVAL_JUDGE_TIMEOUT_S).",
    )
    run_p.add_argument("--max-latency-ms", type=float, default=5000.0)
    run_p.add_argument("--max-cost-usd", type=float, default=0.05)
    run_p.add_argument("--workers", type=int, default=4)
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
    diff_p.set_defaults(func=_cmd_diff)

    cal_p = sub.add_parser("calibrate", help="Verify LLM judge agreement against human labels.")
    cal_p.add_argument("--dataset", default="datasets/judge_calibration.jsonl")
    cal_p.add_argument("--judge-model", default=configured_judge_model())
    cal_p.add_argument(
        "--judge-fallback-models",
        default=configured_fallback_models(),
        help="Comma-separated fallback judge models; empty string disables fallbacks.",
    )
    cal_p.add_argument(
        "--judge-base-url",
        default=os.environ.get("EVAL_JUDGE_BASE_URL", GEMINI_OPENAI_BASE_URL),
    )
    cal_p.add_argument(
        "--judge-timeout-s",
        type=float,
        default=configured_timeout_s(),
        help="Timeout per judge request in seconds (default: 180; EVAL_JUDGE_TIMEOUT_S).",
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

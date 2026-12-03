from __future__ import annotations

import json

from pydantic import BaseModel, ValidationError

from eval_harness.graders.base import MetricResult
from eval_harness.schemas import AgentSpan, EvalCase, EvalTrace


def _is_subsequence(expected: list[str], actual: list[str]) -> bool:
    """Return True if all items in expected appear in actual in the same relative order."""
    it = iter(actual)
    return all(item in it for item in expected)


def _detect_consecutive_tool_loop(
    spans: list[AgentSpan],
    max_consecutive_identical: int = 2,
) -> tuple[bool, str | None]:
    """Flag when an agent repeats the exact same tool + arguments too many times in a row."""
    ordered = sorted(spans, key=lambda s: s.step_index)
    tool_spans = [s for s in ordered if s.span_type == "tool_call"]

    last_sig: tuple[str, str] | None = None
    streak = 0

    for span in tool_spans:
        args_key = json.dumps(span.arguments, sort_keys=True, default=str)
        sig = (span.target_name, args_key)
        if sig == last_sig:
            streak += 1
        else:
            last_sig = sig
            streak = 1

        if streak > max_consecutive_identical:
            return True, f"Tool '{span.target_name}' repeated {streak} times with identical args"

    return False, None


def grade_trajectory(
    case: EvalCase,
    trace: EvalTrace,
    *,
    max_consecutive_identical: int = 2,
    tool_schemas: dict[str, type[BaseModel]] | None = None,
) -> list[MetricResult]:
    """Run deterministic trajectory assertions for single-agent and multi-agent traces."""
    results: list[MetricResult] = []
    actual_tools = trace.tool_sequence
    actual_handoffs = trace.handoff_sequence

    # 1. Required tool recall & relative ordering
    if case.expected_tools:
        actual_set = set(actual_tools)
        missing_tools = [t for t in case.expected_tools if t not in actual_set]
        tool_recall = (len(case.expected_tools) - len(missing_tools)) / len(case.expected_tools)
        in_order = _is_subsequence(case.expected_tools, actual_tools)

        results.append(
            MetricResult(
                name="tool_selection_recall",
                plane="trajectory",
                score=round(tool_recall, 4),
                passed=len(missing_tools) == 0,
                reason=f"Missing tools: {missing_tools}" if missing_tools else None,
                details={"expected": case.expected_tools, "actual": actual_tools},
            )
        )
        results.append(
            MetricResult(
                name="tool_order_match",
                plane="trajectory",
                score=1.0 if in_order else 0.0,
                passed=in_order,
                reason=(
                    None
                    if in_order
                    else f"Expected order {case.expected_tools}, got {actual_tools}"
                ),
            )
        )

    # 2. Forbidden tools guardrail
    if case.forbidden_tools:
        violated = [t for t in actual_tools if t in set(case.forbidden_tools)]
        clean = len(violated) == 0
        results.append(
            MetricResult(
                name="no_forbidden_tools",
                plane="trajectory",
                score=1.0 if clean else 0.0,
                passed=clean,
                reason=f"Called forbidden tools: {violated}" if violated else None,
                details={"violated_tools": violated},
            )
        )

    # 3. Multi-agent handoff routing
    if case.expected_handoffs:
        handoff_ok = _is_subsequence(case.expected_handoffs, actual_handoffs)
        results.append(
            MetricResult(
                name="handoff_accuracy",
                plane="trajectory",
                score=1.0 if handoff_ok else 0.0,
                passed=handoff_ok,
                reason=(
                    None
                    if handoff_ok
                    else f"Expected handoffs {case.expected_handoffs}, got {actual_handoffs}"
                ),
                details={"expected": case.expected_handoffs, "actual": actual_handoffs},
            )
        )

    # 4. Step budget check
    if case.max_steps is not None:
        step_count = len(trace.spans)
        within_budget = step_count <= case.max_steps
        results.append(
            MetricResult(
                name="within_max_steps",
                plane="trajectory",
                score=1.0 if within_budget else 0.0,
                passed=within_budget,
                reason=(
                    None
                    if within_budget
                    else f"Executed {step_count} steps (max allowed: {case.max_steps})"
                ),
                details={"step_count": step_count, "max_steps": case.max_steps},
            )
        )

    # 5. Infinite/stuck retry loop detection (runs on any trace with spans)
    if trace.spans:
        has_loop, loop_reason = _detect_consecutive_tool_loop(
            trace.spans,
            max_consecutive_identical=max_consecutive_identical,
        )
        results.append(
            MetricResult(
                name="no_retry_loops",
                plane="trajectory",
                score=0.0 if has_loop else 1.0,
                passed=not has_loop,
                reason=loop_reason,
            )
        )

    # 6. Optional Pydantic validation of tool call arguments
    if tool_schemas:
        checked = 0
        errors: list[dict[str, str]] = []
        for span in trace.spans:
            if span.span_type != "tool_call" or span.target_name not in tool_schemas:
                continue
            checked += 1
            try:
                tool_schemas[span.target_name].model_validate(span.arguments)
            except ValidationError as exc:
                errors.append({"tool": span.target_name, "error": str(exc.errors()[0]["msg"])})

        if checked > 0:
            validity_score = (checked - len(errors)) / checked
            results.append(
                MetricResult(
                    name="tool_arg_schema_validity",
                    plane="trajectory",
                    score=round(validity_score, 4),
                    passed=len(errors) == 0,
                    reason=f"{len(errors)}/{checked} tool calls had invalid arguments"
                    if errors
                    else None,
                    details={"checked": checked, "errors": errors},
                )
            )

    return results

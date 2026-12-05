from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from eval_harness.graders.judge import (
    JudgeClient,
    grade_abstention,
    grade_answer_correctness,
    grade_faithfulness,
)
from eval_harness.schemas import EvalCase, EvalTrace, RetrievedChunk


class CalibrationExample(BaseModel):
    """A single human-graded example used to validate LLM-as-judge alignment."""

    example_id: str
    metric: Literal["faithfulness", "answer_correctness", "abstention_accuracy"]
    query: str
    answer: str
    context_chunks: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    human_passed: bool
    notes: str = ""


class CalibrationReport(BaseModel):
    """Agreement statistics between human ground truth and LLM judge verdicts."""

    total: int
    tp: int
    tn: int
    fp: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    cohens_kappa: float
    mismatched_ids: list[str] = Field(default_factory=list)


def compute_cohens_kappa(human_labels: list[bool], judge_labels: list[bool]) -> float:
    """Compute chance-corrected inter-rater agreement (Cohen's kappa) for binary labels."""
    if len(human_labels) != len(judge_labels) or not human_labels:
        raise ValueError("human_labels and judge_labels must be non-empty and equal length")

    n = len(human_labels)
    tp = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if h and j)
    tn = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if not h and not j)
    fp = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if not h and j)
    fn = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if h and not j)

    p_o = (tp + tn) / n
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    p_e = p_yes + p_no

    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def load_calibration_set(path: str | Path) -> list[CalibrationExample]:
    """Load human-labeled judge calibration examples from a JSONL file."""
    examples: list[CalibrationExample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            examples.append(CalibrationExample.model_validate_json(stripped))
    return examples


def run_judge_calibration(
    examples: list[CalibrationExample],
    client: JudgeClient,
) -> CalibrationReport:
    """Evaluate a JudgeClient against human labels and return agreement statistics."""
    human_labels: list[bool] = []
    judge_labels: list[bool] = []
    mismatched_ids: list[str] = []

    for ex in examples:
        case = EvalCase(
            case_id=ex.example_id,
            query=ex.query,
            system_type="rag",
            reference_answer=ex.reference_answer,
            should_abstain=(ex.metric == "abstention_accuracy"),
        )
        trace = EvalTrace(
            case_id=ex.example_id,
            query=ex.query,
            final_answer=ex.answer,
            retrieved_chunks=[
                RetrievedChunk(chunk_id=f"c{idx + 1}", text=txt, rank=idx + 1)
                for idx, txt in enumerate(ex.context_chunks)
            ],
        )

        if ex.metric == "faithfulness":
            res = grade_faithfulness(trace, client)
        elif ex.metric == "answer_correctness":
            res = grade_answer_correctness(case, trace, client)
        else:
            res = grade_abstention(case, trace, client)

        human_labels.append(ex.human_passed)
        judge_labels.append(res.passed)
        if ex.human_passed != res.passed:
            mismatched_ids.append(ex.example_id)

    n = len(human_labels)
    tp = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if h and j)
    tn = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if not h and not j)
    fp = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if not h and j)
    fn = sum(1 for h, j in zip(human_labels, judge_labels, strict=True) if h and not j)

    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    kappa = compute_cohens_kappa(human_labels, judge_labels)

    return CalibrationReport(
        total=n,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        cohens_kappa=round(kappa, 4),
        mismatched_ids=mismatched_ids,
    )
from __future__ import annotations

from pathlib import Path
from typing import Literal

from eval_harness.schemas import EvalCase


def load_dataset(
    path: str | Path,
    *,
    tags: list[str] | None = None,
    system_type: Literal["rag", "agent", "hybrid"] | None = None,
) -> list[EvalCase]:
    """Load and validate EvalCase records from a JSONL file with optional filtering."""
    file_path = Path(path)
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()

    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            try:
                case = EvalCase.model_validate_json(line)
            except Exception as exc:
                raise ValueError(f"Invalid EvalCase at {file_path}:{line_no}: {exc}") from exc

            if case.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id '{case.case_id}' at {file_path}:{line_no}")
            seen_ids.add(case.case_id)

            if system_type and case.system_type != system_type:
                continue
            if tags and not any(t in case.tags for t in tags):
                continue

            cases.append(case)

    return cases
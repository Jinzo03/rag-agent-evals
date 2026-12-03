from __future__ import annotations

import math

from eval_harness.graders.base import MetricResult
from eval_harness.schemas import EvalCase, EvalTrace


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Fraction of expected chunks present in the top-k unique retrieved results."""
    if not expected_ids or k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    expected = set(expected_ids)
    hits = sum(1 for cid in top_k if cid in expected)
    return hits / len(expected)


def mrr_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Reciprocal rank (1 / position) of the first relevant chunk in the top-k."""
    if not expected_ids or k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    expected = set(expected_ids)
    for rank, cid in enumerate(top_k, start=1):
        if cid in expected:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at k."""
    if not expected_ids or k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    expected = set(expected_ids)

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, cid in enumerate(top_k, start=1)
        if cid in expected
    )
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def context_precision_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Mean precision at each relevant hit in top-k (rewards ranking hits early)."""
    if not expected_ids or k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved_ids)[:k]
    expected = set(expected_ids)

    hits = 0
    precision_sum = 0.0
    for rank, cid in enumerate(top_k, start=1):
        if cid in expected:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / hits if hits > 0 else 0.0


def grade_retrieval(
    case: EvalCase,
    trace: EvalTrace,
    *,
    k: int = 5,
    min_recall: float = 0.8,
) -> list[MetricResult]:
    """Run all deterministic retrieval metrics for cases with ground-truth chunk IDs."""
    if not case.expected_chunk_ids:
        return []

    retrieved = trace.retrieved_chunk_ids
    expected = case.expected_chunk_ids
    missing = [cid for cid in expected if cid not in set(_dedupe_preserve_order(retrieved)[:k])]

    rec = recall_at_k(retrieved, expected, k)
    mrr = mrr_at_k(retrieved, expected, k)
    ndcg = ndcg_at_k(retrieved, expected, k)
    prec = context_precision_at_k(retrieved, expected, k)

    return [
        MetricResult(
            name=f"recall@{k}",
            plane="retrieval",
            score=round(rec, 4),
            passed=rec >= min_recall,
            reason=f"Missing expected chunks: {missing}" if missing else None,
            details={"k": k, "missing_chunk_ids": missing, "retrieved_top_k": retrieved[:k]},
        ),
        MetricResult(
            name=f"mrr@{k}",
            plane="retrieval",
            score=round(mrr, 4),
            passed=mrr > 0.0,
            details={"k": k},
        ),
        MetricResult(
            name=f"ndcg@{k}",
            plane="retrieval",
            score=round(ndcg, 4),
            passed=ndcg >= min_recall,
            details={"k": k},
        ),
        MetricResult(
            name=f"context_precision@{k}",
            plane="retrieval",
            score=round(prec, 4),
            passed=prec > 0.0,
            details={"k": k},
        ),
    ]
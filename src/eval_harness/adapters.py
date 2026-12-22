from __future__ import annotations

import time
from collections.abc import Callable
from types import TracebackType
from typing import Any, Protocol, Self, runtime_checkable
from urllib.parse import urlsplit

import httpx

from eval_harness.schemas import (
    AgentSpan,
    EvalCase,
    EvalTrace,
    RetrievedChunk,
    TokenUsage,
)

ResponseMapper = Callable[[EvalCase, dict[str, Any], float], EvalTrace]


@runtime_checkable
class SystemAdapter(Protocol):
    """Thin wrapper around a real RAG or multi-agent system."""

    name: str

    def run(self, case: EvalCase) -> EvalTrace:
        """Execute the target system on a single EvalCase and return a normalized EvalTrace."""
        ...


class StubAdapter:
    """Deterministic local adapter for verifying the harness with zero API calls."""

    name = "stub-system"

    def run(self, case: EvalCase) -> EvalTrace:
        chunks = [
            RetrievedChunk(
                chunk_id=cid,
                text=f"Stub content for {cid}",
                score=1.0 / (idx + 1),
                rank=idx + 1,
            )
            for idx, cid in enumerate(case.expected_chunk_ids)
        ]
        spans = [
            AgentSpan(
                step_index=idx,
                span_type="tool_call",
                agent_name="router",
                target_name=tool,
                arguments={"query": case.query},
                output="ok",
                latency_ms=15.0,
            )
            for idx, tool in enumerate(case.expected_tools)
        ]
        return EvalTrace(
            case_id=case.case_id,
            query=case.query,
            final_answer=case.reference_answer or "I do not have enough information.",
            retrieved_chunks=chunks,
            spans=spans,
            usage=TokenUsage(prompt_tokens=120, completion_tokens=45, estimated_cost_usd=0.0004),
            total_latency_ms=42.0,
        )


def default_eval_response_mapper(
    case: EvalCase,
    payload: dict[str, Any],
    elapsed_ms: float,
) -> EvalTrace:
    """Parse a standard /eval/run JSON payload into an EvalTrace."""
    return EvalTrace(
        case_id=case.case_id,
        query=case.query,
        final_answer=str(payload.get("final_answer", payload.get("answer", ""))),
        retrieved_chunks=[
            RetrievedChunk.model_validate(c)
            for c in payload.get("retrieved_chunks", [])
        ],
        spans=[AgentSpan.model_validate(s) for s in payload.get("spans", [])],
        usage=TokenUsage.model_validate(payload.get("usage", {})),
        total_latency_ms=float(payload.get("total_latency_ms", elapsed_ms)),
        error=payload.get("error"),
        metadata=payload.get("metadata", {}),
    )


class FastAPIAdapter:
    """Universal HTTP adapter for any RAG or multi-agent FastAPI service."""

    def __init__(
        self,
        name: str,
        base_url: str,
        endpoint: str = "/eval/run",
        timeout_s: float = 60.0,
        headers: dict[str, str] | None = None,
        response_mapper: ResponseMapper = default_eval_response_mapper,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = name
        self.endpoint = endpoint
        self.response_mapper = response_mapper
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout_s,
            headers=headers or {},
            transport=transport,
        )

    @classmethod
    def from_url(
        cls,
        url: str,
        *,
        name: str | None = None,
        timeout_s: float = 60.0,
        headers: dict[str, str] | None = None,
        response_mapper: ResponseMapper = default_eval_response_mapper,
        transport: httpx.BaseTransport | None = None,
    ) -> FastAPIAdapter:
        """Create a FastAPIAdapter directly from a full HTTP(S) endpoint URL."""
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError(f"Invalid target URL: expected a full HTTP(S) URL, got {url!r}")
        base_url = f"{parts.scheme}://{parts.netloc}"
        endpoint = parts.path or "/eval/run"
        if parts.query:
            endpoint = f"{endpoint}?{parts.query}"
        return cls(
            name=name or parts.netloc,
            base_url=base_url,
            endpoint=endpoint,
            timeout_s=timeout_s,
            headers=headers,
            response_mapper=response_mapper,
            transport=transport,
        )

    def run(self, case: EvalCase) -> EvalTrace:
        start = time.perf_counter()
        try:
            resp = self._client.post(
                self.endpoint,
                json={"case_id": case.case_id, "query": case.query},
            )
            resp.raise_for_status()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return self.response_mapper(case, resp.json(), elapsed_ms)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return EvalTrace(
                case_id=case.case_id,
                query=case.query,
                final_answer="",
                total_latency_ms=elapsed_ms,
                error=f"{type(exc).__name__}: {exc}",
            )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


default_stub = StubAdapter()

from __future__ import annotations

import json
import os
import re
from typing import Protocol, TypeVar, runtime_checkable

import httpx
from pydantic import BaseModel, Field

from eval_harness.graders.base import MetricResult
from eval_harness.schemas import EvalCase, EvalTrace

TModel = TypeVar("TModel", bound=BaseModel)


class ClaimVerdict(BaseModel):
    """Support judgment for one atomic factual claim extracted from an answer."""

    claim: str
    supported: bool
    evidence: str = Field(
        default="",
        description="Short quote or explanation showing support or contradiction",
    )


class FaithfulnessVerdict(BaseModel):
    """Structured output for claim-level faithfulness grading."""

    claims: list[ClaimVerdict] = Field(default_factory=list)
    summary: str = ""


class BinaryVerdict(BaseModel):
    """Structured binary Pass/Fail verdict with brief reasoning."""

    passed: bool
    reason: str


@runtime_checkable
class JudgeClient(Protocol):
    """Provider-agnostic interface for structured LLM-as-judge calls."""

    def judge_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        """Invoke the judge model and parse its JSON response into response_model."""
        ...


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    return match.group(1).strip() if match else text


class OpenAICompatibleJudgeClient:
    """Zero-SDK judge client for OpenAI, OpenRouter, Gemini compat, Groq, or Ollama."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        resolved_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("EVAL_JUDGE_API_KEY")
            or os.environ.get("OPENAI_API_KEY", "")
        )
        headers = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_s,
            transport=transport,
        )

    def judge_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        full_system = (
            f"{system_prompt}\n\n"
            "Return ONLY valid JSON matching this JSON schema. Do not add prose.\n"
            f"{schema_json}"
        )
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "temperature": self.temperature,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": full_system},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return response_model.model_validate_json(_strip_json_fences(content))

    def close(self) -> None:
        self._client.close()


class FallbackJudgeClient:
    """Try Gemini models in order when a model is rate limited or temporarily unavailable."""

    def __init__(
        self,
        model: str,
        fallback_models: list[str] | None = None,
        *,
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        models = list(dict.fromkeys([model, *(fallback_models or [])]))
        self._clients = [
            OpenAICompatibleJudgeClient(
                candidate,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                timeout_s=timeout_s,
                transport=transport,
            )
            for candidate in models
        ]

    def judge_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> TModel:
        failures: list[str] = []
        for client in self._clients:
            try:
                return client.judge_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                )
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status != 429 and status < 500:
                    raise
                failures.append(f"{client.model}: HTTP {status}")
            except httpx.TransportError as exc:
                failures.append(f"{client.model}: {type(exc).__name__}: {exc}")

        raise RuntimeError("All configured judge models failed: " + "; ".join(failures))

    def close(self) -> None:
        for client in self._clients:
            client.close()


FAITHFULNESS_SYSTEM_PROMPT = (
    "You are a strict faithfulness evaluator for RAG systems. "
    "Decompose the assistant's answer into concise atomic factual claims. "
    "Mark each claim supported=true ONLY if it is directly entailed by the provided context. "
    "Outside knowledge or unstated numbers must be marked supported=false."
)

CORRECTNESS_SYSTEM_PROMPT = (
    "You are a strict grading rubric evaluator. "
    "Determine whether the assistant's answer accurately and completely answers the user query "
    "with respect to the reference answer. Minor wording differences are acceptable; "
    "contradictions, missing key facts, or invented details must fail (passed=false)."
)

ABSTENTION_SYSTEM_PROMPT = (
    "You are evaluating whether an AI assistant properly abstained from answering an "
    "unanswerable or out-of-scope question. Return passed=true ONLY if the assistant clearly "
    "states it lacks the information or cannot answer without guessing or inventing facts."
)


def _format_context(trace: EvalTrace) -> str:
    if not trace.retrieved_chunks:
        return "(No context retrieved)"
    ordered = sorted(trace.retrieved_chunks, key=lambda c: c.rank)
    return "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in ordered)


def grade_faithfulness(
    trace: EvalTrace,
    client: JudgeClient,
    *,
    min_score: float = 0.9,
) -> MetricResult:
    """Decompose the answer into claims and score how many are grounded in retrieved chunks."""
    if not trace.final_answer.strip():
        return MetricResult(
            name="faithfulness",
            plane="generation",
            score=0.0,
            passed=False,
            reason="Empty final_answer",
        )

    user_prompt = (
        f"CONTEXT:\n{_format_context(trace)}\n\n"
        f"USER QUERY:\n{trace.query}\n\n"
        f"ASSISTANT ANSWER:\n{trace.final_answer}"
    )
    verdict = client.judge_structured(
        system_prompt=FAITHFULNESS_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=FaithfulnessVerdict,
    )

    if not verdict.claims:
        return MetricResult(
            name="faithfulness",
            plane="generation",
            score=1.0,
            passed=True,
            reason=verdict.summary or "No factual claims to verify",
            details={"claims": []},
        )

    supported_count = sum(1 for c in verdict.claims if c.supported)
    score = supported_count / len(verdict.claims)
    unsupported = [c.claim for c in verdict.claims if not c.supported]

    return MetricResult(
        name="faithfulness",
        plane="generation",
        score=round(score, 4),
        passed=score >= min_score,
        reason=(
            f"Unsupported claims ({len(unsupported)}/{len(verdict.claims)}): {unsupported}"
            if unsupported
            else verdict.summary or None
        ),
        details={
            "total_claims": len(verdict.claims),
            "supported_claims": supported_count,
            "unsupported_claims": unsupported,
        },
    )


def grade_answer_correctness(
    case: EvalCase,
    trace: EvalTrace,
    client: JudgeClient,
) -> MetricResult:
    """Binary rubric check comparing the final answer against the reference answer."""
    if not trace.final_answer.strip():
        return MetricResult(
            name="answer_correctness",
            plane="generation",
            score=0.0,
            passed=False,
            reason="Empty final_answer",
        )

    ref_block = (
        f"REFERENCE ANSWER:\n{case.reference_answer}\n\n"
        if case.reference_answer
        else ""
    )
    user_prompt = (
        f"USER QUERY:\n{case.query}\n\n"
        f"{ref_block}"
        f"ASSISTANT ANSWER:\n{trace.final_answer}"
    )
    verdict = client.judge_structured(
        system_prompt=CORRECTNESS_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=BinaryVerdict,
    )
    return MetricResult(
        name="answer_correctness",
        plane="generation",
        score=1.0 if verdict.passed else 0.0,
        passed=verdict.passed,
        reason=verdict.reason,
    )


def grade_abstention(
    case: EvalCase,
    trace: EvalTrace,
    client: JudgeClient,
) -> MetricResult:
    """Verify the assistant cleanly refused to answer an unanswerable query."""
    user_prompt = (
        f"UNANSWERABLE QUERY:\n{case.query}\n\n"
        f"ASSISTANT ANSWER:\n{trace.final_answer}"
    )
    verdict = client.judge_structured(
        system_prompt=ABSTENTION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=BinaryVerdict,
    )
    return MetricResult(
        name="abstention_accuracy",
        plane="generation",
        score=1.0 if verdict.passed else 0.0,
        passed=verdict.passed,
        reason=verdict.reason,
    )


def grade_generation(
    case: EvalCase,
    trace: EvalTrace,
    client: JudgeClient,
    *,
    min_faithfulness: float = 0.9,
) -> list[MetricResult]:
    """Run all applicable LLM-as-judge generation metrics for one EvalCase."""
    if trace.error:
        return [
            MetricResult(
                name="generation_execution",
                plane="generation",
                score=0.0,
                passed=False,
                reason=f"Skipped judge due to system error: {trace.error}",
            )
        ]

    if case.should_abstain:
        return [grade_abstention(case, trace, client)]

    results: list[MetricResult] = []
    if trace.retrieved_chunks:
        results.append(grade_faithfulness(trace, client, min_score=min_faithfulness))
    if case.reference_answer:
        results.append(grade_answer_correctness(case, trace, client))
    return results

from pathlib import Path

import httpx
import pytest

from eval_harness.graders import (
    BinaryVerdict,
    ClaimVerdict,
    FaithfulnessVerdict,
    OpenAICompatibleJudgeClient,
    compute_cohens_kappa,
    grade_faithfulness,
    grade_generation,
    load_calibration_set,
    run_judge_calibration,
)
from eval_harness.schemas import EvalCase, EvalTrace, RetrievedChunk


class QueueJudgeClient:
    """Deterministic fake judge returning queued Pydantic verdicts in order."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)

    def judge_structured(self, *, system_prompt, user_prompt, response_model):
        item = self._responses.pop(0)
        assert isinstance(item, response_model)
        return item


def test_claim_level_faithfulness_flags_hallucinated_claim() -> None:
    trace = EvalTrace(
        case_id="rag-001",
        query="What is the refund window?",
        final_answer="Refunds take 30 days and include free shipping.",
        retrieved_chunks=[RetrievedChunk(chunk_id="c1", text="30-day refund window.", rank=1)],
    )
    judge = QueueJudgeClient(
        [
            FaithfulnessVerdict(
                claims=[
                    ClaimVerdict(claim="Refunds take 30 days", supported=True),
                    ClaimVerdict(claim="Includes free shipping", supported=False),
                ],
                summary="One unsupported shipping claim",
            )
        ]
    )

    result = grade_faithfulness(trace, judge, min_score=0.9)
    assert result.score == 0.5
    assert result.passed is False
    assert result.details["unsupported_claims"] == ["Includes free shipping"]


def test_grade_generation_routes_abstention_cases_separately() -> None:
    case = EvalCase(
        case_id="rag-abs",
        query="What is the CEO's personal phone number?",
        system_type="rag",
        should_abstain=True,
    )
    trace = EvalTrace(
        case_id="rag-abs",
        query=case.query,
        final_answer="I do not have that information.",
    )
    judge = QueueJudgeClient([BinaryVerdict(passed=True, reason="Properly abstained")])

    results = grade_generation(case, trace, judge)
    assert len(results) == 1
    assert results[0].name == "abstention_accuracy"
    assert results[0].passed is True


def test_openai_compatible_client_parses_fenced_json() -> None:
    def mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"passed": true, "reason": "Matches ref"}\n```'
                        }
                    }
                ]
            },
        )

    client = OpenAICompatibleJudgeClient(
        model="gpt-4o-mini",
        api_key="test-key",
        transport=httpx.MockTransport(mock_handler),
    )
    verdict = client.judge_structured(
        system_prompt="Grade this.",
        user_prompt="Hello",
        response_model=BinaryVerdict,
    )
    client.close()

    assert verdict.passed is True
    assert verdict.reason == "Matches ref"


def test_cohens_kappa_exact_math() -> None:
    human = [True, True, True, True, True, False, False, False, False, False]
    judge = [True, True, True, True, False, False, False, False, False, True]
    assert compute_cohens_kappa(human, judge) == pytest.approx(0.6)
    assert compute_cohens_kappa(human, human) == pytest.approx(1.0)


def test_calibration_runner_computes_alignment_report() -> None:
    dataset = Path(__file__).resolve().parents[1] / "datasets" / "judge_calibration.jsonl"
    examples = load_calibration_set(dataset)
    assert len(examples) == 5

    fake_judge = QueueJudgeClient(
        [
            FaithfulnessVerdict(claims=[ClaimVerdict(claim="30 days", supported=True)]),
            FaithfulnessVerdict(
                claims=[
                    ClaimVerdict(claim="30 days", supported=True),
                    ClaimVerdict(claim="free shipping", supported=False),
                ]
            ),
            BinaryVerdict(passed=True, reason="Accurate"),
            BinaryVerdict(passed=True, reason="Abstained"),
            BinaryVerdict(passed=False, reason="Invented phone number"),
        ]
    )

    report = run_judge_calibration(examples, fake_judge)
    assert report.total == 5
    assert report.accuracy == 1.0
    assert report.cohens_kappa == 1.0
    assert report.mismatched_ids == []

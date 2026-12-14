"""Default Gemini judge configuration and environment variable names."""

import os

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_JUDGE_MODEL = "gemini-4-hydrogen"
DEFAULT_JUDGE_FALLBACK_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)


def configured_judge_model() -> str:
    return os.environ.get("EVAL_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)


def configured_fallback_models() -> str:
    configured = os.environ.get("EVAL_JUDGE_FALLBACK_MODELS")
    if configured is not None:
        return configured
    return ",".join(DEFAULT_JUDGE_FALLBACK_MODELS)


def configured_timeout_s() -> float:
    return float(os.environ.get("EVAL_JUDGE_TIMEOUT_S", "180"))


def parse_model_list(value: str) -> list[str]:
    """Parse a comma-separated model list, ignoring blanks and duplicates."""
    return list(dict.fromkeys(model.strip() for model in value.split(",") if model.strip()))

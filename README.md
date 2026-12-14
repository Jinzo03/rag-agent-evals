# RAG and agent evaluation harness

## Gemini judge setup

The CLI uses Google's Gemini OpenAI-compatible API for LLM judging. Create an API
key in Google AI Studio and set `GEMINI_API_KEY` in your shell. The free tier has
limited per-model quotas; free-tier prompts may also be used by Google to improve
its products. See Google's [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)
and [model list](https://ai.google.dev/gemini-api/docs/models) for current availability.

The default primary model is `gemini-4-hydrogen`. On rate limits or temporary
server/network errors, requests fall back in this order:

1. `gemini-3.8-flash`
2. `gemini-3.6-flash`
3. `gemini-3.5-flash-lite`
4. `gemini-3.1-flash-lite`

Configure with environment variables or the matching CLI options:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | — | Gemini API key |
| `EVAL_JUDGE_MODEL` | `gemini-4-hydrogen` | Primary judge model |
| `EVAL_JUDGE_FALLBACK_MODELS` | The four models above | Comma-separated fallback models; set empty to disable |
| `EVAL_JUDGE_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` | Gemini OpenAI-compatible endpoint |
| `EVAL_JUDGE_TIMEOUT_S` | `180` | Per-request timeout in seconds |

Example:

```powershell
$env:GEMINI_API_KEY = "your-key"
uv run eval-harness run --dataset datasets/starter_golden.jsonl --target-url http://localhost:8000/eval/run --out baselines/run.json
```

You can override the model settings with `--judge-model`,
`--judge-fallback-models`, `--judge-base-url`, and `--judge-timeout-s`. The
`calibrate` command uses the same Gemini defaults.

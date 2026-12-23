# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Automatic analysis of LLM reasoning. ThinkARM (git submodule in `ThinkARM/`, never edit) is the starting point; the repo is expected to grow beyond it. Keep code very simple with minimal boilerplate; add comments and docstrings only where really needed. Tests and ruff are recommended for agentic workflows, not strictly required. See `README.md` for the full evaluation walkthrough.

## Commands

Python >= 3.13, managed with `uv`. Run everything from the repo root (paths such as `ThinkARM/...`, `runs/` and `configs/` are relative to it).

```bash
git submodule update --init --recursive   # if ThinkARM is empty
uv sync
uv run pytest                              # offline; no API calls
uv run pytest tests/test_run.py::test_name # single test
uv run ruff check . && uv run ruff format .
uv run python scripts/convert_thinkarm.py deepseekR1 --human-only --out data/thinkarm
uv run python -m generation configs/generate.yaml --run <name>
uv run python -m generation.grade configs/grade.yaml --run <name>
uv run python -m labeling label configs/labeling/llm.yaml --run <name>
uv run python -m labeling evaluate --labels runs/<name>/labels.jsonl --human data/thinkarm/human.jsonl
```

## Architecture

Pipeline: `scripts/convert_thinkarm.py` (ThinkARM raw/ground-truth JSON -> `traces.jsonl` + `human.jsonl`) -> `labeling label` (`run.py`) -> `runs/<name>/labels.jsonl` -> `labeling evaluate` (`evaluate.py`, accuracy/kappa/confusion vs `human.jsonl`).

- `labeling/run.py` orchestrates a run: validates the YAML config and JSONL input, creates/resumes `runs/<name>/`, and runs `traces_in_flight` workers that append one result line per trace. Any failed trace gives a nonzero exit.
- `utils/runs.py` (`prepare_run`) is the run folder shared by labeling and generation: it stores a config copy and git commit, on resume allows only the caller's `resume_keys` to differ (`concurrency` and `traces_in_flight` for labeling), and repairs a truncated last line of the output. `utils/api.py` holds `api_key`, `redact_error`, `backoff` and `is_retryable`.
- `generation/run.py` (`python -m generation`) writes `data/new/<name>/traces.jsonl`, directly usable as labeling `input`: questions from a Hugging Face dataset or a local `.json`/`.jsonl` file, one chat completion per question with `concurrency` workers, separate thinking joined as `thinking</think>content`. On resume only `concurrency` and `limit` may differ. `GRADERS` maps a config `grader` name to `async grade(row, judge) -> (reward, reason)`, saved as `reward` and `reward_reason`; if it raises, the trace is kept with both null and the exit is nonzero. `math_verify` compares the answer after `</think>` with `reference` (None for an empty or unparsable reference). `math_verify_or_judge` does that for rows with a `reference` and sends the others to `Judge`, an LLM that grades the same text against `solution` using `prompts/judge.py` (the prompt and the Pydantic model `Verdict`, sent and parsed with the SDK's `parse`) and the config's `judge` section (`make_judge` builds it; for graders outside `JUDGED` `judge` is None). `math_verify_then_judge` scores a rejected final answer 0 without a request and sends the rest, matching answers included, to the judge (a matching answer without `solution` keeps 1.0). Invalid verdicts are retried, API errors are retried in `_complete`. math-verify's own timeout is off everywhere (on Windows it makes every parse return nothing), so a hanging sympy call would stall the run. It must not import from `labeling`.
- `generation/grade.py` (`python -m generation.grade`) applies `GRADERS` to an existing `traces.jsonl` and writes a new run `data/new/<name>/traces.jsonl`; the input is never changed. `answer_key` and `solution_key` map input fields to `reference` and `solution`. Rows with a reward keep it unless `regrade: true`; a row whose grading raises is not written, so a rerun retries it (only `concurrency` may change on resume). The input is read by iterating the file, not `splitlines()`, because U+2028 may occur inside traces.
- Input records carry either `trace` (raw text, split into sentences by `splitting.py`) or pre-split `sentences`, never both.
- `labelers.py` holds `LABELS`, `Prediction`, the `Labeler` protocol, prompt building (`prompts/*.md` filled in a single regex pass so inserted text stays literal) and `OpenAICompatLabeler`. It labels sentences in batches, each batch seeing all earlier sentences as context, with retries on invalid responses and 429/5xx/connection errors. New backends are registered in `labelers.REGISTRY` and selected by the config's `labeler` key.
- `splitting.py` is a heuristic sentence splitter ported from ThinkARM (math spans, abbreviations, decimals, `</think>` handling, colon/`=` merging). Its exact output defines sentence indices, so changes silently break comparison with human labels.
- API keys come from `LABELER_API_KEY` or `OPENAI_API_KEY` (env or `.env`), and the judge's only from `JUDGE_API_KEY`, with no fallback; `utils.api.redact_error` masks them in all error output.

## Testing notes

Tests monkeypatch module-level names (`AsyncOpenAI`, `sleep` in `labelers`; `load_dotenv`, `REGISTRY`, `process_response_to_sentences` in `labeling.run`; `AsyncOpenAI`, `sleep`, `load_dotenv`, `load_dataset`, `GRADERS` in `generation.run`; `load_dotenv` in `generation.grade`), so keep those names importable at module level. `tests/test_convert.py` loads the script by file path.

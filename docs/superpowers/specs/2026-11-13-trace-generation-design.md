# Reasoning trace generation

Status: draft, awaiting approval. Nothing below is built yet.

## Intent

Generate many reasoning traces in parallel from any dataset, in a format `labeling label`
reads directly, so new models and new datasets can be labeled without a conversion step.

## Goals

- Query an OpenAI-compatible endpoint (litellm, vLLM) with many requests in flight.
- Read questions from a Hugging Face dataset or a local JSON/JSONL file, with the question
  column named in the config.
- Write traces under `data/new/<name>/` in the format `data/thinkarm/traces.jsonl` already uses.
- Resume an interrupted run without repeating finished questions.
- Leave a clear place to plug in automatic grading (for example math-verify) later, with the
  reward saved next to the trace.

## Non-goals

- Implementing any grader now.
- Several samples per question.
- Compatibility with ThinkARM's own file formats.
- Multi-turn prompts, tools, or system prompts.

## Anti-goals

- Changing `splitting.py` or how existing labeling runs behave.
- A generator that lives inside the `labeling` package.

## Approaches considered

Where the code lives:

1. Subcommand of `labeling` (`python -m labeling generate`). Least code, but rejected:
   `labeling` is for labeling.
2. Standalone script in `scripts/`. Rejected: it would duplicate resume logic and is awkward
   to test.
3. **Separate package `src/generation/` (chosen).**

How it shares run-folder code with `labeling`:

1. `generation` imports from `labeling.run`. Rejected: makes one feature depend on the other.
2. Copy the helpers. Rejected: about 60 duplicated lines that must stay in sync.
3. **Move the shared helpers to a new package `src/utils/` that both import (chosen).**
   The existing tests only touch `run`, `REGISTRY`, `load_dotenv`,
   `process_response_to_sentences` in `labeling.run` and `backoff`, `sleep`, `AsyncOpenAI` in
   `labeling.labelers`, so the move does not disturb them as long as `labelers.backoff` stays
   importable.

## Design

### Layout

```
src/utils/__init__.py
src/utils/runs.py        # run folder: create/resume, config check, truncated-line repair
src/utils/api.py         # redact_error, API key lookup, backoff, is_retryable
src/generation/__init__.py
src/generation/__main__.py
src/generation/run.py    # config, dataset loading, request, worker loop, GRADERS
configs/generate.yaml
tests/test_generation.py
```

`pyproject.toml`: add `src/utils` and `src/generation` to the hatch wheel packages.
`datasets` is already added as a dependency and `data/` is already in `.gitignore`.

### Shared helpers (`src/utils/`)

Moved out of `labeling`, behaviour unchanged for labeling:

- From `labeling/run.py`: `redact_error`, `API_KEY_VARIABLES`, `RUN_NAME_PATTERN`,
  `REPO_ROOT`, `_create_run_folder`, `_recover_completed`, `_without_scheduling`,
  `prepare_run`.
- From `labeling/labelers.py`: `backoff`, `_is_retryable`. `labelers` keeps importing
  `backoff` by name so `tests/test_labelers.py` still finds it.

`prepare_run` becomes general: the caller passes the root directory (`runs` or `data/new`), the
output filename (`labels.jsonl` or `traces.jsonl`) and the set of config keys allowed to
differ on resume. Labeling passes `runs`, `labels.jsonl`, `{concurrency, traces_in_flight}`,
so its behaviour and tests are unchanged.

### Command

```bash
uv run python -m generation configs/generate.yaml --run <name>
```

Writes `data/new/<name>/config.yaml`, `data/new/<name>/meta.json` (git commit) and
`data/new/<name>/traces.jsonl`. Exit code is nonzero if any question failed; rerunning the same
name retries only the missing ones. To label the result, set
`input: data/new/<name>/traces.jsonl` in a labeling config.

### Config

```yaml
dataset: HuggingFaceH4/MATH-500   # HF dataset name, or a path ending in .json / .jsonl
subset: null                      # HF config name, if the dataset has several
split: test                       # required for HF, ignored for local files
question_column: problem
answer_column: answer             # optional; copied to `reference`
id_column: null                   # optional; default is the row index
limit: null                       # first N rows
model: Qwen3.8-27B
base_url: https://llm.hpc.pcss.pl/v1
concurrency: 32                   # requests in flight
temperature: null
max_tokens: null
chat_template_kwargs:
  enable_thinking: true
prompt: null                      # optional template containing {question}
grader: null                      # name in GRADERS; none registered yet
```

Required: `dataset`, `question_column`, `model`. A local `.json` file is a list of objects;
`.jsonl` is one object per line. A missing column, a non-string question, or duplicate ids
is an error before any request is sent. On resume only `concurrency` and `limit` may differ
from the saved config.

The API key comes from `LABELER_API_KEY` or `OPENAI_API_KEY`, as in labeling.

### Output row

One JSON object per line, appended when the question finishes:

```json
{"id": "17", "problem": "...", "trace": "thinking...</think>final answer",
 "model": "Qwen3.8-27B", "finish_reason": "stop", "reference": "...", "reward": null}
```

- `id`: row index as a string, or the `id_column` value converted to a string.
- `problem`: the raw question, not the prompt-wrapped text sent to the model.
- `trace`: if the server returns the thinking separately (`reasoning_content` or `reasoning`
  on the message), it is `thinking + '</think>' + content`; otherwise it is `content`
  unchanged, which may already contain inline `<think>...</think>`. This is what
  `splitting.py` expects.
- `finish_reason`: as returned; `length` marks a trace cut off by `max_tokens`. Truncated
  traces are saved, not treated as failures.
- `reference`: the `answer_column` value, or null.
- `reward`: null unless a grader is configured.

`labeling label` requires only `id`, `problem`, `trace` and ignores the rest.

### Requests

One chat completion per question with a single user message (the question, or `prompt` with
`{question}` filled in). `concurrency` workers pull from a shared iterator. A request is
retried up to 5 times on 429, 5xx and connection errors with the shared backoff. A response
with neither thinking nor content counts as a failure. Failures are printed with the id and
the key redacted, and the run continues.

### Grading hook

`GRADERS` is a dict from name to a function `grade(row) -> float`, where `row` is the
finished output row (so it has `trace` and `reference`). It is empty for now. When
`grader` is set, the function is called before the row is written and its result is stored
in `reward`. An unknown grader name is a config error. Adding math-verify later is one
function, one registry entry and one config value.

### Tests

Offline, in the style of the existing tests, with a fake `AsyncOpenAI` and a fake HF loader.
Required tests:

1. A local `.json` file (list of objects) and a `.jsonl` file with the same content give the
   same rows.
2. An HF dataset goes through the fake loader, which receives the configured name, `subset`
   and `split`; `limit` keeps only the first N rows.
3. A missing question column, a non-string question, or duplicate ids fails before any
   request is sent.
4. Thinking returned separately (as `reasoning_content`, and as `reasoning`) gives
   `thinking</think>answer`.
5. With no separate thinking the content is passed through unchanged, including inline
   `<think>...</think>`; a response with neither thinking nor content is a failure.
6. The model receives the prompt-wrapped question while the saved `problem` is the raw
   question.
7. A 429 or 500 followed by success is retried and saved; a 400 fails at once without a
   retry.
8. A first run creates `data/new/<name>/` with `config.yaml`, `meta.json` and `traces.jsonl`.
9. A run with one failing question exits nonzero; rerunning sends only that question and
   then exits zero.
10. Resuming with a changed `model` is refused; a changed `concurrency` or `limit` is
    accepted.
11. The generated `traces.jsonl` passes `labeling.run.read_input`, and a fake labeler labels
    it end to end.
12. A fake grader registered in `GRADERS` receives the finished row and its return value is
    saved as `reward`; without a grader `reward` is null.
13. The existing `labeling` suite passes unchanged after the helper move.

### Docs

Add a short "Generate traces" section to `README.md` and update the architecture notes in
`CLAUDE.md`.

## My calls (not yet confirmed)

- The shared package is named `utils` with two files, `runs.py` and `api.py`.
- `limit` may change on resume, so a run can be extended.
- `finish_reason` is stored and truncated traces are kept.
- A grader that raises makes that question fail, so it is retried on resume. This means the
  trace is regenerated; a cheaper "regrade only" path is left for when a grader exists.
- The HF loader is imported only when the dataset is not a local file, to keep startup fast.

## Left to the builder

Exact function signatures, config validation messages, and how the fake HF loader is
injected in tests.

# Anatomy of Reasoning

## Setup

Install [Git](https://git-scm.com/downloads) and [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone --recurse-submodules <repo-url>
cd anatomy-of-reasoning
uv sync
```

Already cloned without ThinkARM? Run `git submodule update --init --recursive`.

## Evaluate a model

Run commands from the repository root. `configs/labeling/llm.yaml` already points to the
evaluation data below; use it directly.

1. Set your API key in your shell or `.env`. To create a credentials file:

   ```bash
   cp -n secrets.example .env
   ```

   Fill in `OPENAI_API_KEY` or `LABELER_API_KEY` (which takes precedence).
   Existing shell values override `.env`; credentials files are gitignored.

2. Edit `model` and `base_url` in `configs/labeling/llm.yaml`. Use your server's model
   name and API root, such as `http://localhost:4000/v1`. For OpenAI, use
   `https://api.openai.com/v1` and set `chat_template_kwargs: null`.

   The server must accept OpenAI-compatible `/chat/completions` requests. If it
   lacks strict JSON schema support, set `response_format: json_object`. For a
   server without authentication, leave both API keys empty or unset.

3. Export ThinkARM's human-annotated sentence prefixes:

   ```bash
   uv run python scripts/convert_thinkarm.py deepseekR1 --human-only --out data/thinkarm
   ```

   This creates `traces.jsonl` and `human.jsonl`. `deepseekR1` selects the source
   traces (nine annotated prefixes); `model` in the config selects the labeler.

4. Label and evaluate:

   ```bash
   uv run python -m labeling label configs/labeling/llm.yaml --run thinkarm-1
   uv run python -m labeling evaluate --labels runs/thinkarm-1/labels.jsonl --human data/thinkarm/human.jsonl
   ```

Evaluation prints accuracy, Cohen's kappa, counts, skipped ids, and a confusion
matrix. Missing traces and sentence-text mismatches are reported and excluded.

Results, config, and repository commit are saved under `runs/thinkarm-1/`.
Repeat the label command to resume; completed traces are skipped and failures
produce a nonzero exit status. Only `concurrency` and `traces_in_flight` may
change when resuming. Use a new run name for other config changes.

## Reasoning on vLLM

The included config disables thinking for model templates supporting this switch:

```yaml
chat_template_kwargs:
  enable_thinking: false
```

Some templates use `thinking: false` instead. Set the switch to `true` to enable
thinking, or `chat_template_kwargs: null` to use server defaults. Use `null` for
OpenAI and servers without template-argument support. The output's per-sentence
`reason` is separate from thinking mode.

## Label full ThinkARM traces

Export all traces, or select the first N per source model:

```bash
# All full traces, including those without human labels
uv run python scripts/convert_thinkarm.py deepseekR1 --out data/thinkarm-all

# First 20 full traces
uv run python scripts/convert_thinkarm.py deepseekR1 --limit 20 --out data/thinkarm-20
```

Set `input` in `configs/labeling/llm.yaml` to the exported `traces.jsonl`, then use a new
run name:

```bash
uv run python -m labeling label configs/labeling/llm.yaml --run thinkarm-20
```

Both modes also write available matching annotations to `human.jsonl`; evaluation
scores only those annotated prefixes. `--limit` works with `--human-only` too.
Multiple source models can be supplied before the options; ids remain stable.

## Generate traces

Generate reasoning traces for any dataset from an OpenAI-compatible server, in the format
`labeling label` reads:

```bash
uv run python -m generation configs/generate.yaml --run math500-qwen
```

In `configs/generate.yaml`, `dataset` is a Hugging Face dataset name (with `split`, and `subset`
if it has several configs) or a local `.json` (list of objects) / `.jsonl` file.
`question_column` names the question field; `answer_column` and `id_column` are optional (ids
default to the row index). `prompt` may wrap the question in a template containing `{question}`,
and `limit` keeps the first N rows. The API key is read as in labeling.

Each question is one request, `concurrency` at a time. Results go to
`data/new/<name>/traces.jsonl` with `id`, `problem`, `trace`, `model`, `finish_reason`,
`reference` and `reward`. Thinking returned separately by the server is joined as
`thinking</think>answer`. A trace cut off by `max_tokens` is kept with `finish_reason: length`.
Failed questions give a nonzero exit status; repeat the command to retry only those. Only
`concurrency` and `limit` may change when resuming.

To label the result, set `input: data/new/<name>/traces.jsonl` in `configs/labeling/llm.yaml`.

With `grader: math_verify`, `reward` is 1.0 when the final answer (the trace after the last
`</think>`, usually its last `\boxed{}`) matches `reference`, 0.0 when it does not or there is
none, and null when `reference` is empty (proof problems) or cannot be parsed. Write the answers
in `answer_column` as `\boxed{...}`, with `\boxed{Yes}` / `\boxed{No}` for yes/no questions;
the prompt in `configs/generate.yaml` asks the model for the same words, and an answer such as
`\boxed{True}` scores 0.0. Without a grader `reward` is null. Other graders are `grade(row) -> float` functions added to
`generation.run.GRADERS`.

## Label with basal (optional)

[`Remek/basal-2.0-4.5B`](https://huggingface.co/Remek/basal-2.0-4.5B) is a classifier: it
returns a probability for each of the eight labels in one forward pass, without generating text.
It runs as a server on an NVIDIA GPU. Skip this section if you do not use it; the default
install does not need it.

Install it into this repository's environment with the `basal` extra (it adds torch built for
CUDA 12.8, so it needs an NVIDIA driver for CUDA 12.8 or newer), then start the server:

```bash
uv sync --extra basal
uv run basal-serve --model Remek/basal-2.0-4.5B --mode fast --template-prefix off --port 8000
```

A later plain `uv sync` removes the extra again; keep `--extra basal` while you use it.

Wait for `basal: model ... ready` (the first start downloads the model and compiles, which takes
several minutes). Then, from this repository, in another shell:

```bash
uv run python -m labeling label configs/labeling/basal.yaml --run basal-1
uv run python -m labeling evaluate --labels runs/basal-1/labels.jsonl --human data/thinkarm/human.jsonl
```

Each request covers a batch of `batch_size` sentences. Its state
(`src/labeling/prompts/basal_state.md`) holds a short task description, the full `guidebook` and
the problem, but no other sentences of the response, so it is the same for every batch of a trace
(about 5.5k tokens). The request asks one question per sentence that quotes the sentence, with
only the label names as options (`criteria`, `src/labeling/prompts/basal.md`); each sentence is
judged without its surrounding context. The server reads the shared state once per request.
`configs/labeling/basal.yaml` also sets the server address (`base_url`) and `concurrency`; `labels.jsonl`
stores every label's probability in `probs`. The run prints the labeling time per trace and per
sentence for comparison with an LLM run on the same traces.

## Analyze episodes (Tables 2 and 3 of ThinkARM)

Both commands take labeled traces, one JSONL file per model (`runs/<name>/labels.jsonl` or
the `human.jsonl` format); the model name is the file name, or the run folder for
`labels.jsonl`. To reproduce the paper, export ThinkARM's automatic labels of full traces
(unfinished traces of reasoning models are skipped, as in the paper):

```bash
uv run python scripts/convert_thinkarm.py deepseekR1 gpt4o --auto-labels --out data/thinkarm_labels
```

`coverage` (Table 2) prints each model's mean tokens per episode (GPT-4 tokenizer,
`cl100k_base`) and their share of all its tokens, and writes `table2.csv`, `per_trace.csv`
(one row per trace, with block transition counts) and `transitions_<model>.csv`
(P(next block | current block)) to `--out` (default `results/coverage`):

```bash
uv run python -m analysis coverage data/thinkarm_labels/deepseekR1.jsonl data/thinkarm_labels/gpt4o.jsonl
```

`patterns` (right half of Table 3) ranks episode n-grams of 2-3 blocks by the mutual
information between their presence in a trace and the trace's group, and writes `table3.csv`
to `--out` (default `results/patterns`):

```bash
uv run python -m analysis patterns --reasoning data/thinkarm_labels/deepseekR1.jsonl \
  --nonreasoning data/thinkarm_labels/gpt4o.jsonl
```

With the paper's models, Table 2 matches to the digit (a few token counts differ by one
because of the paper's rounding); Table 3 is close but not exact, as is the authors' own code.

## Development

Run offline tests with `uv run pytest`.

To add a backend, implement `Labeler.label(problem, sentences)` and register its
factory in `labelers.REGISTRY`. Return one `Prediction` per sentence or raise.

# Grading proofs with an LLM judge

Status: implemented. Issue: #7.

## Intent

`math_verify` compares short final answers, so problems without one get `reward: null`: 185 of the
226 in the Polish Math Olympiad benchmark (`data/benchmark_om.jsonl`). Issues #2 and #5 need to
know whether a trace is correct, so these traces are unusable there. A strong LLM should grade
them against the reference solution and save the verdict as `reward`.

## Goals

- One generation run grades a mixed dataset: `math_verify` for problems with a short answer, the
  judge for the rest.
- Traces that already exist can be graded without generating them again, also repeatedly with
  another judge model or prompt.
- A correct solution that differs from the reference is accepted.
- A judge failure never loses a generated trace.

## Non-goals

- Partial points. `reward` stays `1.0`, `0.0` or `null`.
- Several judge votes per trace.
- Grading old files that contain no full solution (e.g. `data/new/math-verify-windows`).
- A tool for comparing the judge with human grades; see Validation.
- Cleaning the benchmark's short answers. That is issue #8 (decided by Eryk, instead of letting the
  judge grade all 226 problems). Until it is done, `math_verify` rewards on the benchmark are not
  reliable, and the 46 problems with a missing answer go to the judge.

## Anti-goal

- A judge that accepts proofs because they look convincing. A wrongly accepted proof is worse
  than a wrongly rejected one.

## Constraints

- Bielik's traces have no `</think>` (0 of 55), so the text to grade is the whole reasoning,
  including abandoned attempts.
- The generation prompt asks for a `\boxed{}` answer only when the problem asks for a result. Traces
  generated before this change also have one in proofs, such as `\boxed{Yes}` or `\boxed{1}`.
- Not every problem without a short answer is a proof: number 41 asks to decide and to count.
- In `data/traces_with_answers.jsonl` the full solution is in `reference` and the short answer in
  `answer`. In newly generated files `reference` is the short answer.
- The benchmark has a full `solution` for all 226 problems and an `answer` for 41. By wording
  (a keyword search, so approximate), 139 are proofs; the other 46 without an answer mostly ask
  for a result, e.g. number 5, "find all pairs".
- Most of the 41 answers are Polish sentences in `\boxed{}`, and math-verify misreads many of them:
  "2, 3, 4 lub 7" becomes 7, "n=1 lub n=2" becomes n=2, and "Można." never matches `Yes`. Four are
  cut off (150, 156, 165, 179). The 19 short answers in `data/traces_with_answers.jsonl` are clean.

## Approaches

1. Grading as a separate step only (`python -m grading`), generation unchanged. Least code, one
   path for old and new traces, but two commands, and the judge is not in `GRADERS`.
2. **Judge in `GRADERS`, plus a command for existing traces (chosen by Eryk).** New traces are
   graded by one command, as the issue asks. Costs async graders, a judge section in the
   generation config, and saving a trace whose grading failed.
3. Judge during generation only. Ruled out: changing the judge would need new traces, so grades
   made by hand would be lost.

## Design

### Graders (`src/generation/run.py`)

Every entry in `GRADERS` becomes `async grade(row, judge) -> (reward, reason)`. `judge` is `None`
unless the config has a `judge` section.

- `math_verify`: as today, reason `None`. `math_verify_grade(row)` itself does not change.
- `math_verify_or_judge` (new):
  - `reference` not blank: `math_verify`. An unparsable reference still gives `null`.
  - `reference` blank and `solution` blank: `null`.
  - otherwise the judge decides.

### Judge (`src/generation/run.py`, prompt in `src/generation/prompts/judge.py`)

The prompt gets the problem, the reference solution and the text after the last `</think>` (the
whole trace if there is none). If that text is blank, the reward is `0.0` without a request.
Placeholders are filled with `str.format`, so inserted text stays literal.

The prompt is in English and tells the judge to:

- grade the final solution; a mistake the author later corrects or abandons does not count;
- accept any valid method; the reference shows one way and the expected result;
- accept routine facts stated without proof, unless they are the main point of the problem;
- reject gaps in essential steps, claims without justification, checking only examples or special
  cases, and assuming what is to be proved;
- reject when unsure;
- check the result too when the problem asks for one;
- name the first serious error, or say why there is none, before giving the verdict.

The answer is JSON, `{"reason": "...", "correct": true}`, reason first, defined by the Pydantic model
`Verdict` next to the prompt. The SDK's `chat.completions.parse` sends its strict JSON schema and
validates the reply; a truncated, filtered or refused reply counts as invalid. Servers
without JSON schema support are not supported. `correct` gives `1.0` or `0.0`. Requests reuse
`_complete` (5 attempts on 429, 5xx and connection errors); an invalid answer is also retried, up
to 5 attempts in total.

### Config (`configs/generate.yaml`)

```yaml
answer_column: answer
solution_column: solution        # optional; full solution, copied to `solution` for the judge
grader: math_verify_or_judge
judge:                           # required by math_verify_or_judge
  model: <strong model>
  base_url: https://...          # required
  temperature: null
  max_tokens: null
  chat_template_kwargs: null
```

`math_verify_or_judge` without `judge.model`, `judge.base_url` or `solution_column` is a config
error. The key comes
from `JUDGE_API_KEY`, and a missing one is an error before any request. There is no fallback to
`LABELER_API_KEY` or `OPENAI_API_KEY`, so a key is never sent to another provider's server.
`redact_error` masks the new key too, and `secrets.example` lists it.

### Output row

Two new keys:

- `solution`: the `solution_column` value, or null.
- `reward_reason`: the judge's reason, or null. Needed to check its verdicts by hand.

`labeling` ignores both.

### Failed grading

If a grader raises, the row is saved with `reward: null`, the id is printed under `grading failed`
and the run exits nonzero. Today the trace is discarded and generated again. Resuming generation
does not retry the grading; the message points to the command below.

### Grading existing traces (`src/generation/grade.py`)

```bash
uv run python -m generation.grade configs/grade.yaml --run om-judged
```

```yaml
input: data/traces_with_answers.jsonl
answer_key: answer               # default: reference
solution_key: reference          # default: solution
grader: math_verify_or_judge
regrade: false                   # true: also grade rows that already have a reward
concurrency: 16
judge: {...}                     # as above
```

- Writes `data/new/<name>/traces.jsonl` through `prepare_run`. The input file is never changed.
- Output rows are the input rows with `reference` and `solution` set from the two keys, plus
  `reward` and `reward_reason`.
- With `regrade: false`, rows that have a reward keep it. This fills the gaps after failed
  grading, and grades only the 36 proofs in `traces_with_answers.jsonl`.
- A failed row is not written; repeating the command retries only those. Only `concurrency` may
  change on resume.
- A missing key or a duplicate id is an error before any request.

### Docs

`README.md` (the Generate traces section) and `CLAUDE.md` (architecture and the monkeypatched
names).

## Tests

Offline, with a fake client, in `tests/test_generation.py` and `tests/test_grade.py`:

1. A mixed dataset in one run: the short answer goes to math-verify without a judge request, the
   proof goes to the judge, and `reward`, `reward_reason` and `solution` are saved.
2. The judge uses its own model, base URL and key.
3. Only the text after `</think>` is sent; without the tag the whole trace is. A blank solution
   text scores `0.0` without a request.
4. No reference and no solution gives `null` without a request.
5. An invalid verdict is retried; five invalid ones fail the grading.
6. Failed grading saves the trace with `reward: null` and exits nonzero. This replaces
   `test_failing_grader_fails_the_question`.
7. Config errors: no `judge`, no `solution_column`, no `JUDGE_API_KEY`.
8. `JUDGE_API_KEY` is masked in errors.
9. `generation.grade`: key mapping, kept rewards, `regrade: true`, input file unchanged, and only
   failed rows retried on resume.

## Validation

Done once by a person, with the result written in the PR:

1. Run `generation.grade` on the 36 proofs.
2. Take every proof the judge accepted and about 10 it rejected, shuffle them, and grade them by
   hand without looking at the verdicts.
3. Report the confusion table and look at each false positive. If there are any, change the
   prompt or model and run again on the same traces.

If the judge accepts almost no proofs, that also matters for #5: a regression cannot learn
correctness from traces that are nearly all wrong.

## My calls (approved with this document)

- The grader's name, and no separate judge-only grader: a dataset with no short answers already
  sends everything to the judge.
- `reward_reason` is saved.
- `JUDGE_API_KEY` is required, with no fallback.
- The judge is told to reject when unsure.
- Any grader error, including math-verify's, now keeps the trace.
- `configs/generate.yaml` uses `solution_column: solution` and the new grader.

## Left to the builder

The prompt's exact wording, how the two commands share the worker loop, and error messages.

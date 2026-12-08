# Answer grading with math-verify

Status: implemented. Issue: #1.

## Intent

Generated traces should say whether the model's final answer is correct, so that issue #2 can
compare correct and incorrect traces on the Polish Math Olympiad. The result goes in the
existing `reward` key of `traces.jsonl`, written during generation.

## Goals

- A `math_verify` grader in `generation.run.GRADERS`, selected with `grader: math_verify`.
- `reward` is `1.0` (correct), `0.0` (wrong or no answer) or `null` (cannot be graded).
- Proof problems are not graded.

## Non-goals

- Grading proofs, or an LLM judge.
- Grading traces that were already generated (no separate command).
- Detecting proof problems from the question text.
- Extracting short answers from full solutions; the dataset provides them.

## Constraints

- Olympiad solutions (`reference` today) are full texts; math-verify cannot find the answer in
  them (tried on `data/traces.jsonl`). The team adds a short-answer column to the dataset,
  left empty for proof problems, and the config points `answer_column` at it. Each answer is
  written as `\boxed{...}`, e.g. `\boxed{(2,3,5)}` or `\boxed{\frac{3^n-1}{2}}`; yes/no answers as
  `\boxed{Yes}` / `\boxed{No}`, because the models answer in English (on `data/traces.jsonl`
  Bielik's final answers were `Yes` 7, `True` 2, `No` 1, with `Tak` inside its reasoning). The
  grader first mapped `\boxed{True}` / `\boxed{False}` to `\boxed{Yes}` / `\boxed{No}`. Then the
  prompt was changed to ask for `\boxed{Yes}` / `\boxed{No}`; on 4 yes/no olympiad questions
  Bielik wrote only `Yes` / `No` (no `True`, `False`, `Tak` or `Nie`, also inside the
  reasoning), so the mapping was removed to keep the grader simple. A `\boxed{True}` answer now
  scores 0.0.
- math-verify 0.9.0 on Windows: with the default timeout every `parse` returns `[]`, because
  its Windows timeout starts a process with a nested function, which cannot be pickled. With
  the timeout disabled it works. On Linux the timeout uses `signal.alarm`, fine in the main
  thread, where generation runs.

## Approaches

How to handle math-verify's timeout:

1. Default settings. Chosen first; the first grader test failed on Windows (a correct answer
   scored `0.0`).
2. **Disable the timeout everywhere (in use).** Same behaviour on every system, least code. An
   expression that makes sympy hang would stop the run; a rerun resumes it. No hang in 83 graded
   Bielik traces on Windows (55 from `data/traces.jsonl`, 28 newly generated).
3. Timeout on Linux only (`None if os.name == 'nt' else 10`). Used for a while, then dropped
   for 2 after the Windows run showed no hangs.
4. Grade in a separate process with our own timeout (`multiprocessing.Pool`, null after the
   limit). Built and working on Windows (about 0.6 s per grade, a hang stopped after the
   limit), then dropped as too complex for a hang never seen.

## Design

`src/generation/run.py`: one function `math_verify_grade(row)` and `GRADERS = {'math_verify':
math_verify_grade}`.

- `row['reference']` is `None` or blank: return `None` (proof problem).
- Gold: `parse` of the reference as it is (already `\boxed{...}`). If nothing parses: return `None`, so a bad answer in the
  dataset does not look like a wrong model.
- Prediction: `parse` of the trace text after the last `</think>`, or the whole trace if there
  is none. math-verify prefers `\boxed{}` and the last match, which is where the models put the
  final answer (every trace in `data/traces.jsonl` ends with one).
- Nothing parsed from the prediction (no answer, e.g. a truncated trace): `0.0`.
- Otherwise `1.0 if verify(gold, prediction) else 0.0`.

A grader exception already fails that question, which is retried on resume.

Other changes:

- `pyproject.toml`: `math-verify[antlr4_13_2]`; `uv.lock` updated.
- `configs/generate.yaml`: `answer_column` points at the short-answer column, `grader:
math_verify`, and `prompt` asks (in Polish) for the final answer in `\boxed{}` and for
  `\boxed{Yes}` / `\boxed{No}` instead of tak/nie.
- `README.md` and `CLAUDE.md`: say that `math_verify` exists and what `null` means.

## Tests

Offline, real math-verify, in `tests/test_generation.py`:

1. Correct answer in `\boxed{}` gives `1.0` (e.g. reference `\boxed{(2,3,5)}` vs trace
   ending in `\boxed{(2,\ 3,\ 5)}`).
2. Wrong answer gives `0.0`.
3. No reference, or an empty one, gives `None`.
4. A reference math-verify cannot parse gives `None`.
5. A trace with no answer gives `0.0`.
6. With `thinking</think>answer` only the part after `</think>` is graded (a correct
   `\boxed{}` only in the thinking gives `0.0`).
7. `grader: math_verify` passes config validation and the end-to-end run saves `reward`.

## Left to the builder

Test fixtures and wording in the docs.

## My calls (not yet confirmed)

- An unparsable reference gives `null`, not `0.0`.
- A trace with no answer gives `0.0`, not `null`.
- The grader lives in `run.py`, not a new module.

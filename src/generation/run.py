"""Generate reasoning traces: one chat completion per dataset question, written resumably.

Each run lives in `data/new/<name>/` with the config copy, git commit metadata and
`traces.jsonl`, which `labeling label` reads directly.
"""

import asyncio
from asyncio import sleep
from itertools import islice
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from math_verify import parse, verify
from openai import (
    APIConnectionError,
    APIStatusError,
    AsyncOpenAI,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
)
from tqdm import tqdm
import yaml

from generation.prompts.judge import JUDGE_PROMPT, Verdict
from utils.api import api_key, backoff, is_retryable, redact_error
from utils.runs import prepare_run

DEFAULTS = dict(concurrency=32)
MAX_ATTEMPTS = 5
# Settings that may change between resumed runs of the same name.
RESUME_KEYS = frozenset({'concurrency', 'limit'})


def math_verify_grade(row):
    """1.0 if the trace's final answer matches `reference`; 0.0 if it doesn't; None without a
    reference (proofs) or when parsing the reference fails."""
    if not (row['reference'] or '').strip():
        return None
    # math-verify's own timeout is off (None). Its default (5 s) is broken on Windows: it runs
    # parsing in a new process with a nested function that cannot be pickled, so every parse
    # returns nothing and every reward would be null.

    gold = parse(row['reference'], parsing_timeout=None)
    if not gold:
        return None
    answer = row['trace'].rpartition('</think>')[2]
    prediction = parse(answer, parsing_timeout=None)
    return float(verify(gold, prediction, timeout_seconds=None))


async def _math_verify(row, judge):
    return math_verify_grade(row), None


async def math_verify_or_judge(row, judge):
    """math-verify for rows with a short `reference`; the judge for those with only a `solution`."""
    # Use math-verify if there's a reference answer.
    if (row['reference'] or '').strip():
        return math_verify_grade(row), None
    return await _judge(row, judge)


async def math_verify_then_judge(row, judge):
    """math-verify scores a wrong final answer 0 without a request; the judge grades the rest, so
    a right answer reached by a wrong argument (or a guessed Yes/No) still scores 0."""
    reward = math_verify_grade(row)
    if reward == 0.0:
        return 0.0, 'The final answer does not match the reference'
    if reward is not None and not (row['solution'] or '').strip():
        return reward, None
    return await _judge(row, judge)


async def _judge(row, judge):
    # Use the judge only if there's a solution to check against.
    if not (row['solution'] or '').strip():
        return None, None
    # If the trace has no thinking separator, the whole trace is the answer.
    answer = row['trace'].rpartition('</think>')[2]
    if not answer.strip():
        return 0.0, 'Empty solution'
    return await judge.grade(row['problem'], row['solution'], answer)


# name -> async grade(row, judge) -> (reward, reason), where row is the finished output row.
# judge is None unless the grader is in JUDGED.
GRADERS = {
    'math_verify': _math_verify,
    'math_verify_or_judge': math_verify_or_judge,
    'math_verify_then_judge': math_verify_then_judge,
}
JUDGED = frozenset({'math_verify_or_judge', 'math_verify_then_judge'})


def check_grader(config):
    """Raise ValueError for an unknown grader or an invalid `judge` section."""
    grader, judge = config.get('grader'), config.get('judge')
    if grader is not None and grader not in GRADERS:
        raise ValueError(f'Unknown grader {grader!r}; registered: {", ".join(GRADERS) or "none"}')
    if grader not in JUDGED:
        return
    if not isinstance(judge, dict):
        raise ValueError(f'{grader} requires a judge section')
    for key in ('model', 'base_url'):
        if not isinstance(judge.get(key), str) or not judge[key]:
            raise ValueError(f'{grader} requires judge.{key}')
    if not isinstance(judge.get('chat_template_kwargs'), dict | None):
        raise ValueError('judge.chat_template_kwargs must be a mapping or null')


class Judge:
    """Grades a solution against the reference solution with an LLM."""

    def __init__(self, section):
        key = os.getenv('JUDGE_API_KEY')
        if not key:
            raise ValueError('The judge requires JUDGE_API_KEY')
        self.config = section
        # 0 max retries because we retry in _complete() with backoff.
        self.client = AsyncOpenAI(base_url=section['base_url'], api_key=key, max_retries=0)

    async def grade(self, problem, solution, answer):
        """Return `(reward, reason)`, asking again after an invalid verdict."""
        prompt = JUDGE_PROMPT.format(problem=problem, solution=solution, answer=answer)
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = await _complete(
                    self.client.chat.completions.parse,
                    self.config,
                    prompt,
                    response_format=Verdict,
                )
                verdict = response.choices[0].message.parsed
                if verdict is None:
                    raise ValueError('The judge refused or returned an empty reply')
                return float(verdict.correct), verdict.reason
            except (
                LengthFinishReasonError,
                ContentFilterFinishReasonError,
                AttributeError,
                IndexError,
                TypeError,
                ValueError,
            ):
                if attempt == MAX_ATTEMPTS - 1:
                    raise


def make_judge(config):
    """Return the judge if the config's grader needs one, else None."""
    if config.get('grader') not in JUDGED:
        return None
    return Judge(config['judge'])


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('Config must be a YAML mapping')
    for key in ('dataset', 'question_column', 'model'):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f'Config requires {key}')
    for key in ('concurrency', 'limit'):
        value = config.get(key, DEFAULTS.get(key))
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f'{key} must be a positive integer')
    if not _is_local(config['dataset']) and not config.get('split'):
        raise ValueError('split is required for a Hugging Face dataset')
    if config.get('prompt') is not None and '{question}' not in config['prompt']:
        raise ValueError('prompt must contain {question}')
    check_grader(config)
    if config.get('grader') in JUDGED and not config.get('solution_column'):
        raise ValueError(f'{config["grader"]} requires solution_column')
    if not isinstance(config.get('chat_template_kwargs'), dict | None):
        raise ValueError('chat_template_kwargs must be a mapping or null')
    return config


def _is_local(dataset):
    return dataset.endswith(('.json', '.jsonl'))


def load_dataset(name, subset, split):
    # Imported lazily: datasets is slow to import and not needed for local files.
    from datasets import load_dataset as hf_load_dataset

    return hf_load_dataset(name, subset, split=split)


def _read_rows(config):
    dataset = config['dataset']
    if not _is_local(dataset):
        return load_dataset(dataset, config.get('subset'), config['split'])
    if dataset.endswith('.jsonl'):
        with open(dataset, encoding='utf-8') as stream:
            return [json.loads(line) for line in stream if line.strip()]
    return json.loads(Path(dataset).read_text(encoding='utf-8'))


def load_questions(config):
    """Return `{id, problem, reference, solution}` for the first `limit` rows of the dataset."""
    questions, ids = [], set()
    for index, row in enumerate(islice(_read_rows(config), config.get('limit'))):
        try:
            if not isinstance(row[config['question_column']], str):
                raise ValueError('question must be a string')
            id_column, answer_column = config.get('id_column'), config.get('answer_column')
            solution_column = config.get('solution_column')
            question = {
                'id': str(row[id_column]) if id_column else str(index),
                'problem': row[config['question_column']],
                'reference': row[answer_column] if answer_column else None,
                'solution': row[solution_column] if solution_column else None,
            }
        except (KeyError, TypeError) as exc:
            raise ValueError(f'{config["dataset"]}, row {index}: missing column {exc}') from exc
        if question['id'] in ids:
            raise ValueError(f'{config["dataset"]}: duplicate id {question["id"]!r}')
        ids.add(question['id'])
        questions.append(question)
    return questions


def build_trace(message):
    """Join separately returned thinking and the answer the way `splitting.py` expects."""
    thinking = getattr(message, 'reasoning_content', None) or getattr(message, 'reasoning', None)
    content = message.content or ''
    if not thinking and not content:
        raise ValueError('Empty response')
    return f'{thinking}</think>{content}' if thinking else content


async def _complete(send, config, prompt, **options):
    """Call `send` (the client's `create` or `parse`), retrying transient API errors."""
    for key in ('temperature', 'max_tokens', 'reasoning_effort'):
        if config.get(key) is not None:
            options[key] = config[key]
    if config.get('chat_template_kwargs') is not None:
        options['extra_body'] = {'chat_template_kwargs': config['chat_template_kwargs']}
    for attempt in range(MAX_ATTEMPTS):
        try:
            return await send(
                model=config['model'], messages=[{'role': 'user', 'content': prompt}], **options
            )
        except (APIStatusError, APIConnectionError) as exc:
            if not is_retryable(exc) or attempt == MAX_ATTEMPTS - 1:
                raise
            await sleep(backoff(attempt))


async def _generate(client, config, question, judge, grading_failed):
    prompt = question['problem']
    if config.get('prompt') is not None:
        prompt = config['prompt'].replace('{question}', prompt)
    response = await _complete(client.chat.completions.create, config, prompt)
    try:
        choice = response.choices[0]
        trace = build_trace(choice.message)
    except (AttributeError, IndexError, TypeError) as exc:
        raise ValueError('Empty response') from exc
    row = {
        'id': question['id'],
        'problem': question['problem'],
        'trace': trace,
        'model': config['model'],
        'finish_reason': choice.finish_reason,
        'reference': question['reference'],
        'solution': question['solution'],
        'reward': None,
        'reward_reason': None,
    }
    if config.get('grader') is not None:
        try:
            row['reward'], row['reward_reason'] = await GRADERS[config['grader']](row, judge)
        except Exception as exc:
            grading_failed.append(question['id'])
            tqdm.write(f'Grading failed {question["id"]}: {redact_error(exc)}')
            row['reward'] = row['reward_reason'] = None
    return row


async def process(items, work, output, concurrency):
    """Append `work(item)` of every item to `output`; return the ids of the items that failed."""
    failed = []
    semaphore = asyncio.Semaphore(concurrency)

    async def process_one(item):
        async with semaphore:
            try:
                row = await work(item)
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                stream.flush()
            except Exception as exc:
                failed.append(item['id'])
                tqdm.write(f'Failed {item["id"]}: {redact_error(exc)}')
            progress.update()

    with output.open('a', encoding='utf-8') as stream, tqdm(total=len(items)) as progress:
        await asyncio.gather(*map(process_one, items))
    return failed


async def run(config_path, name):
    """Generate all pending traces of a config; return 1 if any failed, else 0."""
    load_dotenv()
    config = load_config(config_path)
    questions = load_questions(config)
    judge = make_judge(config)
    output, completed = prepare_run(
        config_path, config, name, root='data/new', filename='traces.jsonl', resume_keys=RESUME_KEYS
    )
    pending = [question for question in questions if question['id'] not in completed]
    base_url = config.get('base_url')
    client = AsyncOpenAI(
        base_url=base_url, api_key=api_key() or ('unused' if base_url else None), max_retries=0
    )
    grading_failed = []

    async def work(question):
        return await _generate(client, config, question, judge, grading_failed)

    failed = await process(
        pending, work, output, config.get('concurrency', DEFAULTS['concurrency'])
    )
    print(
        f'Succeeded: {len(pending) - len(failed)}; already completed: {len(completed)}; '
        f'failed ids: {", ".join(failed) or "none"}; '
        f'grading failed ids: {", ".join(grading_failed) or "none"}'
    )
    if grading_failed:
        print('Grade them later with: python -m generation.grade')
    return int(bool(failed or grading_failed))

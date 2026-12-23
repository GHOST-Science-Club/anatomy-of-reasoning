"""Grade the traces of an existing `traces.jsonl` into a new run: `python -m generation.grade`."""

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv
import yaml

from utils.api import redact_error
from utils.runs import prepare_run

from .run import GRADERS, check_grader, make_judge, process

DEFAULTS = dict(answer_key='reference', solution_key='solution', regrade=False, concurrency=16)


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('Config must be a YAML mapping')
    for key in ('input', 'grader'):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f'Config requires {key}')
    for key in ('answer_key', 'solution_key'):
        if not isinstance(config.get(key, DEFAULTS[key]), str):
            raise ValueError(f'{key} must be a string')
    concurrency = config.get('concurrency', DEFAULTS['concurrency'])
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError('concurrency must be a positive integer')
    if not isinstance(config.get('regrade', False), bool):
        raise ValueError('regrade must be a boolean')
    check_grader(config)
    return config


def load_rows(config):
    """Return the input rows with `reference` and `solution` set from the configured keys."""
    answer_key = config.get('answer_key', DEFAULTS['answer_key'])
    solution_key = config.get('solution_key', DEFAULTS['solution_key'])
    rows, ids = [], set()
    with open(config['input'], encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ('id', 'problem', 'trace', answer_key, solution_key):
                if key not in row:
                    raise ValueError(f'{config["input"]}, row {row.get("id")!r}: missing {key}')
            if row['id'] in ids:
                raise ValueError(f'{config["input"]}: duplicate id {row["id"]!r}')
            ids.add(row['id'])
            row['reference'], row['solution'] = row[answer_key], row[solution_key]
            rows.append(row)
    return rows


async def run(config_path, name):
    """Grade all pending rows of a config; return 1 if any failed, else 0."""
    load_dotenv()
    config = load_config(config_path)
    rows = load_rows(config)
    judge = make_judge(config)
    output, completed = prepare_run(
        config_path,
        config,
        name,
        root='data/new',
        filename='traces.jsonl',
        resume_keys={'concurrency'},
    )
    pending = [row for row in rows if row['id'] not in completed]
    regrade = config.get('regrade', DEFAULTS['regrade'])
    grade = GRADERS[config['grader']]

    async def work(row):
        if regrade or row.get('reward') is None:
            row['reward'], row['reward_reason'] = await grade(row, judge)
        else:
            row['reward_reason'] = row.get('reward_reason')
        return row

    failed = await process(
        pending, work, output, config.get('concurrency', DEFAULTS['concurrency'])
    )
    ungraded = sum(row['reward'] is None for row in pending if row['id'] not in failed)
    print(
        f'Succeeded: {len(pending) - len(failed)}; already completed: {len(completed)}; '
        f'without a reward: {ungraded}; failed ids: {", ".join(map(str, failed)) or "none"}'
    )
    return int(bool(failed))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='generation.grade')
    parser.add_argument('config')
    parser.add_argument('--run', required=True)
    args = parser.parse_args(argv)
    try:
        return asyncio.run(run(args.config, args.run))
    except (ValueError, OSError) as exc:
        parser.exit(1, f'error: {redact_error(exc)}\n')


if __name__ == '__main__':
    raise SystemExit(main())

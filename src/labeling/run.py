"""Run a labeling job: load config and input, label traces concurrently, write resumable output.

Each run lives in `runs/<name>/` with the config copy, git commit metadata and
`labels.jsonl`. Re-running the same name skips already labeled traces.
"""

import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import time

from dotenv import load_dotenv
from tqdm import tqdm
import yaml

from utils.api import redact_error
from utils.runs import prepare_run

from .labelers import LABELS, REGISTRY
from .splitting import process_response_to_sentences

DEFAULTS = dict(batch_size=20, concurrency=16, traces_in_flight=2, response_format='json_schema')
RESPONSE_FORMATS = ('json_schema', 'json_object')
# Settings that may change between resumed runs of the same name.
SCHEDULING_KEYS = frozenset({'concurrency', 'traces_in_flight'})


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('Config must be a YAML mapping')
    for key in ('input', 'labeler', 'model'):
        if not isinstance(config.get(key), str) or not config[key]:
            raise ValueError(f'Config requires {key}')
    for key in ('batch_size', 'concurrency', 'traces_in_flight'):
        value = config.get(key, DEFAULTS[key])
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    if config.get('response_format', DEFAULTS['response_format']) not in RESPONSE_FORMATS:
        raise ValueError('response_format must be json_schema or json_object')
    if config['labeler'] not in REGISTRY:
        raise ValueError(
            f'Unknown labeler {config["labeler"]!r}; registered: {", ".join(REGISTRY)}'
        )
    return config


def _validate_row(row):
    if (
        not isinstance(row, dict)
        or not isinstance(row.get('id'), str)
        or not isinstance(row.get('problem'), str)
    ):
        raise ValueError('id and problem must be strings')
    if ('trace' in row) == ('sentences' in row):
        raise ValueError('provide exactly one of trace or sentences')
    if 'trace' in row and not isinstance(row['trace'], str):
        raise ValueError('trace must be a string')
    if 'sentences' in row and (
        not isinstance(row['sentences'], list)
        or not all(isinstance(s, str) for s in row['sentences'])
    ):
        raise ValueError('sentences must be a list of strings')


def read_input(path):
    """Read and validate the JSONL input, rejecting duplicate ids."""
    records, ids = [], set()
    # split('\n'), not splitlines(): that also splits at characters such as U+2028 in the text.
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').split('\n'), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            _validate_row(row)
            if row['id'] in ids:
                raise ValueError(f'duplicate id {row["id"]!r}')
            ids.add(row['id'])
            records.append(row)
        except ValueError as exc:
            raise ValueError(f'{path}, line {number}: {exc}') from exc
    return records


async def _label_row(labeler, row):
    sentences = (
        row['sentences'] if 'sentences' in row else process_response_to_sentences(row['trace'])
    )
    predictions = await labeler.label(row['problem'], sentences) if sentences else []
    if len(predictions) != len(sentences) or any(p.label not in LABELS for p in predictions):
        raise ValueError('Labeler returned invalid predictions or sentence count')
    return {
        'id': row['id'],
        'sentences': [
            {'index': i, 'text': text, **asdict(prediction)}
            for i, (text, prediction) in enumerate(zip(sentences, predictions, strict=True))
        ],
    }


async def run(config_path, name):
    """Label all pending traces of a config; return 1 if any failed, else 0."""
    load_dotenv()
    config = load_config(config_path)
    records = read_input(config['input'])
    output, completed = prepare_run(
        config_path, config, name, root='runs', filename='labels.jsonl', resume_keys=SCHEDULING_KEYS
    )
    pending = [row for row in records if row['id'] not in completed]
    succeeded, failed = 0, []
    if not pending:
        print(f'Succeeded: 0; already completed: {len(completed)}; failed ids: none')
        return 0
    labeler = REGISTRY[config['labeler']](config)
    iterator = iter(pending)
    sentence_count = 0
    start = time.perf_counter()
    with (
        output.open('a', encoding='utf-8') as stream,
        tqdm(total=len(pending), unit='trace') as progress,
    ):

        async def worker():
            nonlocal succeeded, sentence_count
            for row in iterator:
                try:
                    result = await _label_row(labeler, row)
                    stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                    stream.flush()
                    succeeded += 1
                    sentence_count += len(result['sentences'])
                except Exception as exc:
                    failed.append(row['id'])
                    tqdm.write(f'Failed {row["id"]}: {redact_error(exc)}')
                finally:
                    progress.update(1)

        workers = min(config.get('traces_in_flight', DEFAULTS['traces_in_flight']), len(pending))
        await asyncio.gather(*(worker() for _ in range(workers)))
    elapsed = time.perf_counter() - start
    print(f'Succeeded: {succeeded}; failed ids: {", ".join(failed) or "none"}')
    if succeeded:
        print(
            f'Elapsed: {elapsed:.1f}s; {elapsed / succeeded:.2f}s per trace; '
            f'{elapsed / max(sentence_count, 1):.3f}s per sentence ({sentence_count} sentences)'
        )
    return int(bool(failed))

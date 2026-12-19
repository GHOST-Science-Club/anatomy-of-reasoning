import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
import yaml

from generation import grade as g
from generation import run as m

ROWS = [
    {
        'id': 'short',
        'problem': 'P1',
        'trace': r'\boxed{2}',
        'reference': 'S1',
        'answer': r'\boxed{2}',
        'reward': 0.0,
    },
    {
        'id': 'proof',
        'problem': 'P2',
        'trace': 'T2',
        'reference': 'S2',
        'answer': None,
        'reward': None,
    },
    {
        'id': 'proof2',
        'problem': 'P3',
        'trace': 'T3',
        'reference': 'S3',
        'answer': None,
        'model': 'm',
    },
]
VERDICT = json.dumps({'reason': 'ok', 'correct': True})


def api_error(status):
    request = httpx.Request('POST', 'http://local')
    return openai.APIStatusError(
        'failed', response=httpx.Response(status, request=request), body=None
    )


def write_rows(rows, path='old.jsonl'):
    lines = (json.dumps(row, ensure_ascii=False) for row in rows)
    Path(path).write_text('\n'.join(lines) + '\n', encoding='utf-8')


def graded(name='graded'):
    with open(f'data/new/{name}/traces.jsonl', encoding='utf-8') as stream:
        return {row['id']: row for row in map(json.loads, stream)}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(g, 'load_dotenv', lambda: None)
    monkeypatch.setenv('JUDGE_API_KEY', 'judge-key')
    write_rows(ROWS)
    config = {
        'input': 'old.jsonl',
        'answer_key': 'answer',
        'solution_key': 'reference',
        'grader': 'math_verify_or_judge',
        'judge': {'model': 'judge-model', 'base_url': 'http://judge/v1'},
    }
    calls = []

    async def default(**kw):
        message = SimpleNamespace(content=VERDICT)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    handler = [default]

    async def create(**kw):
        calls.append(kw)
        await asyncio.sleep(0)
        return await handler[0](**kw)

    async def parse(**kw):
        # Like the SDK: the reply is parsed into the Pydantic model given as response_format.
        completion = await create(**kw)
        msg = completion.choices[0].message
        msg.parsed = kw['response_format'].model_validate_json(msg.content) if msg.content else None
        return completion

    def client(**kw):
        completions = SimpleNamespace(create=create, parse=parse)
        return SimpleNamespace(chat=SimpleNamespace(completions=completions))

    async def sleep(delay):
        pass

    monkeypatch.setattr(m, 'AsyncOpenAI', client)
    monkeypatch.setattr(m, 'sleep', sleep)

    def run(name='graded', **changes):
        config.update(changes)
        Path('config.yaml').write_text(yaml.safe_dump(config))
        return asyncio.run(g.run('config.yaml', name))

    return SimpleNamespace(config=config, calls=calls, handler=handler, run=run)


def test_grades_only_rows_without_a_reward(setup):
    before = Path('old.jsonl').read_bytes()
    assert setup.run() == 0
    rows = graded()
    assert {i: row['reward'] for i, row in rows.items()} == {
        'short': 0.0,
        'proof': 1.0,
        'proof2': 1.0,
    }
    assert (rows['short']['reference'], rows['short']['solution']) == (r'\boxed{2}', 'S1')
    assert (rows['proof']['reference'], rows['proof']['solution']) == (None, 'S2')
    assert rows['proof']['reward_reason'] == 'ok'
    assert rows['proof2']['model'] == 'm'
    assert len(setup.calls) == 2
    assert Path('old.jsonl').read_bytes() == before


def test_regrade_replaces_existing_rewards(setup):
    assert setup.run(regrade=True) == 0
    assert graded()['short']['reward'] == 1.0


def test_failed_row_is_retried_on_resume(setup):
    works = setup.handler[0]

    async def one_fails(**kw):
        if 'T2' in kw['messages'][0]['content']:
            raise api_error(400)
        return await works(**kw)

    setup.handler[0] = one_fails
    assert setup.run() == 1
    assert sorted(graded()) == ['proof2', 'short']
    setup.handler[0] = works
    setup.calls.clear()
    assert setup.run(concurrency=1) == 0
    assert len(setup.calls) == 1
    assert sorted(graded()) == ['proof', 'proof2', 'short']
    with pytest.raises(ValueError, match='new run'):
        setup.run(regrade=True)


def test_grading_into_the_source_run_is_refused(setup):
    folder = Path('data/new/source')
    folder.mkdir(parents=True)
    (folder / 'config.yaml').write_text('model: generator\n')
    Path('old.jsonl').rename(folder / 'traces.jsonl')
    before = (folder / 'traces.jsonl').read_bytes()
    with pytest.raises(ValueError, match='new run'):
        setup.run('source', input='data/new/source/traces.jsonl')
    assert (folder / 'traces.jsonl').read_bytes() == before


def test_blank_lines_are_skipped(setup):
    Path('old.jsonl').write_text(Path('old.jsonl').read_text() + '\n\n')
    assert setup.run() == 0
    assert len(graded()) == 3


def test_line_separator_in_a_trace_survives(setup):
    trace = 'a\u2028b'
    write_rows([{**ROWS[1], 'trace': trace}])
    assert setup.run() == 0
    assert graded()['proof']['trace'] == trace


def test_missing_key_is_an_error(setup):
    with pytest.raises(ValueError, match="missing.*row 'short'|row 'short'.*missing"):
        setup.run(answer_key='missing')
    assert not setup.calls
    assert not Path('data').exists()


def test_duplicate_ids_are_an_error(setup):
    write_rows([ROWS[0], ROWS[0]])
    with pytest.raises(ValueError, match='duplicate id'):
        setup.run()
    assert not setup.calls
    assert not Path('data').exists()


def test_grader_is_required(setup):
    with pytest.raises(ValueError, match='grader'):
        setup.run(grader=None)
    assert not setup.calls
    assert not Path('data').exists()


def test_cli_exit_codes(setup):
    setup.run('first')
    Path('config.yaml').write_text(yaml.safe_dump(setup.config))
    assert g.main(['config.yaml', '--run', 'cli']) == 0
    with pytest.raises(SystemExit) as exc:
        g.main(['nope.yaml', '--run', 'cli2'])
    assert exc.value.code == 1


def test_generated_rows_are_graded_with_the_default_keys(setup):
    write_rows(
        [
            {
                'id': 'g',
                'problem': 'P',
                'trace': 'T',
                'reference': '',
                'solution': 'S',
                'reward': None,
            }
        ]
    )
    del setup.config['answer_key'], setup.config['solution_key']
    assert setup.run() == 0
    assert len(setup.calls) == 1
    assert 'S' in setup.calls[0]['messages'][0]['content']
    assert graded()['g']['reward'] == 1.0


def test_summary_counts_rows_without_a_reward(setup, capsys):
    write_rows([{'id': 'x', 'problem': 'P', 'trace': 'T', 'a': '', 'b': ''}])
    assert setup.run(answer_key='a', solution_key='b') == 0
    assert not setup.calls
    assert graded()['x']['reward'] is None
    assert 'without a reward: 1' in capsys.readouterr().out

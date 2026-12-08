import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
import yaml

from generation import run as m

ROWS = [
    {'problem': 'What is 1+1?', 'answer': '2', 'uid': 'a'},
    {'problem': 'What is 2+2?', 'answer': '4', 'uid': 'b'},
    {'problem': 'What is 3+3?', 'answer': '6', 'uid': 'c'},
]


def message(content='answer', **extra):
    return SimpleNamespace(content=content, **extra)


def response(msg, finish_reason='stop'):
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)])


def api_error(status):
    request = httpx.Request('POST', 'http://local')
    return openai.APIStatusError(
        'failed', response=httpx.Response(status, request=request), body=None
    )


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(m, 'load_dotenv', lambda: None)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('LABELER_API_KEY', raising=False)
    Path('questions.json').write_text(json.dumps(ROWS))
    config = {
        'dataset': 'questions.json',
        'question_column': 'problem',
        'answer_column': 'answer',
        'model': 'test-model',
        'base_url': 'http://localhost:4000/v1',
        'concurrency': 2,
    }
    calls, sleeps = [], []

    async def default(**kw):
        return response(message('answer'))

    handler = [default]

    async def create(**kw):
        calls.append(kw)
        await asyncio.sleep(0)
        return await handler[0](**kw)

    async def sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(
        m,
        'AsyncOpenAI',
        lambda **kw: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )
    monkeypatch.setattr(m, 'sleep', sleep)

    def run(name='trial', **changes):
        config.update(changes)
        Path('config.yaml').write_text(yaml.safe_dump(config))
        return asyncio.run(m.run('config.yaml', name))

    def sent():
        return [kw['messages'][0]['content'] for kw in calls]

    return SimpleNamespace(
        config=config, calls=calls, sleeps=sleeps, handler=handler, run=run, sent=sent
    )


def test_json_and_jsonl_files_give_the_same_questions(setup):
    Path('questions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in ROWS))
    from_json = m.load_questions(setup.config)
    from_jsonl = m.load_questions(setup.config | {'dataset': 'questions.jsonl'})
    assert from_json == from_jsonl
    assert from_json[1] == {'id': '1', 'problem': 'What is 2+2?', 'reference': '4'}


def test_hf_dataset_uses_name_subset_split_and_limit(setup, monkeypatch):
    received = []

    def fake_loader(name, subset, split):
        received.append((name, subset, split))
        return iter(ROWS)

    monkeypatch.setattr(m, 'load_dataset', fake_loader)
    config = setup.config | {'dataset': 'org/math', 'subset': 'algebra', 'split': 'test'}
    questions = m.load_questions(config | {'limit': 2})
    assert received == [('org/math', 'algebra', 'test')]
    assert [q['problem'] for q in questions] == ['What is 1+1?', 'What is 2+2?']


def test_id_column_and_missing_answer_column(setup):
    config = setup.config | {'id_column': 'uid'}
    del config['answer_column']
    assert m.load_questions(config)[2] == {'id': 'c', 'problem': 'What is 3+3?', 'reference': None}


@pytest.mark.parametrize(
    'rows,changes',
    [
        ([{'question': 'Q'}], {}),
        ([{'problem': 5, 'answer': '5'}], {}),
        ([{'problem': 'Q'}], {}),
        ([{'problem': 'Q', 'answer': 'A', 'uid': 1}] * 2, {'id_column': 'uid'}),
        ([{'problem': 'Q', 'answer': 'A'}], {'id_column': 'uid'}),
    ],
    ids=['no-question', 'non-string-question', 'no-answer', 'duplicate-ids', 'no-id'],
)
def test_bad_dataset_fails_before_any_request(setup, rows, changes):
    Path('questions.json').write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        setup.run(**changes)
    assert not setup.calls
    assert not Path('data').exists()


@pytest.mark.parametrize(
    'changes',
    [
        {'model': None},
        {'question_column': ''},
        {'concurrency': 0},
        {'limit': -1},
        {'dataset': 'org/math'},
        {'prompt': 'no placeholder'},
        {'grader': 'unknown'},
        {'chat_template_kwargs': 'yes'},
    ],
    ids=str,
)
def test_invalid_config(setup, changes):
    with pytest.raises(ValueError):
        setup.run(**changes)
    assert not setup.calls


def traces(name='trial'):
    return read_jsonl(Path('data/new', name, 'traces.jsonl'))


@pytest.mark.parametrize('field', ['reasoning_content', 'reasoning'])
def test_separate_thinking_is_joined_with_think_tag(setup, field):
    async def thinking(**kw):
        return response(message('The answer is 2.', **{field: 'Let me add.'}))

    setup.handler[0] = thinking
    assert setup.run(limit=1) == 0
    assert traces()[0]['trace'] == 'Let me add.</think>The answer is 2.'


def test_thinking_without_content_is_saved_as_truncated(setup):
    async def cut_off(**kw):
        return response(message(None, reasoning_content='Still thinking'), 'length')

    setup.handler[0] = cut_off
    assert setup.run(limit=1) == 0
    row = traces()[0]
    assert (row['trace'], row['finish_reason']) == ('Still thinking</think>', 'length')


def test_content_without_separate_thinking_is_unchanged(setup):
    async def inline(**kw):
        return response(message('<think>Let me add.</think>The answer is 2.'))

    setup.handler[0] = inline
    assert setup.run(limit=1) == 0
    assert traces()[0]['trace'] == '<think>Let me add.</think>The answer is 2.'


@pytest.mark.parametrize('empty', [message(None), message(''), None])
def test_empty_response_is_a_failure(setup, empty, capsys):
    async def nothing(**kw):
        if empty is None:
            return SimpleNamespace(choices=[])
        return response(empty if '1+1' in kw['messages'][0]['content'] else message('ok'))

    setup.handler[0] = nothing
    assert setup.run() == 1
    assert '0' not in [row['id'] for row in traces()]
    assert 'Failed 0' in capsys.readouterr().out


def test_output_row_and_run_folder(setup):
    assert setup.run(limit=1, temperature=0.5, chat_template_kwargs={'enable_thinking': True}) == 0
    folder = Path('data/new/trial')
    assert traces() == [
        {
            'id': '0',
            'problem': 'What is 1+1?',
            'trace': 'answer',
            'model': 'test-model',
            'finish_reason': 'stop',
            'reference': '2',
            'reward': None,
        }
    ]
    assert (folder / 'config.yaml').read_bytes() == Path('config.yaml').read_bytes()
    assert 'commit' in json.loads((folder / 'meta.json').read_text())
    assert setup.calls == [
        {
            'model': 'test-model',
            'messages': [{'role': 'user', 'content': 'What is 1+1?'}],
            'temperature': 0.5,
            'extra_body': {'chat_template_kwargs': {'enable_thinking': True}},
        }
    ]


def test_prompt_wraps_the_question_but_problem_stays_raw(setup):
    Path('questions.json').write_text(json.dumps([{'problem': 'Solve {x} for {question}'}]))
    del setup.config['answer_column']
    assert setup.run(prompt='Think. {question} Box it.') == 0
    assert setup.sent() == ['Think. Solve {x} for {question} Box it.']
    assert traces()[0]['problem'] == 'Solve {x} for {question}'


@pytest.mark.parametrize('status', [429, 500, 'connection'])
def test_transient_error_is_retried_and_saved(setup, status):
    async def flaky(**kw):
        if len(setup.calls) == 1:
            if status == 'connection':
                raise openai.APIConnectionError(request=httpx.Request('POST', 'http://local'))
            raise api_error(status)
        return response(message('answer'))

    setup.handler[0] = flaky
    assert setup.run(limit=1) == 0
    assert len(setup.calls) == 2
    assert len(setup.sleeps) == 1
    assert [row['id'] for row in traces()] == ['0']


def test_bad_request_fails_without_retry(setup):
    async def rejected(**kw):
        raise api_error(400)

    setup.handler[0] = rejected
    assert setup.run(limit=1) == 1
    assert len(setup.calls) == 1
    assert setup.sleeps == []
    assert traces() == []


def test_persistent_server_error_gives_up_after_five_attempts(setup):
    async def down(**kw):
        raise api_error(503)

    setup.handler[0] = down
    assert setup.run(limit=1) == 1
    assert len(setup.calls) == 5
    assert len(setup.sleeps) == 4


def test_failed_question_is_the_only_one_resent_on_resume(setup, capsys):
    async def one_fails(**kw):
        if '2+2' in kw['messages'][0]['content']:
            raise api_error(400)
        return response(message('answer'))

    setup.handler[0] = one_fails
    assert setup.run() == 1
    assert sorted(row['id'] for row in traces()) == ['0', '2']
    assert 'Failed 1' in capsys.readouterr().out
    with Path('data/new/trial/traces.jsonl').open('a') as stream:
        stream.write('{"id": "torn')
    setup.calls.clear()

    async def works(**kw):
        return response(message('answer'))

    setup.handler[0] = works
    assert setup.run() == 0
    assert setup.sent() == ['What is 2+2?']
    assert sorted(row['id'] for row in traces()) == ['0', '1', '2']
    setup.calls.clear()
    assert setup.run() == 0
    assert setup.calls == []


def test_resume_refuses_changed_model_but_allows_concurrency_and_limit(setup):
    assert setup.run(limit=1) == 0
    assert setup.run(limit=3, concurrency=5) == 0
    assert sorted(row['id'] for row in traces()) == ['0', '1', '2']
    with pytest.raises(ValueError, match='new run'):
        setup.run(model='other')


def test_concurrency_limits_requests_in_flight(setup):
    Path('questions.json').write_text(json.dumps([{'problem': str(i)} for i in range(8)]))
    del setup.config['answer_column']
    active = peak = 0

    async def slow(**kw):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return response(message('answer'))

    setup.handler[0] = slow
    assert setup.run(concurrency=3) == 0
    assert peak == 3
    assert len(traces()) == 8


def test_grader_receives_finished_row_and_sets_reward(setup, monkeypatch):
    graded = []

    def exact(row):
        graded.append(dict(row))
        return float(row['trace'] == row['reference'])

    async def two(**kw):
        return response(message('2'))

    monkeypatch.setitem(m.GRADERS, 'exact', exact)
    setup.handler[0] = two
    assert setup.run(limit=2, grader='exact') == 0
    assert {row['id']: row['reward'] for row in traces()} == {'0': 1.0, '1': 0.0}
    assert sorted(row['id'] for row in graded) == ['0', '1']
    assert graded[0]['reward'] is None


def test_failing_grader_fails_the_question(setup, monkeypatch):
    def broken(row):
        raise RuntimeError('cannot parse')

    monkeypatch.setitem(m.GRADERS, 'broken', broken)
    assert setup.run(limit=1, grader='broken') == 1
    assert traces() == []


def test_errors_do_not_expose_the_api_key(setup, monkeypatch, capsys):
    monkeypatch.setenv('LABELER_API_KEY', 'synthetic-secret')

    async def echo(**kw):
        raise ValueError('rejected synthetic-secret')

    setup.handler[0] = echo
    assert setup.run(limit=1) == 1
    out = capsys.readouterr().out
    assert 'rejected' in out and 'synthetic-secret' not in out


def test_generated_traces_are_labeled_end_to_end(setup, monkeypatch):
    from labeling import run as labeling
    from labeling.labelers import Prediction

    async def thinking(**kw):
        return response(message('The answer is 2.', reasoning_content='First add. Then check.'))

    setup.handler[0] = thinking
    assert setup.run() == 0
    records = labeling.read_input('data/new/trial/traces.jsonl')
    assert [row['id'] for row in records] == ['0', '1', '2']

    class Fake:
        async def label(self, problem, sentences):
            return [Prediction('Read') for _ in sentences]

    monkeypatch.setattr(labeling, 'load_dotenv', lambda: None)
    monkeypatch.setitem(labeling.REGISTRY, 'fake', lambda config: Fake())
    Path('label.yaml').write_text(
        yaml.safe_dump({'input': 'data/new/trial/traces.jsonl', 'labeler': 'fake', 'model': 'test'})
    )
    assert asyncio.run(labeling.run('label.yaml', 'labeled')) == 0
    labeled = read_jsonl('runs/labeled/labels.jsonl')
    assert sorted(row['id'] for row in labeled) == ['0', '1', '2']
    assert all(row['sentences'] for row in labeled)


def test_cli_exit_codes(setup, monkeypatch, capsys):
    from generation.__main__ import main

    Path('config.yaml').write_text(yaml.safe_dump(setup.config))
    assert main(['config.yaml', '--run', 'cli']) == 0
    assert len(traces('cli')) == 3
    with pytest.raises(SystemExit) as exc:
        main(['config.yaml'])
    assert exc.value.code == 2
    monkeypatch.setenv('LABELER_API_KEY', 'synthetic-secret')
    with pytest.raises(SystemExit) as exc:
        main(['synthetic-secret.yaml', '--run', 'cli'])
    assert exc.value.code == 1
    assert 'synthetic-secret' not in capsys.readouterr().err


def grade(trace, reference):
    return m.math_verify_grade({'trace': trace, 'reference': reference})


def test_math_verify_correct_boxed_answer_scores_one():
    assert grade(r'Sprawdzamy... Odpowiedź: \boxed{(2,\ 3,\ 5)}', r'\boxed{(2,3,5)}') == 1.0


def test_math_verify_wrong_answer_scores_zero():
    assert grade(r'Odpowiedź: \boxed{(2,\ 3,\ 7)}', r'\boxed{(2,3,5)}') == 0.0


def test_math_verify_trace_without_answer_scores_zero():
    assert grade('Nie udało mi się rozwiązać tego zadania.', r'\boxed{(2,3,5)}') == 0.0


@pytest.mark.parametrize('reference', [None, '', '  \n'])
def test_math_verify_problem_without_reference_is_not_graded(reference):
    assert grade(r'Odpowiedź: \boxed{2}', reference) is None


def test_math_verify_unparsable_reference_is_not_graded():
    assert grade(r'Odpowiedź: \boxed{2}', 'brak odpowiedzi') is None


def test_math_verify_grades_only_the_answer_after_thinking():
    reference = r'\boxed{(2,3,5)}'
    assert grade(r'Może \boxed{(2,3,5)}?</think>Odpowiedź: \boxed{(2,3,7)}', reference) == 0.0
    assert grade(r'Może \boxed{(2,3,5)}?</think>Nie wiem.', reference) == 0.0
    assert grade(r'Może \boxed{(2,3,7)}?</think>Odpowiedź: \boxed{(2,3,5)}', reference) == 1.0


def test_math_verify_grader_saves_reward_during_generation(setup):
    rows = [
        {'problem': 'Ile to 1+1?', 'answer': r'\boxed{2}'},
        {'problem': 'Ile to 2+2?', 'answer': r'\boxed{4}'},
        {'problem': 'Wykazać, że 2 > 1.', 'answer': None},
    ]
    Path('questions.json').write_text(json.dumps(rows))

    async def two(**kw):
        return response(message(r'Odpowiedź: \boxed{2}', reasoning_content='Liczę...'))

    setup.handler[0] = two
    assert setup.run(grader='math_verify') == 0
    assert {row['id']: row['reward'] for row in traces()} == {'0': 1.0, '1': 0.0, '2': None}


@pytest.mark.parametrize(
    'trace,reference,reward',
    [
        (r'\boxed{True}', r'\boxed{Yes}', 1.0),
        (r'\boxed{\text{True}}', r'\boxed{Yes}', 1.0),
        (r'\boxed{False}', r'\boxed{No}', 1.0),
        (r'\boxed{Yes}', r'\boxed{Yes}', 1.0),
        (r'\boxed{Yes}', r'\boxed{True}', 1.0),
        (r'\boxed{False}', r'\boxed{Yes}', 0.0),
        (r'\boxed{True}', r'\boxed{No}', 0.0),
        (r'\boxed{No}', r'\boxed{Yes}', 0.0),
    ],
)
def test_math_verify_true_false_count_as_yes_no(trace, reference, reward):
    assert grade(f'Odpowiedź: {trace}', reference) == reward

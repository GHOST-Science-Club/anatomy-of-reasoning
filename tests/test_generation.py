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
    monkeypatch.delenv('JUDGE_API_KEY', raising=False)
    Path('questions.json').write_text(json.dumps(ROWS))
    config = {
        'dataset': 'questions.json',
        'question_column': 'problem',
        'answer_column': 'answer',
        'model': 'test-model',
        'base_url': 'http://localhost:4000/v1',
        'concurrency': 2,
    }
    calls, sleeps, clients = [], [], []

    async def default(**kw):
        return response(message('answer'))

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

    async def sleep(delay):
        sleeps.append(delay)

    def client(**kw):
        clients.append(kw)
        completions = SimpleNamespace(create=create, parse=parse)
        return SimpleNamespace(chat=SimpleNamespace(completions=completions))

    monkeypatch.setattr(m, 'AsyncOpenAI', client)
    monkeypatch.setattr(m, 'sleep', sleep)

    def run(name='trial', **changes):
        config.update(changes)
        Path('config.yaml').write_text(yaml.safe_dump(config))
        return asyncio.run(m.run('config.yaml', name))

    def sent():
        return [kw['messages'][0]['content'] for kw in calls]

    return SimpleNamespace(
        config=config,
        calls=calls,
        sleeps=sleeps,
        clients=clients,
        handler=handler,
        run=run,
        sent=sent,
    )


JUDGE = {'model': 'judge-model', 'base_url': 'http://judge/v1'}
MIXED = [
    {'problem': 'Ile to 1+1?', 'answer': r'\boxed{2}', 'solution': 'Dodajemy.'},
    {'problem': 'Wykazać, że 2 > 1.', 'answer': '', 'solution': 'Bo 2 - 1 > 0.'},
]


@pytest.fixture
def judged(setup, monkeypatch):
    """`run()` generates MIXED; `verdicts` are the judge's replies in order, the last repeating."""
    monkeypatch.setenv('JUDGE_API_KEY', 'judge-secret')
    Path('questions.json').write_text(json.dumps(MIXED))
    setup.config.update(solution_column='solution', grader='math_verify_or_judge', judge=JUDGE)
    setup.trace = message(r'Dowód. \boxed{2}', reasoning_content='Myślę.')
    setup.verdicts = ['{"reason": "ok", "correct": true}']

    async def reply(**kw):
        if kw['model'] != 'judge-model':
            return response(setup.trace)
        verdict = setup.verdicts.pop(0) if len(setup.verdicts) > 1 else setup.verdicts[0]
        if isinstance(verdict, Exception):
            raise verdict
        return response(message(verdict))

    setup.handler[0] = reply
    setup.judge_calls = lambda: [kw for kw in setup.calls if kw['model'] == 'judge-model']
    return setup


def test_jsonl_question_with_a_line_separator_is_loaded_unchanged(setup):
    row = {'problem': 'a\u2028b', 'answer': '1', 'uid': 'x'}
    Path('q.jsonl').write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
    questions = m.load_questions(setup.config | {'dataset': 'q.jsonl'})
    assert questions[0]['problem'] == 'a\u2028b'


def test_json_and_jsonl_files_give_the_same_questions(setup):
    Path('questions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in ROWS))
    from_json = m.load_questions(setup.config)
    from_jsonl = m.load_questions(setup.config | {'dataset': 'questions.jsonl'})
    assert from_json == from_jsonl
    assert from_json[1] == {
        'id': '1',
        'problem': 'What is 2+2?',
        'reference': '4',
        'solution': None,
    }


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
    assert m.load_questions(config)[2] == {
        'id': 'c',
        'problem': 'What is 3+3?',
        'reference': None,
        'solution': None,
    }


@pytest.mark.parametrize(
    'rows,changes',
    [
        ([{'question': 'Q'}], {}),
        ([{'problem': 5, 'answer': '5'}], {}),
        ([{'problem': 'Q'}], {}),
        ([{'problem': 'Q', 'answer': 'A', 'uid': 1}] * 2, {'id_column': 'uid'}),
        ([{'problem': 'Q', 'answer': 'A'}], {'id_column': 'uid'}),
        ([{'problem': 'Q', 'answer': 'A'}], {'solution_column': 'proof'}),
    ],
    ids=[
        'no-question',
        'non-string-question',
        'no-answer',
        'duplicate-ids',
        'no-id',
        'no-solution',
    ],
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
            'solution': None,
            'reward': None,
            'reward_reason': None,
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

    async def exact(row, judge):
        graded.append(dict(row))
        return float(row['trace'] == row['reference']), 'compared'

    async def two(**kw):
        return response(message('2'))

    monkeypatch.setitem(m.GRADERS, 'exact', exact)
    setup.handler[0] = two
    assert setup.run(limit=2, grader='exact') == 0
    assert {row['id']: row['reward'] for row in traces()} == {'0': 1.0, '1': 0.0}
    assert sorted(row['id'] for row in graded) == ['0', '1']
    assert graded[0]['reward'] is None
    assert {row['reward_reason'] for row in traces()} == {'compared'}


def test_failed_grading_keeps_the_trace(setup, monkeypatch, capsys):
    async def broken(row, judge):
        raise RuntimeError('cannot grade')

    monkeypatch.setitem(m.GRADERS, 'broken', broken)
    assert setup.run(limit=1, grader='broken') == 1
    [row] = traces()
    assert (row['trace'], row['reward'], row['reward_reason']) == ('answer', None, None)
    out = capsys.readouterr().out
    assert 'Grading failed 0: cannot grade' in out
    assert 'generation.grade' in out
    setup.calls.clear()
    assert setup.run(limit=1, grader='broken') == 0
    assert setup.calls == []


def test_solution_column_is_saved(setup):
    Path('questions.json').write_text(json.dumps([{'problem': 'Q', 'answer': '', 'proof': 'P'}]))
    assert setup.run(solution_column='proof') == 0
    assert traces()[0]['solution'] == 'P'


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


def test_mixed_dataset_uses_math_verify_and_the_judge(judged):
    assert judged.run() == 0
    rows = {row['id']: row for row in traces()}
    assert (rows['0']['reward'], rows['0']['reward_reason']) == (1.0, None)
    assert (rows['1']['reward'], rows['1']['reward_reason']) == (1.0, 'ok')
    assert rows['1']['solution'] == 'Bo 2 - 1 > 0.'
    [call] = judged.judge_calls()
    assert call['response_format'] is m.Verdict
    prompt = call['messages'][0]['content']
    assert all(text in prompt for text in ('Wykazać, że 2 > 1.', 'Bo 2 - 1 > 0.', 'Dowód.'))
    assert 'Myślę.' not in prompt


def test_then_judge_scores_a_wrong_answer_zero_without_the_judge(judged):
    judged.trace = message(r'Dowód. \boxed{3}', reasoning_content='Myślę.')
    assert judged.run(grader='math_verify_then_judge') == 0
    rows = {row['id']: row for row in traces()}
    assert rows['0']['reward'] == 0.0
    assert (rows['1']['reward'], rows['1']['reward_reason']) == (1.0, 'ok')
    [call] = judged.judge_calls()
    assert 'Wykazać, że 2 > 1.' in call['messages'][0]['content']


def test_then_judge_sends_a_right_answer_to_the_judge(judged):
    judged.verdicts = ['{"reason": "guessed", "correct": false}']
    assert judged.run(grader='math_verify_then_judge') == 0
    rows = {row['id']: row for row in traces()}
    assert (rows['0']['reward'], rows['0']['reward_reason']) == (0.0, 'guessed')
    assert len(judged.judge_calls()) == 2


def test_then_judge_keeps_math_verify_without_a_solution(judged):
    Path('questions.json').write_text(json.dumps([MIXED[0] | {'solution': ''}]))
    assert judged.run(grader='math_verify_then_judge') == 0
    assert traces()[0]['reward'] == 1.0
    assert judged.judge_calls() == []


def test_then_judge_requires_a_judge_section(judged):
    with pytest.raises(ValueError, match='judge section'):
        judged.run(grader='math_verify_then_judge', judge=None)
    assert not judged.calls


def test_judge_has_its_own_server_and_key(judged, monkeypatch):
    monkeypatch.setenv('LABELER_API_KEY', 'generator-secret')
    assert judged.run() == 0
    keys = {client['base_url']: client['api_key'] for client in judged.clients}
    assert keys == {
        'http://localhost:4000/v1': 'generator-secret',
        'http://judge/v1': 'judge-secret',
    }


def test_rejected_proof_scores_zero(judged):
    judged.verdicts = ['{"reason": "gap", "correct": false}']
    assert judged.run() == 0
    assert {row['id']: row['reward'] for row in traces()} == {'0': 1.0, '1': 0.0}


def test_trace_without_think_tag_is_judged_whole(judged):
    judged.trace = message('Cały tok rozumowania.')
    assert judged.run() == 0
    assert 'Cały tok rozumowania.' in judged.judge_calls()[0]['messages'][0]['content']


def test_empty_solution_scores_zero_without_a_request(judged):
    judged.trace = message('', reasoning_content='Myślę.')
    assert judged.run() == 0
    assert {row['reward'] for row in traces()} == {0.0}
    assert judged.judge_calls() == []


def test_problem_without_answer_and_solution_is_not_graded(judged):
    Path('questions.json').write_text(json.dumps([MIXED[1] | {'solution': ' '}]))
    assert judged.run() == 0
    assert traces()[0]['reward'] is None
    assert judged.judge_calls() == []


def test_inserted_text_stays_literal(judged):
    rows = [{'problem': r'Wykazać {solution} \frac{1}{2}', 'answer': '', 'solution': 'WZOR'}]
    Path('questions.json').write_text(json.dumps(rows))
    assert judged.run() == 0
    prompt = judged.judge_calls()[0]['messages'][0]['content']
    assert r'Wykazać {solution} \frac{1}{2}' in prompt
    assert prompt.count('WZOR') == 1


@pytest.mark.parametrize(
    'bad',
    [
        'not json',
        '[]',
        '{"correct": true}',
        r'{"reason": "\ud835", "correct": true}',
        None,
    ],
    ids=str,
)
def test_invalid_verdict_is_retried(judged, bad):
    judged.verdicts = [bad, '{"reason": "ok", "correct": false}']
    assert judged.run() == 0
    assert len(judged.judge_calls()) == 2
    assert {row['id']: row['reward'] for row in traces()}['1'] == 0.0


@pytest.mark.parametrize(
    'bad',
    [
        {'finish_reason': 'length', 'message': {'role': 'assistant', 'content': '{"rea'}},
        {'finish_reason': 'content_filter', 'message': {'role': 'assistant', 'content': None}},
        {'finish_reason': 'stop', 'message': {'role': 'assistant', 'refusal': 'No.'}},
    ],
    ids=['truncated', 'filtered', 'refused'],
)
def test_judge_with_the_real_sdk(monkeypatch, bad):
    good = {'role': 'assistant', 'content': '{"reason": "ok", "correct": true}'}
    choices = [bad, {'finish_reason': 'stop', 'message': good}]
    requests = []

    def server(request):
        requests.append(json.loads(request.content))
        choice = {'index': 0} | choices[len(requests) - 1]
        body = {'id': 'x', 'object': 'chat.completion', 'created': 0, 'model': 'j'}
        return httpx.Response(200, json=body | {'choices': [choice]})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    monkeypatch.setenv('JUDGE_API_KEY', 'judge-secret')
    monkeypatch.setattr(
        m, 'AsyncOpenAI', lambda **kw: openai.AsyncOpenAI(http_client=http_client, **kw)
    )
    assert asyncio.run(m.Judge(JUDGE).grade('P', 'S', 'A')) == (1.0, 'ok')
    assert len(requests) == 2
    sent = requests[0]['response_format']
    schema = sent['json_schema']['schema']
    assert sent['type'] == 'json_schema' and sent['json_schema']['strict'] is True
    assert list(schema['properties']) == schema['required'] == ['reason', 'correct']
    assert schema['additionalProperties'] is False


def test_five_invalid_verdicts_fail_the_grading(judged, capsys):
    judged.verdicts = ['not json']
    assert judged.run() == 1
    assert len(judged.judge_calls()) == 5
    assert {row['id']: row['reward'] for row in traces()} == {'0': 1.0, '1': None}
    assert 'Grading failed 1' in capsys.readouterr().out


def test_rejected_judge_key_keeps_traces_and_is_not_retried(judged):
    judged.verdicts = [api_error(401)]
    assert judged.run() == 1
    assert len(judged.judge_calls()) == 1
    assert len(traces()) == 2


def test_judge_key_is_masked_in_errors(judged, capsys):
    judged.verdicts = [RuntimeError('rejected judge-secret')]
    assert judged.run() == 1
    out = capsys.readouterr().out
    assert 'rejected' in out and 'judge-secret' not in out


@pytest.mark.parametrize(
    'changes',
    [
        {'judge': None},
        {'judge': {'base_url': 'http://judge/v1'}},
        {'judge': {'model': 'judge-model'}},
        {'judge': JUDGE | {'base_url': ''}},
        {'judge': JUDGE | {'chat_template_kwargs': 'yes'}},
        {'solution_column': None},
    ],
    ids=str,
)
def test_invalid_judge_config(judged, changes):
    with pytest.raises(ValueError):
        judged.run(**changes)
    assert not judged.calls and not Path('data').exists()


def test_missing_judge_key_fails_before_any_request(judged, monkeypatch):
    monkeypatch.delenv('JUDGE_API_KEY')
    monkeypatch.setenv('OPENAI_API_KEY', 'other-secret')
    with pytest.raises(ValueError, match='JUDGE_API_KEY'):
        judged.run()
    assert not judged.calls and not Path('data').exists()


def test_judge_options(judged):
    judge = JUDGE | {
        'temperature': 0,
        'max_tokens': 50,
        'reasoning_effort': 'max',
        'chat_template_kwargs': {'enable_thinking': True},
    }
    assert judged.run(judge=judge) == 0
    [call] = judged.judge_calls()
    del call['messages']
    assert call == {
        'model': 'judge-model',
        'response_format': m.Verdict,
        'temperature': 0,
        'max_tokens': 50,
        'reasoning_effort': 'max',
        'extra_body': {'chat_template_kwargs': {'enable_thinking': True}},
    }

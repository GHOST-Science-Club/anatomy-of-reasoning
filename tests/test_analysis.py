import json

import pytest

from analysis import __main__ as cli
from analysis import coverage
from analysis.episodes import blocks, load_models, model_name
from analysis.patterns import mutual_information, table3


@pytest.fixture(autouse=True)
def words_as_tokens(monkeypatch):
    monkeypatch.setattr(coverage, 'count_tokens', lambda text: len(text.split()))


def write(path, traces):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            'id': trace_id,
            'sentences': [{'index': i, 'text': t, 'label': lab} for i, (t, lab) in enumerate(s)],
        }
        for trace_id, s in traces
    ]
    path.write_text(
        ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8'
    )
    return path


def test_model_name_comes_from_file_or_run_folder():
    assert model_name('runs/bielik/labels.jsonl') == 'bielik'
    assert model_name('data/thinkarm_labels/gpt4o.jsonl') == 'gpt4o'


def test_blocks_merge_consecutive_repeats():
    assert blocks(['Read', 'Read', 'Plan', 'Read']) == ['Read', 'Plan', 'Read']
    assert blocks([]) == []


def test_load_keeps_unicode_line_separators_inside_text(tmp_path):
    path = write(tmp_path / 'm.jsonl', [('1', [('a\u2028b', 'Read')])])
    assert load_models([path])['m'] == [('1', [('a\u2028b', 'Read')])]


def test_load_rejects_unknown_labels_and_duplicate_models(tmp_path):
    with pytest.raises(ValueError, match='unknown label'):
        load_models([write(tmp_path / 'm.jsonl', [('1', [('x', 'Guess')])])])
    a = write(tmp_path / 'a/labels.jsonl', [('1', [('x', 'Read')])])
    b = write(tmp_path / 'b/a.jsonl', [('1', [('x', 'Read')])])
    with pytest.raises(ValueError, match='model name'):
        load_models([a, b])


def test_table2_shares_come_from_pooled_tokens_not_mean_of_shares(tmp_path):
    path = write(
        tmp_path / 'm.jsonl',
        [
            ('short', [('one', 'Read'), ('one', 'Implement')]),
            ('long', [('a b c d e f g h', 'Implement')]),
        ],
    )
    traces = coverage.per_trace(load_models([path]))
    assert list(traces['share_Read']) == [0.5, 0.0]
    row = coverage.table2(traces).loc['m']
    assert row['# Read'] == 0 and row['# Imp'] == 4 and row['Avg Tok'] == 5
    assert row['% Read'] == 10.0  # 0.5 / 5 tokens on average, not the mean share 25%
    assert row['% Imp'] == 90.0


def test_transitions_count_blocks_and_normalize_rows(tmp_path):
    path = write(
        tmp_path / 'm.jsonl',
        [
            ('1', [('x', 'Read'), ('x', 'Read'), ('x', 'Plan'), ('x', 'Implement')]),
            ('2', [('x', 'Read'), ('x', 'Implement')]),
        ],
    )
    traces = coverage.per_trace(load_models([path]))
    assert traces.loc[0, 'Read->Plan'] == 1 and 'Read->Read' not in traces
    matrix = coverage.transitions(traces, 'm')
    assert matrix.loc['Read', 'Plan'] == 0.5 and matrix.loc['Read', 'Implement'] == 0.5
    assert matrix.loc['Plan', 'Implement'] == 1.0
    assert matrix.loc['Verify'].sum() == 0


def test_mutual_information_bounds():
    assert mutual_information(10, 10, 0, 10) == pytest.approx(1.0)
    assert mutual_information(5, 10, 5, 10) == pytest.approx(0.0)


def test_table3_ranks_separating_ngrams_first():
    a = [('Explore', 'Monitor', 'Explore')] * 4
    b = [('Read', 'Implement')] * 4
    table = table3(a, b)
    assert list(table['rank']) == [1, 2, 3, 4]
    assert table.loc[0, 'mi'] == pytest.approx(1.0)
    assert set(table['pattern']) == {'Exp-Mon', 'Mon-Exp', 'Exp-Mon-Exp', 'Read-Imp'}
    row = table.set_index('pattern').loc['Read-Imp']
    assert row['share_reasoning'] == 0.0 and row['share_nonreasoning'] == 1.0


def test_cli_writes_files_and_lists_them(tmp_path, capsys):
    a = write(
        tmp_path / 'runs/r1/labels.jsonl',
        [(str(i), [('x', 'Explore'), ('y', 'Monitor')]) for i in range(3)],
    )
    b = write(
        tmp_path / 'nr.jsonl', [(str(i), [('x', 'Read'), ('y', 'Implement')]) for i in range(3)]
    )
    out = tmp_path / 'out'
    assert cli.main(['coverage', str(a), str(b), '--out', str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {
        'table2.csv',
        'per_trace.csv',
        'transitions_r1.csv',
        'transitions_nr.csv',
    }
    assert (
        cli.main(['patterns', '--reasoning', str(a), '--nonreasoning', str(b), '--out', str(out)])
        == 0
    )
    assert (out / 'table3.csv').read_text().startswith('rank,pattern,mi')
    printed = capsys.readouterr().out
    assert 'Saved:' in printed and str(out / 'table3.csv') in printed


def test_cli_reports_bad_input(tmp_path, capsys):
    missing = tmp_path / 'missing.jsonl'
    with pytest.raises(SystemExit) as exit_info:
        cli.main(['coverage', str(missing), '--out', str(tmp_path / 'out')])
    assert exit_info.value.code == 1
    assert 'error' in capsys.readouterr().err

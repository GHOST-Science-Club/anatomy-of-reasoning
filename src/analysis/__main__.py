"""Command-line entry point: `python -m analysis {coverage,patterns}`."""

import argparse
from pathlib import Path

import pandas as pd

from .coverage import per_trace, table2, transitions
from .episodes import load_models
from .patterns import sequences, table3


def build_parser():
    parser = argparse.ArgumentParser(prog='analysis')
    commands = parser.add_subparsers(dest='command', required=True)
    coverage = commands.add_parser('coverage', help='Table 2 and transition matrices')
    coverage.add_argument('files', nargs='+', help='labeled traces, one JSONL file per model')
    coverage.add_argument('--out', type=Path, default=Path('results/coverage'))
    patterns = commands.add_parser('patterns', help='Table 3: n-grams that separate two groups')
    patterns.add_argument('--reasoning', nargs='+', required=True, metavar='FILE')
    patterns.add_argument('--nonreasoning', nargs='+', required=True, metavar='FILE')
    patterns.add_argument('--top-k', type=int, default=10)
    patterns.add_argument('--out', type=Path, default=Path('results/patterns'))
    return parser


def save(table, path, saved, index=True):
    table.to_csv(path, index=index)
    saved.append(path)


def coverage(args):
    models = load_models(args.files)
    traces = per_trace(models)
    table = table2(traces)
    args.out.mkdir(parents=True, exist_ok=True)
    saved = []
    save(table, args.out / 'table2.csv', saved)
    save(traces, args.out / 'per_trace.csv', saved, index=False)
    for model in models:
        save(transitions(traces, model), args.out / f'transitions_{model}.csv', saved)
    print(table.to_string())
    return saved


def patterns(args):
    reasoning = sequences(load_models(args.reasoning))
    nonreasoning = sequences(load_models(args.nonreasoning))
    table = table3(reasoning, nonreasoning, top_k=args.top_k)
    args.out.mkdir(parents=True, exist_ok=True)
    saved = []
    save(table, args.out / 'table3.csv', saved, index=False)
    print(f'reasoning: {len(reasoning)} traces, nonreasoning: {len(nonreasoning)} traces')
    print(table.to_string(index=False))
    return saved


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        with pd.option_context('display.width', 250, 'display.max_columns', None):
            saved = coverage(args) if args.command == 'coverage' else patterns(args)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'error: {exc!r}\n')
    print('\nSaved:\n' + '\n'.join(f'  {path}' for path in saved))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""Convert ThinkARM raw traces and human labels into the JSONL formats used by `labeling`.

Writes `traces.jsonl` (labeling input) and `human.jsonl` (evaluation reference), or with
`--auto-labels` one `<model>.jsonl` of ThinkARM's automatic labels per model (analysis input).
"""

import argparse
import json
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def build_parser():
    parser = argparse.ArgumentParser(
        description='Convert ThinkARM reasoning traces and available human labels to JSONL'
    )
    parser.add_argument('models', nargs='+', help='source model names under ThinkARM/data/raw')
    parser.add_argument(
        '--out', type=Path, required=True, help='destination for traces.jsonl and human.jsonl'
    )
    parser.add_argument(
        '--limit', type=positive_int, help='maximum traces per model, after filtering'
    )
    parser.add_argument(
        '--human-only',
        action='store_true',
        help='export only human-annotated sentence prefixes for evaluation',
    )
    parser.add_argument(
        '--auto-labels',
        action='store_true',
        help='export the automatic labels of full traces (data/label) to <out>/<model>.jsonl',
    )
    return parser


def write_jsonl(path, rows):
    path.write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8'
    )


def export_auto_labels(models, out, limit):
    """Write `<out>/<model>.jsonl` with ThinkARM's automatic labels, in the `human.jsonl` format.

    Like the paper, unfinished traces of models with visible thinking (no thinking or no
    answer part) are skipped.
    """
    out.mkdir(parents=True, exist_ok=True)
    for model in models:
        files = sorted(
            Path(f'ThinkARM/data/label/{model}').glob('*.json'), key=lambda p: int(p.stem)
        )
        if not files:
            raise SystemExit(f'No automatic labels found for {model}')
        traces = [(f'{model}-{f.stem}', json.loads(f.read_text(encoding='utf-8'))) for f in files]
        types = [{s['sentence-type'] for s in sentences} for _, sentences in traces]
        thinks = any('think' in t for t in types)
        rows = [
            {
                'id': trace_id,
                'sentences': [
                    {'index': index, 'text': s['sentence'], 'label': s['sentence-category']}
                    for index, s in enumerate(sentences)
                ],
            }
            for (trace_id, sentences), t in zip(traces, types, strict=True)
            if not thinks or {'think', 'answer'} <= t
        ][:limit]
        write_jsonl(out / f'{model}.jsonl', rows)
        skipped = len(traces) - len(rows) if limit is None else 0
        note = f' (skipped {skipped} unfinished)' if skipped else ''
        print(f'Wrote {len(rows)} labeled traces to {out / f"{model}.jsonl"}{note}')


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.auto_labels:
        if args.human_only:
            parser.error('--auto-labels and --human-only cannot be combined')
        export_auto_labels(args.models, args.out, args.limit)
        return
    traces, human = [], []
    for model in args.models:
        raw = json.loads(Path(f'ThinkARM/data/raw/{model}.json').read_text(encoding='utf-8'))
        count = 0
        for number, row in enumerate(raw, 1):
            if args.limit is not None and count >= args.limit:
                break
            ground = Path(f'ThinkARM/data/ground_truth/{model}/{number}.json')
            if args.human_only and not ground.is_file():
                continue
            sentences = json.loads(ground.read_text(encoding='utf-8')) if ground.is_file() else None
            trace_id = f'{model}-{number}'
            trace = {'id': trace_id, 'problem': row['Instruction']}
            if args.human_only:
                trace['sentences'] = [s['sentence'] for s in sentences]
            else:
                trace['trace'] = row['Response']
            traces.append(trace)
            count += 1
            if sentences is not None:
                human.append(
                    {
                        'id': trace_id,
                        'sentences': [
                            {'index': index, 'text': s['sentence'], 'label': s['human_label']}
                            for index, s in enumerate(sentences)
                        ],
                    }
                )
        if args.human_only and not count:
            parser.error(f'No human labels found for {model}')
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / 'traces.jsonl', traces)
    write_jsonl(args.out / 'human.jsonl', human)
    print(f'Wrote {len(traces)} traces and {len(human)} human-labeled prefixes to {args.out}')


if __name__ == '__main__':
    main()

"""Load labeled traces (one JSONL file per model) and turn them into episode sequences."""

import json
from pathlib import Path

# Column order and abbreviations of Table 2 in the ThinkARM paper.
EPISODES = ['Read', 'Analyze', 'Plan', 'Implement', 'Explore', 'Verify', 'Answer', 'Monitor']
SHORT = dict(zip(EPISODES, ['Read', 'Ana', 'Plan', 'Imp', 'Exp', 'Ver', 'Ans', 'Mon'], strict=True))


def model_name(path):
    """`runs/bielik/labels.jsonl` -> `bielik`, `data/thinkarm_labels/gpt4o.jsonl` -> `gpt4o`."""
    path = Path(path)
    return path.parent.name if path.stem == 'labels' else path.stem


def load(path):
    """Return the traces of a file as `[(id, [(text, label), ...]), ...]`."""
    traces = []
    # Not str.splitlines(): it also splits at characters such as U+2028 inside sentence text.
    for line in Path(path).read_text(encoding='utf-8').split('\n'):
        if not line.strip():
            continue
        row = json.loads(line)
        sentences = [(s['text'], s['label']) for s in row['sentences']]
        for _, label in sentences:
            if label not in EPISODES:
                raise ValueError(f'{path}: unknown label {label!r} in trace {row["id"]!r}')
        traces.append((row['id'], sentences))
    return traces


def load_models(paths):
    """Return `{model: traces}` in the given order; model names must be unique."""
    models = {}
    for path in paths:
        name = model_name(path)
        if name in models:
            raise ValueError(f'Two input files give the model name {name!r}')
        models[name] = load(path)
    return models


def blocks(labels):
    """Merge consecutive repeats: Read, Read, Plan, Read -> Read, Plan, Read."""
    return [label for i, label in enumerate(labels) if i == 0 or label != labels[i - 1]]

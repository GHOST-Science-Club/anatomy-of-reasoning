"""Episode coverage (Table 2 of the ThinkARM paper) and block transition matrices."""

from collections import Counter

import pandas as pd
import tiktoken

from .episodes import EPISODES, SHORT, blocks

_encoding = None


def count_tokens(text):
    """Tokens of the GPT-4 tokenizer (cl100k_base), as the paper's analysis code counts them."""
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding('cl100k_base')
    return len(_encoding.encode(text))


def per_trace(models):
    """One row per trace: tokens and share of each episode, and block transition counts."""
    rows = []
    for model, traces in models.items():
        for trace_id, sentences in traces:
            tokens = Counter()
            for text, label in sentences:
                tokens[label] += count_tokens(text)
            total = sum(tokens.values())
            row = {'model': model, 'id': trace_id, 'tokens': total}
            row |= {f'tokens_{e}': tokens[e] for e in EPISODES}
            row |= {f'share_{e}': tokens[e] / total if total else 0.0 for e in EPISODES}
            sequence = blocks([label for _, label in sentences])
            moves = Counter(zip(sequence, sequence[1:], strict=False))
            row |= {f'{a}->{b}': moves[a, b] for a in EPISODES for b in EPISODES if a != b}
            rows.append(row)
    return pd.DataFrame(rows)


def table2(traces):
    """Per model: mean tokens of each episode and its share of all the model's tokens."""
    mean = traces.groupby('model', sort=False)[[f'tokens_{e}' for e in EPISODES]].mean()
    total = mean.sum(axis=1)
    table = pd.DataFrame(index=mean.index)
    for e in EPISODES:
        table[f'% {SHORT[e]}'] = (100 * mean[f'tokens_{e}'] / total).round(2)
    for e in EPISODES:
        table[f'# {SHORT[e]}'] = mean[f'tokens_{e}'].round().astype(int)
    table['Avg Tok'] = total.round().astype(int)
    return table


def transitions(traces, model):
    """P(next block | current block) for one model, from all its traces."""
    rows = traces[traces['model'] == model]
    counts = pd.DataFrame(0.0, index=EPISODES, columns=EPISODES)
    for a in EPISODES:
        for b in EPISODES:
            if a != b:
                counts.loc[a, b] = rows[f'{a}->{b}'].sum()
    totals = counts.sum(axis=1)
    return counts.div(totals.where(totals > 0, 1), axis=0).round(4)

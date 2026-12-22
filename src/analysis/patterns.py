"""Episode n-grams that best separate two groups of traces (Table 3 of the ThinkARM paper).

Adapted from `ThinkARM/analysis/episode_ngram_discriminate.py` (MIT License, Copyright (c)
2025 Fcr09): n-grams of 2-3 episode blocks seen at least twice in total, ranked by the mutual
information between the n-gram being present in a trace and the trace's group.
"""

from collections import Counter
import math

import pandas as pd

from .episodes import SHORT, blocks


def sequences(models):
    """One tuple of episode blocks per trace, over all given models."""
    return [
        tuple(blocks([label for _, label in sentences]))
        for traces in models.values()
        for _, sentences in traces
    ]


def ngrams(sequence, min_len, max_len):
    return [
        sequence[i : i + n]
        for n in range(min_len, max_len + 1)
        for i in range(len(sequence) - n + 1)
    ]


def mutual_information(present_a, size_a, present_b, size_b):
    """MI in bits between presence (yes/no) and group (a/b), from a 2x2 table of trace counts."""
    cells = [present_a, size_a - present_a, present_b, size_b - present_b]
    total = size_a + size_b
    rows = [present_a + present_b, total - present_a - present_b]  # present, absent
    groups = [size_a, size_b]
    mi = 0.0
    for k, count in enumerate(cells):
        if count:
            row, group = rows[k % 2], groups[k // 2]
            mi += count / total * math.log2(count * total / (row * group))
    return mi


def table3(
    group_a,
    group_b,
    names=('reasoning', 'nonreasoning'),
    top_k=10,
    min_len=2,
    max_len=3,
    min_count=2,
):
    """Top n-grams by MI, with the share of traces of each group that contain them."""
    counts = Counter()
    present = []
    for group in (group_a, group_b):
        seen = Counter()
        for sequence in group:
            grams = ngrams(sequence, min_len, max_len)
            counts.update(grams)
            seen.update(set(grams))
        present.append(seen)
    rows = []
    for gram, count in counts.items():
        if count < min_count:
            continue
        a, b = present[0][gram], present[1][gram]
        share_a, share_b = a / len(group_a), b / len(group_b)
        rows.append(
            {
                'pattern': '-'.join(SHORT[e] for e in gram),
                'mi': mutual_information(a, len(group_a), b, len(group_b)),
                f'share_{names[0]}': round(share_a, 4),
                f'share_{names[1]}': round(share_b, 4),
            }
        )
    if not rows:
        raise ValueError(f'No episode n-gram occurs at least {min_count} times')
    table = pd.DataFrame(rows).sort_values(['mi', 'pattern'], ascending=[False, True]).head(top_k)
    table['mi'] = table['mi'].round(4)
    table.insert(0, 'rank', range(1, len(table) + 1))
    return table.reset_index(drop=True)

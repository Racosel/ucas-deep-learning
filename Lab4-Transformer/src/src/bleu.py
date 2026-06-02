from __future__ import annotations

import math
from collections import Counter
from typing import Iterable, Sequence


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def corpus_bleu(
    references: Iterable[Sequence[str]],
    hypotheses: Iterable[Sequence[str]],
    max_n: int = 4,
    smooth: float = 1.0,
) -> float:
    """Compute BLEU-N on tokenized corpora and return a percentage score."""
    clipped = [0.0] * max_n
    totals = [0.0] * max_n
    ref_len = 0
    hyp_len = 0

    for ref, hyp in zip(references, hypotheses):
        ref = list(ref)
        hyp = list(hyp)
        ref_len += len(ref)
        hyp_len += len(hyp)
        for n in range(1, max_n + 1):
            ref_counts = _ngrams(ref, n)
            hyp_counts = _ngrams(hyp, n)
            totals[n - 1] += sum(hyp_counts.values())
            clipped[n - 1] += sum(min(count, ref_counts[gram]) for gram, count in hyp_counts.items())

    if hyp_len == 0:
        return 0.0

    precisions = [
        (clipped[i] + smooth) / (totals[i] + smooth)
        for i in range(max_n)
    ]
    brevity_penalty = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / max(hyp_len, 1))
    return 100.0 * brevity_penalty * math.exp(sum(math.log(p) for p in precisions) / max_n)


def read_tokenized(path: str) -> list[list[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip().split() for line in f if line.strip()]


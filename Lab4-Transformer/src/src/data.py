from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .vocab import Vocab


@dataclass
class ParallelExample:
    src: list[str]
    tgt: list[str]


def read_parallel(src_path: str | Path, tgt_path: str | Path) -> list[ParallelExample]:
    src_lines = Path(src_path).read_text(encoding="utf-8").splitlines()
    tgt_lines = Path(tgt_path).read_text(encoding="utf-8").splitlines()
    if len(src_lines) != len(tgt_lines):
        raise ValueError(f"parallel files have different lengths: {len(src_lines)} vs {len(tgt_lines)}")
    return [
        ParallelExample(s.strip().split(), t.strip().split())
        for s, t in zip(src_lines, tgt_lines)
        if s.strip() and t.strip()
    ]


def read_niutrans_paired(path: str | Path) -> list[ParallelExample]:
    """Read NiuTrans dev/reference files where non-empty lines alternate zh/en."""
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) % 2:
        raise ValueError(f"expected an even number of non-empty lines in {path}, got {len(lines)}")
    examples: list[ParallelExample] = []
    for i in range(0, len(lines), 2):
        examples.append(ParallelExample(lines[i].split(), lines[i + 1].split()))
    return examples


def filter_examples(
    examples: list[ParallelExample],
    max_examples: int | None = None,
    max_src_len: int | None = None,
    max_tgt_len: int | None = None,
) -> list[ParallelExample]:
    kept = []
    for ex in examples:
        if max_src_len is not None and len(ex.src) > max_src_len:
            continue
        if max_tgt_len is not None and len(ex.tgt) > max_tgt_len:
            continue
        kept.append(ex)
        if max_examples is not None and len(kept) >= max_examples:
            break
    return kept


def batch_iter(examples: list[ParallelExample], batch_size: int, shuffle: bool = False) -> Iterator[list[ParallelExample]]:
    order = list(range(len(examples)))
    if shuffle:
        import random

        random.shuffle(order)
    for i in range(0, len(order), batch_size):
        yield [examples[j] for j in order[i : i + batch_size]]


def make_batch(batch: list[ParallelExample], src_vocab: Vocab, tgt_vocab: Vocab, device: str = "cpu"):
    import torch

    src_ids = [src_vocab.encode(ex.src) for ex in batch]
    tgt_ids = [tgt_vocab.encode(ex.tgt, add_bos=True) for ex in batch]
    max_src = max(len(x) for x in src_ids)
    max_tgt = max(len(x) for x in tgt_ids)

    def pad(rows: list[list[int]], width: int, pad_id: int):
        return torch.tensor([r + [pad_id] * (width - len(r)) for r in rows], dtype=torch.long, device=device)

    return {
        "src": pad(src_ids, max_src, src_vocab.pad_id),
        "tgt_in": pad([x[:-1] for x in tgt_ids], max_tgt - 1, tgt_vocab.pad_id),
        "tgt_out": pad([x[1:] for x in tgt_ids], max_tgt - 1, tgt_vocab.pad_id),
    }

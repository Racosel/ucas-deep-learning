from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]


@dataclass
class Vocab:
    stoi: dict[str, int]
    itos: list[str]

    @classmethod
    def build(cls, lines: Iterable[Iterable[str]], min_freq: int = 1, max_size: int | None = None) -> "Vocab":
        counter: Counter[str] = Counter()
        for tokens in lines:
            counter.update(tokens)
        words = [w for w, c in counter.most_common() if c >= min_freq and w not in SPECIALS]
        if max_size is not None:
            words = words[: max(0, max_size - len(SPECIALS))]
        itos = SPECIALS + words
        return cls({w: i for i, w in enumerate(itos)}, itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS]

    @property
    def unk_id(self) -> int:
        return self.stoi[UNK]

    def encode(self, tokens: Iterable[str], add_bos: bool = False, add_eos: bool = True) -> list[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in tokens]
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int]) -> list[str]:
        words: list[str] = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id):
                continue
            words.append(self.itos[idx] if 0 <= idx < len(self.itos) else UNK)
        return words


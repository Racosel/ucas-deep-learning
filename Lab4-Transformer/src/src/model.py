from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerNMT(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        src_pad_id: int,
        tgt_pad_id: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=src_pad_id)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=tgt_pad_id)
        self.pos = PositionalEncoding(d_model, dropout)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        self.scale = math.sqrt(d_model)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        src_mask = src.eq(self.src_pad_id)
        tgt_pad_mask = tgt_in.eq(self.tgt_pad_id)
        causal = torch.triu(
            torch.ones(tgt_in.size(1), tgt_in.size(1), dtype=torch.bool, device=tgt_in.device),
            diagonal=1,
        )
        src_emb = self.pos(self.src_embed(src) * self.scale)
        tgt_emb = self.pos(self.tgt_embed(tgt_in) * self.scale)
        out = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=causal,
            src_key_padding_mask=src_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_mask,
        )
        return self.generator(out)

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, bos_id: int, eos_id: int, max_len: int = 80) -> torch.Tensor:
        self.eval()
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        for _ in range(max_len - 1):
            next_token = self(src, ys)[:, -1].argmax(dim=-1, keepdim=True)
            ys = torch.cat([ys, next_token], dim=1)
            if bool((next_token == eos_id).all()):
                break
        return ys

    @torch.no_grad()
    def beam_decode(
        self,
        src: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 80,
        beam_size: int = 5,
        len_penalty: float = 0.6,
    ) -> torch.Tensor:
        if src.size(0) != 1:
            raise ValueError("beam_decode expects a batch size of 1")
        if beam_size <= 1:
            return self.greedy_decode(src, bos_id, eos_id, max_len=max_len)

        self.eval()
        beams: list[tuple[list[int], float, bool]] = [([bos_id], 0.0, False)]
        for _ in range(max_len - 1):
            candidates: list[tuple[list[int], float, bool]] = []
            for ids, score, ended in beams:
                if ended:
                    candidates.append((ids, score, True))
                    continue
                tgt = torch.tensor([ids], dtype=torch.long, device=src.device)
                log_probs = F.log_softmax(self(src, tgt)[0, -1], dim=-1)
                values, indices = torch.topk(log_probs, beam_size)
                for value, idx in zip(values.tolist(), indices.tolist()):
                    candidates.append((ids + [idx], score + value, idx == eos_id))

            def rank(item: tuple[list[int], float, bool]) -> float:
                ids, score, _ = item
                penalty = ((5 + len(ids)) / 6) ** len_penalty
                return score / penalty

            beams = sorted(candidates, key=rank, reverse=True)[:beam_size]
            if all(ended for _, _, ended in beams):
                break

        best = max(beams, key=lambda item: item[1] / (((5 + len(item[0])) / 6) ** len_penalty))
        return torch.tensor([best[0]], dtype=torch.long, device=src.device)

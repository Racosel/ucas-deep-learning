from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.bleu import corpus_bleu
from src.data import batch_iter, filter_examples, make_batch, read_niutrans_paired, read_parallel
from src.train_utils import resolve_device
from src.vocab import Vocab


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Transformer NMT model.")
    parser.add_argument("--train-src", default="data/niutrans_sample/TM-training-set/chinese.txt")
    parser.add_argument("--train-tgt", default="data/niutrans_sample/TM-training-set/english.txt")
    parser.add_argument("--dev-paired", default="data/niutrans_sample/Dev-set/Niu.dev.txt")
    parser.add_argument("--dev-src", default=None)
    parser.add_argument("--dev-tgt", default=None)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-dev", type=int, default=None)
    parser.add_argument("--max-src-len", type=int, default=80)
    parser.add_argument("--max-tgt-len", type=int, default=90)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--max-vocab", type=int, default=50000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="runs/nmt.pt")
    parser.add_argument("--best-out", default=None)
    args = parser.parse_args()

    import torch
    from torch import nn

    from src.model import TransformerNMT

    device = resolve_device(args.device)
    print(f"device={device}")

    train_data = filter_examples(
        read_parallel(args.train_src, args.train_tgt),
        max_examples=args.max_train,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
    )
    if args.dev_src and args.dev_tgt:
        dev_data = read_parallel(args.dev_src, args.dev_tgt)
    else:
        dev_data = read_niutrans_paired(args.dev_paired)
    dev_data = filter_examples(
        dev_data,
        max_examples=args.max_dev,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
    )
    src_vocab = Vocab.build((ex.src for ex in train_data), min_freq=args.min_freq, max_size=args.max_vocab)
    tgt_vocab = Vocab.build((ex.tgt for ex in train_data), min_freq=args.min_freq, max_size=args.max_vocab)
    print(f"train_examples={len(train_data)} dev_examples={len(dev_data)}")
    print(f"src_vocab={len(src_vocab.itos)} tgt_vocab={len(tgt_vocab.itos)}")

    model = TransformerNMT(len(src_vocab.itos), len(tgt_vocab.itos), src_vocab.pad_id, tgt_vocab.pad_id).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_id, label_smoothing=args.label_smoothing)
    best_bleu = -1.0
    out = Path(args.out)
    best_out = Path(args.best_out) if args.best_out else out.with_name(f"{out.stem}.best{out.suffix}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        steps = 0
        for batch in batch_iter(train_data, args.batch_size, shuffle=True):
            tensors = make_batch(batch, src_vocab, tgt_vocab, str(device))
            logits = model(tensors["src"], tensors["tgt_in"])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), tensors["tgt_out"].reshape(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach())
            steps += 1

        refs, hyps = evaluate(model, dev_data, src_vocab, tgt_vocab, str(device))
        bleu = corpus_bleu(refs, hyps)
        print(f"epoch={epoch} loss={total / max(steps, 1):.4f} dev_bleu4={bleu:.2f}")
        if bleu > best_bleu:
            best_bleu = bleu
            save_checkpoint(best_out, model, src_vocab, tgt_vocab, best_bleu, epoch)
            print(f"saved_best={best_out} best_dev_bleu4={best_bleu:.2f}")

    save_checkpoint(out, model, src_vocab, tgt_vocab, best_bleu, args.epochs)


def save_checkpoint(out: Path, model, src_vocab, tgt_vocab, best_bleu: float, epoch: int) -> None:
    import torch

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "src_vocab": src_vocab.__dict__,
            "tgt_vocab": tgt_vocab.__dict__,
            "best_dev_bleu4": best_bleu,
            "epoch": epoch,
        },
        out,
    )
    Path(out.with_suffix(".meta.json")).write_text(
        json.dumps(
            {
                "src_vocab_size": len(src_vocab.itos),
                "tgt_vocab_size": len(tgt_vocab.itos),
                "best_dev_bleu4": best_bleu,
                "epoch": epoch,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def evaluate(model, dev_data, src_vocab, tgt_vocab, device):
    import torch

    refs = []
    hyps = []
    for ex in dev_data:
        src = torch.tensor([src_vocab.encode(ex.src)], dtype=torch.long, device=device)
        pred = model.greedy_decode(src, tgt_vocab.bos_id, tgt_vocab.eos_id)[0].tolist()
        refs.append(ex.tgt)
        hyps.append(tgt_vocab.decode(pred))
    return refs, hyps


if __name__ == "__main__":
    main()

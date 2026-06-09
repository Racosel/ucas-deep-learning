from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate tokenized Chinese sentences.")
    parser.add_argument("--checkpoint", default="runs/nmt.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=90)
    parser.add_argument("--len-penalty", type=float, default=0.6)
    parser.add_argument("sentence", nargs="+", help="Tokenized source sentence, e.g. '我 喜欢 学习'")
    args = parser.parse_args()

    import torch

    from src.train_utils import decode_ids, load_checkpoint, model_device

    model, src_vocab, tgt_vocab = load_checkpoint(args.checkpoint, args.device)

    src = torch.tensor([src_vocab.encode(args.sentence)], dtype=torch.long, device=model_device(model))
    ids = decode_ids(
        model,
        src,
        tgt_vocab,
        beam_size=args.beam_size,
        max_len=args.max_len,
        len_penalty=args.len_penalty,
    )
    print(" ".join(tgt_vocab.decode(ids)))


if __name__ == "__main__":
    main()

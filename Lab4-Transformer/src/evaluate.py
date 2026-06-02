from __future__ import annotations

import argparse

from src.bleu import corpus_bleu
from src.data import filter_examples, read_niutrans_paired
from src.train_utils import load_checkpoint, translate_examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on NiuTrans paired reference data.")
    parser.add_argument("--checkpoint", default="runs/nmt.pt")
    parser.add_argument("--paired", default="data/niutrans_sample/Reference-for-evaluation/Niu.test.reference")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=90)
    parser.add_argument("--len-penalty", type=float, default=0.6)
    args = parser.parse_args()

    model, src_vocab, tgt_vocab = load_checkpoint(args.checkpoint, args.device)
    examples = filter_examples(read_niutrans_paired(args.paired), max_examples=args.max_examples)
    refs, hyps = translate_examples(
        model,
        examples,
        src_vocab,
        tgt_vocab,
        args.device,
        beam_size=args.beam_size,
        max_len=args.max_len,
        len_penalty=args.len_penalty,
    )
    print(f"bleu4={corpus_bleu(refs, hyps):.2f} examples={len(examples)}")


if __name__ == "__main__":
    main()

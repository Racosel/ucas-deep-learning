from __future__ import annotations


def resolve_device(requested: str):
    import torch

    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"requested device '{requested}' is unavailable. "
            "Install/enable the NVIDIA driver and a CUDA-enabled PyTorch build, "
            "or use --device auto/--device cpu."
        )
    return torch.device(requested)


def load_checkpoint(path: str, device: str):
    import torch

    from .model import TransformerNMT
    from .vocab import Vocab

    device_obj = resolve_device(device)
    ckpt = torch.load(path, map_location=device_obj)
    src_vocab = Vocab(**ckpt["src_vocab"])
    tgt_vocab = Vocab(**ckpt["tgt_vocab"])
    model = TransformerNMT(len(src_vocab.itos), len(tgt_vocab.itos), src_vocab.pad_id, tgt_vocab.pad_id).to(device_obj)
    model.load_state_dict(ckpt["model"])
    return model, src_vocab, tgt_vocab


def model_device(model):
    return next(model.parameters()).device


def decode_ids(
    model,
    src,
    tgt_vocab,
    beam_size: int = 1,
    max_len: int = 80,
    len_penalty: float = 0.6,
):
    if beam_size > 1:
        return model.beam_decode(
            src,
            tgt_vocab.bos_id,
            tgt_vocab.eos_id,
            max_len=max_len,
            beam_size=beam_size,
            len_penalty=len_penalty,
        )[0].tolist()
    return model.greedy_decode(src, tgt_vocab.bos_id, tgt_vocab.eos_id, max_len=max_len)[0].tolist()


def translate_examples(
    model,
    examples,
    src_vocab,
    tgt_vocab,
    device=None,
    beam_size: int = 1,
    max_len: int = 80,
    len_penalty: float = 0.6,
):
    import torch

    device = model_device(model) if device is None else resolve_device(str(device))
    refs = []
    hyps = []
    for ex in examples:
        src = torch.tensor([src_vocab.encode(ex.src)], dtype=torch.long, device=device)
        pred = decode_ids(model, src, tgt_vocab, beam_size=beam_size, max_len=max_len, len_penalty=len_penalty)
        refs.append(ex.tgt)
        hyps.append(tgt_vocab.decode(pred))
    return refs, hyps

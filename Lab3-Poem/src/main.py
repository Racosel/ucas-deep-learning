from __future__ import annotations

import argparse
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

try:
    import numpy as np
    NUMPY_IMPORT_ERROR = None
except Exception as exc:
    np = None
    NUMPY_IMPORT_ERROR = exc

try:
    import torch
    import torch.nn as nn
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import DataLoader, Dataset
    TORCH_IMPORT_ERROR = None
except Exception as exc:
    torch = None
    nn = None
    pad_sequence = None
    DataLoader = None
    Dataset = object
    TORCH_IMPORT_ERROR = exc


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "tang.npz"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
SPECIAL_TOKENS = {"<START>", "<EOP>", "</s>"}
SENTENCE_BREAKS = {"，", "。", "！", "？"}


@dataclass
class ModelConfig:
    vocab_size: int
    pad_idx: int
    embed_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.3


def ensure_numpy_available() -> None:
    if np is None:
        raise RuntimeError(f"numpy import failed: {NUMPY_IMPORT_ERROR}")


def ensure_torch_available() -> None:
    if torch is None:
        raise RuntimeError(f"torch import failed: {TORCH_IMPORT_ERROR}")


def load_poetry_assets(data_path: Path) -> tuple["np.ndarray", dict[int, str], dict[str, int]]:
    ensure_numpy_available()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    bundle = np.load(data_path, allow_pickle=True)
    data = bundle["data"]
    ix2word = {int(k): str(v) for k, v in bundle["ix2word"].item().items()}
    word2ix = {str(k): int(v) for k, v in bundle["word2ix"].item().items()}

    for token in ("<START>", "<EOP>", "</s>"):
        if token not in word2ix:
            raise KeyError(f"Required token missing from dataset: {token}")
    return data, ix2word, word2ix


def trim_padding(row: "np.ndarray", pad_idx: int) -> list[int]:
    tokens = [int(token) for token in row.tolist()]
    left = 0
    right = len(tokens)

    while left < right and tokens[left] == pad_idx:
        left += 1
    while right > left and tokens[right - 1] == pad_idx:
        right -= 1

    return tokens[left:right]


if torch is not None:
    class PoetryDataset(Dataset):
        def __init__(self, data: "np.ndarray", pad_idx: int) -> None:
            self.samples: list[tuple[list[int], list[int]]] = []
            for row in data:
                sequence = trim_padding(row, pad_idx)
                if len(sequence) < 2:
                    continue
                self.samples.append((sequence[:-1], sequence[1:]))

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
            return self.samples[index]


    class PoetryModel(nn.Module):
        def __init__(self, config: ModelConfig) -> None:
            super().__init__()
            recurrent_dropout = config.dropout if config.num_layers > 1 else 0.0
            self.embedding = nn.Embedding(
                config.vocab_size,
                config.embed_dim,
                padding_idx=config.pad_idx,
            )
            self.dropout = nn.Dropout(config.dropout)
            self.lstm = nn.LSTM(
                input_size=config.embed_dim,
                hidden_size=config.hidden_dim,
                num_layers=config.num_layers,
                dropout=recurrent_dropout,
                batch_first=True,
            )
            self.output = nn.Linear(config.hidden_dim, config.vocab_size)

        def forward(
            self,
            inputs: "torch.Tensor",
            hidden: tuple["torch.Tensor", "torch.Tensor"] | None = None,
        ) -> tuple["torch.Tensor", tuple["torch.Tensor", "torch.Tensor"]]:
            embeddings = self.dropout(self.embedding(inputs))
            features, hidden = self.lstm(embeddings, hidden)
            logits = self.output(self.dropout(features))
            return logits, hidden


def make_collate_fn(pad_idx: int):
    ensure_torch_available()

    def collate(batch: list[tuple[list[int], list[int]]]) -> tuple["torch.Tensor", "torch.Tensor"]:
        inputs = [torch.tensor(item[0], dtype=torch.long) for item in batch]
        targets = [torch.tensor(item[1], dtype=torch.long) for item in batch]
        padded_inputs = pad_sequence(inputs, batch_first=True, padding_value=pad_idx)
        padded_targets = pad_sequence(targets, batch_first=True, padding_value=pad_idx)
        return padded_inputs, padded_targets

    return collate


def set_seed(seed: int) -> None:
    random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> "torch.device":
    ensure_torch_available()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    return torch.device(requested)


def unknown_characters(text: str, word2ix: dict[str, int]) -> list[str]:
    return sorted({char for char in text if char not in word2ix})


def ensure_known_text(text: str, word2ix: dict[str, int], label: str) -> None:
    unknown = unknown_characters(text, word2ix)
    if unknown:
        joined = "".join(unknown)
        raise ValueError(f"{label} contains characters not in the vocabulary: {joined}")


def sample_next_token(
    logits: "torch.Tensor",
    temperature: float,
    top_k: int,
    blocked_ids: Iterable[int],
    eop_idx: int,
    allow_eop: bool,
) -> int:
    ensure_torch_available()
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0.")

    logits = logits.detach().clone()
    for token_id in blocked_ids:
        logits[token_id] = -torch.inf
    if not allow_eop:
        logits[eop_idx] = -torch.inf

    if not torch.isfinite(logits).any():
        return eop_idx

    logits = logits / temperature

    if 0 < top_k < logits.numel():
        values, indices = torch.topk(logits, k=top_k)
        probabilities = torch.softmax(values, dim=-1)
        choice = torch.multinomial(probabilities, num_samples=1).item()
        return indices[choice].item()

    probabilities = torch.softmax(logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1).item()


def model_step(
    model: "PoetryModel",
    token_id: int,
    hidden: tuple["torch.Tensor", "torch.Tensor"] | None,
    device: "torch.device",
) -> tuple["torch.Tensor", tuple["torch.Tensor", "torch.Tensor"]]:
    ensure_torch_available()
    token = torch.tensor([[token_id]], dtype=torch.long, device=device)
    logits, hidden = model(token, hidden)
    return logits[0, -1], hidden


def generate_text(
    model: "PoetryModel",
    prefix: str,
    ix2word: dict[int, str],
    word2ix: dict[str, int],
    device: "torch.device",
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    ensure_torch_available()
    ensure_known_text(prefix, word2ix, "start text")

    model_was_training = model.training
    model.eval()

    start_idx = word2ix["<START>"]
    eop_idx = word2ix["<EOP>"]
    pad_idx = word2ix["</s>"]
    blocked_ids = {start_idx, pad_idx}

    current_token = start_idx
    hidden = None
    results = list(prefix)

    with torch.no_grad():
        for char in prefix:
            _, hidden = model_step(model, current_token, hidden, device)
            current_token = word2ix[char]

        for generated_count in range(max_new_tokens):
            logits, hidden = model_step(model, current_token, hidden, device)
            next_token = sample_next_token(
                logits=logits,
                temperature=temperature,
                top_k=top_k,
                blocked_ids=blocked_ids,
                eop_idx=eop_idx,
                allow_eop=generated_count >= min_new_tokens,
            )
            if next_token == eop_idx:
                break
            results.append(ix2word[next_token])
            current_token = next_token

    if model_was_training:
        model.train()
    return "".join(results)


def generate_acrostic(
    model: "PoetryModel",
    head: str,
    ix2word: dict[int, str],
    word2ix: dict[str, int],
    device: "torch.device",
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    ensure_torch_available()
    ensure_known_text(head, word2ix, "acrostic head")

    model_was_training = model.training
    model.eval()

    start_idx = word2ix["<START>"]
    eop_idx = word2ix["<EOP>"]
    pad_idx = word2ix["</s>"]
    blocked_ids = {start_idx, pad_idx}

    current_token = start_idx
    hidden = None
    results: list[str] = []
    head_chars = list(head)
    head_index = 0

    with torch.no_grad():
        for generated_count in range(max_new_tokens):
            logits, hidden = model_step(model, current_token, hidden, device)
            should_force_head = (not results or results[-1] in SENTENCE_BREAKS) and head_index < len(head_chars)

            if should_force_head:
                next_char = head_chars[head_index]
                next_token = word2ix[next_char]
                head_index += 1
            else:
                allow_eop = head_index >= len(head_chars) and generated_count >= min_new_tokens
                next_token = sample_next_token(
                    logits=logits,
                    temperature=temperature,
                    top_k=top_k,
                    blocked_ids=blocked_ids,
                    eop_idx=eop_idx,
                    allow_eop=allow_eop,
                )

            if next_token == eop_idx:
                break

            next_char = ix2word[next_token]
            results.append(next_char)
            current_token = next_token

    if model_was_training:
        model.train()
    return "".join(results)


def save_checkpoint(
    checkpoint_path: Path,
    model: "PoetryModel",
    config: ModelConfig,
    epoch: int,
    average_loss: float,
) -> None:
    ensure_torch_available()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": asdict(config),
            "epoch": epoch,
            "average_loss": average_loss,
        },
        checkpoint_path,
    )


def load_checkpoint(checkpoint_path: Path, device: "torch.device") -> dict:
    ensure_torch_available()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def load_model_from_checkpoint(checkpoint_path: Path, device: "torch.device") -> tuple["PoetryModel", ModelConfig, dict]:
    ensure_torch_available()
    checkpoint = load_checkpoint(checkpoint_path, device)
    config = ModelConfig(**checkpoint["config"])
    model = PoetryModel(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, config, checkpoint


def command_check_env(args: argparse.Namespace) -> int:
    print(f"Python: {sys.version.split()[0]}")

    if np is None:
        print(f"numpy: missing ({NUMPY_IMPORT_ERROR})")
    else:
        print(f"numpy: {np.__version__}")

    if torch is None:
        print(f"torch: missing ({TORCH_IMPORT_ERROR})")
    else:
        print(f"torch: {torch.__version__}")
        print(f"cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda device: {torch.cuda.get_device_name(0)}")

    if not args.data.exists():
        print(f"dataset: missing ({args.data})")
        return 1

    try:
        data, _, word2ix = load_poetry_assets(args.data)
        print(f"dataset: ok ({args.data})")
        print(f"data shape: {tuple(data.shape)}")
        print(f"vocab size: {len(word2ix)}")
    except Exception as exc:
        print(f"dataset: failed ({exc})")
        return 1

    if torch is None:
        print("forward check: skipped because torch is not installed")
        return 1

    try:
        pad_idx = word2ix["</s>"]
        config = ModelConfig(vocab_size=len(word2ix), pad_idx=pad_idx)
        device = resolve_device(args.device)
        model = PoetryModel(config).to(device)
        dataset = PoetryDataset(data[:4], pad_idx)
        inputs, _ = make_collate_fn(pad_idx)([dataset[index] for index in range(min(2, len(dataset)))])
        logits, _ = model(inputs.to(device))
        print(f"forward check: ok (input={tuple(inputs.shape)}, logits={tuple(logits.shape)}, device={device})")
        return 0
    except Exception as exc:
        print(f"forward check: failed ({exc})")
        return 1


def command_train(args: argparse.Namespace) -> int:
    ensure_numpy_available()
    ensure_torch_available()

    set_seed(args.seed)
    device = resolve_device(args.device)
    data, ix2word, word2ix = load_poetry_assets(args.data)

    pad_idx = word2ix["</s>"]
    dataset = PoetryDataset(data, pad_idx)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=make_collate_fn(pad_idx),
    )

    config = ModelConfig(
        vocab_size=len(word2ix),
        pad_idx=pad_idx,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    model = PoetryModel(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)

    print(f"device: {device}")
    print(f"samples: {len(dataset)}")
    print(f"checkpoints: {args.checkpoint_dir}")

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        batch_count = 0

        for batch_index, (inputs, targets) in enumerate(dataloader, start=1):
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            batch_count += 1

            if args.max_batches is not None and batch_index >= args.max_batches:
                break

        average_loss = running_loss / max(batch_count, 1)
        last_checkpoint = args.checkpoint_dir / "last.pt"
        best_checkpoint = args.checkpoint_dir / "best.pt"
        save_checkpoint(last_checkpoint, model, config, epoch, average_loss)
        if average_loss < best_loss:
            best_loss = average_loss
            save_checkpoint(best_checkpoint, model, config, epoch, average_loss)

        sample = generate_text(
            model=model,
            prefix=args.sample_start,
            ix2word=ix2word,
            word2ix=word2ix,
            device=device,
            max_new_tokens=args.sample_new_tokens,
            min_new_tokens=args.min_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(f"[Epoch {epoch}/{args.epochs}] loss={average_loss:.4f} sample={sample}")

    return 0


def command_generate(args: argparse.Namespace) -> int:
    ensure_numpy_available()
    ensure_torch_available()

    device = resolve_device(args.device)
    _, ix2word, word2ix = load_poetry_assets(args.data)
    model, config, checkpoint = load_model_from_checkpoint(args.checkpoint, device)

    if config.vocab_size != len(word2ix):
        raise RuntimeError("Checkpoint vocabulary size does not match tang.npz.")

    output = generate_text(
        model=model,
        prefix=args.start,
        ix2word=ix2word,
        word2ix=word2ix,
        device=device,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(f"loaded epoch: {checkpoint.get('epoch', 'unknown')}")
    print(output)
    return 0


def command_acrostic(args: argparse.Namespace) -> int:
    ensure_numpy_available()
    ensure_torch_available()

    device = resolve_device(args.device)
    _, ix2word, word2ix = load_poetry_assets(args.data)
    model, config, checkpoint = load_model_from_checkpoint(args.checkpoint, device)

    if config.vocab_size != len(word2ix):
        raise RuntimeError("Checkpoint vocabulary size does not match tang.npz.")

    output = generate_acrostic(
        model=model,
        head=args.head,
        ix2word=ix2word,
        word2ix=word2ix,
        device=device,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(f"loaded epoch: {checkpoint.get('epoch', 'unknown')}")
    print(output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Lab3 automatic Chinese poem generation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser("check-env", help="check local runtime environment")
    check_parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    check_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    check_parser.set_defaults(func=command_check_env)

    train_parser = subparsers.add_parser("train", help="train the poem model")
    train_parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    train_parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    train_parser.add_argument("--epochs", type=int, default=10)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--num-workers", type=int, default=0)
    train_parser.add_argument("--lr", type=float, default=1e-3)
    train_parser.add_argument("--embed-dim", type=int, default=128)
    train_parser.add_argument("--hidden-dim", type=int, default=256)
    train_parser.add_argument("--num-layers", type=int, default=2)
    train_parser.add_argument("--dropout", type=float, default=0.3)
    train_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--max-batches", type=int, default=None)
    train_parser.add_argument("--sample-start", default="湖光秋月两相和")
    train_parser.add_argument("--sample-new-tokens", type=int, default=40)
    train_parser.add_argument("--min-new-tokens", type=int, default=8)
    train_parser.add_argument("--temperature", type=float, default=0.8)
    train_parser.add_argument("--top-k", type=int, default=8)
    train_parser.set_defaults(func=command_train)

    generate_parser = subparsers.add_parser("generate", help="continue a poem from a given prefix")
    generate_parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    generate_parser.add_argument("--checkpoint", type=Path, required=True)
    generate_parser.add_argument("--start", required=True)
    generate_parser.add_argument("--max-new-tokens", type=int, default=60)
    generate_parser.add_argument("--min-new-tokens", type=int, default=8)
    generate_parser.add_argument("--temperature", type=float, default=0.8)
    generate_parser.add_argument("--top-k", type=int, default=8)
    generate_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    generate_parser.set_defaults(func=command_generate)

    acrostic_parser = subparsers.add_parser("acrostic", help="generate an acrostic poem")
    acrostic_parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    acrostic_parser.add_argument("--checkpoint", type=Path, required=True)
    acrostic_parser.add_argument("--head", required=True)
    acrostic_parser.add_argument("--max-new-tokens", type=int, default=80)
    acrostic_parser.add_argument("--min-new-tokens", type=int, default=8)
    acrostic_parser.add_argument("--temperature", type=float, default=0.8)
    acrostic_parser.add_argument("--top-k", type=int, default=8)
    acrostic_parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    acrostic_parser.set_defaults(func=command_acrostic)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

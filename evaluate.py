
import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from tokenizer import NOVATokenizer
from transformer import NOVAZero, NOVAConfig


def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    config = NOVAConfig(**checkpoint["config"])
    model = NOVAZero(config).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, config


def load_dataset(path, tokenizer):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError("Dataset is empty.")

    # Check for unknown characters
    unknown_chars = sorted({
        char for char in text
        if char not in tokenizer.vocab
    })

    if unknown_chars:
        preview = "".join(unknown_chars[:20])
        raise ValueError(
            f"Dataset contains characters missing from tokenizer: {preview!r}. "
            "Use the same vocabulary that was used during training."
        )

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    if len(token_ids) < 2:
        raise ValueError("Dataset needs at least 2 tokens.")

    return token_ids


def create_batches(token_ids, seq_len, batch_size, device):
    samples = []

    # Next-token prediction windows
    for start in range(0, len(token_ids) - 1, seq_len):
        x = token_ids[start:start + seq_len]
        y = token_ids[start + 1:start + seq_len + 1]

        if len(x) != len(y) or len(x) == 0:
            continue

        samples.append((x, y))

    if not samples:
        raise ValueError("Not enough tokens to create evaluation batches.")

    # Pad final short sequences
    pad_id = 0
    inputs = []
    targets = []

    for x, y in samples:
        padding = seq_len - len(x)

        inputs.append(x + [pad_id] * padding)
        targets.append(y + [-100] * padding)

    x_tensor = torch.tensor(inputs, dtype=torch.long)
    y_tensor = torch.tensor(targets, dtype=torch.long)

    dataset = TensorDataset(x_tensor, y_tensor)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False
    )


@torch.no_grad()
def evaluate(model, loader, device):
    total_loss = 0.0
    total_tokens = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        logits, loss = model(inputs, targets)

        valid_tokens = (targets != -100).sum().item()

        if valid_tokens == 0:
            continue

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No valid evaluation tokens.")

    average_loss = total_loss / total_tokens

    # Prevent exponential overflow
    perplexity = math.exp(min(average_loss, 20))

    return average_loss, perplexity


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate NOVA ZERO"
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best.pt"
    )

    parser.add_argument(
        "--tokenizer",
        default="nova_vocab.json"
    )

    parser.add_argument(
        "--dataset",
        default="dataset/validation.txt"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nNOVA ZERO Evaluation")
    print("=" * 40)
    print("Device:", device)

    tokenizer = NOVATokenizer()
    tokenizer.load(args.tokenizer)

    model, config = load_model(
        args.checkpoint,
        device
    )

    if len(tokenizer.vocab) != config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary size does not match model configuration."
        )

    token_ids = load_dataset(
        args.dataset,
        tokenizer
    )

    loader = create_batches(
        token_ids,
        config.max_seq_len,
        args.batch_size,
        device
    )

    loss, perplexity = evaluate(
        model,
        loader,
        device
    )

    print("\nEvaluation Results")
    print("-" * 40)
    print(f"Tokens evaluated : {sum(len(x) for x, _ in loader.dataset)}")
    print(f"Validation Loss  : {loss:.4f}")
    print(f"Perplexity       : {perplexity:.4f}")
    print("-" * 40)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()

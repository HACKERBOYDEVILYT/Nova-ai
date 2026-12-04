
import argparse
from pathlib import Path

from tokenizer import NOVATokenizer


def load_training_text(dataset_path):
    path = Path(dataset_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {path}"
        )

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError("Training dataset is empty.")

    return text


def build_tokenizer(dataset_path, output_path):
    print("\nNOVA ZERO TOKENIZER BUILDER")
    print("=" * 45)

    text = load_training_text(dataset_path)

    print("Dataset characters:", len(text))

    # Split into documents for tokenizer training
    documents = [
        document.strip()
        for document in text.split("\n\n")
        if document.strip()
    ]

    tokenizer = NOVATokenizer()

    # Build vocabulary from training data only
    tokenizer.train(documents)

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer.save(str(output_path))

    print("\nTOKENIZER SUMMARY")
    print("-" * 45)
    print("Documents:", len(documents))
    print("Vocabulary size:", len(tokenizer.vocab))
    print("Special tokens:", tokenizer.special_tokens)
    print("Saved to:", output_path)

    # Test encoding and decoding
    sample = "আমি NOVA ZERO তৈরি করছি।"

    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    print("\nTEST")
    print("Original:", sample)
    print("Token IDs:", encoded)
    print("Decoded:", decoded)

    if sample != decoded:
        print("Warning: Some characters may be missing from vocabulary.")
    else:
        print("Tokenizer test passed.")

    return tokenizer


def main():
    parser = argparse.ArgumentParser(
        description="Build NOVA ZERO tokenizer"
    )

    parser.add_argument(
        "--dataset",
        default="dataset/training.txt"
    )

    parser.add_argument(
        "--output",
        default="nova_vocab.json"
    )

    args = parser.parse_args()

    build_tokenizer(
        args.dataset,
        args.output
    )


if __name__ == "__main__":
    main()

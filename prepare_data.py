
import argparse
import hashlib
import random
import re
import unicodedata
from pathlib import Path


def normalize_text(text):
    # Unicode normalization
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove null characters and unwanted control characters
    text = "".join(
        char for char in text
        if char == "\n" or char == "\t" or not unicodedata.category(char).startswith("C")
    )

    # Remove trailing spaces from lines
    lines = [line.strip() for line in text.split("\n")]

    # Collapse excessive blank lines
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def content_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_raw_files(input_dir):
    input_path = Path(input_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input directory not found: {input_path}"
        )

    files = sorted(input_path.rglob("*.txt"))

    if not files:
        raise ValueError(
            "No .txt files found in the input directory."
        )

    documents = []

    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8")
            text = normalize_text(text)

            if len(text) < 20:
                continue

            documents.append(text)

            print(f"Loaded: {file_path}")

        except UnicodeDecodeError:
            print(f"Skipped invalid UTF-8 file: {file_path}")

    return documents


def remove_duplicates(documents):
    unique_documents = []
    seen_hashes = set()

    for document in documents:
        document_hash = content_hash(document)

        if document_hash in seen_hashes:
            continue

        seen_hashes.add(document_hash)
        unique_documents.append(document)

    return unique_documents


def split_dataset(
    documents,
    train_ratio=0.90,
    validation_ratio=0.05,
    seed=42
):
    if train_ratio <= 0 or validation_ratio < 0:
        raise ValueError("Invalid split ratios.")

    if train_ratio + validation_ratio >= 1:
        raise ValueError(
            "Train and validation ratios must sum to less than 1."
        )

    random.seed(seed)

    documents = documents.copy()
    random.shuffle(documents)

    total = len(documents)

    if total < 3:
        raise ValueError(
            "At least 3 unique documents are recommended."
        )

    train_end = max(1, int(total * train_ratio))
    validation_end = train_end + max(
        1,
        int(total * validation_ratio)
    )

    # Keep at least one document for test
    validation_end = min(validation_end, total - 1)

    train_data = documents[:train_end]
    validation_data = documents[train_end:validation_end]
    test_data = documents[validation_end:]

    if not validation_data or not test_data:
        raise ValueError(
            "Not enough documents for all three dataset splits."
        )

    return train_data, validation_data, test_data


def save_dataset(documents, output_file):
    output_path = Path(output_file)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    content = "\n\n".join(documents)

    output_path.write_text(
        content + "\n",
        encoding="utf-8"
    )

    print(
        f"Saved {len(documents)} documents: {output_path}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="NOVA ZERO Dataset Preparation"
    )

    parser.add_argument(
        "--input",
        default="dataset/raw"
    )

    parser.add_argument(
        "--output",
        default="dataset"
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.90
    )

    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.05
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    print("\nNOVA ZERO DATA PREPARATION")
    print("=" * 40)

    documents = load_raw_files(args.input)

    print("\nOriginal documents:", len(documents))

    documents = remove_duplicates(documents)

    print("Unique documents:", len(documents))

    if len(documents) < 3:
        raise ValueError(
            "Add at least 3 unique text files before splitting."
        )

    train, validation, test = split_dataset(
        documents,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        seed=args.seed
    )

    save_dataset(
        train,
        Path(args.output) / "training.txt"
    )

    save_dataset(
        validation,
        Path(args.output) / "validation.txt"
    )

    save_dataset(
        test,
        Path(args.output) / "test.txt"
    )

    print("\nDATASET SUMMARY")
    print("-" * 40)
    print("Training documents:", len(train))
    print("Validation documents:", len(validation))
    print("Test documents:", len(test))
    print("\nDataset preparation completed!")


if __name__ == "__main__":
    main()

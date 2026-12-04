
import os
import json
import random
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader

from tokenizer import NOVATokenizer
from transformer import NOVAZero, NOVAConfig


# ==========================================
# NOVA TRAINING CONFIGURATION
# ==========================================

CONFIG = {
    "dataset": "dataset/training.txt",
    "checkpoint_dir": "checkpoints",

    "max_seq_len": 128,
    "batch_size": 4,

    "epochs": 20,
    "learning_rate": 3e-4,
    "weight_decay": 0.01,

    "gradient_clip": 1.0,
    "validation_split": 0.1,

    "save_every": 1,
    "seed": 42
}


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed):

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# DEVICE DETECTION
# ==========================================

def get_device():

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# ==========================================
# DATASET LOADER
# ==========================================

class NOVADataset(Dataset):

    def __init__(self, token_ids, seq_len):

        self.data = token_ids
        self.seq_len = seq_len

        if len(self.data) < seq_len + 1:
            raise ValueError(
                "Dataset too small for sequence length!"
            )

    def __len__(self):

        return max(
            1,
            len(self.data) - self.seq_len
        )

    def __getitem__(self, index):

        x = self.data[
            index:index + self.seq_len
        ]

        y = self.data[
            index + 1:index + self.seq_len + 1
        ]

        return (
            torch.tensor(x, dtype=torch.long),
            torch.tensor(y, dtype=torch.long)
        )


# ==========================================
# TOKENIZER INITIALIZATION
# ==========================================

def prepare_tokenizer(dataset_path):

    tokenizer = NOVATokenizer()

    vocab_path = Path("nova_vocab.json")

    text = Path(dataset_path).read_text(
        encoding="utf-8"
    )

    if vocab_path.exists():

        tokenizer.load(str(vocab_path))

        # Ensure tokenizer covers the entire dataset.
        unknown = tokenizer.vocab["<UNK>"]

        missing = any(
            tokenizer.vocab.get(char, unknown) == unknown
            for char in text
        )

        if missing:
            print("Dataset contains unknown characters.")
            print("Rebuilding tokenizer vocabulary...")

            tokenizer.train([text])
            tokenizer.save(str(vocab_path))

    else:

        tokenizer.train([text])
        tokenizer.save(str(vocab_path))

    return tokenizer, text


# ==========================================
# DATASET ENCODING
# ==========================================

def prepare_data(tokenizer, text):

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    if len(token_ids) < 10:
        raise ValueError(
            "Add more text to the training dataset!"
        )

    return token_ids


# ==========================================
# TRAIN VALIDATION SPLIT
# ==========================================

def split_dataset(token_ids, validation_ratio):

    split_index = int(
        len(token_ids) * (1 - validation_ratio)
    )

    # Keep sequences continuous rather than
    # randomly shuffling individual characters.

    train_tokens = token_ids[:split_index]

    validation_tokens = token_ids[
        max(0, split_index - 1):
    ]

    return train_tokens, validation_tokens


# ==========================================
# CHECKPOINT MANAGEMENT
# ==========================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    global_step,
    best_loss,
    config
):

    os.makedirs(
        os.path.dirname(path) or ".",
        exist_ok=True
    )

    temporary_path = path + ".tmp"

    checkpoint = {
        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "epoch": epoch,

        "global_step": global_step,

        "best_loss": best_loss,

        "config": config
    }

    torch.save(
        checkpoint,
        temporary_path
    )

    os.replace(
        temporary_path,
        path
    )

    print("Checkpoint saved:", path)


def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    device
):

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    print("Checkpoint restored!")

    return (
        checkpoint["epoch"] + 1,
        checkpoint["global_step"],
        checkpoint["best_loss"]
    )


# ==========================================
# TRAINING LOOP
# ==========================================

def train_epoch(
    model,
    loader,
    optimizer,
    device,
    gradient_clip
):

    model.train()

    total_loss = 0.0

    for step, (x, y) in enumerate(loader):

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(
            set_to_none=True
        )

        logits, loss = model(
            x,
            targets=y
        )

        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(
                "Invalid training loss!"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            gradient_clip
        )

        optimizer.step()

        total_loss += loss.item()

        if step % 10 == 0:

            print(
                f"Step {step}/{len(loader)} "
                f"Loss: {loss.item():.4f}"
            )

    return total_loss / max(1, len(loader))


# ==========================================
# VALIDATION
# ==========================================

@torch.no_grad()
def validate(model, loader, device):

    model.eval()

    total_loss = 0.0

    for x, y in loader:

        x = x.to(device)
        y = y.to(device)

        _, loss = model(
            x,
            targets=y
        )

        total_loss += loss.item()

    return total_loss / max(1, len(loader))


# ==========================================
# MAIN TRAINING ENGINE
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=CONFIG["epochs"]
    )

    args = parser.parse_args()

    set_seed(CONFIG["seed"])

    device = get_device()

    print("\nNOVA ZERO TRAINING ENGINE")
    print("=" * 45)

    print("Device:", device)

    # Dataset

    tokenizer, text = prepare_tokenizer(
        CONFIG["dataset"]
    )

    token_ids = prepare_data(
        tokenizer,
        text
    )

    train_tokens, validation_tokens = split_dataset(
        token_ids,
        CONFIG["validation_split"]
    )

    seq_len = CONFIG["max_seq_len"]

    train_dataset = NOVADataset(
        train_tokens,
        seq_len
    )

    validation_dataset = NOVADataset(
        validation_tokens,
        seq_len
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        drop_last=False
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False
    )

    print("Vocabulary:", len(tokenizer.vocab))
    print("Training tokens:", len(train_tokens))
    print("Validation tokens:", len(validation_tokens))

    # Model configuration

    model_config = NOVAConfig(
        vocab_size=len(tokenizer.vocab),
        max_seq_len=seq_len,
        embed_dim=128,
        num_heads=4,
        num_layers=4,
        dropout=0.1
    )

    model = NOVAZero(
        model_config
    ).to(device)

    # Optimizer

    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs)
    )

    # Checkpoint directory

    checkpoint_dir = CONFIG["checkpoint_dir"]

    os.makedirs(
        checkpoint_dir,
        exist_ok=True
    )

    latest_path = os.path.join(
        checkpoint_dir,
        "latest.pt"
    )

    best_path = os.path.join(
        checkpoint_dir,
        "best.pt"
    )

    start_epoch = 0
    global_step = 0
    best_loss = float("inf")

    # Resume training

    if args.resume:

        if not os.path.exists(latest_path):

            raise FileNotFoundError(
                "No checkpoint available!"
            )

        start_epoch, global_step, best_loss = load_checkpoint(
            latest_path,
            model,
            optimizer,
            scheduler,
            device
        )

    # Training

    for epoch in range(
        start_epoch,
        args.epochs
    ):

        print("\n" + "=" * 45)

        print(
            f"Epoch {epoch + 1}/{args.epochs}"
        )

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            CONFIG["gradient_clip"]
        )

        val_loss = validate(
            model,
            validation_loader,
            device
        )

        scheduler.step()

        global_step += len(train_loader)

        print("\nTRAIN LOSS:", round(train_loss, 4))
        print("VALIDATION LOSS:", round(val_loss, 4))

        print(
            "Learning Rate:",
            optimizer.param_groups[0]["lr"]
        )

        # Save latest checkpoint

        if (epoch + 1) % CONFIG["save_every"] == 0:

            save_checkpoint(
                latest_path,
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                best_loss,
                model_config.__dict__
            )

        # Save best model

        if val_loss < best_loss:

            best_loss = val_loss

            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                best_loss,
                model_config.__dict__
            )

        print("BEST LOSS:", round(best_loss, 4))

    print("\nNOVA ZERO TRAINING COMPLETED!")


if __name__ == "__main__":

    main()

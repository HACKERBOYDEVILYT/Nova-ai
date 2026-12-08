"""Run a lightweight end-to-end health check for NOVA ZERO.

Usage:
    python smoke_test.py

This test uses a tiny temporary vocabulary and random model weights. It does
not download data, train a useful language model, or modify project files.
"""

import tempfile
from pathlib import Path

import torch

from tokenizer import NOVATokenizer
from transformer import NOVAConfig, NOVAZero


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def main():
    torch.manual_seed(7)
    device = torch.device("cpu")

    print("\nNOVA ZERO — AUTOMATED SMOKE TEST")
    print("=" * 48)

    # 1. Tokenizer train / encode / decode / save / load
    sample_text = "আমি NOVA ZERO"
    tokenizer = NOVATokenizer()
    tokenizer.train([sample_text, "আমি একটি AI মডেল"])

    encoded = tokenizer.encode(sample_text, add_special_tokens=True)
    decoded = tokenizer.decode(encoded)
    check(decoded == sample_text, "Tokenizer encode/decode round-trip")

    with tempfile.TemporaryDirectory() as temp_dir:
        vocab_path = Path(temp_dir) / "vocab.json"
        tokenizer.save(str(vocab_path))

        restored_tokenizer = NOVATokenizer()
        restored_tokenizer.load(str(vocab_path))
        check(
            restored_tokenizer.encode(sample_text) == encoded,
            "Tokenizer save/load compatibility",
        )

        # 2. Small scratch-built Transformer
        config = NOVAConfig(
            vocab_size=len(restored_tokenizer.vocab),
            max_seq_len=32,
            embed_dim=32,
            num_heads=4,
            num_layers=2,
            dropout=0.0,
        )
        model = NOVAZero(config).to(device)
        model.eval()

        input_ids = torch.tensor(
            [restored_tokenizer.encode(sample_text, add_special_tokens=False)],
            dtype=torch.long,
            device=device,
        )
        logits, loss = model(input_ids, targets=input_ids)

        check(
            logits.shape == (1, input_ids.shape[1], config.vocab_size),
            "Transformer forward output shape",
        )
        check(loss is not None and torch.isfinite(loss).item(), "Finite language-model loss")

        # 3. Backpropagation
        model.train()
        model.zero_grad(set_to_none=True)
        _, train_loss = model(input_ids, targets=input_ids)
        train_loss.backward()

        has_gradient = any(
            parameter.grad is not None
            and torch.isfinite(parameter.grad).all().item()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        check(has_gradient, "Backpropagation produces finite gradients")

        # 4. Causal attention: future tokens must not affect earlier logits.
        model.eval()
        original = input_ids.clone()
        changed = input_ids.clone()
        if changed.shape[1] >= 2:
            changed[0, -1] = (
                changed[0, -1] + 1
            ) % config.vocab_size

            with torch.inference_mode():
                original_logits, _ = model(original)
                changed_logits, _ = model(changed)

            check(
                torch.allclose(
                    original_logits[:, :-1, :],
                    changed_logits[:, :-1, :],
                    atol=1e-6,
                    rtol=1e-5,
                ),
                "Causal mask blocks information from future tokens",
            )
        else:
            print("[SKIP] Causal mask test needs at least two tokens")

        # 5. Generation
        with torch.inference_mode():
            generated = model.generate(
                input_ids[:, :1],
                max_new_tokens=3,
                temperature=0.0,
            )

        check(
            generated.shape == (1, 4),
            "Greedy text generation returns expected sequence length",
        )

        # 6. Checkpoint save/load
        checkpoint_path = Path(temp_dir) / "smoke_checkpoint.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": config.__dict__,
            },
            checkpoint_path,
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        restored_config = NOVAConfig(**checkpoint["config"])
        restored_model = NOVAZero(restored_config).to(device)
        restored_model.load_state_dict(checkpoint["model_state_dict"])
        restored_model.eval()

        with torch.inference_mode():
            restored_logits, _ = restored_model(input_ids)

        check(
            torch.allclose(original_logits, restored_logits, atol=1e-6),
            "Checkpoint save/load preserves model output",
        )

    print("=" * 48)
    print("ALL SMOKE TESTS PASSED")
    print("Note: this verifies code paths, not model quality or training data.")


if __name__ == "__main__":
    main()

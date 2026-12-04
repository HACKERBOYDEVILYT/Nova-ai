
import argparse
import torch

from tokenizer import NOVATokenizer
from transformer import NOVAZero, NOVAConfig


def load_model(checkpoint_path, tokenizer_path, device):
    tokenizer = NOVATokenizer()
    tokenizer.load(tokenizer_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    config = NOVAConfig(**checkpoint["config"])

    if len(tokenizer.vocab) != config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary does not match checkpoint."
        )

    model = NOVAZero(config).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, tokenizer


@torch.inference_mode()
def generate_text(
    model,
    tokenizer,
    prompt,
    device,
    max_tokens,
    temperature,
    top_k
):
    if temperature < 0:
        raise ValueError("Temperature cannot be negative.")

    if top_k < 0:
        raise ValueError("top_k cannot be negative.")

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False
    )

    if not prompt_ids:
        raise ValueError("Prompt cannot be empty.")

    bos_id = tokenizer.vocab["<BOS>"]

    input_ids = torch.tensor(
        [[bos_id] + prompt_ids],
        dtype=torch.long,
        device=device
    )

    # Preserve space for newly generated tokens
    max_context = model.config.max_seq_len

    if input_ids.shape[1] >= max_context:
        input_ids = input_ids[:, -(max_context - 1):]

    output_ids = [input_ids]

    for _ in range(max_tokens):
        context = output_ids[-1][:, -max_context:]

        logits, _ = model(context)

        next_logits = logits[:, -1, :]

        if temperature == 0:
            next_token = torch.argmax(
                next_logits,
                dim=-1,
                keepdim=True
            )
        else:
            next_logits = next_logits / temperature

            # Never generate special control tokens
            for token in tokenizer.special_tokens:
                token_id = tokenizer.vocab[token]
                next_logits[:, token_id] = float("-inf")

            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                values, _ = torch.topk(next_logits, k)

                threshold = values[:, -1].unsqueeze(-1)

                next_logits = next_logits.masked_fill(
                    next_logits < threshold,
                    float("-inf")
                )

            probabilities = torch.softmax(
                next_logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

        output_ids.append(next_token)

        if next_token.item() == tokenizer.vocab["<EOS>"]:
            break

        # Reconstruct context without exceeding maximum length
        output_ids = [
            torch.cat(output_ids, dim=1)[:, -max_context:]
        ]

    generated = torch.cat(output_ids, dim=1)[0].tolist()

    # Remove BOS and decode
    generated = [
        token for token in generated
        if token not in [
            tokenizer.vocab["<BOS>"],
            tokenizer.vocab["<PAD>"],
            tokenizer.vocab["<EOS>"]
        ]
    ]

    return tokenizer.decode(generated)


def main():
    parser = argparse.ArgumentParser(
        description="NOVA ZERO Text Generator"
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
        "--prompt",
        default="আমি"
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=100
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=40
    )

    args = parser.parse_args()

    if args.max_tokens < 1:
        raise ValueError("max-tokens must be positive.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nNOVA ZERO GENERATOR")
    print("=" * 40)
    print("Device:", device)

    model, tokenizer = load_model(
        args.checkpoint,
        args.tokenizer,
        device
    )

    result = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        device=device,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k
    )

    print("\nPROMPT:")
    print(args.prompt)

    print("\nGENERATED TEXT:")
    print(result)

    print("\nGeneration completed.")


if __name__ == "__main__":
    main()

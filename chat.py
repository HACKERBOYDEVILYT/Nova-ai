
import argparse
import torch

from tokenizer import NOVATokenizer
from transformer import NOVAZero, NOVAConfig


def load_nova(checkpoint_path, tokenizer_path, device):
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
            "Tokenizer and model vocabulary do not match."
        )

    model = NOVAZero(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, tokenizer


@torch.no_grad()
def generate_response(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens=100,
    temperature=0.8
):
    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False
    )

    if not prompt_ids:
        return ""

    input_ids = torch.tensor(
        [[tokenizer.vocab["<BOS>"]] + prompt_ids],
        dtype=torch.long,
        device=device
    )

    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature
    )

    generated_ids = output_ids[0].tolist()

    # Return only newly generated tokens
    new_ids = generated_ids[input_ids.shape[1]:]

    return tokenizer.decode(new_ids).strip()


def main():
    parser = argparse.ArgumentParser(
        description="NOVA ZERO Chat"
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
        "--max-tokens",
        type=int,
        default=100
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8
    )

    args = parser.parse_args()

    if args.max_tokens < 1:
        raise ValueError("max-tokens must be positive.")

    if args.temperature < 0:
        raise ValueError("Temperature cannot be negative.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n" + "=" * 45)
    print("          NOVA ZERO AI")
    print("       Your Own Language Model")
    print("=" * 45)

    print("Device:", device)
    print("Type /exit to quit.")
    print("Type /clear to clear conversation context.")
    print("=" * 45)

    model, tokenizer = load_nova(
        args.checkpoint,
        args.tokenizer,
        device
    )

    conversation = []

    while True:
        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["/exit", "exit", "quit"]:
                print("\nNOVA ZERO: Goodbye!")
                break

            if user_input.lower() == "/clear":
                conversation.clear()
                print("Conversation cleared.")
                continue

            conversation.append(
                f"User: {user_input}\nAssistant:"
            )

            prompt = "\n".join(conversation)

            # Keep prompt within context window
            max_chars = model.config.max_seq_len - 20
            prompt_ids = tokenizer.encode(
                prompt,
                add_special_tokens=False
            )

            if len(prompt_ids) > max_chars:
                prompt_ids = prompt_ids[-max_chars:]
                prompt = tokenizer.decode(prompt_ids)

            response = generate_response(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature
            )

            if not response:
                response = "[No response generated]"

            print("\nNOVA ZERO:", response)

            conversation.append(response)

        except KeyboardInterrupt:
            print("\n\nNOVA ZERO: Chat stopped.")
            break

        except Exception as error:
            print("\nError:", str(error))


if __name__ == "__main__":
    main()

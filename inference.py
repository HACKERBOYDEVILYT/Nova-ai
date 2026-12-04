
import argparse
import torch
import torch.nn.functional as F

from pathlib import Path

from tokenizer import NOVATokenizer
from transformer import NOVAZero, NOVAConfig


class NOVAInference:

    def __init__(
        self,
        checkpoint_path="checkpoints/best.pt",
        tokenizer_path="nova_vocab.json",
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        max_new_tokens=100,
        repetition_penalty=1.1
    ):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty

        self.tokenizer = NOVATokenizer()
        self.tokenizer.load(tokenizer_path)

        self.pad_id = self.tokenizer.vocab["<PAD>"]
        self.bos_id = self.tokenizer.vocab["<BOS>"]
        self.eos_id = self.tokenizer.vocab["<EOS>"]

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        config_data = checkpoint["config"]

        self.config = NOVAConfig(
            vocab_size=config_data["vocab_size"],
            max_seq_len=config_data["max_seq_len"],
            embed_dim=config_data["embed_dim"],
            num_heads=config_data["num_heads"],
            num_layers=config_data["num_layers"],
            dropout=config_data["dropout"]
        )

        if self.config.vocab_size != len(self.tokenizer.vocab):
            raise ValueError(
                "Tokenizer and checkpoint vocabulary mismatch!"
            )

        self.model = NOVAZero(self.config).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print("NOVA ZERO loaded successfully!")
        print("Device:", self.device)
        print("Vocabulary:", self.config.vocab_size)

    def apply_repetition_penalty(
        self, logits, generated
    ):

        if self.repetition_penalty <= 1:
            return logits

        unique_tokens = set(generated)

        for token_id in unique_tokens:

            if logits[token_id] < 0:
                logits[token_id] *= self.repetition_penalty
            else:
                logits[token_id] /= self.repetition_penalty

        return logits

    def filter_top_k(self, logits):

        if self.top_k is None or self.top_k <= 0:
            return logits

        k = min(self.top_k, logits.size(-1))

        values, _ = torch.topk(logits, k)

        threshold = values[-1]

        return logits.masked_fill(
            logits < threshold,
            float("-inf")
        )

    def filter_top_p(self, logits):

        if self.top_p >= 1:
            return logits

        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True
        )

        probabilities = F.softmax(
            sorted_logits,
            dim=-1
        )

        cumulative = torch.cumsum(
            probabilities,
            dim=-1
        )

        remove = cumulative > self.top_p

        # Keep the first token that crosses the threshold.
        remove[1:] = remove[:-1].clone()
        remove[0] = False

        remove_indices = sorted_indices[remove]

        logits[remove_indices] = float("-inf")

        return logits

    @torch.inference_mode()
    def generate(self, prompt):

        if not prompt.strip():
            return "Please enter a message."

        token_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=False
        )

        if not token_ids:
            token_ids = [self.eos_id]

        input_ids = torch.tensor(
            [[self.bos_id] + token_ids],
            dtype=torch.long,
            device=self.device
        )

        generated = list(token_ids)

        for _ in range(self.max_new_tokens):

            context = input_ids[
                :, -self.config.max_seq_len:
            ]

            logits, _ = self.model(context)

            next_logits = logits[0, -1, :].clone()

            next_logits = self.apply_repetition_penalty(
                next_logits,
                generated
            )

            if self.temperature <= 0:

                next_token = torch.argmax(
                    next_logits
                ).item()

            else:

                next_logits /= self.temperature

                next_logits = self.filter_top_k(
                    next_logits
                )

                next_logits = self.filter_top_p(
                    next_logits
                )

                probabilities = F.softmax(
                    next_logits,
                    dim=-1
                )

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1
                ).item()

            if next_token == self.eos_id:
                break

            if next_token in (self.pad_id, self.bos_id):
                break

            generated.append(next_token)

            next_tensor = torch.tensor(
                [[next_token]],
                dtype=torch.long,
                device=self.device
            )

            input_ids = torch.cat(
                [input_ids, next_tensor],
                dim=1
            )

        return self.tokenizer.decode(generated)

    def chat(self):

        print("\n" + "=" * 45)
        print("NOVA ZERO PERSONAL AI")
        print("Type 'exit' to stop.")
        print("=" * 45)

        while True:

            try:
                prompt = input("\nYou: ").strip()

                if prompt.lower() in ("exit", "quit"):
                    print("NOVA: Goodbye!")
                    break

                if not prompt:
                    continue

                answer = self.generate(prompt)

                print("\nNOVA:", answer)

            except KeyboardInterrupt:
                print("\nNOVA: Session stopped.")
                break

            except Exception as error:
                print("Error:", error)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best.pt"
    )

    parser.add_argument(
        "--tokenizer",
        default="nova_vocab.json"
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

    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9
    )

    parser.add_argument(
        "--tokens",
        type=int,
        default=100
    )

    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1
    )

    args = parser.parse_args()

    ai = NOVAInference(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_new_tokens=args.tokens,
        repetition_penalty=args.repetition_penalty
    )

    ai.chat()


if __name__ == "__main__":
    main()

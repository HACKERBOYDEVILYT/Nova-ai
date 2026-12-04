
import json
from pathlib import Path


class NOVATokenizer:
    def __init__(self):
        self.special_tokens = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        self.vocab = {}
        self.reverse_vocab = {}

    def train(self, texts):
        characters = set()

        for text in texts:
            characters.update(text)

        characters = sorted(characters)

        tokens = self.special_tokens + [
            char for char in characters
            if char not in self.special_tokens
        ]

        self.vocab = {
            token: index
            for index, token in enumerate(tokens)
        }

        self.reverse_vocab = {
            index: token
            for token, index in self.vocab.items()
        }

        print("NOVA Tokenizer trained!")
        print("Vocabulary size:", len(self.vocab))

    def encode(self, text, add_special_tokens=True):
        if not self.vocab:
            raise ValueError("Train tokenizer first!")

        tokens = [
            self.vocab.get(char, self.vocab["<UNK>"])
            for char in text
        ]

        if add_special_tokens:
            tokens = (
                [self.vocab["<BOS>"]]
                + tokens
                + [self.vocab["<EOS>"]]
            )

        return tokens

    def decode(self, token_ids):
        if not self.reverse_vocab:
            raise ValueError("Tokenizer is not loaded!")

        ignored = set(self.special_tokens)
        output = []

        for token_id in token_ids:
            token = self.reverse_vocab.get(
                token_id, "<UNK>"
            )

            if token not in ignored:
                output.append(token)

        return "".join(output)

    def save(self, filename="nova_vocab.json"):
        data = {
            "special_tokens": self.special_tokens,
            "vocab": self.vocab
        }

        Path(filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        print("Vocabulary saved:", filename)

    def load(self, filename="nova_vocab.json"):
        data = json.loads(
            Path(filename).read_text(encoding="utf-8")
        )

        self.special_tokens = data["special_tokens"]
        self.vocab = data["vocab"]

        self.reverse_vocab = {
            int(index): token
            for token, index in self.vocab.items()
        }

        print("Vocabulary loaded!")


if __name__ == "__main__":

    training_data = [
        "আমার নাম NOVA",
        "আমি একটি নিজস্ব AI Model",
        "আমি বাংলা ভাষা শিখছি",
        "Hello, I am NOVA",
        "I am learning language",
        "Artificial intelligence is interesting",
        "আমি নিজের মতো উত্তর দিতে চাই",
        "I can learn from my dataset"
    ]

    tokenizer = NOVATokenizer()

    tokenizer.train(training_data)

    sentence = "আমি NOVA"

    encoded = tokenizer.encode(sentence)
    decoded = tokenizer.decode(encoded)

    print("\nOriginal:", sentence)
    print("Encoded:", encoded)
    print("Decoded:", decoded)

    tokenizer.save()

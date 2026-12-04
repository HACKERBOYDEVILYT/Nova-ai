
import json
from pathlib import Path
from dataclasses import dataclass, asdict, field


@dataclass
class ModelSettings:
    name: str = "NOVA ZERO"
    version: str = "0.1.0"

    vocab_size: int = 512
    max_seq_len: int = 128
    embed_dim: int = 128
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.1


@dataclass
class TrainingSettings:
    dataset_path: str = "dataset/training.txt"
    validation_path: str = "dataset/validation.txt"

    checkpoint_dir: str = "checkpoints"

    batch_size: int = 4
    epochs: int = 20

    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    gradient_clip: float = 1.0

    validation_split: float = 0.1
    seed: int = 42


@dataclass
class GenerationSettings:
    max_new_tokens: int = 100
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.1


@dataclass
class MemorySettings:
    enabled: bool = True
    memory_file: str = "nova_memory.json"
    max_history: int = 1000
    context_messages: int = 10


@dataclass
class SafetySettings:
    enabled: bool = True
    config_file: str = "nova_safety.json"
    max_input_length: int = 10000
    max_output_length: int = 20000
    redact_sensitive_data: bool = True


@dataclass
class NOVAConfig:
    model: ModelSettings = field(default_factory=ModelSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    generation: GenerationSettings = field(default_factory=GenerationSettings)
    memory: MemorySettings = field(default_factory=MemorySettings)
    safety: SafetySettings = field(default_factory=SafetySettings)

    device: str = "auto"
    tokenizer_file: str = "nova_vocab.json"

    def validate(self):
        m = self.model
        t = self.training
        g = self.generation

        if m.vocab_size < 4:
            raise ValueError("vocab_size must be at least 4.")

        if m.max_seq_len < 2:
            raise ValueError("max_seq_len must be at least 2.")

        if m.embed_dim <= 0 or m.num_heads <= 0:
            raise ValueError("Invalid model dimensions.")

        if m.embed_dim % m.num_heads != 0:
            raise ValueError(
                "embed_dim must be divisible by num_heads."
            )

        if m.num_layers < 1:
            raise ValueError("num_layers must be positive.")

        if not 0 <= m.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")

        if t.batch_size < 1 or t.epochs < 1:
            raise ValueError("Invalid training settings.")

        if t.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if t.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")

        if t.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive.")

        if not 0 <= t.validation_split < 1:
            raise ValueError("Invalid validation_split.")

        if g.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")

        if g.temperature < 0:
            raise ValueError("temperature cannot be negative.")

        if g.top_k < 0:
            raise ValueError("top_k cannot be negative.")

        if not 0 < g.top_p <= 1:
            raise ValueError("top_p must be in (0, 1].")

        if g.repetition_penalty <= 0:
            raise ValueError("Invalid repetition_penalty.")

        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError("Unsupported device setting.")

        return True

    def to_dict(self):
        return asdict(self)

    def save(self, path="nova_config.json"):
        self.validate()

        output = Path(path)
        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary = output.with_suffix(
            output.suffix + ".tmp"
        )

        temporary.write_text(
            json.dumps(
                self.to_dict(),
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        temporary.replace(output)

    @classmethod
    def load(cls, path="nova_config.json"):
        config_path = Path(path)

        if not config_path.exists():
            config = cls()
            config.save(path)
            return config

        data = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        config = cls(
            model=ModelSettings(**data.get("model", {})),
            training=TrainingSettings(**data.get("training", {})),
            generation=GenerationSettings(**data.get("generation", {})),
            memory=MemorySettings(**data.get("memory", {})),
            safety=SafetySettings(**data.get("safety", {})),
            device=data.get("device", "auto"),
            tokenizer_file=data.get(
                "tokenizer_file",
                "nova_vocab.json"
            )
        )

        config.validate()
        return config


if __name__ == "__main__":

    config = NOVAConfig.load()

    print("\nNOVA ZERO CONFIGURATION")
    print("=" * 40)

    print("Model:", config.model.name)
    print("Version:", config.model.version)
    print("Embedding:", config.model.embed_dim)
    print("Layers:", config.model.num_layers)
    print("Heads:", config.model.num_heads)

    print("\nTraining")
    print("Batch size:", config.training.batch_size)
    print("Epochs:", config.training.epochs)
    print("Learning rate:", config.training.learning_rate)

    print("\nGeneration")
    print("Temperature:", config.generation.temperature)
    print("Max tokens:", config.generation.max_new_tokens)

    print("\nMemory:", config.memory.enabled)
    print("Safety:", config.safety.enabled)

    print("\nConfiguration valid.")

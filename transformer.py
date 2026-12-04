
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import dataclass


# ==========================================
# NOVA ZERO CONFIGURATION
# ==========================================

@dataclass
class NOVAConfig:

    vocab_size: int = 512
    max_seq_len: int = 128

    embed_dim: int = 128
    num_heads: int = 4
    num_layers: int = 4

    dropout: float = 0.1

    @property
    def head_dim(self):
        assert self.embed_dim % self.num_heads == 0
        return self.embed_dim // self.num_heads


# ==========================================
# CAUSAL SELF ATTENTION
# ==========================================

class CausalSelfAttention(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.num_heads = config.num_heads
        self.head_dim = config.head_dim

        self.qkv = nn.Linear(
            config.embed_dim,
            3 * config.embed_dim
        )

        self.output = nn.Linear(
            config.embed_dim,
            config.embed_dim
        )

        self.dropout = nn.Dropout(config.dropout)

        mask = torch.tril(
            torch.ones(
                config.max_seq_len,
                config.max_seq_len
            )
        )

        self.register_buffer(
            "causal_mask",
            mask.view(1, 1, config.max_seq_len, config.max_seq_len)
        )

    def forward(self, x):

        batch, seq_len, embed_dim = x.shape

        qkv = self.qkv(x)

        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(
            batch, seq_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch, seq_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch, seq_len,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        scores = (
            q @ k.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        mask = self.causal_mask[
            :, :, :seq_len, :seq_len
        ]

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        attention = F.softmax(scores, dim=-1)

        attention = self.dropout(attention)

        output = attention @ v

        output = output.transpose(
            1, 2
        ).contiguous().view(
            batch, seq_len, embed_dim
        )

        return self.output(output)


# ==========================================
# FEED FORWARD NETWORK
# ==========================================

class FeedForward(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                config.embed_dim,
                config.embed_dim * 4
            ),

            nn.GELU(),

            nn.Linear(
                config.embed_dim * 4,
                config.embed_dim
            ),

            nn.Dropout(config.dropout)

        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# TRANSFORMER BLOCK
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.norm1 = nn.LayerNorm(config.embed_dim)

        self.attention = CausalSelfAttention(config)

        self.norm2 = nn.LayerNorm(config.embed_dim)

        self.feed_forward = FeedForward(config)

    def forward(self, x):

        x = x + self.attention(
            self.norm1(x)
        )

        x = x + self.feed_forward(
            self.norm2(x)
        )

        return x


# ==========================================
# NOVA ZERO MODEL
# ==========================================

class NOVAZero(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embed_dim
        )

        self.position_embedding = nn.Embedding(
            config.max_seq_len,
            config.embed_dim
        )

        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(
            config.embed_dim
        )

        self.language_head = nn.Linear(
            config.embed_dim,
            config.vocab_size,
            bias=False
        )

        self.apply(self._initialize_weights)

        # Weight tying
        self.language_head.weight = (
            self.token_embedding.weight
        )

    def _initialize_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, input_ids, targets=None):

        batch, seq_len = input_ids.shape

        if seq_len > self.config.max_seq_len:
            raise ValueError("Sequence length exceeded!")

        positions = torch.arange(
            seq_len,
            device=input_ids.device
        )

        token_embeddings = self.token_embedding(
            input_ids
        )

        position_embeddings = self.position_embedding(
            positions
        )

        x = token_embeddings + position_embeddings

        x = self.dropout(x)

        for block in self.blocks:

            x = block(x)

        x = self.final_norm(x)

        logits = self.language_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=50,
        temperature=0.8,
        top_k=40
    ):

        self.eval()

        for _ in range(max_new_tokens):

            input_context = input_ids[
                :, -self.config.max_seq_len:
            ]

            logits, _ = self(input_context)

            logits = logits[:, -1, :]

            if temperature <= 0:
                next_token = logits.argmax(
                    dim=-1, keepdim=True
                )
            else:

                logits = logits / temperature

                if top_k is not None:

                    k = min(top_k, logits.size(-1))

                    values, _ = torch.topk(
                        logits, k
                    )

                    logits[
                        logits < values[:, [-1]]
                    ] = float("-inf")

                probabilities = F.softmax(
                    logits, dim=-1
                )

                next_token = torch.multinomial(
                    probabilities, num_samples=1
                )

            input_ids = torch.cat(
                (input_ids, next_token),
                dim=1
            )

        return input_ids


# ==========================================
# TEST NOVA ZERO
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    config = NOVAConfig(
        vocab_size=512,
        max_seq_len=128,
        embed_dim=128,
        num_heads=4,
        num_layers=4,
        dropout=0.1
    )

    model = NOVAZero(config).to(device)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 40)
    print("NOVA ZERO NEURAL ENGINE")
    print("=" * 40)

    print("Device:", device)
    print("Parameters:", f"{parameters:,}")

    sample = torch.randint(
        0,
        config.vocab_size,
        (2, 16),
        device=device
    )

    logits, loss = model(
        sample,
        targets=sample
    )

    print("Input shape:", sample.shape)
    print("Output shape:", logits.shape)
    print("Test loss:", loss.item())

    generated = model.generate(
        sample[:1, :5],
        max_new_tokens=10
    )

    print("Generated token IDs:")
    print(generated.tolist())

    print("NOVA ZERO ENGINE READY!")

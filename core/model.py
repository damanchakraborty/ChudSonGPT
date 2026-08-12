import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# ATTENTION HEAD
# ==========================================

class Head(nn.Module):

    def __init__(self, head_size, n_embd, block_size, dropout):

        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1)

        wei = wei * (C ** -0.5)

        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        wei = F.softmax(wei, dim=-1)

        wei = self.dropout(wei)

        v = self.value(x)

        out = wei @ v

        return out

# ==========================================
# MULTIHEAD ATTENTION
# ==========================================

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size, n_embd, block_size, dropout):

        super().__init__()

        self.heads = nn.ModuleList([
            Head(
                head_size,
                n_embd,
                block_size,
                dropout
            )
            for _ in range(num_heads)
        ])

        self.proj = nn.Linear(
            head_size * num_heads,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        out = torch.cat(
            [h(x) for h in self.heads],
            dim=-1
        )

        out = self.proj(out)

        out = self.dropout(out)

        return out

# ==========================================
# FEEDFORWARD
# ==========================================

class FeedForward(nn.Module):

    def __init__(self, n_embd, dropout):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.net(x)

# ==========================================
# TRANSFORMER BLOCK
# ==========================================

class Block(nn.Module):

    def __init__(self, n_embd, n_head, block_size, dropout):

        super().__init__()

        head_size = n_embd // n_head

        self.sa = MultiHeadAttention(
            n_head,
            head_size,
            n_embd,
            block_size,
            dropout
        )

        self.ffwd = FeedForward(
            n_embd,
            dropout
        )

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.sa(self.ln1(x))

        x = x + self.ffwd(self.ln2(x))

        return x

# ==========================================
# MAIN MODEL
# ==========================================

class TinyLLM(nn.Module):

    def __init__(self, vocab_size):

        super().__init__()

        self.block_size = 128

        n_embd = 256
        n_head = 8
        n_layer = 8
        dropout = 0.2

        self.token_embedding_table = nn.Embedding(
            vocab_size,
            n_embd
        )

        self.position_embedding_table = nn.Embedding(
            self.block_size,
            n_embd
        )

        self.blocks = nn.Sequential(*[
            Block(
                n_embd,
                n_head,
                self.block_size,
                dropout
            )
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size,
            bias=False
        )

        self.lm_head.weight = self.token_embedding_table.weight


    def forward(self, idx):

        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)

        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )

        x = tok_emb + pos_emb

        x = self.blocks(x)

        x = self.ln_f(x)

        logits = self.lm_head(x)

        return logits
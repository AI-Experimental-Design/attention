"""Models for the attention lecture.

All three models start the same way. Each base is embedded and a
convolution with kernel width 6 turns each position into a vector that
describes the 6-mer starting there. They differ in how they combine
information across positions.

    cnn      two more convolution layers, then max pooling over positions.
             Each output position sees a window of nearby bases. Pooling
             keeps the strongest response anywhere but forgets where it was.
    attn     one or more transformer layers. In each layer every position
             can look at every other position, and how much it looks is
             learned from the content of both.

--no_pos turns off the learned positional embedding, so the attention model
has no way to know where anything is except what the convolution sees
locally.
"""
import math

import torch
import torch.nn as nn


class Front(nn.Module):
    def __init__(self, d, length, use_pos):
        super().__init__()
        self.embed = nn.Embedding(4, d)
        self.conv = nn.Conv1d(d, d, 6)
        self.pos = nn.Parameter(torch.randn(length - 5, d) * 0.1) if use_pos else None

    def forward(self, x):
        h = self.conv(self.embed(x).transpose(1, 2)).transpose(1, 2)
        h = torch.relu(h)
        if self.pos is not None:
            if h.shape[1] != self.pos.shape[0]:
                raise SystemExit(f'this model learned positions for sequences of length '
                                 f'{self.pos.shape[0] + 5} and cannot read length '
                                 f'{h.shape[1] + 5}')
            h = h + self.pos
        return h


class CNN(nn.Module):
    def __init__(self, d=32, length=100, kernel=9, **_):
        super().__init__()
        self.front = Front(d, length, use_pos=False)
        self.c1 = nn.Conv1d(d, d, kernel, padding=kernel // 2)
        self.c2 = nn.Conv1d(d, d, kernel, padding=kernel // 2)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        h = self.front(x).transpose(1, 2)
        h = torch.relu(self.c2(torch.relu(self.c1(h))))
        return self.out(h.max(dim=2).values).squeeze(-1)


class SelfAttention(nn.Module):
    """Multi-head self-attention written out step by step."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        self.last_weights = None

    def forward(self, x):
        B, L, d = x.shape
        split = lambda t: t.view(B, L, self.h, self.dk).transpose(1, 2)
        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.dk)   # (B, heads, L, L)
        w = torch.softmax(scores, dim=-1)                        # each row sums to 1
        self.last_weights = w.detach()
        out = (w @ v).transpose(1, 2).reshape(B, L, d)
        return self.o(out)


class Block(nn.Module):
    """A transformer layer: attention and a small MLP, each with a residual
    connection and layer normalization."""

    def __init__(self, d, heads):
        super().__init__()
        self.attn = SelfAttention(d, heads)
        self.norm1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        return self.norm2(x + self.mlp(x))


class Attn(nn.Module):
    def __init__(self, d=32, length=100, heads=2, layers=1, use_pos=True, **_):
        super().__init__()
        self.front = Front(d, length, use_pos)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.out = nn.Linear(2 * d, 1)

    def forward(self, x):
        h = self.front(x)
        for b in self.blocks:
            h = b(h)
        # read out from the first position (the barcode) and the max over all
        return self.out(torch.cat([h[:, 0], h.max(dim=1).values], -1)).squeeze(-1)


MODELS = {'cnn': CNN, 'attn': Attn}

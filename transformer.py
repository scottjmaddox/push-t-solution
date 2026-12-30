"""Dense transformer blocks and a bidirectional stack over a 2-D token grid."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rms(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def clip_heads(x):
    """Bound each token and head independently, preserving short vectors."""
    cap = 2 * math.sqrt(x.size(-1))
    norm = x.float().norm(dim=-1, keepdim=True)
    return x * (cap / norm.clamp_min(cap)).to(x.dtype)


def axial_angles(side, head_dim, base=100.0):
    """Half the rotary pairs encode row offsets and half encode columns."""
    if head_dim % 4:
        raise ValueError("2D RoPE requires a head dimension divisible by four")
    freq = base ** (-torch.arange(head_dim // 4) * (4 / head_dim))
    grid = torch.arange(side)
    positions = torch.cartesian_prod(grid, grid)
    return (positions[..., None] * freq).flatten(1)


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Attention(nn.Module):
    def __init__(self, width, heads, kv_heads=1):
        super().__init__()
        if min(width, heads, kv_heads) < 1 or width % heads or heads % kv_heads:
            raise ValueError("heads must divide width and kv_heads must divide heads")
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        kv_width = kv_heads * self.head_dim
        self.qkv_sizes = (width, kv_width, kv_width)
        self.qkv = nn.Linear(width, sum(self.qkv_sizes), bias=False)
        self.q_scale = nn.Parameter(torch.ones(heads, self.head_dim))
        self.gate = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def project(self, x):
        q, k, v = (
            t.unflatten(-1, (-1, self.head_dim))
            for t in self.qkv(x).split(self.qkv_sizes, dim=-1)
        )
        # Gain is per head and channel, before the norm cap and rotary embedding.
        q = (q.float() * self.q_scale).to(q.dtype)
        return (
            clip_heads(q).transpose(1, 2),
            clip_heads(k).transpose(1, 2),
            rms(v).transpose(1, 2),
        )

    def forward(self, x, cos, sin, *, causal=False):
        # A single key always has weight one. Keep the original fused QKV
        # projection for identical rounding and skip the redundant attention.
        if x.size(1) == 1 and self.kv_heads == 1 and torch.is_inference_mode_enabled():
            v = self.qkv(x)[..., -self.head_dim :]
            gate = self.gate(x).float().sigmoid().unflatten(-1, (self.heads, -1))
            y = (gate * rms(v).float().unsqueeze(2)).flatten(2)
            return self.out(y.to(v.dtype))
        q, k, v = self.project(x)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        y = F.scaled_dot_product_attention(
            rotate(q, cos, sin),
            rotate(k, cos, sin),
            v,
            is_causal=causal,
            enable_gqa=self.heads != self.kv_heads,
        )
        y = y.transpose(1, 2).reshape_as(x)
        gate = self.gate(x).float().sigmoid()
        return self.out((y.float() * gate).to(y.dtype))


class SwiGLU(nn.Module):
    def __init__(self, width, hidden=None):
        super().__init__()
        if hidden is None:
            hidden = 64 * math.ceil(8 * width / (3 * 64))
        self.up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


class Block(nn.Module):
    def __init__(self, width, heads, depth, kv_heads):
        super().__init__()
        self.attn = Attention(width, heads, kv_heads)
        self.mlp = SwiGLU(width)
        for layer in (self.attn.out, self.mlp.down):
            nn.init.normal_(layer.weight, std=(2 * depth * layer.in_features) ** -0.5)

    def forward(self, x, cos, sin, *, causal=False):
        x = x + self.attn(rms(x), cos, sin, causal=causal)
        return x + self.mlp(rms(x))


class Transformer(nn.Module):
    """Input and output shape [batch, side ** 2, width], in row-major order."""

    def __init__(self, side, width, depth, heads, kv_heads=1):
        super().__init__()
        if min(side, width, depth, heads) < 1 or width % heads:
            raise ValueError("Use positive sizes and a width divisible by heads")
        angles = axial_angles(side, width // heads)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.blocks = nn.ModuleList(
            Block(width, heads, depth, kv_heads) for _ in range(depth)
        )

    def forward(self, x, *, final_norm=True):
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        return rms(x) if final_norm else x


class GlobalAverageEncoder(nn.Module):
    """Average the final residuals directly into one width-dimensional token."""

    def __init__(self, side, inputs, width, depth, heads, kv_heads=1):
        super().__init__()
        self.proj = nn.Linear(inputs, width, bias=False)
        self.backbone = Transformer(side, width, depth, heads, kv_heads)

    def forward(self, patches):
        states = self.backbone(self.proj(patches), final_norm=False)
        return states.float().mean(dim=1, keepdim=True)

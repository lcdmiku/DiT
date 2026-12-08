from src.models.attention import MultiheadSelfAttention
from src.models.dit import DiTBlock, FeedForward, FinalLayer, PatchEmbed, modulate
from src.models.embeddings import (
    LabelEmbedder,
    RotaryEmbedding2D,
    TimestepEmbedder,
    build_2d_sincos_pos_embed,
)

# 兼容旧版类名别名
RoPE = RotaryEmbedding2D
Encoder = DiTBlock
MLP = FeedForward
MultiheadAttention = MultiheadSelfAttention
UnPatchify = FinalLayer

__all__ = [
    "TimestepEmbedder",
    "LabelEmbedder",
    "RotaryEmbedding2D",
    "RoPE",
    "build_2d_sincos_pos_embed",
    "MultiheadSelfAttention",
    "MultiheadAttention",
    "PatchEmbed",
    "FeedForward",
    "MLP",
    "DiTBlock",
    "Encoder",
    "FinalLayer",
    "UnPatchify",
    "modulate",
]

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class ScaledDotProductAttention(nn.Module):
    """
    Vanilla scaled dot-product attention as described in
    'Attention Is All You Need' (Vaswani et al., 2017).

    Computes:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    """

    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            q: Query tensor of shape (batch, heads, seq_len, d_k)
            k: Key tensor of shape (batch, heads, seq_len, d_k)
            v: Value tensor of shape (batch, heads, seq_len, d_v)
            mask: Optional boolean mask of shape (batch, 1, seq_len, seq_len)

        Returns:
            output: Attention-weighted values, shape (batch, heads, seq_len, d_v)
            attn_weights: Attention weights for visualization
        """
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        output = torch.matmul(attn_weights, v)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module.

    Projects queries, keys, and values into h subspaces, applies
    scaled dot-product attention in each, then concatenates and projects back.

    Computes:
        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O
        where head_i = Attention(Q * W_Q_i, K * W_K_i, V * W_V_i)
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.size()
        return x.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, heads, seq_len, d_k = x.size()
        return x.transpose(1, 2).contiguous().view(batch, seq_len, self.d_model)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        q = self.split_heads(self.W_q(q))
        k = self.split_heads(self.W_k(k))
        v = self.split_heads(self.W_v(v))

        attn_output, attn_weights = self.attention(q, k, v, mask)

        output = self.W_o(self.merge_heads(attn_output))
        return output, attn_weights


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA) as described in
    'GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints'
    (Ainslie et al., 2023).

    GQA is a memory-efficient alternative to MHA used in modern LLMs like LLaMA-2/3.
    Instead of one K/V head per Q head, K and V heads are shared across groups of Q heads.

    When num_kv_heads == 1: equivalent to Multi-Query Attention (MQA)
    When num_kv_heads == num_heads: equivalent to standard Multi-Head Attention (MHA)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_heads // num_kv_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, num_heads * self.d_k, bias=False)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.d_k, bias=False)
        self.W_o = nn.Linear(num_heads * self.d_k, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ):
        batch, seq_len, _ = x.size()

        q = self.W_q(x).view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = self.W_k(x).view(batch, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)
        v = self.W_v(x).view(batch, seq_len, self.num_kv_heads, self.d_k).transpose(1, 2)

        # Expand K and V to match number of Q heads
        k = k.repeat_interleave(self.num_groups, dim=1)
        v = v.repeat_interleave(self.num_groups, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, self.num_heads * self.d_k)
        return self.W_o(out), attn_weights

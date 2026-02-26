"""
tests.py — Unit tests for attention implementations.
Run with: python -m pytest tests.py -v
"""

import torch
import pytest
import math
from src.attention import ScaledDotProductAttention, MultiHeadAttention, GroupedQueryAttention


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def default_config():
    return dict(batch=2, seq_len=16, d_model=64, num_heads=4)


@pytest.fixture
def sample_input(default_config):
    b, s, d = default_config["batch"], default_config["seq_len"], default_config["d_model"]
    return torch.randn(b, s, d)


# ── ScaledDotProductAttention ────────────────────────────────────────────────

class TestScaledDotProductAttention:

    def test_output_shape(self):
        attn = ScaledDotProductAttention()
        b, h, s, d = 2, 4, 16, 32
        q = k = v = torch.randn(b, h, s, d)
        out, weights = attn(q, k, v)
        assert out.shape == (b, h, s, d)
        assert weights.shape == (b, h, s, s)

    def test_attention_weights_sum_to_one(self):
        attn = ScaledDotProductAttention()
        q = k = v = torch.randn(2, 4, 8, 16)
        _, weights = attn(q, k, v)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)

    def test_causal_mask_applied(self):
        attn = ScaledDotProductAttention()
        s = 8
        q = k = v = torch.randn(1, 1, s, 16)
        mask = torch.tril(torch.ones(s, s)).unsqueeze(0).unsqueeze(0)
        _, weights = attn(q, k, v, mask)
        # Upper triangle (future positions) should be ~0
        upper = weights[0, 0].triu(diagonal=1)
        assert upper.abs().max().item() < 1e-6

    def test_scaling_by_sqrt_dk(self):
        """Without scaling, large d_k causes extreme logits and peaky attention.
        With scaling, attention stays well-distributed regardless of d_k."""
        torch.manual_seed(42)
        seq_len, d_k = 8, 64
        q = k = v = torch.randn(1, 1, seq_len, d_k)

        # Scaled attention (correct)
        attn = ScaledDotProductAttention()
        _, w_scaled = attn(q, k, v)

        # Manually compute unscaled attention (no sqrt division)
        scores_unscaled = torch.matmul(q, k.transpose(-2, -1))  # no scaling
        w_unscaled = torch.softmax(scores_unscaled, dim=-1)

        entropy_scaled = -(w_scaled * torch.log(w_scaled + 1e-9)).sum(-1).mean()
        entropy_unscaled = -(w_unscaled * torch.log(w_unscaled + 1e-9)).sum(-1).mean()

        # Scaled attention should be more uniform (higher entropy) than unscaled
        assert entropy_scaled > entropy_unscaled, (
            f"Scaled entropy {entropy_scaled:.4f} should exceed unscaled {entropy_unscaled:.4f}"
        )


# ── MultiHeadAttention ───────────────────────────────────────────────────────

class TestMultiHeadAttention:

    def test_output_shape(self, default_config, sample_input):
        mha = MultiHeadAttention(default_config["d_model"], default_config["num_heads"])
        out, weights = mha(sample_input, sample_input, sample_input)
        b, s, d = sample_input.shape
        assert out.shape == (b, s, d)
        assert weights.shape == (b, default_config["num_heads"], s, s)

    def test_invalid_d_model_raises(self):
        with pytest.raises(AssertionError):
            MultiHeadAttention(d_model=65, num_heads=4)  # 65 not divisible by 4

    def test_different_seq_len_qkv(self):
        """Cross-attention: Q and K/V can have different sequence lengths."""
        mha = MultiHeadAttention(64, 4)
        q = torch.randn(2, 10, 64)
        kv = torch.randn(2, 20, 64)
        out, weights = mha(q, kv, kv)
        assert out.shape == (2, 10, 64)
        assert weights.shape == (2, 4, 10, 20)

    def test_parameter_count(self):
        d, h = 128, 8
        mha = MultiHeadAttention(d, h)
        # 4 weight matrices: W_q, W_k, W_v, W_o each of shape (d, d)
        expected = 4 * d * d
        actual = sum(p.numel() for p in mha.parameters())
        assert actual == expected

    def test_output_is_deterministic(self, default_config, sample_input):
        mha = MultiHeadAttention(default_config["d_model"], default_config["num_heads"])
        mha.eval()
        with torch.no_grad():
            out1, _ = mha(sample_input, sample_input, sample_input)
            out2, _ = mha(sample_input, sample_input, sample_input)
        assert torch.allclose(out1, out2)


# ── GroupedQueryAttention ────────────────────────────────────────────────────

class TestGroupedQueryAttention:

    def test_output_shape_gqa(self, default_config, sample_input):
        gqa = GroupedQueryAttention(
            default_config["d_model"], default_config["num_heads"], num_kv_heads=2
        )
        out, weights = gqa(sample_input)
        b, s, d = sample_input.shape
        assert out.shape == (b, s, d)

    def test_mqa_is_special_case_of_gqa(self, default_config, sample_input):
        """MQA (num_kv_heads=1) is a special case of GQA."""
        mqa = GroupedQueryAttention(
            default_config["d_model"], default_config["num_heads"], num_kv_heads=1
        )
        out, _ = mqa(sample_input)
        assert out.shape == sample_input.shape

    def test_invalid_kv_heads_raises(self):
        with pytest.raises(AssertionError):
            GroupedQueryAttention(64, num_heads=8, num_kv_heads=3)  # 8 not divisible by 3

    def test_gqa_fewer_params_than_mha(self, default_config):
        d, h = default_config["d_model"], default_config["num_heads"]
        mha = MultiHeadAttention(d, h)
        gqa = GroupedQueryAttention(d, h, num_kv_heads=2)
        mha_params = sum(p.numel() for p in mha.parameters())
        gqa_params = sum(p.numel() for p in gqa.parameters())
        assert gqa_params < mha_params, "GQA should have fewer params than MHA"

    def test_causal_mask_in_gqa(self, default_config, sample_input):
        s = sample_input.size(1)
        mask = torch.tril(torch.ones(s, s)).unsqueeze(0).unsqueeze(0)
        gqa = GroupedQueryAttention(
            default_config["d_model"], default_config["num_heads"], num_kv_heads=2
        )
        out, weights = gqa(sample_input, mask)
        upper = weights[0, 0].triu(diagonal=1)
        assert upper.abs().max().item() < 1e-6
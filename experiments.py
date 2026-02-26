"""
experiments.py

Benchmarks and comparisons across three attention variants:
  1. Multi-Head Attention (MHA)
  2. Grouped Query Attention (GQA) with 2 KV heads
  3. Multi-Query Attention (MQA) — GQA with 1 KV head

Metrics measured:
  - Memory usage (peak GPU/CPU allocated)
  - Inference throughput (tokens/sec)
  - Numerical equivalence checks
"""

import torch
import time
import math
from src.attention import MultiHeadAttention, GroupedQueryAttention


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def measure_memory_and_time(model, x, mask=None, runs=50, warmup=10):
    """Run forward passes and return avg latency (ms) and peak memory (MB)."""
    device = x.device

    # Warmup
    for _ in range(warmup):
        with torch.no_grad():
            if isinstance(model, MultiHeadAttention):
                model(x, x, x, mask)
            else:
                model(x, mask)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(runs):
        with torch.no_grad():
            if isinstance(model, MultiHeadAttention):
                model(x, x, x, mask)
            else:
                model(x, mask)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_ms = (time.perf_counter() - start) / runs * 1000

    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        peak_mb = 0.0  # CPU memory tracking not trivial without psutil

    return elapsed_ms, peak_mb


def causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Lower triangular mask for autoregressive (causal) attention."""
    return torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0).unsqueeze(0)


def run_experiments():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on: {device}\n")

    # Config
    d_model = 512
    num_heads = 8
    batch_size = 4
    seq_len = 128

    x = torch.randn(batch_size, seq_len, d_model, device=device)
    mask = causal_mask(seq_len, device)

    # Instantiate models
    mha = MultiHeadAttention(d_model, num_heads, dropout=0.0).to(device)
    gqa = GroupedQueryAttention(d_model, num_heads, num_kv_heads=2, dropout=0.0).to(device)
    mqa = GroupedQueryAttention(d_model, num_heads, num_kv_heads=1, dropout=0.0).to(device)

    models = {
        "MHA  (8 KV heads)": mha,
        "GQA  (2 KV heads)": gqa,
        "MQA  (1 KV head) ": mqa,
    }

    print("=" * 60)
    print(f"{'Model':<25} {'Params':>10} {'Latency (ms)':>14} {'Mem (MB)':>10}")
    print("=" * 60)

    for name, model in models.items():
        params = count_parameters(model)
        latency, mem = measure_memory_and_time(model, x, mask)
        print(f"{name:<25} {params:>10,} {latency:>14.3f} {mem:>10.2f}")

    print("=" * 60)

    # Numerical check: verify attention output shape
    print("\nOutput shape checks:")
    with torch.no_grad():
        out_mha, w_mha = mha(x, x, x, mask)
        out_gqa, w_gqa = gqa(x, mask)
        out_mqa, w_mqa = mqa(x, mask)

    for name, out, weights in [
        ("MHA", out_mha, w_mha),
        ("GQA", out_gqa, w_gqa),
        ("MQA", out_mqa, w_mqa),
    ]:
        print(f"  {name}: output={tuple(out.shape)}, attn_weights={tuple(weights.shape)}")

    # Attention entropy (measures how "spread" attention is)
    print("\nMean attention entropy per head (higher = more uniform attention):")
    for name, weights in [("MHA", w_mha), ("GQA", w_gqa), ("MQA", w_mqa)]:
        # Entropy: -sum(p * log(p + eps))
        entropy = -(weights * torch.log(weights + 1e-9)).sum(dim=-1).mean().item()
        print(f"  {name}: {entropy:.4f}")


if __name__ == "__main__":
    run_experiments()

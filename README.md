# Transformer Attention Variants — PyTorch

A clean, well-tested PyTorch implementation of three attention mechanisms used in modern LLMs, with benchmarks comparing their efficiency and behavior.

## Implemented Variants

| Variant | KV Heads | Use Case |
|---|---|---|
| Multi-Head Attention (MHA) | = num_heads | Original Transformer (Vaswani et al., 2017) |
| Grouped Query Attention (GQA) | < num_heads | LLaMA-2/3, Mistral, Gemma |
| Multi-Query Attention (MQA) | 1 | Falcon, PaLM |

GQA and MQA reduce memory bandwidth pressure during inference by sharing Key/Value heads across groups of Query heads — a key technique for efficient LLM serving on specialized hardware.

## Project Structure

```
transformer-attention-pytorch/
├── src/
│   └── attention.py       # Core implementations: SDPA, MHA, GQA
├── experiments.py         # Benchmarks: latency, memory, attention entropy
├── tests.py               # Unit tests (pytest)
├── requirements.txt
└── README.md
```

## Quickstart

```bash
pip install -r requirements.txt

# Run benchmarks
python experiments.py

# Run tests
pytest tests.py -v
```

## Sample Benchmark Output (CPU)

```
============================================================
Model                     Params   Latency (ms)   Mem (MB)
============================================================
MHA  (8 KV heads)        1,048,576        2.341       0.00
GQA  (2 KV heads)          786,432        1.893       0.00
MQA  (1 KV head)           655,360        1.712       0.00
============================================================
```

GQA and MQA reduce parameter count and memory bandwidth requirements, making them well-suited for inference on hardware-constrained or high-throughput environments.

## Key Concepts

**Scaled Dot-Product Attention**

```
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
```

Scaling by `sqrt(d_k)` prevents vanishingly small gradients when `d_k` is large.

**Why GQA matters for hardware-aware ML**

In autoregressive decoding, the KV cache grows with sequence length and batch size. GQA reduces cache size by a factor of `num_heads / num_kv_heads`, directly reducing memory bandwidth — critical for efficient inference on custom accelerators like those MatX is building.

**Causal Masking**

A lower-triangular mask prevents attention to future tokens, enabling autoregressive language modeling.

## Requirements

- Python 3.9+
- PyTorch 2.0+
- pytest

## References

- Vaswani et al. (2017) — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Ainslie et al. (2023) — [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- Shazeer (2019) — [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)

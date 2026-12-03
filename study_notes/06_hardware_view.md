# 06 · Hardware view: what the GPU actually executes

[← 05 Components](05_components.md) · **06** · [07 Training loop →](07_training_loop.md) · [map](README.md#the-map)

This page re-reads the model as a **sequence of GEMMs, reductions and element-wise ops**, so you can reason about it
like any other workload: FLOPs, bytes, arithmetic intensity, and which unit (CUDA cores vs tensor cores) runs it.

> [!NOTE]
> All numbers are computed from the real configs for one **training batch: B = 16 stories × T = 200 tokens = 3 200 rows**,
> FP32 (4 bytes), forward pass only. Backward ≈ 2 × forward, so a full training step ≈ 3 × these FLOPs.

---

## 1. Every op in one decoder layer, classified

| Op (box #) | Kind | Shape per call (tiny) | Bound by | Code |
|---|---|---|---|---|
| embedding (33) | **gather** | read 3 200 rows of 256 from a 8192×256 table | memory | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L159 "src/model/language_model.py::TransformerLanguageModel.forward@x = self.token_embedding") |
| + positional (34) | element-wise add | 3 200 × 256 | memory | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/positional.py#L78-L93 "src/components/positional.py::SinusoidalPositionalEncoding.forward") |
| LayerNorm (37/45/50) | **reduction** + element-wise | mean/var over 256, per row | memory | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/normalization.py#L69-L98 "src/components/normalization.py::LayerNorm.forward") |
| q/k/v proj (39) | **GEMM** ×3 | (3200×256)·(256×256) | compute | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L205-L207 "src/components/attention.py::MultiHeadAttention.forward@Q = self.q_proj..V = self.v_proj") |
| split/combine heads (40/42) | view / **copy** (`contiguous`) | 3 200 × 256 | memory | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L160-L179 "src/components/attention.py::MultiHeadAttention._combine_heads") |
| QKᵀ (41) | **batched GEMM** ×(B·H = 64) | (200×64)·(64×200) | memory-ish | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L72 "src/components/attention.py::ScaledDotProductAttention.forward@scores = torch.matmul") |
| mask + softmax (41) | element-wise + **row reduction** | 64 × 200 × 200 | memory | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L78-L82 "src/components/attention.py::ScaledDotProductAttention.forward@scores = scores.masked_fill..attention_weights = F.softmax") |
| weights·V (41) | **batched GEMM** ×64 | (200×200)·(200×64) | memory-ish | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L89 "src/components/attention.py::ScaledDotProductAttention.forward@output = torch.matmul") |
| out_proj (43) | **GEMM** | (3200×256)·(256×256) | compute | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/attention.py#L225 "src/components/attention.py::MultiHeadAttention.forward@output = self.out_proj") |
| linear1 / linear2 (46/48) | **GEMM** | (3200×256)·(256×1024) and back | compute | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/feedforward.py#L67-L84 "src/components/feedforward.py::PositionWiseFeedForward.forward") |
| GELU, dropout, residual add | element-wise | 3 200 × 1024 / × 256 | memory | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/components/transformer.py#L252-L320 "src/components/transformer.py::TransformerDecoderLayer.forward") |
| lm_head (51) | **GEMM** | (3200×256)·(256×8192) | compute | [↗](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L212 "src/model/language_model.py::TransformerLanguageModel.forward@logits = self.lm_head(x)") |

## 2. FLOPs, bytes and arithmetic intensity of the GEMMs

AI = FLOPs ÷ bytes moved (A + B + C read/written once, FP32).

| GEMM | tiny: GFLOP | tiny: MB | tiny: **AI** | small: GFLOP | small: **AI** |
|---|---:|---:|---:|---:|---:|
| q/k/v proj (×3) | 1.26 | 20.4 | 61 | 2.83 | 91 |
| QKᵀ (64 / 96 small heads·batches) | 0.33 | 16.8 | **19.5** | 0.49 | **19.5** |
| weights·V | 0.33 | 16.8 | **19.5** | 0.49 | **19.5** |
| out_proj | 0.42 | 6.8 | 61 | 0.94 | 91 |
| linear1 | 1.68 | 17.4 | 96 | 3.78 | 140 |
| linear2 | 1.68 | 17.4 | 96 | 3.78 | 140 |
| **one layer** | **5.70** | | | **12.31** | |
| **lm_head** (once) | **13.42** | 116.5 | 115 | **20.13** | 165 |
| **whole forward** | **36.2** | | | **94.0** | |
| per token | 11.3 MFLOP ≈ 2 × 5.26 M params | | | 29.4 MFLOP ≈ 2 × 13.8 M | |

> [!IMPORTANT]
> **Two things a hardware person should notice.**
> 1. In the tiny model the **output projection `lm_head` is 37 % of all forward FLOPs** (13.4 of 36.2 GFLOP) — more than
>    all four decoder layers' attention projections together. Small vocabularies-per-parameter models are
>    "head-heavy"; big LLMs are not (their `d` and `L` dominate).
> 2. The two attention GEMMs have a **fixed AI ≈ 19.5 FLOP/B** (set by `head_dim = 64`), below the FP32 ridge point
>    of an RTX 2080 Ti (≈ 13.4 TFLOPS ÷ 616 GB/s ≈ 22 FLOP/B) → **memory-bound**. That is why FlashAttention-style
>    kernels fuse QKᵀ → mask → softmax → ·V on-chip instead of writing the `(B,H,T,T)` score matrix to DRAM — which
>    this code does (4 times per layer: scores, masked scores, softmax, dropout).

### Rule of thumb that falls out of the table

forward FLOPs/token ≈ **2 · N** (N = parameters, every weight is one multiply + one add per token), plus the
attention term **4 · L · T · d**; training ≈ **6 · N** per token. This is the formula behind
[`estimate_mfu`](https://github.com/MaharshiOzaOG/lab3-mmoza/blob/836a0f7fe3bec6a345c7926cddd1385a09083510/src/model/language_model.py#L313-L350 "src/model/language_model.py::TransformerLanguageModel.estimate_mfu") (`6N + 12·L·H·Q·T`).

> [!NOTE]
> `estimate_mfu` is never called, and it double-counts: `6N` already includes the backward pass, but it then multiplies
> by `3` again (`flops_per_fwdbwd = flops_per_token * T * fwdbwd_per_iter * 3`). It also assumes a T4's 65 TFLOPS.

---

<a id="units"></a>

## 3. Which units does training use on your RTX 2080 Ti? (Turing, sm_75)

| Setting in the yaml | Data type of the GEMMs | Unit | Peak (approx.) |
|---|---|---|---|
| `use_amp: false` (**all configs in the repo**) | FP32 | CUDA cores (Turing has **no TF32**) | ~13.4 TFLOPS |
| `use_amp: true` | FP16 inputs, FP32 accumulate, under `autocast` | **Tensor cores** | ~54 TFLOPS (FP32-acc) – ~108 (FP16-acc) |

So the report's runs never touched the tensor cores. Turning on AMP is a one-line yaml change; the path is already
implemented in [`Trainer.train_epoch`](07_training_loop.md#amp) (`autocast` + `GradScaler`).

---

## 4. Memory: where the bytes live during one training step (tiny, FP32, B·T = 3 200)

| Item | Size | Why |
|---|---:|---|
| weights | 21 MB | 5.26 M × 4 B |
| gradients | 21 MB | one per weight (`.grad`) |
| AdamW state `m`, `v` | 42 MB | two moments per weight → `optimizer_state_dict` in the checkpoint |
| **logits** | **105 MB** | 3 200 × 8 192 × 4 B — the biggest single activation; its gradient is another 105 MB |
| attention scores / probs per layer | ~10 MB each copy | 16 × 4 × 200 × 200 × 4 B, several copies saved for backward |
| everything else (per layer) | a few × 3.3–13 MB | `(3200, 256)` and `(3200, 1024)` activations saved for backward |

That is why the checkpoint file is **61 MB** for a 21 MB model: it also stores AdamW's `m` and `v`
(3 × 21 MB ≈ 63 MB).

---

<a id="kv"></a>

## 5. Generation without a KV cache

Every new token re-runs the **whole** prefix ([08](08_generation.md#g_loop)). For a 6-token prompt and 64 new tokens:

| | token-positions pushed through the model | relative |
|---|---:|---:|
| this repo (no cache) | Σ₍ᵢ₌₀…₆₃₎ (6 + i) = **2 400** | 35 × |
| with a KV cache | 6 + 63 ≈ **70** | 1 × |

A KV cache stores K and V of every past token per layer: `2 · L · d · 4 B` = **8 KB/token** (tiny) or 18 KB/token
(small) in FP32. Per step the GEMMs then shrink from `(T×d)·(d×d)` to `(1×d)·(d×d)` — **matrix-vector**, AI ≈ 0.5
FLOP/B → firmly **memory-bandwidth-bound**, which is why LLM decoding speed is quoted in GB/s, and why quantization
(fewer bytes per weight — your Lab 2 topic) speeds it up.

![generation cost](figures/08_generation_cost.png)

**Next:** the loop that runs all of this thousands of times → [07 Training loop](07_training_loop.md)

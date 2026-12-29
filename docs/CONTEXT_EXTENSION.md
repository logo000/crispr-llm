# Context Extension Architecture — Exact N4 Host-KV & 1M-Token BasinKV

This document explains how `CRISPR-LLM` extends effective context length to **1,000,000 tokens** on frozen hybrid Attention/DeltaNet models (`Qwen/Qwen3.5-4B`) with `< 200 MB` active GPU working-set VRAM and `0` weight edits.

---

## 1. Why Hybrid Models Break Under Naive Long Context — and How Line-A N4 Fixes It

`Qwen3.5-4B` has **32 layers**:
- **24 Gated-DeltaNet (recurrent) layers** — constant-size recurrent state that naturally decays over multi-thousand-token spans.
- **8 Full-Attention layers** (`L3, L7, L11, L15, L19, L23, L27, L31`) with `n_kv_heads = 4` and `head_dim = 256`.

Instead of compressing past chunks through a lossy bottleneck (which blurs exact identifiers like ports, hex addresses, or function names), **Line-A Exact N4 Host-KV** (`src/context_kv/eval_n4_exact_kv_proof.py`):
1. Captures exact native `(K_ref, V_ref)` **only** on the 8 Full-Attention layers.
2. Cleanly resets all 24 Gated-DeltaNet layers at chunk boundaries (`0` recurrent decay across chunks).
3. Shifts RoPE seamlessly via a 4-line `rotary_emb` offset (`position_ids + pos_offset`) so relative positions between `Q_cur` and `K_ref` match contiguous attention bit-for-bit.

---

## 2. BasinKV WHT-INT4 Pre-RoPE Compression (`3.88×` Compression, `8.448 MB / 1K tok`)

Implemented in `src/context_kv/membran_v11_3_basinkv_n4_bench_a100.py`:

```mermaid
flowchart LR
    KV["Pre-RoPE K, V (8 Full-Attn Layers, 4 KV Heads, D=256)"] --> WHT["Orthonormal FWHT (O(D log D), H @ H.T = I)"]
    WHT --> Q["Symmetric Group-128 INT4 Packing (8.448 MB / 1K tok)"]
    Q --> RAM["Pinned Host RAM (8.86 GB for 1,048,576 Tokens)"]
    KV --> SI["136-Byte SphereIndex per 256-Token Block (0.557 MB GPU VRAM for 1M Tokens)"]
    SI --> ROUTE["GPU Block Scoring (< 0.15 ms over 4,096 Blocks) -> Top-12 Blocks (3,072 tok)"]
    RAM --> PCIE["Async Double-Buffered PCIe Prefetch (copy_stream overlapped w/ 3 DeltaNet Layers)"]
    ROUTE --> PCIE
    PCIE --> INV["GPU Inverse-FWHT + RoPE -> Active Attention (153.26 MB VRAM)"]
```

### Key Building Blocks
1. **Orthonormal Fast Walsh-Hadamard Transform (`fwht_last_dim`):**
   - Exact involution ($H = H^\top$, $H H^\top = I$, $O(D \log D)$ for `head_dim = 256`).
   - Spreads outlier channel energy uniformly before quantization, preserving retrieval fidelity under INT4.
2. **Symmetric Per-Group INT4 Packing (`group_size = 128`, 2 FP16 scales per 256-dim head):**
   - `BF16 Pre-RoPE N4`: `32.768 MB / 1K tokens`
   - `WHT-INT4 Pre-RoPE N4`: **`8.448 MB / 1K tokens`** (`~3.88×` compression)
   - Full **1,048,576-token** bank (`4,096` blocks × `256` tokens) fits in **`8.86 GB` Pinned Host RAM**.
3. **136-Byte `SphereIndex` Bounding-Centroid Descriptor (GPU-Resident):**
   - Per 256-token block: `128 B` int8 centroid + `2 B` fp16 scale + `2 B` fp16 radius + `2 B` fp16 `norm_max` + `2 B` uint16 flags = **`136 bytes`**.
   - All `4,096` blocks (1M tokens) occupy **`0.557 MB` GPU VRAM** (`< 1 MB`), enabling sub-`0.15 ms` GPU scoring across 1M tokens.
4. **Async Double-Buffered PCIe Prefetch Behind 3 Frozen Gated-DeltaNet Layers:**
   - Because Qwen3.5 alternates 3 DeltaNet layers between every Full-Attention layer, `copy_stream` prefetches the Top-12 routed blocks (`3,072` tokens) from Pinned Host RAM while `compute_stream` runs the 3 DeltaNet layers.
   - Verified A100 measurements (`data/reports/qwen35_darkspace_paper_v1_abnahme.json`):
     - **`73.22 %`** PCIe transfer latency hidden behind DeltaNet compute
     - **`153.26 MB`** active GPU working-set VRAM at 1M-token capacity
     - Multi-horizon needle retrieval (`4K`, `16K`, `64K`, `128K` × 5 needles): **`18/20`** (`WHT-INT4`) vs **`17/20`** (`BF16`)

---

## 3. 1M-Prototype SplitProtoVault (`V11.1`) & Native `llama.cpp` KV-Pull

- **`V11.1` 1M SplitProtoVault:** `1,048,576` prototypes in **`122.35 MB` VRAM**, **`0.2501 ms`** CUDAGraph lookup, **`56.86 GB/s`** hot-swap.
- **Native `llama.cpp` Q-Adapter Hook (`llama_cpp_patch/src/llama-membran.h`):** Low-rank query adapter (`q_A [n_embd, r]`, `q_B [r, q_dim]`) on global-attention layers + C++ tools `llama_cpp_patch/examples/membran-kvpull/` and `membran-pull-e2e/`.

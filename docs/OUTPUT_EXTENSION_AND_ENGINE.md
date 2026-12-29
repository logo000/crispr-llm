# Output & Generation Extension — Patched `llama.cpp` Engine Layer

This document explains how `CRISPR-LLM` extends and steers token generation on frozen models inside `llama.cpp` (`8e23278c7c36f4429fb237467d50e2935a91e655`) with **bit-exact `0.000000e+00` zero drift** whenever an extension is inactive or its gate does not fire.

---

## 1. Native `llama-membran.{cpp,h}` — Four Zero-Drift Runtime Hooks

Implemented in `llama_cpp_patch/src/llama-membran.{cpp,h}` (graph-reuse safe via explicit `version` counter checked in `llama_context::process_ubatch`):

1. **Single-Pass Native Capture `(a)`:**
   - Captures post-block residual `l_out[il]` and post-norm/RoPE Global-Attention `Q/K/V` (`L5, 11, 17, 23`) in a single forward pass without modifying the compute graph output.
2. **Native Symbiont Network `snet` `(b)`:**
   - Reads `l_out[snet_read_layer]` -> optional normalization (`mu`, `inv_sd`) -> 2-layer MLP (`W1/b1`, ReLU/SiLU, `W2/b2`) -> `M` decision channels -> optional residual write `Wwrite` at `snet_write_layer`.
   - When `snet_write_scale == 0.0` (read-only), no write node is added (`0-ULP` identical to upstream).
3. **Multi-Layer Gated Sidechain `mside` `(b2)` & Stateful GRU Symbiont `symb` `(b3)`:**
   - `mside`: Applies per-layer low-rank residual adapters (`A [n_embd, r]`, `B [r, n_embd]`, optional shift `d`) gated by a hard-zero-clamped `[0, 1]` decision channel from `snet`.
   - `symb`: Maintains a persistent recurrent GRU state `symb_h_dev [H]` on device across decoding steps, enabling multi-token state tracking outside host weights.
4. **Global-Attention Q-Adapter `(c)`:**
   - Low-rank Q-projection hook (`q_A`, `q_B`) on global-attention layers for N4 KV-pull.

---

## 2. Native `llama-qwen35-gfm.{cpp,h}` — 1,536-Byte Complex GFM-0.2 Steering

A tiny, gradient-free complex dynamical controller that monitors every generated token and intervenes only on detected loops or conjunctive knowledge-pull triggers:

- **Persistent Material = Exact `1,536` Raw Bytes (`complex128`):**
  - `768 B` Law carrier `M[3, 4, 4]` (3 non-commuting complex `4×4` operators, direct imprint, `0` backprop).
  - `768 B` Relation carrier `R[3, 4, 4]` (asymmetric conjunctive left/right role binding).
- **Read Path (`~2 us/token`):** Projects `l_out[20]` into `24` floats (`u_L in C^4`, `u_R in C^4`, `deja_vu in R^8`, `96 B/token` GPU->CPU) without touching the residual stream.
- **Transient Complex Field & Deja-Vu Ring Buffer:**
  - Evolves `z_field in C^4`, endogenous bistable attractors `attractor[3]` (`decay = 0.92`, `self_feedback = 0.25`), and a `16`-slot Deja-Vu repetition buffer (`dejavu_thr = 0.90`), cleanly reset at `pos[0] == 0`.
  - Uses true complex adjoint $G^H$ (not $G^{-1}$).
- **Gated Write Path (`l_out[28]`):** Writes `write_delta_dev` (mode 1 = loop-break, mode 2 = pull/focus) **only** when `write_scale != 0` and attractor 1 or 2 is active; `0.000000e+00` bit-identical otherwise.

---

## 3. Native `llama-qwen35-loop.{cpp,h}` — Workspace-Loop, Prompt-Docking & 1-ms Holo Organ

Extends generation depth and local output correction **without duplicating KV-cache or corrupting DeltaNet state**:

1. **10-Microsecond CPU Prompt-Docking Router (`pos[0] == 0`):**
   - Evaluates a precomputed vocabulary projection (`router_tok_proj`) at prefill.
   - If `g_dock == 0` (e.g., control prompts `C01..C03`), **zero extra graph ops** are added (`0.000e+00` bit-identical).
2. **Zero-KV-Duplication Latent Workspace-Loop:**
   - **Pass 0** runs full hybrid Attention + DeltaNet once (plus optional permanent low-rank Pass-0 Matrix-Fix imprint `B @ silu(A @ attn_post_norm)` on `L12..L31`).
   - **Passes `p = 1..T-1`** refine the latent workspace strictly through `WorkspaceEntry` + **8 frozen SwiGLU FFNs (`L12..L19`)** + `CrossPassMixer` + `LoopCD-Hidden` extrapolation — leaving KV-cache and DeltaNet states untouched and staying 100 % compatible with `--spec-type draft-mtp`.
3. **1-ms Holographic Null-Space Imprint Organ (`qwen35_holo_weights` on `L30` `ffn_down`):**
   - Formula: `c = W_org @ par; act = clamp(c, 0, 1.5) * step(c - floor); ffn_out += D_org @ act`.
   - When `c <= floor` (all controls and normal tokens): `delta == 0.000000e+00` bit-identical.

---

## 4. High-Throughput Continuous Batching & Native Tools

- `src/context_kv/apply_continuous_batch_3000tps_patch.py` — Continuous batching throughput patch.
- `llama_cpp_patch/examples/` — 5 standalone C++ binaries (`membran-kvpull`, `membran-pull-e2e`, `membran-real-bench`, `membran-sidechain`, `membran-verify`).
- Build instructions: see [llama_cpp_patch/README.md](../llama_cpp_patch/README.md).

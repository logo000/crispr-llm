#pragma once

// [MEMBRAN-Loop v1] Native Workspace-Loop + Pass-0 Matrix-Fix Imprint + Prompt-Docking Router
// for Qwen3.5-4B-MTP (and any Qwen3.5 dense trunk).
//
// Guarantees:
//   1. When MEMBRAN_LOOP_FILE is unset -> 0 extra graph ops, 0.000e+00 bit-identical to upstream.
//   2. When Prompt-Docking Router latches g_dock == 0 (e.g., non-3D controls C01..C03) ->
//      0 extra graph ops, 0.000e+00 bit-identical to upstream.
//   3. Zero KV-cache duplication and zero DeltaNet state corruption: Pass 0 runs full hybrid
//      Attention/DeltaNet once; Passes p = 1..T-1 refine the latent workspace through
//      WorkspaceEntry + 8 frozen SwiGLU FFNs (L12..L19) + CrossPassMixer + LoopCD-Hidden.
//   4. 100% compatible with --spec-type draft-mtp and MEMBRAN_RECR_INJECT.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <string>
#include <vector>

struct llama_model;
struct llama_ubatch;

struct qwen35_loop_weights {
    bool     loaded        = false;
    uint32_t n_embd        = 0;
    uint32_t n_ff          = 0;
    uint32_t n_layer       = 0;
    uint32_t loop_start    = 12;
    uint32_t loop_end      = 20;
    uint32_t imprint_start = 12;
    uint32_t imprint_end   = 32;
    uint32_t max_passes    = 3;
    uint32_t r_entry       = 32;
    uint32_t r_mix         = 16;
    uint32_t r_imprint     = 32;
    uint32_t n_vocab       = 0;
    uint32_t router_proj_d = 8;
    uint32_t router_hid    = 16;
    float    router_thresh = 0.0f;

    // Runtime configuration (from env vars)
    int   n_passes      = 2;     // MEMBRAN_LOOP_T (1..max_passes)
    float alpha_cd      = 0.0f;  // MEMBRAN_LOOP_CD (LoopCD-Hidden extrapolation)
    float imprint_scale = 1.0f;  // MEMBRAN_LOOP_IMPRINT_SCALE
    float loop_scale    = 1.0f;  // MEMBRAN_LOOP_SCALE
    int   force_gate    = -1;    // MEMBRAN_LOOP_FORCE_GATE (-1=router, 0=off, 1=on)

    // Latched prompt-docking router decision (updated on prefill pos[0] == 0)
    bool  gate_active     = false;
    float last_gate_logit = 0.0f;

    // CPU-resident Prompt-Docking Router (10 microseconds at prefill pos[0] == 0!)
    // router_tok_proj: [n_vocab * router_proj_d] float32 (precomputed tok_embd @ W0)
    std::vector<float> router_tok_proj;
    std::vector<float> router_w1; // [router_hid * router_proj_d]
    std::vector<float> router_b1; // [router_hid]
    std::vector<float> router_w2; // [router_hid]
    float              router_b2 = 0.0f;

    // GPU-resident GGML weights (allocated on same backend device as trunk layers)
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    // 1. Permanent Pass-0 Matrix-Fix Imprint on L[imprint_start .. imprint_end)
    //    delta = imprint_B[k] @ silu(imprint_A[k] @ attn_post_norm)
    std::vector<ggml_tensor *> imprint_A; // [n_embd, r_imprint]
    std::vector<ggml_tensor *> imprint_B; // [r_imprint, n_embd]

    // 2. WorkspaceEntry (anchor-grounded recurrent entry gate for pass p >= 1)
    ggml_tensor * entry_norm_s = nullptr; // [n_embd]
    ggml_tensor * entry_norm_a = nullptr; // [n_embd]
    ggml_tensor * entry_A      = nullptr; // [2 * n_embd, r_entry]
    ggml_tensor * entry_B      = nullptr; // [r_entry, n_embd]
    std::vector<float> entry_g_anchor;    // [max_passes] -> scalar tanh(entry_g_anchor[p])

    // 3. Per-layer CrossPassMixer + frozen-FFN pass gate on L[loop_start .. loop_end)
    std::vector<ggml_tensor *> mix_A;     // [n_embd, r_mix]
    std::vector<ggml_tensor *> mix_B;     // [r_mix, n_embd]
    // loop_gate[p * n_loop_layers + k] -> scalar tanh(...) gating frozen FFN reuse
    std::vector<float> loop_gate;
    // mix_scale[p * n_loop_layers + k] -> scalar scale on CrossPassMixer output
    std::vector<float> mix_scale;
};

// Singleton-per-model helper (lazy-loaded on first graph build when MEMBRAN_LOOP_FILE is set).
qwen35_loop_weights * qwen35_loop_get(const llama_model & model);

// Evaluates/updates latched prompt-docking gate from ubatch tokens when pos[0] == 0.
// Returns true iff loop/imprint should be active for this ubatch.
bool qwen35_loop_should_activate(qwen35_loop_weights * w, const llama_ubatch & ubatch);

// [MEMBRAN-Holo v1] Gradient-free 1-ms Holographic Null-Space Imprint Organ on ffn_down (L30).
// Formula: c = W_org @ par; act = clamp(c, 0, 1.5) * step(c - floor); ffn_out += D_org @ act
// When c <= floor (all controls C01..C03 and normal tokens): delta == 0.000000e+00 bit-identical!
struct qwen35_holo_weights {
    bool     loaded = false;
    uint32_t layer  = 30;
    uint32_t K      = 0;
    uint32_t n_ff   = 9216;
    uint32_t n_embd = 2560;
    float    floor  = 0.45f;
    float    scale  = 1.0f; // MEMBRAN_HOLO_SCALE

    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor * W_org   = nullptr; // [n_ff, K]
    ggml_tensor * D_org   = nullptr; // [K, n_embd]
    ggml_tensor * floor_t = nullptr; // [1]
};

qwen35_holo_weights * qwen35_holo_get(const llama_model & model);

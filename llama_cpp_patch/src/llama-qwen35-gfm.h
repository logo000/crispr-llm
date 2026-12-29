#pragma once

// [MEMBRAN GFM-Symbiont v1] Unified Line 2 (GFM-0.2) + Line 3 (Pandora N1-N4 snet) for Qwen3.5.
//
// Core properties:
//   1. Persistent GFM-0.2 material = exact 1,536 raw bytes (complex128):
//        - 768 B Law carrier      M[3, 4, 4] (3 non-commuting complex 4x4 operators, direct imprint, 0 backprop)
//        - 768 B Relation carrier R[3, 4, 4] (conjunctive left/right role binding, asymmetric)
//   2. Reads every token natively from l_out[read_layer] via tiny 24-float GPU->CPU projection
//      (96 bytes/token, ~2 us/token), leaving l_out completely untouched on the read path.
//   3. Transient complex control/attractor field z_t in C^4 + endogenous bistable attractors a[3]
//      + 16-slot Deja-Vu ring buffer (Pandora §6.8), reset cleanly on every new request (pos[0] == 0).
//   4. Exact 0.000000e+00 bit-identity guarantee:
//        - When MEMBRAN_GFM_FILE is unset -> 0 extra graph ops.
//        - When write_scale == 0.0 or no steering attractor active -> 0 write ops on residual stream.
//   5. True complex adjoint G^H (NOT G^-1) and full causal relation telemetry (MEMBRAN_GFM_LOG).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <array>
#include <complex>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_ubatch;

struct qwen35_gfm_state {
    static constexpr int N_CTRL   = 3;
    static constexpr int D_CPLX   = 4;
    static constexpr int PROJ_DIM = 24; // 8 (u_L in C^4) + 8 (u_R in C^4) + 8 (deja_vu in R^8)
    static constexpr int MEM_SLOTS = 16;

    bool     loaded      = false;
    uint32_t read_layer  = 20;
    uint32_t write_layer = 28;
    uint32_t n_embd      = 2560;

    // Runtime configuration (loaded from GFM1 header, overridable via env vars)
    float write_scale   = 0.0f;  // 0.0 => neutral/read-only (0.000e+00 bit-identical)
    float thr_loop      = 0.35f; // relation threshold for loop-break attractor (ctrl 1)
    float thr_pull      = 0.35f; // relation threshold for knowledge-pull attractor (ctrl 2)
    float decay         = 0.92f; // endogenous attractor decay
    float self_feedback = 0.25f; // nonlinear bistable attractor self-sustain
    float dejavu_thr    = 0.90f; // cosine threshold for deja-vu repetition detector

    // ---- Exact 1,536-byte GFM-0.2 Persistent Material (complex128) ----
    // M[k][out][in]: 3 x 4 x 4 x 16 B = 768 bytes
    std::complex<double> M[N_CTRL][D_CPLX][D_CPLX];
    // R[r][left][right]: 3 x 4 x 4 x 16 B = 768 bytes
    std::complex<double> R[N_CTRL][D_CPLX][D_CPLX];

    // ---- Native Qwen3.5 Read/Write Interface ----
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor * P_read          = nullptr; // [n_embd, PROJ_DIM] fp32 on device
    ggml_tensor * write_delta_dev = nullptr; // [n_embd] fp32 on device (updated only when steering active)

    // Host steering basis directions [2][n_embd] (mode 1 = loop-break, mode 2 = pull/focus)
    std::vector<float> W_steer_host;

    // Per-cgraph output handle for tiny [PROJ_DIM, n_tokens] projection (graph-reuse safe!)
    mutable std::unordered_map<const ggml_cgraph *, ggml_tensor *> read_proj_by_gf;

    // ---- Transient Request Field (reset on pos[0] == 0) ----
    std::complex<double> z_field[D_CPLX];
    double               attractor[N_CTRL] = { 1.0, 0.0, 0.0 };
    double               last_rel_ev[N_CTRL] = { 0.0, 0.0, 0.0 };
    float                last_dejavu_max = 0.0f;
    int                  dejavu_hits     = 0;
    int                  dejavu_count    = 0;
    int                  dejavu_head     = 0;
    float                dejavu_mem[MEM_SLOTS][8];

    bool     write_active    = false; // true iff write_scale != 0 && attractor[1 or 2] active
    bool     pull_requested  = false; // N4 pull signal raised by conjunctive relation attractor
    uint64_t request_id      = 0;
    uint64_t request_tokens  = 0;

    // Timing & telemetry
    uint64_t total_steps   = 0;
    double   total_step_us = 0.0;
    double   last_step_us  = 0.0;
    std::string log_path;

    // Reset transient field for a fresh request
    void reset_transient();

    // Pure GFM-0.2 complex dynamics step (exposed for both runtime & exact unit verification)
    void step_complex(const std::complex<double> u_L[D_CPLX],
                      const std::complex<double> u_R[D_CPLX],
                      double dejavu_sim);
};

// Lazy singleton loader (active only when MEMBRAN_GFM_FILE is set).
qwen35_gfm_state * qwen35_gfm_get(const llama_model & model);

// Called in llama_context::graph_reserve / process_ubatch BEFORE build_graph.
// Resets transient field when pos[0] == 0, updates device steering vector if active,
// and returns a version bit to mix into graph-reuse invalidation.
uint64_t qwen35_gfm_prepare_ubatch(qwen35_gfm_state * g, const llama_ubatch & ubatch);

// Called in llama_context::process_ubatch AFTER graph_compute (synchronized).
// Reads the tiny 24-float projection per token and advances the GFM-0.2 complex state.
void qwen35_gfm_post_compute(qwen35_gfm_state * g, const ggml_cgraph * gf);

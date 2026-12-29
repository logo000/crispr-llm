#pragma once

// [MEMBRAN v2] Clean, minimal native runtime hooks for Gemma-4 / Nemotron-3.5-Bolt E4B.
// Design guarantees:
//   1. Bit-identical to upstream when inactive (zero extra graph ops).
//   2. Bit-identical to upstream when snet is loaded in neutral/read-only mode (write_scale == 0
//      or Wwrite == 0).
//   3. Graph-reuse safe via explicit `version` counter checked in llama_context::process_ubatch.
//   4. Three clean building blocks:
//        (a) Native capture of l_out[il] and global-attention Q/K/V (L5,11,17,23) in one pass
//        (b) Native Symbiont Network `snet` (read l_out -> MLP -> decisions -> optional residual write)
//        (c) Native low-rank Q-adapter hook on global attention layers (for N4 Global-KV Pull)

#include "llama.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <vector>

struct llama_model;

struct llama_membran_tensor_copy {
    int32_t layer = -1;
    int64_t ne[4] = { 0, 0, 0, 0 };
    std::vector<float> data;
};

struct llama_membran_mside_layer {
    int32_t       layer = -1;
    float         scale = 1.0f;
    ggml_tensor * mu    = nullptr; // [n_embd] (optional input centering)
    ggml_tensor * A     = nullptr; // [n_embd, r] (optional low-rank down-proj)
    ggml_tensor * B     = nullptr; // [r, n_embd] (optional low-rank up-proj)
    ggml_tensor * d     = nullptr; // [n_embd] (optional layer shift)
};

struct llama_membran {
    uint64_t version = 1; // bump on any structural/config change to invalidate graph reuse

    // ---- (a) Native Capture ----
    std::vector<int32_t> cap_lout_layers; // layers whose post-block residual `l_out` is captured
    std::vector<int32_t> cap_qkv_layers;  // layers whose post-norm/RoPE Q, K, V are captured
    bool                 cap_keep_all_rows = false;

    mutable std::vector<ggml_tensor *> cap_lout_nodes;
    mutable std::vector<ggml_tensor *> cap_q_nodes;
    mutable std::vector<ggml_tensor *> cap_k_nodes;
    mutable std::vector<ggml_tensor *> cap_v_nodes;

    mutable std::vector<llama_membran_tensor_copy> host_lout;
    mutable std::vector<llama_membran_tensor_copy> host_q;
    mutable std::vector<llama_membran_tensor_copy> host_k;
    mutable std::vector<llama_membran_tensor_copy> host_v;

    // ---- (b) Native Symbiont Network `snet` (N1-N3) ----
    bool    snet_loaded      = false;
    bool    snet_enabled     = false;
    int32_t snet_read_layer  = -1;
    int32_t snet_write_layer = -1;
    int32_t snet_act         = 0;    // 0 = ReLU, 1 = SiLU
    int32_t snet_hidden      = 0;    // K
    int32_t snet_n_dec       = 0;    // M
    float   snet_write_scale = 0.0f; // 0.0 => read-only / no write node added
    bool    snet_force_write_node = false; // for testing zero-init Wwrite bit-identity

    ggml_tensor * snet_mu     = nullptr; // [n_embd] (optional)
    ggml_tensor * snet_inv_sd = nullptr; // [n_embd] (optional)
    ggml_tensor * snet_W1     = nullptr; // [n_embd, K]
    ggml_tensor * snet_b1     = nullptr; // [K]
    ggml_tensor * snet_W2     = nullptr; // [K, M]
    ggml_tensor * snet_b2     = nullptr; // [M]
    ggml_tensor * snet_Wwrite = nullptr; // [K, n_embd] (optional)

    mutable ggml_tensor * snet_h_node   = nullptr; // per graph build: [K, n_rows]
    mutable ggml_tensor * snet_dec_node = nullptr; // per graph build: [M, n_rows]
    mutable llama_membran_tensor_copy host_snet_dec;
    mutable double last_snet_read_us = 0.0;

    // ---- (b2) Multi-layer snet-gated Sidechain `mside` ----
    bool    mside_loaded           = false;
    bool    mside_enabled          = false;
    bool    mside_gated            = true;
    bool    mside_force_write_node = false;
    int32_t mside_act              = 0;    // 0 = linear, 1 = ReLU, 2 = SiLU
    int32_t mside_gate_idx         = 0;    // channel in snet dec [0..M-1]
    float   mside_scale            = 1.0f;
    std::vector<llama_membran_mside_layer> mside_layers;

    mutable ggml_tensor * mside_gate_node = nullptr; // per graph build: [1, n_rows], hard-zero clamped [0,1]

    // ---- (b3) Native Stateful GRU Symbiont Network `symb` (N1) ----
    bool    symb_loaded   = false;
    bool    symb_enabled  = false;
    bool    symb_gated    = true;
    int32_t symb_layer    = -1;
    int32_t symb_hidden   = 0;
    int32_t symb_gate_idx = 0;
    float   symb_scale    = 1.0f;

    ggml_tensor * symb_mu    = nullptr; // [n_embd]
    ggml_tensor * symb_W_in  = nullptr; // [n_embd, H]
    ggml_tensor * symb_b_in  = nullptr; // [H]
    ggml_tensor * symb_W_ih  = nullptr; // [H, 3*H]
    ggml_tensor * symb_b_ih  = nullptr; // [3*H]
    ggml_tensor * symb_W_hh  = nullptr; // [H, 3*H]
    ggml_tensor * symb_b_hh  = nullptr; // [3*H]
    ggml_tensor * symb_W_out = nullptr; // [H, n_embd]
    ggml_tensor * symb_b_out = nullptr; // [n_embd]
    ggml_tensor * symb_h_dev = nullptr; // [H] persistent recurrent state on device

    mutable ggml_tensor * symb_h_out_node = nullptr; // per graph build: [H] final state copied back to symb_h_dev
    mutable std::vector<float> symb_h_host;          // host scratch [H]

    // ---- (c) Global-Attention Q-Adapter hook (N4) ----
    bool  q_adapter_enabled = false;
    float q_alpha           = 0.0f;
    std::vector<ggml_tensor *> q_A; // [n_layer], each [n_embd, r]
    std::vector<ggml_tensor *> q_B; // [n_layer], each [r, q_dim]

    // Backing storage for device tensors
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;

    // ---- Helpers ----
    void reset_graph_nodes() const {
        cap_lout_nodes.assign(cap_lout_layers.size(), nullptr);
        cap_q_nodes.assign(cap_qkv_layers.size(), nullptr);
        cap_k_nodes.assign(cap_qkv_layers.size(), nullptr);
        cap_v_nodes.assign(cap_qkv_layers.size(), nullptr);
        snet_h_node     = nullptr;
        snet_dec_node   = nullptr;
        mside_gate_node = nullptr;
        symb_h_out_node = nullptr;
    }

    int find_cap_lout(int il) const {
        for (size_t i = 0; i < cap_lout_layers.size(); ++i) {
            if (cap_lout_layers[i] == il) return (int) i;
        }
        return -1;
    }

    int find_cap_qkv(int il) const {
        for (size_t i = 0; i < cap_qkv_layers.size(); ++i) {
            if (cap_qkv_layers[i] == il) return (int) i;
        }
        return -1;
    }

    bool snet_active() const {
        return snet_loaded && snet_enabled && snet_read_layer >= 0 && snet_W1 && snet_W2;
    }

    bool snet_writes_at(int il) const {
        if (!snet_active()) return false;
        if (il != snet_write_layer || snet_Wwrite == nullptr) return false;
        return snet_force_write_node || (snet_write_scale != 0.0f);
    }

    bool mside_active() const {
        if (!mside_loaded || !mside_enabled || mside_layers.empty()) return false;
        if (!mside_force_write_node && mside_scale == 0.0f) return false;
        if (mside_gated && !snet_active()) return false;
        return true;
    }

    bool symb_active() const {
        if (!symb_loaded || !symb_enabled || symb_layer < 0 || symb_hidden <= 0) return false;
        if (symb_scale == 0.0f) return false;
        if (!symb_W_in || !symb_W_ih || !symb_W_hh || !symb_W_out || !symb_h_dev) return false;
        if (symb_gated && !snet_active()) return false;
        return true;
    }

    bool symb_writes_at(int il) const {
        return symb_active() && il == symb_layer;
    }

    bool needs_gate_node() const {
        return (mside_active() && mside_gated) || (symb_active() && symb_gated);
    }

    int find_mside_layer(int il) const {
        if (!mside_active()) return -1;
        for (size_t i = 0; i < mside_layers.size(); ++i) {
            if (mside_layers[i].layer == il) return (int) i;
        }
        return -1;
    }

    bool has_q_adapter(int il) const {
        return q_adapter_enabled && q_alpha != 0.0f &&
               il >= 0 && il < (int) q_A.size() && q_A[il] != nullptr && q_B[il] != nullptr;
    }

    bool needs_disable_prune_shared(int n_layer_kv_from_start) const {
        if (!cap_keep_all_rows) return false;
        for (int il : cap_lout_layers) {
            if (il >= n_layer_kv_from_start) return true;
        }
        for (int il : cap_qkv_layers) {
            if (il >= n_layer_kv_from_start) return true;
        }
        if (snet_active() && (snet_read_layer >= n_layer_kv_from_start || snet_write_layer >= n_layer_kv_from_start)) {
            return true;
        }
        if (mside_active()) {
            for (const auto & L : mside_layers) {
                if (L.layer >= n_layer_kv_from_start) return true;
            }
        }
        if (symb_active() && symb_layer >= n_layer_kv_from_start) {
            return true;
        }
        return false;
    }

    bool any_readout() const {
        return !cap_lout_layers.empty() || !cap_qkv_layers.empty() || snet_active() || symb_active();
    }

    bool any_active() const {
        return any_readout() || q_adapter_enabled || mside_active() || symb_active();
    }
};

// Lifecycle & readout helpers (implemented in llama-membran.cpp)
void llama_membran_post_compute(const llama_membran & m);
bool llama_membran_snet_load_impl(llama_model & model, const char * path);
bool llama_membran_snet_init_null_impl(
        llama_model & model,
        int32_t read_layer,
        int32_t write_layer,
        int32_t hidden_k,
        int32_t n_dec,
        bool    include_zero_write);
bool llama_membran_mside_init_null_impl(
        llama_model   & model,
        int32_t         read_layer,
        const int32_t * write_layers,
        int32_t         n_write_layers,
        int32_t         rank,
        int32_t         hidden_k,
        int32_t         n_dec,
        bool            gated,
        bool            include_zero_write);

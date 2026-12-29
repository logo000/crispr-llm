#include "llama-membran.h"

#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "gguf.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <string>

static std::atomic<uint64_t> g_membran_version{ 1 };
static inline uint64_t next_membran_version() {
    return g_membran_version.fetch_add(1, std::memory_order_relaxed) + 1;
}

static void copy_tensor_to_host_f32(ggml_tensor * t, int32_t layer, llama_membran_tensor_copy & dst) {
    dst.layer = layer;
    for (int d = 0; d < 4; ++d) dst.ne[d] = 0;
    dst.data.clear();
    if (!t || !t->buffer) return;

    for (int d = 0; d < 4; ++d) dst.ne[d] = t->ne[d];
    const int64_t n = ggml_nelements(t);
    if (n <= 0) return;

    if (t->type == GGML_TYPE_F32) {
        dst.data.resize((size_t) n);
        ggml_backend_tensor_get(t, dst.data.data(), 0, (size_t) n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp((size_t) n);
        ggml_backend_tensor_get(t, tmp.data(), 0, (size_t) n * sizeof(ggml_fp16_t));
        dst.data.resize((size_t) n);
        ggml_fp16_to_fp32_row(tmp.data(), dst.data.data(), n);
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> tmp((size_t) n);
        ggml_backend_tensor_get(t, tmp.data(), 0, (size_t) n * sizeof(ggml_bf16_t));
        dst.data.resize((size_t) n);
        ggml_bf16_to_fp32_row(tmp.data(), dst.data.data(), n);
    } else {
        LLAMA_LOG_WARN("%s: unsupported capture tensor type %d for layer %d\n", __func__, (int) t->type, layer);
    }
}

void llama_membran_post_compute(const llama_membran & m) {
    // 1. Copy captured l_out tensors
    if (!m.cap_lout_layers.empty()) {
        m.host_lout.resize(m.cap_lout_layers.size());
        for (size_t i = 0; i < m.cap_lout_layers.size(); ++i) {
            ggml_tensor * t = (i < m.cap_lout_nodes.size()) ? m.cap_lout_nodes[i] : nullptr;
            copy_tensor_to_host_f32(t, m.cap_lout_layers[i], m.host_lout[i]);
        }
    }

    // 2. Copy captured Q/K/V tensors
    if (!m.cap_qkv_layers.empty()) {
        const size_t n = m.cap_qkv_layers.size();
        m.host_q.resize(n);
        m.host_k.resize(n);
        m.host_v.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const int32_t il = m.cap_qkv_layers[i];
            copy_tensor_to_host_f32(i < m.cap_q_nodes.size() ? m.cap_q_nodes[i] : nullptr, il, m.host_q[i]);
            copy_tensor_to_host_f32(i < m.cap_k_nodes.size() ? m.cap_k_nodes[i] : nullptr, il, m.host_k[i]);
            copy_tensor_to_host_f32(i < m.cap_v_nodes.size() ? m.cap_v_nodes[i] : nullptr, il, m.host_v[i]);
        }
    }

    // 3. Copy snet decisions readout & time it
    if (m.snet_active() && m.snet_dec_node != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        copy_tensor_to_host_f32(m.snet_dec_node, m.snet_read_layer, m.host_snet_dec);
        const auto t1 = std::chrono::steady_clock::now();
        m.last_snet_read_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    // 4. Persist stateful GRU Symbiont N1 hidden state back into symb_h_dev
    if (m.symb_active() && m.symb_h_out_node != nullptr && m.symb_h_out_node->buffer && m.symb_h_dev && m.symb_h_dev->buffer) {
        const size_t nbytes = (size_t) m.symb_hidden * sizeof(float);
        m.symb_h_host.resize((size_t) m.symb_hidden);
        ggml_backend_tensor_get(m.symb_h_out_node, m.symb_h_host.data(), 0, nbytes);
        ggml_backend_tensor_set(m.symb_h_dev, m.symb_h_host.data(), 0, nbytes);
    }
}

static llama_membran & ensure_membran(llama_model & model) {
    if (!model.membran) {
        model.membran = std::make_unique<llama_membran>();
        model.membran->version = next_membran_version();
    }
    return *model.membran;
}

static void clear_snet_storage(llama_membran & m) {
    m.snet_loaded = false;
    m.snet_enabled = false;
    m.snet_read_layer = -1;
    m.snet_write_layer = -1;
    m.snet_hidden = 0;
    m.snet_n_dec = 0;
    m.snet_write_scale = 0.0f;
    m.snet_force_write_node = false;
    m.snet_mu = nullptr;
    m.snet_inv_sd = nullptr;
    m.snet_W1 = nullptr;
    m.snet_b1 = nullptr;
    m.snet_W2 = nullptr;
    m.snet_b2 = nullptr;
    m.snet_Wwrite = nullptr;
    m.snet_h_node = nullptr;
    m.snet_dec_node = nullptr;
    m.host_snet_dec.data.clear();
    m.mside_loaded = false;
    m.mside_enabled = false;
    m.mside_gated = true;
    m.mside_force_write_node = false;
    m.mside_act = 0;
    m.mside_gate_idx = 0;
    m.mside_scale = 1.0f;
    m.mside_layers.clear();
    m.mside_gate_node = nullptr;
    m.symb_loaded   = false;
    m.symb_enabled  = false;
    m.symb_gated    = true;
    m.symb_layer    = -1;
    m.symb_hidden   = 0;
    m.symb_gate_idx = 0;
    m.symb_scale    = 1.0f;
    m.symb_mu       = nullptr;
    m.symb_W_in     = nullptr;
    m.symb_b_in     = nullptr;
    m.symb_W_ih     = nullptr;
    m.symb_b_ih     = nullptr;
    m.symb_W_hh     = nullptr;
    m.symb_b_hh     = nullptr;
    m.symb_W_out    = nullptr;
    m.symb_b_out    = nullptr;
    m.symb_h_dev    = nullptr;
    m.symb_h_out_node = nullptr;
    m.symb_h_host.clear();
    // Free backing buffers if q_adapter isn't using them (currently snet owns ctxs/bufs)
    if (!m.q_adapter_enabled) {
        m.bufs.clear();
        m.ctxs.clear();
    }
}

bool llama_membran_mside_init_null_impl(
        llama_model   & model,
        int32_t         read_layer,
        const int32_t * write_layers,
        int32_t         n_write_layers,
        int32_t         rank,
        int32_t         hidden_k,
        int32_t         n_dec,
        bool            gated,
        bool            include_zero_write) {
    const int n_layer = (int) model.hparams.n_layer();
    const int64_t n_embd = model.hparams.n_embd;

    if (read_layer < 0 || read_layer >= n_layer || hidden_k <= 0 || n_dec <= 0 ||
        !write_layers || n_write_layers <= 0 || rank <= 0) {
        LLAMA_LOG_ERROR("%s: invalid params read=%d n_write=%d rank=%d K=%d M=%d\n",
                        __func__, read_layer, n_write_layers, rank, hidden_k, n_dec);
        return false;
    }
    for (int32_t i = 0; i < n_write_layers; ++i) {
        const int32_t wl = write_layers[i];
        if (wl < 0 || wl >= n_layer || (gated && wl < read_layer)) {
            LLAMA_LOG_ERROR("%s: invalid mside write_layer[%d]=%d (read=%d, n_layer=%d, gated=%d)\n",
                            __func__, i, wl, read_layer, n_layer, (int) gated);
            return false;
        }
    }

    auto & m = ensure_membran(model);
    clear_snet_storage(m);

    ggml_backend_buffer_type_t buft = model.select_buft(read_layer);
    const size_t n_tensors = 4 + (size_t) n_write_layers * 3;
    ggml_init_params gp = { (n_tensors + 4) * ggml_tensor_overhead() + 4096, nullptr, /*no_alloc=*/ true };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return false;
    m.ctxs.emplace_back(ctx);

    m.snet_W1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hidden_k);
    m.snet_b1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_k);
    m.snet_W2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_k, n_dec);
    m.snet_b2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dec);
    ggml_set_name(m.snet_W1, "snet.W1");
    ggml_set_name(m.snet_b1, "snet.b1");
    ggml_set_name(m.snet_W2, "snet.W2");
    ggml_set_name(m.snet_b2, "snet.b2");

    m.mside_layers.resize((size_t) n_write_layers);
    for (int32_t i = 0; i < n_write_layers; ++i) {
        auto & L = m.mside_layers[(size_t) i];
        L.layer = write_layers[i];
        L.scale = 1.0f;
        L.A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, rank);
        L.B = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n_embd);
        L.d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd);
        ggml_format_name(L.A, "mside.%d.A", i);
        ggml_format_name(L.B, "mside.%d.B", i);
        ggml_format_name(L.d, "mside.%d.d", i);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate mside buffer\n", __func__);
        clear_snet_storage(m);
        return false;
    }
    ggml_backend_buffer_clear(buf, 0); // all weights exactly 0.0f
    m.bufs.emplace_back(buf);

    m.snet_loaded      = true;
    m.snet_enabled     = true;
    m.snet_read_layer  = read_layer;
    m.snet_write_layer = read_layer;
    m.snet_act         = 0;
    m.snet_hidden      = hidden_k;
    m.snet_n_dec       = n_dec;
    m.snet_write_scale = 0.0f;
    m.snet_force_write_node = false;

    m.mside_loaded           = true;
    m.mside_enabled          = true;
    m.mside_gated            = gated;
    m.mside_force_write_node = include_zero_write;
    m.mside_act              = 0;
    m.mside_gate_idx         = 0;
    m.mside_scale            = include_zero_write ? 1.0f : 0.0f;
    m.version = next_membran_version();

    LLAMA_LOG_INFO("%s: initialized null mside (read=L%d, n_layers=%d, rank=%d, gated=%d, zero_write=%d)\n",
                   __func__, read_layer, n_write_layers, rank, (int) gated, (int) include_zero_write);
    return true;
}

bool llama_membran_snet_init_null_impl(
        llama_model & model,
        int32_t read_layer,
        int32_t write_layer,
        int32_t hidden_k,
        int32_t n_dec,
        bool    include_zero_write) {
    const int n_layer = (int) model.hparams.n_layer();
    const int64_t n_embd = model.hparams.n_embd;

    if (read_layer < 0 || read_layer >= n_layer || hidden_k <= 0 || n_dec <= 0) {
        LLAMA_LOG_ERROR("%s: invalid params read=%d write=%d K=%d M=%d (n_layer=%d)\n",
                        __func__, read_layer, write_layer, hidden_k, n_dec, n_layer);
        return false;
    }
    if (write_layer < 0) write_layer = read_layer;
    if (write_layer < read_layer || write_layer >= n_layer) {
        LLAMA_LOG_ERROR("%s: invalid write_layer=%d (must be in [%d, %d))\n",
                        __func__, write_layer, read_layer, n_layer);
        return false;
    }

    auto & m = ensure_membran(model);
    clear_snet_storage(m);

    ggml_backend_buffer_type_t buft = model.select_buft(read_layer);
    const size_t n_tensors = include_zero_write ? 6 : 5;
    ggml_init_params gp = { n_tensors * ggml_tensor_overhead() + 4096, nullptr, /*no_alloc=*/ true };
    ggml_context * ctx = ggml_init(gp);
    if (!ctx) return false;
    m.ctxs.emplace_back(ctx);

    m.snet_W1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hidden_k);
    m.snet_b1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_k);
    m.snet_W2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_k, n_dec);
    m.snet_b2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dec);
    ggml_set_name(m.snet_W1, "snet.W1");
    ggml_set_name(m.snet_b1, "snet.b1");
    ggml_set_name(m.snet_W2, "snet.W2");
    ggml_set_name(m.snet_b2, "snet.b2");

    if (include_zero_write) {
        m.snet_Wwrite = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_k, n_embd);
        ggml_set_name(m.snet_Wwrite, "snet.Wwrite");
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate snet buffer\n", __func__);
        clear_snet_storage(m);
        return false;
    }
    ggml_backend_buffer_clear(buf, 0); // all weights exactly 0.0f
    m.bufs.emplace_back(buf);

    m.snet_loaded      = true;
    m.snet_enabled     = true;
    m.snet_read_layer  = read_layer;
    m.snet_write_layer = write_layer;
    m.snet_act         = 0; // ReLU
    m.snet_hidden      = hidden_k;
    m.snet_n_dec       = n_dec;
    m.snet_write_scale = include_zero_write ? 1.0f : 0.0f;
    m.snet_force_write_node = include_zero_write;
    m.version = next_membran_version();

    LLAMA_LOG_INFO("%s: initialized null snet (read=L%d, write=L%d, K=%d, M=%d, zero_write=%d)\n",
                   __func__, read_layer, write_layer, hidden_k, n_dec, (int) include_zero_write);
    return true;
}

bool llama_membran_snet_load_impl(llama_model & model, const char * path) {
    LLAMA_LOG_INFO("%s: loading snet GGUF '%s'\n", __func__, path);

    ggml_context * ctx_meta = nullptr;
    gguf_init_params gp = { /*.no_alloc=*/ true, /*.ctx=*/ &ctx_meta };
    gguf_context_ptr ctx_gguf { gguf_init_from_file(path, gp) };
    if (!ctx_gguf) {
        LLAMA_LOG_ERROR("%s: failed to open '%s'\n", __func__, path);
        return false;
    }
    ggml_context_ptr ctx_meta_ptr { ctx_meta };

    auto get_str = [&](const char * key) -> std::string {
        int id = gguf_find_key(ctx_gguf.get(), key);
        return id < 0 ? std::string() : std::string(gguf_get_val_str(ctx_gguf.get(), id));
    };
    const std::string gtype = get_str("general.type");
    if (gtype != "membran_snet") {
        LLAMA_LOG_ERROR("%s: expected general.type 'membran_snet', got '%s'\n", __func__, gtype.c_str());
        return false;
    }
    const std::string arch = get_str("general.architecture");
    if (!arch.empty() && llm_arch_from_string(arch) != model.arch) {
        LLAMA_LOG_ERROR("%s: arch '%s' does not match loaded model\n", __func__, arch.c_str());
        return false;
    }

    auto get_u32 = [&](const char * key, int32_t def) -> int32_t {
        int id = gguf_find_key(ctx_gguf.get(), key);
        return id < 0 ? def : (int32_t) gguf_get_val_u32(ctx_gguf.get(), id);
    };
    auto get_f32 = [&](const char * key, float def) -> float {
        int id = gguf_find_key(ctx_gguf.get(), key);
        return id < 0 ? def : gguf_get_val_f32(ctx_gguf.get(), id);
    };

    const int n_layer = (int) model.hparams.n_layer();
    const int64_t n_embd = model.hparams.n_embd;
    const int32_t read_layer  = get_u32("membran.snet.read_layer", -1);
    const int32_t write_layer = get_u32("membran.snet.write_layer", read_layer);
    const int32_t act         = get_u32("membran.snet.act", 0);
    const float   write_scale = get_f32("membran.snet.write_scale", 0.0f);

    if (read_layer < 0 || read_layer >= n_layer || write_layer < read_layer || write_layer >= n_layer) {
        LLAMA_LOG_ERROR("%s: invalid layers read=%d write=%d (n_layer=%d)\n", __func__, read_layer, write_layer, n_layer);
        return false;
    }

    ggml_tensor * m_W1 = ggml_get_tensor(ctx_meta, "snet.W1");
    ggml_tensor * m_b1 = ggml_get_tensor(ctx_meta, "snet.b1");
    ggml_tensor * m_W2 = ggml_get_tensor(ctx_meta, "snet.W2");
    ggml_tensor * m_b2 = ggml_get_tensor(ctx_meta, "snet.b2");
    if (!m_W1 || !m_b1 || !m_W2 || !m_b2) {
        LLAMA_LOG_ERROR("%s: missing required tensors snet.{W1,b1,W2,b2}\n", __func__);
        return false;
    }
    if (m_W1->ne[0] != n_embd || m_W1->ne[1] != m_b1->ne[0] || m_W2->ne[0] != m_W1->ne[1] || m_W2->ne[1] != m_b2->ne[0]) {
        LLAMA_LOG_ERROR("%s: snet tensor shape mismatch (n_embd=%lld)\n", __func__, (long long) n_embd);
        return false;
    }

    auto & m = ensure_membran(model);
    clear_snet_storage(m);

    const int n_tensors = (int) gguf_get_n_tensors(ctx_gguf.get());
    ggml_init_params p = { (size_t) (n_tensors + 6) * ggml_tensor_overhead() + 4096, nullptr, /*no_alloc=*/ true };
    ggml_context * ctx = ggml_init(p);
    if (!ctx) return false;
    m.ctxs.emplace_back(ctx);

    struct upload { ggml_tensor * dev; std::string name; size_t nbytes; };
    std::vector<upload> pending;
    auto bind_opt = [&](const char * name, ggml_tensor *& slot) {
        ggml_tensor * meta = ggml_get_tensor(ctx_meta, name);
        if (!meta) return;
        ggml_tensor * dev = ggml_dup_tensor(ctx, meta);
        ggml_set_name(dev, name);
        slot = dev;
        pending.push_back({ dev, name, ggml_nbytes(meta) });
    };

    bind_opt("snet.mu",     m.snet_mu);
    bind_opt("snet.inv_sd", m.snet_inv_sd);
    bind_opt("snet.W1",     m.snet_W1);
    bind_opt("snet.b1",     m.snet_b1);
    bind_opt("snet.W2",     m.snet_W2);
    bind_opt("snet.b2",     m.snet_b2);
    bind_opt("snet.Wwrite", m.snet_Wwrite);

    const int32_t mside_n_layers = get_u32("membran.mside.n_layers", 0);
    const int32_t mside_act      = get_u32("membran.mside.act", 0);
    const float   mside_scale    = get_f32("membran.mside.scale", 1.0f);
    const bool    mside_gated    = get_u32("membran.mside.gated", 1) != 0;
    const int32_t mside_gate_idx = get_u32("membran.mside.gate_idx", 0);

    if (mside_n_layers > 0) {
        if (mside_gate_idx < 0 || mside_gate_idx >= m_W2->ne[1]) {
            LLAMA_LOG_ERROR("%s: invalid mside gate_idx=%d (M=%lld)\n",
                            __func__, mside_gate_idx, (long long) m_W2->ne[1]);
            clear_snet_storage(m);
            return false;
        }
        m.mside_layers.resize((size_t) mside_n_layers);
        for (int32_t i = 0; i < mside_n_layers; ++i) {
            auto & L = m.mside_layers[(size_t) i];
            const std::string k_layer = "membran.mside.layer." + std::to_string(i);
            const std::string k_scale = "membran.mside.scale." + std::to_string(i);
            L.layer = get_u32(k_layer.c_str(), -1);
            L.scale = get_f32(k_scale.c_str(), 1.0f);
            if (L.layer < 0 || L.layer >= n_layer || (mside_gated && L.layer < read_layer)) {
                LLAMA_LOG_ERROR("%s: invalid mside layer[%d]=%d (read=%d, n_layer=%d, gated=%d)\n",
                                __func__, i, L.layer, read_layer, n_layer, (int) mside_gated);
                clear_snet_storage(m);
                return false;
            }
            const std::string pfx = "mside." + std::to_string(i) + ".";
            bind_opt((pfx + "mu").c_str(), L.mu);
            bind_opt((pfx + "A").c_str(),  L.A);
            bind_opt((pfx + "B").c_str(),  L.B);
            bind_opt((pfx + "d").c_str(),  L.d);
            if (L.A && L.B) {
                if (L.A->ne[0] != n_embd || L.B->ne[1] != n_embd || L.A->ne[1] != L.B->ne[0]) {
                    LLAMA_LOG_ERROR("%s: mside.%d A/B shape mismatch (A=[%lld,%lld], B=[%lld,%lld], n_embd=%lld)\n",
                                    __func__, i,
                                    (long long) L.A->ne[0], (long long) L.A->ne[1],
                                    (long long) L.B->ne[0], (long long) L.B->ne[1],
                                    (long long) n_embd);
                    clear_snet_storage(m);
                    return false;
                }
            }
            if (L.d && L.d->ne[0] != n_embd) {
                LLAMA_LOG_ERROR("%s: mside.%d.d shape mismatch (%lld vs %lld)\n",
                                __func__, i, (long long) L.d->ne[0], (long long) n_embd);
                clear_snet_storage(m);
                return false;
            }
            if (L.mu && L.mu->ne[0] != n_embd) {
                LLAMA_LOG_ERROR("%s: mside.%d.mu shape mismatch (%lld vs %lld)\n",
                                __func__, i, (long long) L.mu->ne[0], (long long) n_embd);
                clear_snet_storage(m);
                return false;
            }
        }
    }

    const int32_t symb_layer    = get_u32("membran.symb.layer", -1);
    const int32_t symb_hidden   = get_u32("membran.symb.hidden", 0);
    const float   symb_scale    = get_f32("membran.symb.scale", 1.0f);
    const bool    symb_gated    = get_u32("membran.symb.gated", 1) != 0;
    const int32_t symb_gate_idx = get_u32("membran.symb.gate_idx", 0);
    const bool    has_symb      = (symb_layer >= 0 && symb_hidden > 0);
    if (has_symb) {
        if (symb_layer >= n_layer || (symb_gated && symb_layer < read_layer) || symb_gate_idx < 0 || symb_gate_idx >= m_W2->ne[1]) {
            LLAMA_LOG_ERROR("%s: invalid symb config layer=%d hidden=%d gate_idx=%d\n", __func__, symb_layer, symb_hidden, symb_gate_idx);
            clear_snet_storage(m);
            return false;
        }
        bind_opt("symb.mu",    m.symb_mu);
        bind_opt("symb.W_in",  m.symb_W_in);
        bind_opt("symb.b_in",  m.symb_b_in);
        bind_opt("symb.W_ih",  m.symb_W_ih);
        bind_opt("symb.b_ih",  m.symb_b_ih);
        bind_opt("symb.W_hh",  m.symb_W_hh);
        bind_opt("symb.b_hh",  m.symb_b_hh);
        bind_opt("symb.W_out", m.symb_W_out);
        bind_opt("symb.b_out", m.symb_b_out);
        if (!m.symb_W_in || !m.symb_W_ih || !m.symb_W_hh || !m.symb_W_out ||
            m.symb_W_in->ne[0] != n_embd || m.symb_W_in->ne[1] != symb_hidden ||
            m.symb_W_ih->ne[0] != symb_hidden || m.symb_W_ih->ne[1] != 3 * symb_hidden ||
            m.symb_W_hh->ne[0] != symb_hidden || m.symb_W_hh->ne[1] != 3 * symb_hidden ||
            m.symb_W_out->ne[0] != symb_hidden || m.symb_W_out->ne[1] != n_embd) {
            LLAMA_LOG_ERROR("%s: symb tensor missing or shape mismatch (H=%d, n_embd=%lld)\n", __func__, symb_hidden, (long long) n_embd);
            clear_snet_storage(m);
            return false;
        }
        m.symb_h_dev = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, symb_hidden);
        ggml_set_name(m.symb_h_dev, "symb.h_dev");
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, model.select_buft(read_layer));
    if (!buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate snet backend buffer\n", __func__);
        clear_snet_storage(m);
        return false;
    }
    ggml_backend_buffer_clear(buf, 0);
    m.bufs.emplace_back(buf);

    llama_file file(path, "rb");
    for (const auto & u : pending) {
        const int tid = gguf_find_tensor(ctx_gguf.get(), u.name.c_str());
        const size_t off = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), tid);
        std::vector<uint8_t> tmp(u.nbytes);
        file.seek(off, SEEK_SET);
        file.read_raw(tmp.data(), u.nbytes);
        ggml_backend_tensor_set(u.dev, tmp.data(), 0, u.nbytes);
    }

    m.snet_loaded      = true;
    m.snet_enabled     = true;
    m.snet_read_layer  = read_layer;
    m.snet_write_layer = write_layer;
    m.snet_act         = act;
    m.snet_hidden      = (int32_t) m.snet_W1->ne[1];
    m.snet_n_dec       = (int32_t) m.snet_W2->ne[1];
    m.snet_write_scale = write_scale;
    m.snet_force_write_node = false;
    if (mside_n_layers > 0) {
        m.mside_loaded           = true;
        m.mside_enabled          = true;
        m.mside_gated            = mside_gated;
        m.mside_force_write_node = false;
        m.mside_act              = mside_act;
        m.mside_gate_idx         = mside_gate_idx;
        m.mside_scale            = mside_scale;
    }
    if (has_symb) {
        m.symb_loaded   = true;
        m.symb_enabled  = true;
        m.symb_gated    = symb_gated;
        m.symb_layer    = symb_layer;
        m.symb_hidden   = symb_hidden;
        m.symb_gate_idx = symb_gate_idx;
        m.symb_scale    = symb_scale;
        m.symb_h_host.assign((size_t) symb_hidden, 0.0f);
    }
    m.version = next_membran_version();

    LLAMA_LOG_INFO("%s: loaded snet '%s' (read=L%d, write=L%d, K=%d, M=%d, scale=%.4f, has_write=%d, mside_layers=%d, mside_gated=%d, mside_scale=%.4f, symb_layer=%d, symb_H=%d)\n",
                   __func__, path, read_layer, write_layer, m.snet_hidden, m.snet_n_dec,
                   write_scale, (int) (m.snet_Wwrite != nullptr),
                   (int) m.mside_layers.size(), (int) m.mside_gated, m.mside_scale,
                   m.symb_layer, m.symb_hidden);
    return true;
}

// ---- Public C API implementations ----

extern "C" {

void llama_membran_clear(struct llama_model * model) {
    if (!model) return;
    if (model->membran) {
        model->membran.reset();
    }
}

void llama_membran_capture_set(
        struct llama_model * model,
        const int32_t      * lout_layers,
        int32_t              n_lout,
        const int32_t      * qkv_layers,
        int32_t              n_qkv,
        bool                 keep_all_rows) {
    if (!model) return;
    auto & m = ensure_membran(*model);
    m.cap_lout_layers.assign(lout_layers, lout_layers + (n_lout > 0 ? n_lout : 0));
    m.cap_qkv_layers.assign(qkv_layers, qkv_layers + (n_qkv > 0 ? n_qkv : 0));
    m.cap_keep_all_rows = keep_all_rows;
    m.host_lout.clear();
    m.host_q.clear();
    m.host_k.clear();
    m.host_v.clear();
    m.version = next_membran_version();
}

static const float * find_copy(const std::vector<llama_membran_tensor_copy> & vec, int32_t layer, int64_t ne_out[4]) {
    for (const auto & c : vec) {
        if (c.layer == layer && !c.data.empty()) {
            if (ne_out) {
                for (int d = 0; d < 4; ++d) ne_out[d] = c.ne[d];
            }
            return c.data.data();
        }
    }
    if (ne_out) {
        for (int d = 0; d < 4; ++d) ne_out[d] = 0;
    }
    return nullptr;
}

const float * llama_membran_capture_get_lout(const struct llama_model * model, int32_t layer, int64_t ne_out[4]) {
    if (!model || !model->membran) return nullptr;
    return find_copy(model->membran->host_lout, layer, ne_out);
}

const float * llama_membran_capture_get_q(const struct llama_model * model, int32_t layer, int64_t ne_out[4]) {
    if (!model || !model->membran) return nullptr;
    return find_copy(model->membran->host_q, layer, ne_out);
}

const float * llama_membran_capture_get_k(const struct llama_model * model, int32_t layer, int64_t ne_out[4]) {
    if (!model || !model->membran) return nullptr;
    return find_copy(model->membran->host_k, layer, ne_out);
}

const float * llama_membran_capture_get_v(const struct llama_model * model, int32_t layer, int64_t ne_out[4]) {
    if (!model || !model->membran) return nullptr;
    return find_copy(model->membran->host_v, layer, ne_out);
}

bool llama_membran_snet_load(struct llama_model * model, const char * path) {
    if (!model || !path) return false;
    return llama_membran_snet_load_impl(*model, path);
}

bool llama_membran_snet_init_null(
        struct llama_model * model,
        int32_t              read_layer,
        int32_t              write_layer,
        int32_t              hidden_k,
        int32_t              n_dec,
        bool                 include_zero_write) {
    if (!model) return false;
    return llama_membran_snet_init_null_impl(*model, read_layer, write_layer, hidden_k, n_dec, include_zero_write);
}

void llama_membran_snet_set_enabled(struct llama_model * model, bool enabled, float write_scale) {
    if (!model || !model->membran || !model->membran->snet_loaded) return;
    auto & m = *model->membran;
    if (m.snet_enabled != enabled || m.snet_write_scale != write_scale) {
        m.snet_enabled     = enabled;
        m.snet_write_scale = write_scale;
        m.version = next_membran_version();
    }
}

const float * llama_membran_snet_get_decisions(const struct llama_model * model, int64_t ne_out[4]) {
    if (!model || !model->membran || model->membran->host_snet_dec.data.empty()) {
        if (ne_out) {
            for (int d = 0; d < 4; ++d) ne_out[d] = 0;
        }
        return nullptr;
    }
    const auto & c = model->membran->host_snet_dec;
    if (ne_out) {
        for (int d = 0; d < 4; ++d) ne_out[d] = c.ne[d];
    }
    return c.data.data();
}

double llama_membran_snet_last_us(const struct llama_model * model) {
    if (!model || !model->membran) return 0.0;
    return model->membran->last_snet_read_us;
}

bool llama_membran_mside_init_null(
        struct llama_model * model,
        int32_t              read_layer,
        const int32_t      * write_layers,
        int32_t              n_write_layers,
        int32_t              rank,
        int32_t              hidden_k,
        int32_t              n_dec,
        bool                 gated,
        bool                 include_zero_write) {
    if (!model) return false;
    return llama_membran_mside_init_null_impl(
            *model, read_layer, write_layers, n_write_layers, rank, hidden_k, n_dec, gated, include_zero_write);
}

void llama_membran_mside_set_enabled(
        struct llama_model * model,
        bool                 enabled,
        float                scale,
        bool                 gated) {
    if (!model || !model->membran || !model->membran->mside_loaded) return;
    auto & m = *model->membran;
    if (m.mside_enabled != enabled || m.mside_scale != scale || m.mside_gated != gated) {
        m.mside_enabled = enabled;
        m.mside_scale   = scale;
        m.mside_gated   = gated;
        m.version = next_membran_version();
    }
}

void llama_membran_symb_set_enabled(
        struct llama_model * model,
        bool                 enabled,
        float                scale,
        bool                 gated) {
    if (!model || !model->membran || !model->membran->symb_loaded) return;
    auto & m = *model->membran;
    if (m.symb_enabled != enabled || m.symb_scale != scale || m.symb_gated != gated) {
        m.symb_enabled = enabled;
        m.symb_scale   = scale;
        m.symb_gated   = gated;
        m.version = next_membran_version();
    }
}

void llama_membran_symb_reset(struct llama_model * model) {
    if (!model || !model->membran || !model->membran->symb_loaded) return;
    auto & m = *model->membran;
    if (m.symb_h_dev && m.symb_h_dev->buffer && m.symb_hidden > 0) {
        m.symb_h_host.assign((size_t) m.symb_hidden, 0.0f);
        ggml_backend_tensor_set(m.symb_h_dev, m.symb_h_host.data(), 0, (size_t) m.symb_hidden * sizeof(float));
    }
}

} // extern "C"

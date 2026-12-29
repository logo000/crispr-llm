#include "llama-qwen35-gfm.h"

#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <unordered_map>

static std::mutex g_qwen35_gfm_mutex;
static std::unordered_map<const llama_model *, std::unique_ptr<qwen35_gfm_state>> g_qwen35_gfm_map;

void qwen35_gfm_state::reset_transient() {
    for (int i = 0; i < D_CPLX; ++i) {
        z_field[i] = (i == 0) ? std::complex<double>(1.0, 0.0) : std::complex<double>(0.0, 0.0);
    }
    attractor[0]   = 1.0;
    attractor[1]   = 0.0;
    attractor[2]   = 0.0;
    last_rel_ev[0] = 0.0;
    last_rel_ev[1] = 0.0;
    last_rel_ev[2] = 0.0;
    last_dejavu_max = 0.0f;
    dejavu_hits     = 0;
    dejavu_count    = 0;
    dejavu_head     = 0;
    std::memset(dejavu_mem, 0, sizeof(dejavu_mem));
    write_active   = false;
    pull_requested = false;
    request_tokens = 0;
    request_id++;
}

void qwen35_gfm_state::step_complex(
        const std::complex<double> u_L[D_CPLX],
        const std::complex<double> u_R[D_CPLX],
        double dejavu_sim) {
    // 1. GFM-0.2 Conjunctive Relation Carrier: rel_ev[r] = Re( u_L^H * R[r] * u_R )
    //    Fires ONLY on compatible joint activation of left & right roles.
    for (int r = 0; r < N_CTRL; ++r) {
        std::complex<double> acc(0.0, 0.0);
        for (int i = 0; i < D_CPLX; ++i) {
            std::complex<double> row(0.0, 0.0);
            for (int j = 0; j < D_CPLX; ++j) {
                row += R[r][i][j] * u_R[j];
            }
            acc += std::conj(u_L[i]) * row;
        }
        last_rel_ev[r] = acc.real();
    }

    // 2. Endogenous Nonlinear Control Attractors (GFM-0.2 S4A/S4B):
    //    Mode 1 (loop-break): driven by relation 1 AND optionally reinforced by deja-vu hits.
    //    Mode 2 (N4 pull):    driven strictly by conjunctive relation 2 (domain ^ uncertainty).
    const double dv_boost = (dejavu_sim > (double) dejavu_thr) ? (dejavu_sim - (double) dejavu_thr) : 0.0;
    const double ev1 = std::max(0.0, last_rel_ev[1] - (double) thr_loop) + 0.5 * dv_boost;
    const double ev2 = std::max(0.0, last_rel_ev[2] - (double) thr_pull);

    // Nonlinear bistable attractor update: once latched > 0.5, self-feedback sustains state
    auto update_attr = [&](double a_prev, double ev) -> double {
        const double sustain = (a_prev > 0.5) ? (double) self_feedback * (a_prev - 0.5) : 0.0;
        double a_next = (double) decay * a_prev + ev + sustain;
        if (a_next < 1e-4) a_next = 0.0;
        if (a_next > 1.0)  a_next = 1.0;
        return a_next;
    };

    attractor[1] = update_attr(attractor[1], ev1);
    attractor[2] = update_attr(attractor[2], ev2);
    // Neutral base mode dominates whenever active attractors are zero
    attractor[0] = std::max(0.0, 1.0 - std::max(attractor[1], attractor[2]));

    // 3. Controlled Complex Operator G(c) = sum_k c_k * M[k], z_{t+1} = normalize(G(c) * z_t)
    const double c_sum = attractor[0] + attractor[1] + attractor[2] + 1e-12;
    const double c[N_CTRL] = {
        attractor[0] / c_sum,
        attractor[1] / c_sum,
        attractor[2] / c_sum,
    };

    std::complex<double> z_next[D_CPLX];
    double norm2 = 0.0;
    for (int o = 0; o < D_CPLX; ++o) {
        std::complex<double> sum(0.0, 0.0);
        for (int in = 0; in < D_CPLX; ++in) {
            std::complex<double> g_oi =
                c[0] * M[0][o][in] +
                c[1] * M[1][o][in] +
                c[2] * M[2][o][in];
            sum += g_oi * z_field[in];
        }
        z_next[o] = sum;
        norm2 += std::norm(sum);
    }

    const double inv_n = (norm2 > 1e-18) ? (1.0 / std::sqrt(norm2)) : 1.0;
    for (int o = 0; o < D_CPLX; ++o) {
        z_field[o] = z_next[o] * inv_n;
    }

    if (attractor[2] >= 0.5) {
        pull_requested = true;
    }
}

static bool load_gfm_file(qwen35_gfm_state & g, const llama_model & model, const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.good()) {
        LLAMA_LOG_ERROR("%s: failed to open MEMBRAN_GFM_FILE=%s\n", __func__, path);
        return false;
    }

    char magic[4];
    f.read(magic, 4);
    if (!f.good() || std::memcmp(magic, "GFM1", 4) != 0) {
        LLAMA_LOG_ERROR("%s: bad magic in %s (expected GFM1)\n", __func__, path);
        return false;
    }

    uint32_t hdr_u[6];
    float    hdr_f[6];
    f.read(reinterpret_cast<char *>(hdr_u), sizeof(hdr_u));
    f.read(reinterpret_cast<char *>(hdr_f), sizeof(hdr_f));
    if (!f.good()) {
        LLAMA_LOG_ERROR("%s: truncated header in %s\n", __func__, path);
        return false;
    }

    const uint32_t ver    = hdr_u[0];
    g.read_layer          = hdr_u[1];
    g.write_layer         = hdr_u[2];
    g.n_embd              = hdr_u[3];
    const uint32_t n_ctrl = hdr_u[4];
    const uint32_t d_cplx = hdr_u[5];

    if (ver != 1 || n_ctrl != qwen35_gfm_state::N_CTRL || d_cplx != qwen35_gfm_state::D_CPLX ||
        g.n_embd != model.hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: incompatible GFM1 header ver=%u n_ctrl=%u d=%u n_embd=%u (model=%u)\n",
                __func__, ver, n_ctrl, d_cplx, g.n_embd, model.hparams.n_embd);
        return false;
    }

    g.write_scale   = hdr_f[0];
    g.thr_loop      = hdr_f[1];
    g.thr_pull      = hdr_f[2];
    g.decay         = hdr_f[3];
    g.self_feedback = hdr_f[4];
    g.dejavu_thr    = hdr_f[5];

    // Env overrides
    if (const char * e = std::getenv("MEMBRAN_GFM_WRITE_SCALE")) {
        g.write_scale = std::strtof(e, nullptr);
    }
    if (const char * e = std::getenv("MEMBRAN_GFM_LOG")) {
        if (e[0] != '\0') g.log_path = e;
    }

    // Read exact 1,536-byte GFM-0.2 complex128 persistent material: M (768 B) + R (768 B)
    double buf_M[qwen35_gfm_state::N_CTRL * qwen35_gfm_state::D_CPLX * qwen35_gfm_state::D_CPLX * 2];
    double buf_R[qwen35_gfm_state::N_CTRL * qwen35_gfm_state::D_CPLX * qwen35_gfm_state::D_CPLX * 2];
    f.read(reinterpret_cast<char *>(buf_M), sizeof(buf_M));
    f.read(reinterpret_cast<char *>(buf_R), sizeof(buf_R));
    if (!f.good()) {
        LLAMA_LOG_ERROR("%s: truncated 1536-B GFM material in %s\n", __func__, path);
        return false;
    }

    size_t idx = 0;
    for (int k = 0; k < qwen35_gfm_state::N_CTRL; ++k) {
        for (int o = 0; o < qwen35_gfm_state::D_CPLX; ++o) {
            for (int in = 0; in < qwen35_gfm_state::D_CPLX; ++in) {
                g.M[k][o][in] = std::complex<double>(buf_M[idx], buf_M[idx + 1]);
                g.R[k][o][in] = std::complex<double>(buf_R[idx], buf_R[idx + 1]);
                idx += 2;
            }
        }
    }

    // Read P_read [PROJ_DIM, n_embd] and W_steer [2, n_embd]
    std::vector<float> p_read_host((size_t) qwen35_gfm_state::PROJ_DIM * g.n_embd);
    g.W_steer_host.resize((size_t) 2 * g.n_embd);
    f.read(reinterpret_cast<char *>(p_read_host.data()), p_read_host.size() * sizeof(float));
    f.read(reinterpret_cast<char *>(g.W_steer_host.data()), g.W_steer_host.size() * sizeof(float));
    if (!f.good()) {
        LLAMA_LOG_ERROR("%s: truncated P_read / W_steer in %s\n", __func__, path);
        return false;
    }

    // Allocate GPU tensors on same backend buffer type as target layer
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    const uint32_t ref_layer = std::min(g.read_layer, model.hparams.n_layer() - 1);
    if (ref_layer < model.layers.size() && model.layers[ref_layer].ffn_down &&
        model.layers[ref_layer].ffn_down->buffer) {
        buft = ggml_backend_buffer_get_type(model.layers[ref_layer].ffn_down->buffer);
    }

    ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead() * 8,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    g.ctx.reset(ggml_init(params));
    if (!g.ctx) {
        LLAMA_LOG_ERROR("%s: ggml_init failed\n", __func__);
        return false;
    }

    // ggml_mul_mat(P_read, cur): cur is [n_embd, n_tok], P_read is [n_embd, PROJ_DIM] -> out [PROJ_DIM, n_tok]
    g.P_read          = ggml_new_tensor_2d(g.ctx.get(), GGML_TYPE_F32, g.n_embd, qwen35_gfm_state::PROJ_DIM);
    g.write_delta_dev = ggml_new_tensor_1d(g.ctx.get(), GGML_TYPE_F32, g.n_embd);
    ggml_set_name(g.P_read,          "gfm.P_read");
    ggml_set_name(g.write_delta_dev, "gfm.write_delta");

    g.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(g.ctx.get(), buft));
    if (!g.buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate GFM tensors on backend\n", __func__);
        return false;
    }

    ggml_backend_tensor_set(g.P_read, p_read_host.data(), 0, p_read_host.size() * sizeof(float));
    std::vector<float> zeros(g.n_embd, 0.0f);
    ggml_backend_tensor_set(g.write_delta_dev, zeros.data(), 0, zeros.size() * sizeof(float));

    g.reset_transient();
    g.loaded = true;
    LLAMA_LOG_INFO("[MEMBRAN-GFM v1] loaded %s (1536 B M+R complex128, read=L%u, write=L%u, write_scale=%.3f, buft=%s)\n",
            path, g.read_layer, g.write_layer, g.write_scale, ggml_backend_buft_name(buft));
    return true;
}

qwen35_gfm_state * qwen35_gfm_get(const llama_model & model) {
    const char * env_path = std::getenv("MEMBRAN_GFM_FILE");
    if (!env_path || env_path[0] == '\0') {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_qwen35_gfm_mutex);
    auto it = g_qwen35_gfm_map.find(&model);
    if (it != g_qwen35_gfm_map.end()) {
        return it->second->loaded ? it->second.get() : nullptr;
    }
    auto st = std::make_unique<qwen35_gfm_state>();
    load_gfm_file(*st, model, env_path);
    qwen35_gfm_state * raw = st->loaded ? st.get() : nullptr;
    g_qwen35_gfm_map.emplace(&model, std::move(st));
    return raw;
}

uint64_t qwen35_gfm_prepare_ubatch(qwen35_gfm_state * g, const llama_ubatch & ubatch) {
    if (!g || !g->loaded) {
        return 0;
    }

    // Reset transient complex field cleanly on every new request (pos[0] == 0)
    if (ubatch.n_tokens > 0 && ubatch.pos != nullptr && ubatch.pos[0] == 0) {
        g->reset_transient();
    }

    // Determine whether steering write is active for this ubatch.
    // STRICT BIT-IDENTITY GUARANTEE: when write_scale == 0.0 or both attractors are below threshold,
    // write_active == false -> ZERO write ops added to the residual stream!
    const double a1 = (g->attractor[1] >= 0.5) ? g->attractor[1] : 0.0;
    const double a2 = (g->attractor[2] >= 0.5) ? g->attractor[2] : 0.0;
    g->write_active = (g->write_scale != 0.0f) && (a1 > 0.0 || a2 > 0.0);

    if (g->write_active) {
        std::vector<float> delta(g->n_embd, 0.0f);
        const float s1 = (float) (a1 * g->write_scale);
        const float s2 = (float) (a2 * g->write_scale);
        const float * w1 = g->W_steer_host.data();
        const float * w2 = g->W_steer_host.data() + g->n_embd;
        for (uint32_t i = 0; i < g->n_embd; ++i) {
            delta[i] = s1 * w1[i] + s2 * w2[i];
        }
        ggml_backend_tensor_set(g->write_delta_dev, delta.data(), 0, delta.size() * sizeof(float));
    }

    return (uint64_t(1) << 60) | (uint64_t(g->write_active ? 1 : 0) << 61);
}

void qwen35_gfm_post_compute(qwen35_gfm_state * g, const ggml_cgraph * gf) {
    if (!g || !g->loaded || gf == nullptr) {
        return;
    }
    auto it = g->read_proj_by_gf.find(gf);
    if (it == g->read_proj_by_gf.end() || it->second == nullptr) {
        return;
    }
    ggml_tensor * proj_node = it->second;

    const auto t0 = std::chrono::steady_clock::now();

    const int64_t n_dim = proj_node->ne[0];
    const int64_t n_tok = proj_node->ne[1];
    if (n_dim != qwen35_gfm_state::PROJ_DIM || n_tok <= 0) {
        return;
    }

    std::vector<float> proj((size_t) (n_dim * n_tok));
    ggml_backend_tensor_get(proj_node, proj.data(), 0, proj.size() * sizeof(float));

    for (int64_t t = 0; t < n_tok; ++t) {
        const float * row = proj.data() + t * n_dim;

        // Extract normalized complex left & right role vectors u_L, u_R in C^4
        std::complex<double> u_L[qwen35_gfm_state::D_CPLX];
        std::complex<double> u_R[qwen35_gfm_state::D_CPLX];
        double nL = 0.0, nR = 0.0;
        for (int i = 0; i < qwen35_gfm_state::D_CPLX; ++i) {
            u_L[i] = std::complex<double>((double) row[2 * i],     (double) row[2 * i + 1]);
            u_R[i] = std::complex<double>((double) row[8 + 2 * i], (double) row[8 + 2 * i + 1]);
            nL += std::norm(u_L[i]);
            nR += std::norm(u_R[i]);
        }
        const double invL = (nL > 1e-12) ? (1.0 / std::sqrt(nL)) : 0.0;
        const double invR = (nR > 1e-12) ? (1.0 / std::sqrt(nR)) : 0.0;
        for (int i = 0; i < qwen35_gfm_state::D_CPLX; ++i) {
            u_L[i] *= invL;
            u_R[i] *= invR;
        }

        // Extract unit 8-dim Deja-Vu vector and check 16-slot ring buffer (Pandora §6.8)
        float dv[8];
        float nd = 0.0f;
        for (int i = 0; i < 8; ++i) {
            dv[i] = row[16 + i];
            nd += dv[i] * dv[i];
        }
        const float invD = (nd > 1e-12f) ? (1.0f / std::sqrt(nd)) : 0.0f;
        for (int i = 0; i < 8; ++i) dv[i] *= invD;

        float f_max = 0.0f;
        // Skip the immediately preceding 2 tokens to avoid trivial local adjacency similarity
        const int valid = std::min(g->dejavu_count, qwen35_gfm_state::MEM_SLOTS);
        for (int s = 0; s < valid; ++s) {
            float dot = 0.0f;
            for (int i = 0; i < 8; ++i) dot += dv[i] * g->dejavu_mem[s][i];
            if (dot > f_max) f_max = dot;
        }
        g->last_dejavu_max = f_max;
        if (f_max > g->dejavu_thr) {
            g->dejavu_hits++;
        }

        // Store every 8th token into Deja-Vu ring buffer (matches block-level repetition memory)
        if ((g->request_tokens % 8) == 0) {
            std::memcpy(g->dejavu_mem[g->dejavu_head], dv, sizeof(dv));
            g->dejavu_head = (g->dejavu_head + 1) % qwen35_gfm_state::MEM_SLOTS;
            if (g->dejavu_count < qwen35_gfm_state::MEM_SLOTS) g->dejavu_count++;
        }

        g->step_complex(u_L, u_R, (double) f_max);
        g->request_tokens++;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double dt_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    g->last_step_us   = dt_us / (double) n_tok;
    g->total_step_us += dt_us;
    g->total_steps   += (uint64_t) n_tok;

    // Optional JSONL telemetry log (only when MEMBRAN_GFM_LOG is set, sampled on decode or end-of-prefill)
    if (!g->log_path.empty() && (n_tok > 1 || (g->request_tokens % 32) == 0 || g->pull_requested)) {
        std::ofstream lf(g->log_path, std::ios::app);
        if (lf.good()) {
            char line[512];
            std::snprintf(line, sizeof(line),
                "{\"req\":%llu,\"tok\":%llu,\"ntok\":%lld,\"step_us\":%.2f,\"mean_us\":%.2f,"
                "\"rel\":[%.4f,%.4f,%.4f],\"attr\":[%.4f,%.4f,%.4f],\"dv_max\":%.4f,\"dv_hits\":%d,\"pull\":%s}\n",
                (unsigned long long) g->request_id,
                (unsigned long long) g->request_tokens,
                (long long) n_tok,
                g->last_step_us,
                g->total_steps ? (g->total_step_us / (double) g->total_steps) : 0.0,
                g->last_rel_ev[0], g->last_rel_ev[1], g->last_rel_ev[2],
                g->attractor[0], g->attractor[1], g->attractor[2],
                g->last_dejavu_max,
                g->dejavu_hits,
                g->pull_requested ? "true" : "false");
            lf << line;
        }
    }
}

#include "llama-qwen35-loop.h"

#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {

static std::mutex g_loop_mu;
static std::unordered_map<const llama_model *, std::unique_ptr<qwen35_loop_weights>> g_loop_map;

static bool read_exact(FILE * fp, void * dst, size_t nbytes) {
    return nbytes == 0 || std::fread(dst, 1, nbytes, fp) == nbytes;
}

static bool load_mlop_file(const std::string & path, const llama_model & model, qwen35_loop_weights & out) {
    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        LLAMA_LOG_ERROR("[MEMBRAN-LOOP] cannot open %s\n", path.c_str());
        return false;
    }

    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[14] = {0};
    float thresh = 0.0f;
    if (!read_exact(fp, magic, 4) || std::memcmp(magic, "MLOP", 4) != 0 ||
        !read_exact(fp, hdr, sizeof(hdr)) || !read_exact(fp, &thresh, sizeof(float))) {
        LLAMA_LOG_ERROR("[MEMBRAN-LOOP] bad header in %s\n", path.c_str());
        std::fclose(fp);
        return false;
    }

    const uint32_t version = hdr[0];
    if (version != 1) {
        LLAMA_LOG_ERROR("[MEMBRAN-LOOP] unsupported version %u\n", version);
        std::fclose(fp);
        return false;
    }

    out.n_embd        = hdr[1];
    out.n_ff          = hdr[2];
    out.n_layer       = hdr[3];
    out.loop_start    = hdr[4];
    out.loop_end      = hdr[5];
    out.imprint_start = hdr[6];
    out.imprint_end   = hdr[7];
    out.max_passes    = hdr[8];
    out.r_entry       = hdr[9];
    out.r_mix         = hdr[10];
    out.r_imprint     = hdr[11];
    out.n_vocab       = hdr[12];
    out.router_proj_d = hdr[13] & 0xFFFFu;
    out.router_hid    = (hdr[13] >> 16) & 0xFFFFu;
    out.router_thresh = thresh;

    if (out.n_embd != model.hparams.n_embd || out.n_layer != model.hparams.n_layer()) {
        LLAMA_LOG_ERROR("[MEMBRAN-LOOP] shape mismatch: file=(%u,%u) model=(%u,%u)\n",
            out.n_embd, out.n_layer, model.hparams.n_embd, model.hparams.n_layer());
        std::fclose(fp);
        return false;
    }

    const uint32_t n_imp  = out.imprint_end - out.imprint_start;
    const uint32_t n_loop = out.loop_end - out.loop_start;

    // 1. Read CPU Prompt-Docking Router
    out.router_tok_proj.resize((size_t) out.n_vocab * out.router_proj_d);
    out.router_w1.resize((size_t) out.router_hid * out.router_proj_d);
    out.router_b1.resize(out.router_hid);
    out.router_w2.resize(out.router_hid);
    if (!read_exact(fp, out.router_tok_proj.data(), out.router_tok_proj.size() * sizeof(float)) ||
        !read_exact(fp, out.router_w1.data(),       out.router_w1.size() * sizeof(float)) ||
        !read_exact(fp, out.router_b1.data(),       out.router_b1.size() * sizeof(float)) ||
        !read_exact(fp, out.router_w2.data(),       out.router_w2.size() * sizeof(float)) ||
        !read_exact(fp, &out.router_b2,             sizeof(float))) {
        LLAMA_LOG_ERROR("[MEMBRAN-LOOP] truncated router section\n");
        std::fclose(fp);
        return false;
    }

    // 2. Read scalar pass gates
    out.entry_g_anchor.resize(out.max_passes);
    out.loop_gate.resize((size_t) out.max_passes * n_loop);
    out.mix_scale.resize((size_t) out.max_passes * n_loop);
    if (!read_exact(fp, out.entry_g_anchor.data(), out.entry_g_anchor.size() * sizeof(float)) ||
        !read_exact(fp, out.loop_gate.data(),      out.loop_gate.size() * sizeof(float)) ||
        !read_exact(fp, out.mix_scale.data(),      out.mix_scale.size() * sizeof(float))) {
        LLAMA_LOG_ERROR("[MEMBRAN-LOOP] truncated pass-gate scalars\n");
        std::fclose(fp);
        return false;
    }

    // 3. Allocate GPU GGML context & tensors
    const size_t n_tensors = (size_t) n_imp * 2 + 4 + (size_t) n_loop * 2 + 4;
    ggml_init_params gp = {
        /* .mem_size   = */ n_tensors * ggml_tensor_overhead() + 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    out.ctx.reset(ggml_init(gp));
    if (!out.ctx) {
        std::fclose(fp);
        return false;
    }

    out.imprint_A.resize(n_imp, nullptr);
    out.imprint_B.resize(n_imp, nullptr);
    for (uint32_t k = 0; k < n_imp; ++k) {
        out.imprint_A[k] = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, out.n_embd, out.r_imprint);
        out.imprint_B[k] = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, out.r_imprint, out.n_embd);
        ggml_format_name(out.imprint_A[k], "mlop_imp_A_%u", out.imprint_start + k);
        ggml_format_name(out.imprint_B[k], "mlop_imp_B_%u", out.imprint_start + k);
    }

    out.entry_norm_s = ggml_new_tensor_1d(out.ctx.get(), GGML_TYPE_F32, out.n_embd);
    out.entry_norm_a = ggml_new_tensor_1d(out.ctx.get(), GGML_TYPE_F32, out.n_embd);
    out.entry_A      = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, 2 * out.n_embd, out.r_entry);
    out.entry_B      = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, out.r_entry, out.n_embd);
    ggml_set_name(out.entry_norm_s, "mlop_entry_ns");
    ggml_set_name(out.entry_norm_a, "mlop_entry_na");
    ggml_set_name(out.entry_A,      "mlop_entry_A");
    ggml_set_name(out.entry_B,      "mlop_entry_B");

    out.mix_A.resize(n_loop, nullptr);
    out.mix_B.resize(n_loop, nullptr);
    for (uint32_t k = 0; k < n_loop; ++k) {
        out.mix_A[k] = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, out.n_embd, out.r_mix);
        out.mix_B[k] = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, out.r_mix, out.n_embd);
        ggml_format_name(out.mix_A[k], "mlop_mix_A_%u", out.loop_start + k);
        ggml_format_name(out.mix_B[k], "mlop_mix_B_%u", out.loop_start + k);
    }

    ggml_backend_dev_t dev = model.dev_layer(out.loop_start);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
    out.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(out.ctx.get(), buft));
    if (!out.buf) {
        LLAMA_LOG_ERROR("[MEMBRAN-LOOP] backend alloc failed\n");
        std::fclose(fp);
        return false;
    }

    auto load_tensor = [&](ggml_tensor * t) -> bool {
        const size_t nb = ggml_nbytes(t);
        std::vector<uint8_t> tmp(nb);
        if (!read_exact(fp, tmp.data(), nb)) {
            return false;
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, nb);
        return true;
    };

    for (uint32_t k = 0; k < n_imp; ++k) {
        if (!load_tensor(out.imprint_A[k]) || !load_tensor(out.imprint_B[k])) {
            std::fclose(fp);
            return false;
        }
    }
    if (!load_tensor(out.entry_norm_s) || !load_tensor(out.entry_norm_a) ||
        !load_tensor(out.entry_A)      || !load_tensor(out.entry_B)) {
        std::fclose(fp);
        return false;
    }
    for (uint32_t k = 0; k < n_loop; ++k) {
        if (!load_tensor(out.mix_A[k]) || !load_tensor(out.mix_B[k])) {
            std::fclose(fp);
            return false;
        }
    }
    std::fclose(fp);

    // Runtime env controls
    if (const char * s = std::getenv("MEMBRAN_LOOP_T")) {
        out.n_passes = std::max(1, std::min((int) out.max_passes, std::atoi(s)));
    }
    if (const char * s = std::getenv("MEMBRAN_LOOP_CD")) {
        out.alpha_cd = std::strtof(s, nullptr);
    }
    if (const char * s = std::getenv("MEMBRAN_LOOP_IMPRINT_SCALE")) {
        out.imprint_scale = std::strtof(s, nullptr);
    }
    if (const char * s = std::getenv("MEMBRAN_LOOP_SCALE")) {
        out.loop_scale = std::strtof(s, nullptr);
    }
    if (const char * s = std::getenv("MEMBRAN_LOOP_FORCE_GATE")) {
        out.force_gate = std::atoi(s);
    }

    out.loaded = true;
    LLAMA_LOG_INFO("[MEMBRAN-LOOP] loaded %s (%.2f MiB on %s): loop=L%u..L%u T=%d cd=%.2f imprint=L%u..L%u (r=%u) force_gate=%d\n",
        path.c_str(),
        ggml_backend_buffer_get_size(out.buf.get()) / (1024.0 * 1024.0),
        ggml_backend_buffer_name(out.buf.get()),
        out.loop_start, out.loop_end - 1, out.n_passes, out.alpha_cd,
        out.imprint_start, out.imprint_end - 1, out.r_imprint, out.force_gate);
    return true;
}

} // namespace

qwen35_loop_weights * qwen35_loop_get(const llama_model & model) {
    const char * path = std::getenv("MEMBRAN_LOOP_FILE");
    if (!path || path[0] == '\0') {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_loop_mu);
    auto it = g_loop_map.find(&model);
    if (it != g_loop_map.end()) {
        return it->second && it->second->loaded ? it->second.get() : nullptr;
    }
    auto w = std::make_unique<qwen35_loop_weights>();
    load_mlop_file(path, model, *w);
    auto * ptr = w->loaded ? w.get() : nullptr;
    g_loop_map.emplace(&model, std::move(w));
    return ptr;
}

bool qwen35_loop_should_activate(qwen35_loop_weights * w, const llama_ubatch & ubatch) {
    if (!w || !w->loaded) {
        return false;
    }
    if (w->force_gate == 0) {
        w->gate_active = false;
        return false;
    }
    if (w->force_gate == 1) {
        w->gate_active = true;
        return true;
    }
    // Dynamic Prompt-Docking Router: evaluate ONCE on prompt prefill (pos[0] == 0)
    if (ubatch.token && ubatch.pos && ubatch.n_tokens > 0 && ubatch.pos[0] == 0) {
        const uint32_t d = w->router_proj_d;
        const uint32_t h = w->router_hid;
        std::vector<float> mean(d, 0.0f);
        uint32_t valid = 0;
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            const int32_t tok = ubatch.token[i];
            if (tok >= 0 && (uint32_t) tok < w->n_vocab) {
                const float * row = w->router_tok_proj.data() + (size_t) tok * d;
                for (uint32_t j = 0; j < d; ++j) {
                    mean[j] += row[j];
                }
                ++valid;
            }
        }
        if (valid > 0) {
            const float inv = 1.0f / (float) valid;
            for (uint32_t j = 0; j < d; ++j) {
                mean[j] *= inv;
            }
        }
        float logit = w->router_b2;
        for (uint32_t k = 0; k < h; ++k) {
            float z = w->router_b1[k];
            const float * wk = w->router_w1.data() + (size_t) k * d;
            for (uint32_t j = 0; j < d; ++j) {
                z += wk[j] * mean[j];
            }
            const float act = z / (1.0f + std::exp(-z)); // SiLU
            logit += w->router_w2[k] * act;
        }
        w->last_gate_logit = logit;
        w->gate_active = (logit > w->router_thresh);
        LLAMA_LOG_INFO("[MEMBRAN-LOOP] router prefill n_tok=%u logit=%.3f thresh=%.3f -> %s\n",
            ubatch.n_tokens, logit, w->router_thresh, w->gate_active ? "ACTIVE" : "BYPASS (0.000e+00)");
    }
    return w->gate_active;
}

namespace {

static std::mutex g_holo_mu;
static std::unordered_map<const llama_model *, std::unique_ptr<qwen35_holo_weights>> g_holo_map;

static bool load_holo_file(const std::string & path, const llama_model & model, qwen35_holo_weights & out) {
    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        LLAMA_LOG_ERROR("[MEMBRAN-HOLO] cannot open %s\n", path.c_str());
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0};
    float flr = 0.45f;
    if (!read_exact(fp, magic, 4) || std::memcmp(magic, "HOLO", 4) != 0 ||
        !read_exact(fp, hdr, sizeof(hdr)) || !read_exact(fp, &flr, sizeof(float))) {
        LLAMA_LOG_ERROR("[MEMBRAN-HOLO] bad header in %s\n", path.c_str());
        std::fclose(fp);
        return false;
    }
    if (hdr[0] != 1) {
        std::fclose(fp);
        return false;
    }
    out.layer  = hdr[1];
    out.K      = hdr[2];
    out.n_ff   = hdr[3];
    out.n_embd = hdr[4];
    out.floor  = flr;
    if (const char * s = std::getenv("MEMBRAN_HOLO_FLOOR")) {
        out.floor = std::strtof(s, nullptr);
    }
    if (const char * s = std::getenv("MEMBRAN_HOLO_SCALE")) {
        out.scale = std::strtof(s, nullptr);
    }

    ggml_init_params gp = {
        /* .mem_size   = */ 8 * ggml_tensor_overhead() + 65536,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    out.ctx.reset(ggml_init(gp));
    if (!out.ctx) {
        std::fclose(fp);
        return false;
    }
    out.W_org   = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, out.n_ff, out.K);
    out.D_org   = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, out.K, out.n_embd);
    out.floor_t = ggml_new_tensor_1d(out.ctx.get(), GGML_TYPE_F32, 1);
    ggml_set_name(out.W_org,   "holo_W_org");
    ggml_set_name(out.D_org,   "holo_D_org");
    ggml_set_name(out.floor_t, "holo_floor");

    ggml_backend_dev_t dev = model.dev_layer(out.layer);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
    out.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(out.ctx.get(), buft));
    if (!out.buf) {
        std::fclose(fp);
        return false;
    }
    auto load_t = [&](ggml_tensor * t) -> bool {
        std::vector<uint8_t> tmp(ggml_nbytes(t));
        if (!read_exact(fp, tmp.data(), tmp.size())) {
            return false;
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size());
        return true;
    };
    if (!load_t(out.W_org) || !load_t(out.D_org)) {
        std::fclose(fp);
        return false;
    }
    ggml_backend_tensor_set(out.floor_t, &out.floor, 0, sizeof(float));
    std::fclose(fp);
    out.loaded = true;
    std::fprintf(stderr, "[MEMBRAN-HOLO] loaded %s (%.1f KiB): L%u K=%u floor=%.2f scale=%.2f\n",
        path.c_str(), ggml_backend_buffer_get_size(out.buf.get()) / 1024.0,
        out.layer, out.K, out.floor, out.scale);
    return true;
}

} // namespace

qwen35_holo_weights * qwen35_holo_get(const llama_model & model) {
    const char * path = std::getenv("MEMBRAN_HOLO_FILE");
    if (!path || path[0] == '\0') {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_holo_mu);
    auto it = g_holo_map.find(&model);
    if (it != g_holo_map.end()) {
        return it->second && it->second->loaded ? it->second.get() : nullptr;
    }
    auto w = std::make_unique<qwen35_holo_weights>();
    load_holo_file(path, model, *w);
    auto * ptr = w->loaded ? w.get() : nullptr;
    g_holo_map.emplace(&model, std::move(w));
    return ptr;
}

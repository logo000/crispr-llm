// MEMBRAN v2 — Qwen4-HOLO4S Unified Tool (M1.1)
// Modes:
//   capture    : Capture per-stream unit-normalized L39 res_hc [8192] keys + frozen model.output [2048] rows
//   verify     : Causal bit-identity & surgical logit-flip verification (Stock OFF vs HOLO4S ON)
//   eval-batch : Continuous-batching B=8 generation (Unified VRAM q4_0 131072, Hadamard ON,
//                exact OpenMP SIMD FastSampler, cap-free natural EOS <|im_end|>, --holo4s & --v51d)

#include "llama.h"
#include "llama-ext.h"
#include "ggml.h"
#include "membran_hooks.h"
#include "membran_holo4s.h"
#include "membran_host_kv.h"
#include "membran_ridge.h"
#include "membran_ws.h"
#include "membran_v65.h"
#include "membran_v51d.h"
#include "membran_loop.h"
#include "membran_bind4s.h"
#include "membran_jepa4s.h"
#include "membran_tm4l.h"
#include "membran_tmnp.h"
#include "membran_jws.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;

static void quiet_log(enum ggml_log_level level, const char * text, void * /*u*/) {
    if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static size_t vram_used_bytes() {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) == cudaSuccess) return t - f;
    return 0;
}

static std::string read_file_str(const std::string & p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 32);
    for (unsigned char c : s) {
        if (c == '\\') o += "\\\\";
        else if (c == '"') o += "\\\"";
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) {
            char b[16];
            std::snprintf(b, sizeof(b), "\\u%04x", c);
            o += b;
        } else {
            o += (char)c;
        }
    }
    return o;
}

static std::vector<llama_token> tokenize_text(const llama_vocab * vocab, const std::string & s) {
    int n = -llama_tokenize(vocab, s.c_str(), (int)s.size(), nullptr, 0, false, true);
    std::vector<llama_token> out((size_t)std::max(1, n));
    n = llama_tokenize(vocab, s.c_str(), (int)s.size(), out.data(), (int)out.size(), false, true);
    out.resize((size_t)std::max(0, n));
    return out;
}

static llama_token single_token_id(const llama_vocab * vocab, const std::string & s) {
    auto v = tokenize_text(vocab, s);
    return v.empty() ? -1 : v[0];
}

static std::string detok_piece(const llama_vocab * vocab, llama_token tok) {
    char buf[256];
    int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    return n > 0 ? std::string(buf, (size_t)n) : std::string();
}

static uint32_t fnv1a_32(const std::string & s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h ^= (uint32_t)c;
        h *= 16777619u;
    }
    return h;
}

static ggml_type parse_kv_type(const std::string & s) {
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "bf16") return GGML_TYPE_BF16;
    return GGML_TYPE_Q4_0;
}

static void reset_all_hooks() {
    ggml_membran_loop_set_passes(1);
    ggml_membran_bind4s_set_mask(0ULL);
    ggml_membran_jepa4s_set_mask(0ULL);
    ggml_membran_tm4l_set_mask(0ULL);
    ggml_membran_tmnp_set_mask(0ULL);
    ggml_membran_ws_set_masks(0ULL, 0ULL, 0);
    ggml_membran_v51d_set_masks(0ULL, 0ULL);
    ggml_membran_host_kv_set_enabled(0);
    ggml_membran_jws_set_mask(0ULL);
    ggml_membran_holo4s_set_flags(0, 0);
}

// Exact OpenMP-safe zero-alloc 2-pass Top-K + Top-P + Temperature FastSampler from poc74_jws_runner.cpp
struct FastSampler {
    float temp;
    float top_p;
    int   top_k;
    std::mt19937 rng;

    FastSampler(float t, float p, int k, uint32_t seed)
        : temp(t), top_p(p), top_k(k), rng(seed) {}

    llama_token sample(const float * logits, int n_vocab) {
        if (temp <= 0.0f) {
            int best = 0;
            float bv = logits[0];
            for (int i = 1; i < n_vocab; ++i) {
                if (logits[i] > bv) { bv = logits[i]; best = i; }
            }
            return (llama_token)best;
        }
        const int K = (top_k > 0 && top_k < 256) ? top_k : 64;
        float max_v = -1e30f;
        for (int i = 0; i < n_vocab; ++i) {
            float v = logits[i];
            if (v > max_v) max_v = v;
        }
        float vals[256];
        int   idxs[256];
        int   sz = 0;
        float min_v = -1e30f;
        int   min_p = 0;

        auto insert_cand = [&](float v, int idx) {
            if (sz < K) {
                vals[sz] = v;
                idxs[sz] = idx;
                if (sz == 0 || v < min_v) { min_v = v; min_p = sz; }
                sz++;
            } else if (v > min_v) {
                vals[min_p] = v;
                idxs[min_p] = idx;
                min_v = vals[0];
                min_p = 0;
                for (int j = 1; j < K; ++j) {
                    if (vals[j] < min_v) { min_v = vals[j]; min_p = j; }
                }
            }
        };

        const float thresh = max_v - std::max(14.0f, 20.0f * temp);
        for (int i = 0; i < n_vocab; ++i) {
            float v = logits[i];
            if (__builtin_expect(v > thresh, 0)) {
                insert_cand(v, i);
            }
        }
        if (__builtin_expect(sz < K, 0)) {
            sz = 0; min_v = -1e30f; min_p = 0;
            for (int i = 0; i < n_vocab; ++i) insert_cand(logits[i], i);
        }
        for (int i = 1; i < sz; ++i) {
            float kv = vals[i]; int ki = idxs[i]; int j = i - 1;
            while (j >= 0 && vals[j] < kv) {
                vals[j + 1] = vals[j]; idxs[j + 1] = idxs[j]; j--;
            }
            vals[j + 1] = kv; idxs[j + 1] = ki;
        }

        const float top_v = vals[0];
        const float inv_t = 1.0f / temp;
        float probs[256];
        float sum = 0.0f;
        for (int i = 0; i < sz; ++i) {
            probs[i] = std::exp((vals[i] - top_v) * inv_t);
            sum += probs[i];
        }
        int keep = sz;
        if (top_p > 0.0f && top_p < 1.0f && sum > 0.0f) {
            float cum = 0.0f;
            float p_thresh = top_p * sum;
            for (int i = 0; i < sz; ++i) {
                cum += probs[i];
                if (cum >= p_thresh) { keep = i + 1; break; }
            }
        }
        float keep_sum = 0.0f;
        for (int i = 0; i < keep; ++i) keep_sum += probs[i];
        std::uniform_real_distribution<float> dist(0.0f, keep_sum);
        float r = dist(rng);
        float c = 0.0f;
        for (int i = 0; i < keep; ++i) {
            c += probs[i];
            if (r <= c) return (llama_token)idxs[i];
        }
        return (llama_token)idxs[keep - 1];
    }
};

struct ManifestRow {
    std::string id;
    std::string prompt_path;
    int32_t     bad_tok   = -1;
    int32_t     good_tok  = -1;
    uint32_t    phase_bit = 3u;
};

static std::vector<ManifestRow> load_manifest_tsv(const std::string & path, bool * out_parse_ok = nullptr) {
    std::vector<ManifestRow> rows;
    std::ifstream ifs(path);
    if (!ifs) {
        if (out_parse_ok) *out_parse_ok = false;
        return rows;
    }
    if (out_parse_ok) *out_parse_ok = true;
    std::string line;
    int line_no = 0;
    while (std::getline(ifs, line)) {
        line_no++;
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> cols;
        size_t pos = 0;
        while (true) {
            size_t tab = line.find('\t', pos);
            if (tab == std::string::npos) {
                cols.push_back(line.substr(pos));
                break;
            }
            cols.push_back(line.substr(pos, tab - pos));
            pos = tab + 1;
        }
        if (cols.size() < 2 || cols[0].empty() || cols[1].empty()) {
            std::fprintf(stderr, "FAIL: malformed TSV line %d in %s (need >=2 non-empty tab columns)\n", line_no, path.c_str());
            if (out_parse_ok) *out_parse_ok = false;
            rows.clear();
            return rows;
        }
        ManifestRow r;
        r.id          = cols[0];
        r.prompt_path = cols[1];
        if (cols.size() >= 3 && !cols[2].empty()) r.bad_tok   = std::atoi(cols[2].c_str());
        if (cols.size() >= 4 && !cols[3].empty()) r.good_tok  = std::atoi(cols[3].c_str());
        if (cols.size() >= 5 && !cols[4].empty()) r.phase_bit = (uint32_t)std::strtoul(cols[4].c_str(), nullptr, 10);
        rows.push_back(std::move(r));
    }
    return rows;
}

static bool prefill_tokens(
    llama_context * ctx,
    const std::vector<llama_token> & ptoks,
    int seq_id,
    int prefill_chunk,
    bool decode_final_separately,
    bool holo_on_final,
    uint32_t holo_final_phase,
    int mark_logits_up_to = 0
) {
    const int N = (int)ptoks.size();
    if (N <= 0) return false;
    const int CHUNK = std::max(32, prefill_chunk);
    const int M_body = decode_final_separately ? (N - 1) : N;

    llama_batch pb = llama_batch_init(CHUNK, 0, 1);
    if (M_body > 0) {
        if (holo_on_final) membran_holo4s_set_step(0, nullptr, 1);
        for (int off = 0; off < M_body; off += CHUNK) {
            int cur_n = std::min(CHUNK, M_body - off);
            pb.n_tokens = cur_n;
            for (int i = 0; i < cur_n; ++i) {
                const int p = off + i;
                pb.token[i]     = ptoks[p];
                pb.pos[i]       = p;
                pb.n_seq_id[i]  = 1;
                pb.seq_id[i][0] = seq_id;
                bool want_lg = (mark_logits_up_to > 0)
                    ? (p < mark_logits_up_to)
                    : (!decode_final_separately && (p == N - 1));
                pb.logits[i]    = want_lg ? 1 : 0;
            }
            if (llama_decode(ctx, pb) != 0) {
                llama_batch_free(pb);
                return false;
            }
        }
    }
    if (decode_final_separately) {
        if (holo_on_final) {
            membran_holo4s_set_step(2, &holo_final_phase, 1);
            if (membran_holo4s_last_error() != 0) { llama_batch_free(pb); return false; }
        }
        pb.n_tokens     = 1;
        pb.token[0]     = ptoks[N - 1];
        pb.pos[0]       = N - 1;
        pb.n_seq_id[0]  = 1;
        pb.seq_id[0][0] = seq_id;
        pb.logits[0]    = 1;
        if (llama_decode(ctx, pb) != 0 || membran_holo4s_last_error() != 0) {
            llama_batch_free(pb);
            return false;
        }
    }
    llama_batch_free(pb);
    return true;
}

static bool assistant_turn_has_think_closed(const llama_vocab * vocab, const std::string & prompt_text, llama_token tid_tc) {
    if (tid_tc < 0) return false;
    const std::string marker = "<|im_start|>assistant";
    size_t pos = prompt_text.rfind(marker);
    std::string tail = (pos != std::string::npos) ? prompt_text.substr(pos + marker.size()) : prompt_text;
    auto ttoks = tokenize_text(vocab, tail);
    for (llama_token t : ttoks) {
        if (t == tid_tc) return true;
    }
    return false;
}

static bool all_logits_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

static std::vector<llama_token> parse_token_list(const std::string & csv, const std::string & file_path) {
    std::vector<llama_token> toks;
    if (!csv.empty()) {
        std::string cur;
        for (char c : csv) {
            if (c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                if (!cur.empty()) { toks.push_back((llama_token)std::atoi(cur.c_str())); cur.clear(); }
            } else {
                cur.push_back(c);
            }
        }
        if (!cur.empty()) toks.push_back((llama_token)std::atoi(cur.c_str()));
    }
    if (!file_path.empty()) {
        std::ifstream ifs(file_path);
        int tid = 0;
        while (ifs >> tid) toks.push_back((llama_token)tid);
    }
    return toks;
}

static int run_capture(int argc, char ** argv) {
    std::string model_path, manifest_tsv, out_dir, kv_type = "q4_0";
    std::string output_tokens_csv, output_tokens_file;
    int total_ctx = 16384, prefill_batch = 512, n_threads = 1, last_only = 1, max_tok_per_prompt = 1024;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest_tsv = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--last-only" && i + 1 < argc) last_only = std::atoi(argv[++i]);
        else if (a == "--max-tokens-per-prompt" && i + 1 < argc) max_tok_per_prompt = std::atoi(argv[++i]);
        else if (a == "--output-tokens" && i + 1 < argc) output_tokens_csv = argv[++i];
        else if (a == "--output-tokens-file" && i + 1 < argc) output_tokens_file = argv[++i];
        else if (a == "--total-ctx" && i + 1 < argc) total_ctx = std::atoi(argv[++i]);
        else if (a == "--prefill-batch" && i + 1 < argc) prefill_batch = std::atoi(argv[++i]);
        else if (a == "--kv-type" && i + 1 < argc) kv_type = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
    }
    if (model_path.empty() || out_dir.empty()) {
        std::fprintf(stderr, "Usage: qwen4_holo4s_tool capture --model <gguf> --out-dir <dir> [--manifest <tsv>] [--output-tokens <csv> | --output-tokens-file <txt>]\n");
        return 2;
    }
    fs::create_directories(out_dir);

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    reset_all_hooks();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "FAIL: model load %s\n", model_path.c_str()); return 3; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model);

    // 1. Optional frozen model.output rows extraction
    auto out_toks = parse_token_list(output_tokens_csv, output_tokens_file);
    if (!out_toks.empty()) {
        std::vector<float> rows_f32((size_t)out_toks.size() * (size_t)n_embd, 0.0f);
        uint32_t written = llama_model_get_output_rows(model, out_toks.data(), (uint32_t)out_toks.size(), rows_f32.data());
        if (written != (uint32_t)rows_f32.size()) {
            std::fprintf(stderr, "FAIL: llama_model_get_output_rows returned %u expected %zu\n", written, rows_f32.size());
            llama_model_free(model);
            llama_backend_free();
            return 4;
        }
        std::string bin_p = out_dir + "/output_rows.f32";
        std::ofstream bof(bin_p, std::ios::binary);
        bof.write((const char *)rows_f32.data(), (std::streamsize)(rows_f32.size() * sizeof(float)));
        bof.close();

        std::ofstream mof(out_dir + "/output_rows_meta.json");
        mof << "{\n"
            << "  \"model_path\": \"" << json_escape(model_path) << "\",\n"
            << "  \"n_tokens\": " << out_toks.size() << ",\n"
            << "  \"val_dim\": " << n_embd << ",\n"
            << "  \"binary_path\": \"" << json_escape(bin_p) << "\",\n"
            << "  \"token_ids\": [";
        for (size_t i = 0; i < out_toks.size(); ++i) {
            if (i) mof << ", ";
            mof << out_toks[i];
        }
        mof << "]\n}\n";
        mof.close();
        std::printf("[CAPTURE] Saved %zu frozen model.output rows (dim=%d) -> %s\n", out_toks.size(), n_embd, bin_p.c_str());
    }

    // 2. Optional L39 4-stream key capture for manifest prompts
    // Fixed hook topology: enable capture BEFORE creating llama_context so graph reuse never bypasses capture!
    if (!manifest_tsv.empty()) {
        bool tsv_ok = false;
        auto rows = load_manifest_tsv(manifest_tsv, &tsv_ok);
        if (!tsv_ok || rows.empty()) {
            std::fprintf(stderr, "FAIL: invalid or empty capture manifest %s\n", manifest_tsv.c_str());
            llama_model_free(model); llama_backend_free(); return 4;
        }
        membran_holo4s_capture_begin(1000000, last_only ? 1 : 0);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = (uint32_t)total_ctx;
        cp.kv_unified      = true;
        cp.n_batch         = (uint32_t)std::max(64, prefill_batch);
        cp.n_ubatch        = cp.n_batch;
        cp.n_seq_max       = 1;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k          = parse_kv_type(kv_type);
        cp.type_v          = parse_kv_type(kv_type);
        cp.offload_kqv     = true;
        cp.n_threads       = n_threads;
        cp.n_threads_batch = 16;

        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            membran_holo4s_capture_end();
            std::fprintf(stderr, "FAIL: ctx init in capture\n");
            llama_model_free(model);
            llama_backend_free();
            return 5;
        }
        llama_memory_t mem = llama_get_memory(ctx);

        constexpr int KEY_DIM = 8192;
        std::string keys_bin = out_dir + "/keys.f32";
        std::ofstream kof(keys_bin, std::ios::binary);

        struct CapRec { std::string id; int prompt_len; int offset; int count; int last_tok; };
        std::vector<CapRec> recs;
        recs.reserve(rows.size());
        int total_keys = 0;

        for (size_t ri = 0; ri < rows.size(); ++ri) {
            const auto & r = rows[ri];
            std::string txt = read_file_str(r.prompt_path);
            auto ptoks = tokenize_text(vocab, txt);
            if (ptoks.empty() || (int)ptoks.size() >= total_ctx - 4) {
                std::fprintf(stderr, "FAIL: prompt empty or too long (%zu) for %s\n", ptoks.size(), r.id.c_str());
                llama_free(ctx); membran_holo4s_capture_end();
                llama_model_free(model); llama_backend_free();
                return 6;
            }
            llama_memory_clear(mem, true);

            if (last_only) {
                // Keep cap_active==1 throughout (fixed graph topology); take the exact final-token [N-1] key!
                const int N = (int)ptoks.size();
                membran_holo4s_capture_begin(1000000, 1);
                if (!prefill_tokens(ctx, ptoks, 0, prefill_batch, true, false, 3u, 0)) {
                    std::fprintf(stderr, "FAIL: prefill for %s\n", r.id.c_str());
                    llama_free(ctx); membran_holo4s_capture_end();
                    llama_model_free(model); llama_backend_free(); return 7;
                }
                int cnt = membran_holo4s_capture_count();
                if (membran_holo4s_last_error() != 0 || cnt < 1) {
                    std::fprintf(stderr, "FAIL: capture cuda_err=%d count=%d for %s\n", membran_holo4s_last_error(), cnt, r.id.c_str());
                    llama_free(ctx); membran_holo4s_capture_end();
                    llama_model_free(model); llama_backend_free(); return 9;
                }
                std::vector<float> buf((size_t)cnt * KEY_DIM);
                int got = membran_holo4s_capture_get(buf.data(), (int)buf.size());
                if (got != cnt * KEY_DIM) {
                    std::fprintf(stderr, "FAIL: capture got=%d expected=%d for %s\n", got, cnt * KEY_DIM, r.id.c_str());
                    llama_free(ctx); membran_holo4s_capture_end();
                    llama_model_free(model); llama_backend_free(); return 9;
                }
                const float * last_key = buf.data() + (size_t)(cnt - 1) * KEY_DIM;
                kof.write((const char *)last_key, (std::streamsize)(KEY_DIM * sizeof(float)));
                recs.push_back({r.id, N, total_keys, 1, (int)ptoks.back()});
                total_keys += 1;
            } else {
                // Mark logits=1 for EVERY captured token [0..want-1] so post-crop hook sees all `want` rows!
                const int N = (int)ptoks.size();
                const int want = std::min(N, max_tok_per_prompt);
                membran_holo4s_capture_begin(want, 0);
                if (!prefill_tokens(ctx, ptoks, 0, prefill_batch, false, false, 3u, want)) {
                    std::fprintf(stderr, "FAIL: full prefill for %s\n", r.id.c_str());
                    llama_free(ctx); membran_holo4s_capture_end();
                    llama_model_free(model); llama_backend_free(); return 10;
                }
                int cnt = membran_holo4s_capture_count();
                if (membran_holo4s_last_error() != 0 || cnt != want) {
                    std::fprintf(stderr, "FAIL: incomplete capture cuda_err=%d cnt=%d want=%d for %s\n", membran_holo4s_last_error(), cnt, want, r.id.c_str());
                    llama_free(ctx); membran_holo4s_capture_end();
                    llama_model_free(model); llama_backend_free(); return 11;
                }
                std::vector<float> buf((size_t)cnt * KEY_DIM);
                int got = membran_holo4s_capture_get(buf.data(), (int)buf.size());
                if (got != want * KEY_DIM) {
                    std::fprintf(stderr, "FAIL: capture got=%d want=%d for %s\n", got, want * KEY_DIM, r.id.c_str());
                    llama_free(ctx); membran_holo4s_capture_end();
                    llama_model_free(model); llama_backend_free(); return 11;
                }
                kof.write((const char *)buf.data(), (std::streamsize)(buf.size() * sizeof(float)));
                recs.push_back({r.id, N, total_keys, cnt, (int)ptoks.back()});
                total_keys += cnt;
            }
        }
        kof.close();

        std::ofstream mof(out_dir + "/capture_meta.json");
        mof << "{\n"
            << "  \"model_path\": \"" << json_escape(model_path) << "\",\n"
            << "  \"manifest_path\": \"" << json_escape(manifest_tsv) << "\",\n"
            << "  \"keys_binary\": \"" << json_escape(keys_bin) << "\",\n"
            << "  \"key_dim\": " << KEY_DIM << ",\n"
            << "  \"last_only\": " << (last_only ? "true" : "false") << ",\n"
            << "  \"total_keys\": " << total_keys << ",\n"
            << "  \"records\": [\n";
        for (size_t i = 0; i < recs.size(); ++i) {
            const auto & rc = recs[i];
            mof << "    {\"id\": \"" << json_escape(rc.id) << "\", \"prompt_len\": " << rc.prompt_len
                << ", \"offset\": " << rc.offset << ", \"count\": " << rc.count
                << ", \"last_tok\": " << rc.last_tok << "}" << (i + 1 < recs.size() ? "," : "") << "\n";
        }
        mof << "  ]\n}\n";
        mof.close();
        std::printf("[CAPTURE] Captured %d keys across %zu prompts -> %s\n", total_keys, recs.size(), keys_bin.c_str());
        llama_free(ctx);
        membran_holo4s_capture_end();
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}

static int run_verify(int argc, char ** argv) {
    std::string model_path, manifest_tsv, holo4s_bin, out_json, kv_type = "q4_0";
    float holo_scale = 1.0f;
    int total_ctx = 16384, prefill_batch = 512, n_threads = 1, bit_id_check = 0;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest_tsv = argv[++i];
        else if (a == "--holo4s" && i + 1 < argc) holo4s_bin = argv[++i];
        else if (a == "--holo4s-scale" && i + 1 < argc) holo_scale = (float)std::atof(argv[++i]);
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--total-ctx" && i + 1 < argc) total_ctx = std::atoi(argv[++i]);
        else if (a == "--prefill-batch" && i + 1 < argc) prefill_batch = std::atoi(argv[++i]);
        else if (a == "--kv-type" && i + 1 < argc) kv_type = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else if (a == "--bit-id-check") bit_id_check = 1;
    }
    if (model_path.empty() || manifest_tsv.empty() || holo4s_bin.empty() || out_json.empty()) {
        std::fprintf(stderr, "Usage: qwen4_holo4s_tool verify --model <gguf> --manifest <tsv> --holo4s <bin.h4s> --out-json <path>\n");
        return 2;
    }

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    reset_all_hooks();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "FAIL: model load\n"); return 3; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    bool tsv_ok = false;
    auto rows = load_manifest_tsv(manifest_tsv, &tsv_ok);
    if (!tsv_ok || rows.empty()) {
        std::fprintf(stderr, "FAIL: invalid or empty verify manifest %s\n", manifest_tsv.c_str());
        llama_model_free(model); llama_backend_free(); return 4;
    }

    // Tokenize all prompts upfront (fixed denominator: invalid/empty prompts FAIL hard, never skipped!)
    std::vector<std::vector<llama_token>> all_ptoks(rows.size());
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        all_ptoks[ri] = tokenize_text(vocab, read_file_str(rows[ri].prompt_path));
        if (all_ptoks[ri].empty() || (int)all_ptoks[ri].size() >= total_ctx - 4) {
            std::fprintf(stderr, "FAIL: invalid/empty/overlong prompt (%zu) for %s\n", all_ptoks[ri].size(), rows[ri].id.c_str());
            llama_model_free(model); llama_backend_free(); return 5;
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t)total_ctx;
    cp.kv_unified      = true;
    cp.n_batch         = (uint32_t)std::max(64, prefill_batch);
    cp.n_ubatch        = cp.n_batch;
    cp.n_seq_max       = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = parse_kv_type(kv_type);
    cp.type_v          = parse_kv_type(kv_type);
    cp.offload_kqv     = true;
    cp.n_threads       = n_threads;
    cp.n_threads_batch = 16;

    // PHASE 1: Pure Stock reference on dedicated ctx_stock (0 HOLO4S hooks wired in graph!)
    membran_holo4s_set_active(0);
    llama_context * ctx_stock = llama_init_from_model(model, cp);
    if (!ctx_stock) {
        std::fprintf(stderr, "FAIL: ctx_stock init in verify\n");
        llama_model_free(model); llama_backend_free(); return 5;
    }
    llama_memory_t mem_stock = llama_get_memory(ctx_stock);
    std::vector<std::vector<float>> stock_logits(rows.size());
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        llama_memory_clear(mem_stock, true);
        if (!prefill_tokens(ctx_stock, all_ptoks[ri], 0, prefill_batch, true, false, 3u, 0)) {
            std::fprintf(stderr, "FAIL: stock prefill %s\n", rows[ri].id.c_str());
            llama_free(ctx_stock); llama_model_free(model); llama_backend_free(); return 6;
        }
        const float * lg_s_ptr = llama_get_logits_ith(ctx_stock, -1);
        stock_logits[ri].assign(lg_s_ptr, lg_s_ptr + n_vocab);
    }
    llama_free(ctx_stock);

    // PHASE 2: Dedicated ctx_holo with HOLO4S permanently wired BEFORE ctx creation (fixed graph topology!)
    if (membran_holo4s_load(holo4s_bin.c_str()) != 0) {
        std::fprintf(stderr, "FAIL: membran_holo4s_load(%s)\n", holo4s_bin.c_str());
        llama_model_free(model); llama_backend_free(); return 4;
    }
    const int K = membran_holo4s_get_k();
    membran_holo4s_set_scale(holo_scale);
    membran_holo4s_set_active(1);
    membran_holo4s_set_telemetry(1);
    membran_holo4s_set_step(0, nullptr, 1);

    llama_context * ctx_holo = llama_init_from_model(model, cp);
    if (!ctx_holo) {
        std::fprintf(stderr, "FAIL: ctx_holo init in verify\n");
        membran_holo4s_unload(); llama_model_free(model); llama_backend_free(); return 5;
    }
    llama_memory_t mem_holo = llama_get_memory(ctx_holo);

    auto argmax_tok = [&](const std::vector<float> & lg) -> int {
        int best = 0;
        float bv = lg[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (lg[i] > bv) { bv = lg[i]; best = i; }
        }
        return best;
    };

    struct VerRec {
        std::string id;
        int prompt_len;
        int stock_top1;
        int holo_top1;
        bool stock_finite;
        bool holo_finite;
        bool bit_identical;
        bool mode0_checked;
        bool mode0_bit_identical;
        bool flipped;
        bool stock_already_good;
        bool stock_was_bad;
        bool true_target_flip;
        bool true_bad_to_good_flip;
        bool holo_hit_good_total;
        int bad_tok;
        int good_tok;
        float stock_bad;
        float holo_bad;
        float stock_good;
        float holo_good;
        double max_abs_diff;
        uint64_t fires;
    };
    std::vector<VerRec> vrecs;
    vrecs.reserve(rows.size());

    int n_bit_identical = 0, n_mode0_checked = 0, n_mode0_bit_identical = 0, n_all_finite = 0;
    int n_zero_fires = 0, n_fired_positive = 0, n_flipped = 0;
    int n_with_targets = 0, n_stock_already_good = 0, n_stock_was_bad = 0;
    int n_true_target_flip = 0, n_true_bad_to_good_flip = 0, n_holo_hit_good_total = 0;
    double max_drift_overall = 0.0;
    uint64_t sum_fires = 0;

    for (size_t ri = 0; ri < rows.size(); ++ri) {
        const auto & r = rows[ri];
        const auto & ptoks = all_ptoks[ri];
        const auto & lg_stock = stock_logits[ri];

        bool m0_checked = false;
        bool m0_bit_id  = false;
        if (bit_id_check) {
            llama_memory_clear(mem_holo, true);
            membran_holo4s_reset_telemetry();
            membran_holo4s_set_step(0, nullptr, 1);
            if (!prefill_tokens(ctx_holo, ptoks, 0, prefill_batch, true, false, 3u, 0)) {
                std::fprintf(stderr, "FAIL: mode0 prefill %s\n", r.id.c_str());
                llama_free(ctx_holo); membran_holo4s_unload(); llama_model_free(model); llama_backend_free(); return 6;
            }
            const float * lg_m0_ptr = llama_get_logits_ith(ctx_holo, -1);
            std::vector<float> lg_m0(lg_m0_ptr, lg_m0_ptr + n_vocab);
            uint64_t m0_fires = 0;
            membran_holo4s_get_telemetry(&m0_fires, nullptr, 0);
            m0_checked = true;
            m0_bit_id = (m0_fires == 0) && all_logits_finite(lg_m0) &&
                        (std::memcmp(lg_stock.data(), lg_m0.data(), (size_t)n_vocab * sizeof(float)) == 0);
            n_mode0_checked++;
            if (m0_bit_id) n_mode0_bit_identical++;
        }

        // HOLO4S ON (mode=2 on final token with row's phase_bit)
        llama_memory_clear(mem_holo, true);
        membran_holo4s_reset_telemetry();
        if (!prefill_tokens(ctx_holo, ptoks, 0, prefill_batch, true, true, r.phase_bit, 0)) {
            std::fprintf(stderr, "FAIL: holo prefill %s\n", r.id.c_str());
            llama_free(ctx_holo); membran_holo4s_unload(); llama_model_free(model); llama_backend_free(); return 7;
        }
        const float * lg_h_ptr = llama_get_logits_ith(ctx_holo, -1);
        std::vector<float> lg_holo(lg_h_ptr, lg_h_ptr + n_vocab);
        uint64_t fires = 0;
        membran_holo4s_get_telemetry(&fires, nullptr, 0);

        bool s_fin = all_logits_finite(lg_stock);
        bool h_fin = all_logits_finite(lg_holo);
        bool bit_id = s_fin && h_fin &&
                      (std::memcmp(lg_stock.data(), lg_holo.data(), (size_t)n_vocab * sizeof(float)) == 0);
        double md = 0.0;
        for (int i = 0; i < n_vocab; ++i) md = std::max(md, std::abs((double)lg_stock[i] - (double)lg_holo[i]));

        int st1 = argmax_tok(lg_stock);
        int ht1 = argmax_tok(lg_holo);
        bool fl = (st1 != ht1);
        bool s_already_good = (r.good_tok >= 0 && st1 == r.good_tok);
        bool s_was_bad      = (r.bad_tok >= 0 && st1 == r.bad_tok);
        bool true_tflip     = (r.good_tok >= 0 && st1 != r.good_tok && ht1 == r.good_tok);
        bool true_b2g       = (r.bad_tok >= 0 && r.good_tok >= 0 && st1 == r.bad_tok && ht1 == r.good_tok);
        bool h_hit_good     = (r.good_tok >= 0 && ht1 == r.good_tok);

        if (s_fin && h_fin) n_all_finite++;
        if (bit_id) n_bit_identical++;
        if (fires == 0) n_zero_fires++;
        else n_fired_positive++;
        if (fl) n_flipped++;
        if (r.good_tok >= 0) {
            n_with_targets++;
            if (s_already_good) n_stock_already_good++;
            if (s_was_bad) n_stock_was_bad++;
            if (true_tflip) n_true_target_flip++;
            if (true_b2g) n_true_bad_to_good_flip++;
            if (h_hit_good) n_holo_hit_good_total++;
        }
        max_drift_overall = std::max(max_drift_overall, md);
        sum_fires += fires;

        VerRec vr;
        vr.id = r.id;
        vr.prompt_len = (int)ptoks.size();
        vr.stock_top1 = st1;
        vr.holo_top1  = ht1;
        vr.stock_finite = s_fin;
        vr.holo_finite  = h_fin;
        vr.bit_identical = bit_id;
        vr.mode0_checked = m0_checked;
        vr.mode0_bit_identical = m0_bit_id;
        vr.flipped = fl;
        vr.stock_already_good = s_already_good;
        vr.stock_was_bad = s_was_bad;
        vr.true_target_flip = true_tflip;
        vr.true_bad_to_good_flip = true_b2g;
        vr.holo_hit_good_total = h_hit_good;
        vr.bad_tok = r.bad_tok;
        vr.good_tok = r.good_tok;
        vr.stock_bad  = (r.bad_tok >= 0 && r.bad_tok < n_vocab) ? lg_stock[r.bad_tok] : 0.0f;
        vr.holo_bad   = (r.bad_tok >= 0 && r.bad_tok < n_vocab) ? lg_holo[r.bad_tok]  : 0.0f;
        vr.stock_good = (r.good_tok >= 0 && r.good_tok < n_vocab) ? lg_stock[r.good_tok] : 0.0f;
        vr.holo_good  = (r.good_tok >= 0 && r.good_tok < n_vocab) ? lg_holo[r.good_tok]  : 0.0f;
        vr.max_abs_diff = md;
        vr.fires = fires;
        vrecs.push_back(std::move(vr));
    }

    std::ofstream of(out_json);
    of << std::fixed << std::setprecision(8)
       << "{\n"
       << "  \"model_path\": \"" << json_escape(model_path) << "\",\n"
       << "  \"holo4s_bin\": \"" << json_escape(holo4s_bin) << "\",\n"
       << "  \"K\": " << K << ",\n"
       << "  \"holo4s_scale\": " << holo_scale << ",\n"
       << "  \"separate_stock_and_holo_contexts\": true,\n"
       << "  \"n_manifest_rows\": " << rows.size() << ",\n"
       << "  \"n_all_finite\": " << n_all_finite << ",\n"
       << "  \"n_bit_identical_memcmp\": " << n_bit_identical << ",\n"
       << "  \"n_mode0_checked\": " << n_mode0_checked << ",\n"
       << "  \"n_mode0_bit_identical_memcmp\": " << n_mode0_bit_identical << ",\n"
       << "  \"n_zero_fires\": " << n_zero_fires << ",\n"
       << "  \"n_fired_positive_controls\": " << n_fired_positive << ",\n"
       << "  \"max_drift_overall\": " << max_drift_overall << ",\n"
       << "  \"sum_fires\": " << sum_fires << ",\n"
       << "  \"n_flipped\": " << n_flipped << ",\n"
       << "  \"n_with_targets\": " << n_with_targets << ",\n"
       << "  \"n_stock_already_good\": " << n_stock_already_good << ",\n"
       << "  \"n_stock_was_bad\": " << n_stock_was_bad << ",\n"
       << "  \"n_true_target_flip\": " << n_true_target_flip << ",\n"
       << "  \"n_true_bad_to_good_flip\": " << n_true_bad_to_good_flip << ",\n"
       << "  \"n_holo_hit_good_total\": " << n_holo_hit_good_total << ",\n"
       << "  \"records\": [\n";
    for (size_t i = 0; i < vrecs.size(); ++i) {
        const auto & v = vrecs[i];
        of << "    {\"id\": \"" << json_escape(v.id) << "\", \"prompt_len\": " << v.prompt_len
           << ", \"stock_top1\": " << v.stock_top1 << ", \"holo_top1\": " << v.holo_top1
           << ", \"stock_finite\": " << (v.stock_finite ? "true" : "false")
           << ", \"holo_finite\": " << (v.holo_finite ? "true" : "false")
           << ", \"bit_identical\": " << (v.bit_identical ? "true" : "false")
           << ", \"mode0_checked\": " << (v.mode0_checked ? "true" : "false")
           << ", \"mode0_bit_identical\": " << (v.mode0_bit_identical ? "true" : "false")
           << ", \"flipped\": " << (v.flipped ? "true" : "false")
           << ", \"stock_already_good\": " << (v.stock_already_good ? "true" : "false")
           << ", \"stock_was_bad\": " << (v.stock_was_bad ? "true" : "false")
           << ", \"true_target_flip\": " << (v.true_target_flip ? "true" : "false")
           << ", \"true_bad_to_good_flip\": " << (v.true_bad_to_good_flip ? "true" : "false")
           << ", \"holo_hit_good_total\": " << (v.holo_hit_good_total ? "true" : "false")
           << ", \"bad_tok\": " << v.bad_tok << ", \"good_tok\": " << v.good_tok
           << ", \"stock_bad\": " << v.stock_bad << ", \"holo_bad\": " << v.holo_bad
           << ", \"delta_bad\": " << (v.holo_bad - v.stock_bad)
           << ", \"stock_good\": " << v.stock_good << ", \"holo_good\": " << v.holo_good
           << ", \"delta_good\": " << (v.holo_good - v.stock_good)
           << ", \"max_abs_diff\": " << v.max_abs_diff
           << ", \"fires\": " << v.fires << "}" << (i + 1 < vrecs.size() ? "," : "") << "\n";
    }
    of << "  ]\n}\n";
    of.close();

    std::printf("[VERIFY] n=%zu bit_id=%d mode0_bit_id=%d/%d zero_fires=%d fired=%d true_target_flip=%d true_b2g=%d stock_already_good=%d\n",
                vrecs.size(), n_bit_identical, n_mode0_bit_identical, n_mode0_checked,
                n_zero_fires, n_fired_positive, n_true_target_flip, n_true_bad_to_good_flip, n_stock_already_good);

    llama_free(ctx_holo);
    membran_holo4s_unload();
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

struct EvalSlot {
    int seq_id = 0;
    bool active = false;
    size_t task_idx = 0;
    int prompt_len = 0;
    int pos = 0;
    int think_toks = 0;
    int ans_toks = 0;
    int rep12_hits = 0;
    bool tc = false;
    bool eos = false;
    llama_token cur = 0;
    std::vector<llama_token> gen;
    std::unordered_set<uint64_t> seen_ng12;
    FastSampler * smpl = nullptr;
    double t0 = 0.0;
};

static uint64_t hash_last12(const std::vector<llama_token> & g) {
    uint64_t h = 14695981039346656037ULL;
    const size_t n = g.size();
    for (size_t i = n - 12; i < n; ++i) {
        h ^= (uint64_t)(uint32_t)g[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int run_eval_batch(int argc, char ** argv) {
    std::string model_path, manifest_tsv, out_dir, report_json, kv_type = "q4_0";
    std::string holo4s_bin, v51d_bin;
    int B = 8, total_ctx = 131072, prefill_batch = 512, n_threads = 1, n_threads_batch = 16;
    int top_k = 20, bench_seconds = 0, skip_existing = 0, continue_on_kv_exhaust = 0;
    int holo_tel = 1, holo_think_onset = 0, holo_think_rep_min = 0;
    float temp = 0.6f, top_p = 0.95f, holo_scale = 1.0f;
    float v51_rho_max = 0.20f, v51_a_commit = 0.14f, v51_a_dir = 0.08f, v51_a_antiloop = 0.14f;
    int v51_onset = 0, v51_ramp_end = 0, v51_dir_window = 48;
    uint32_t seed = 42;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--manifest" && i + 1 < argc) manifest_tsv = argv[++i];
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--report-json" && i + 1 < argc) report_json = argv[++i];
        else if (a == "--batch-size" && i + 1 < argc) B = std::atoi(argv[++i]);
        else if (a == "--total-ctx" && i + 1 < argc) total_ctx = std::atoi(argv[++i]);
        else if (a == "--prefill-batch" && i + 1 < argc) prefill_batch = std::atoi(argv[++i]);
        else if (a == "--kv-type" && i + 1 < argc) kv_type = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else if (a == "--threads-batch" && i + 1 < argc) n_threads_batch = std::atoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = (float)std::atof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = (float)std::atof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        else if (a == "--holo4s" && i + 1 < argc) holo4s_bin = argv[++i];
        else if (a == "--holo4s-scale" && i + 1 < argc) holo_scale = (float)std::atof(argv[++i]);
        else if (a == "--holo4s-telemetry" && i + 1 < argc) holo_tel = std::atoi(argv[++i]);
        else if (a == "--holo4s-think-onset" && i + 1 < argc) holo_think_onset = std::atoi(argv[++i]);
        else if (a == "--holo4s-think-rep-min" && i + 1 < argc) holo_think_rep_min = std::atoi(argv[++i]);
        else if (a == "--v51d" && i + 1 < argc) v51d_bin = argv[++i];
        else if (a == "--v51d-rho-max" && i + 1 < argc) v51_rho_max = (float)std::atof(argv[++i]);
        else if (a == "--v51d-commit" && i + 1 < argc) v51_a_commit = (float)std::atof(argv[++i]);
        else if (a == "--v51d-dir" && i + 1 < argc) v51_a_dir = (float)std::atof(argv[++i]);
        else if (a == "--v51d-antiloop" && i + 1 < argc) v51_a_antiloop = (float)std::atof(argv[++i]);
        else if (a == "--v51d-onset" && i + 1 < argc) v51_onset = std::atoi(argv[++i]);
        else if (a == "--v51d-ramp-end" && i + 1 < argc) v51_ramp_end = std::atoi(argv[++i]);
        else if (a == "--v51d-dir-window" && i + 1 < argc) v51_dir_window = std::atoi(argv[++i]);
        else if (a == "--bench-seconds" && i + 1 < argc) bench_seconds = std::atoi(argv[++i]);
        else if (a == "--skip-existing") skip_existing = 1;
        else if (a == "--continue-on-kv-exhaust") continue_on_kv_exhaust = 1;
    }
    if (model_path.empty() || manifest_tsv.empty() || out_dir.empty()) {
        std::fprintf(stderr, "Usage: qwen4_holo4s_tool eval-batch --model <gguf> --manifest <tsv> --out-dir <dir> [opts]\n");
        return 2;
    }
    fs::create_directories(out_dir);
    if (report_json.empty()) report_json = out_dir + "/eval_summary.json";

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    reset_all_hooks();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "FAIL: model load\n"); return 3; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const llama_token tid_tc = single_token_id(vocab, "</think>");

    const bool holo_on = !holo4s_bin.empty();
    int holo_k = 0;
    if (holo_on) {
        if (membran_holo4s_load(holo4s_bin.c_str()) != 0) {
            std::fprintf(stderr, "FAIL: membran_holo4s_load(%s)\n", holo4s_bin.c_str());
            llama_model_free(model); llama_backend_free(); return 4;
        }
        holo_k = membran_holo4s_get_k();
        membran_holo4s_set_scale(holo_scale);
        membran_holo4s_set_active(1);
        membran_holo4s_set_telemetry(holo_tel);
        membran_holo4s_reset_telemetry();
        membran_holo4s_set_step(0, nullptr, 1);
    }

    const bool v51_on = !v51d_bin.empty();
    if (v51_on) {
        if (membran_v51d_load_hc4(v51d_bin.c_str(), v51_rho_max) != 0) {
            std::fprintf(stderr, "FAIL: membran_v51d_load_hc4(%s)\n", v51d_bin.c_str());
            if (holo_on) membran_holo4s_unload();
            llama_model_free(model); llama_backend_free(); return 4;
        }
        membran_v51d_set_active(1);
        membran_v51d_set_telemetry(1);
        membran_v51d_reset_telemetry();
        float z0 = 0.0f;
        membran_v51d_set_step_alphas_3ch(0, &z0, &z0, &z0, 1);
    }

    bool tsv_ok = false;
    auto all_rows = load_manifest_tsv(manifest_tsv, &tsv_ok);
    if (!tsv_ok || all_rows.empty()) {
        std::fprintf(stderr, "FAIL: invalid or empty eval-batch manifest %s\n", manifest_tsv.c_str());
        if (v51_on) membran_v51d_unload();
        if (holo_on) membran_holo4s_unload();
        llama_model_free(model); llama_backend_free(); return 4;
    }
    std::vector<ManifestRow> items;
    size_t skipped_existing = 0;
    for (auto & r : all_rows) {
        if (skip_existing) {
            std::ifstream chk(out_dir + "/" + r.id + ".json", std::ios::ate | std::ios::binary);
            if (chk && chk.tellg() > 10) { skipped_existing++; continue; }
        }
        items.push_back(std::move(r));
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t)total_ctx;
    cp.kv_unified      = true;
    cp.n_batch         = (uint32_t)std::max({64, B, prefill_batch});
    cp.n_ubatch        = cp.n_batch;
    cp.n_seq_max       = (uint32_t)B;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k          = parse_kv_type(kv_type);
    cp.type_v          = parse_kv_type(kv_type);
    cp.offload_kqv     = true;
    cp.n_threads       = n_threads;
    cp.n_threads_batch = n_threads_batch;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "FAIL: ctx init (B=%d total_ctx=%d)\n", B, total_ctx);
        if (v51_on) membran_v51d_unload();
        if (holo_on) membran_holo4s_unload();
        llama_model_free(model); llama_backend_free(); return 5;
    }
    const int eff_ctx     = (int)llama_n_ctx(ctx);
    const int eff_ctx_seq = (int)llama_n_ctx_seq(ctx);
    llama_memory_t mem    = llama_get_memory(ctx);

    const double t_start = now_s();
    size_t next_idx = 0, done_cnt = 0, total_gen_toks = 0, total_eos = 0, total_tc = 0;
    bool hard_error = false, bench_elapsed = false;
    size_t peak_vram = vram_used_bytes();

    std::vector<EvalSlot> slots(B);
    for (int s = 0; s < B; ++s) slots[s].seq_id = s;

    auto active_kv_used = [&]() -> int {
        int u = 0;
        for (int k = 0; k < B; ++k) if (slots[k].active) u += slots[k].pos;
        return u;
    };

    auto start_slot = [&](int s) -> bool {
        if (next_idx >= items.size()) return false;
        auto & sl = slots[s];
        const auto & it_peek = items[next_idx];
        std::string ptxt = read_file_str(it_peek.prompt_path);
        auto ptoks = tokenize_text(vocab, ptxt);
        if (ptoks.empty() || (int)ptoks.size() >= eff_ctx_seq - 4) {
            std::fprintf(stderr, "HARD-FAIL: prompt invalid/too long (%zu) for %s\n", ptoks.size(), it_peek.id.c_str());
            hard_error = true;
            return false;
        }
        int n_act = 0;
        for (int k = 0; k < B; ++k) if (slots[k].active) n_act++;
        if (n_act > 0 && active_kv_used() + (int)ptoks.size() + 8192 > eff_ctx) return false;

        llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
        sl.task_idx = next_idx++;
        const auto & it = items[sl.task_idx];
        sl.prompt_len = (int)ptoks.size();
        sl.pos = (int)ptoks.size();
        sl.think_toks = 0;
        sl.ans_toks = 0;
        sl.rep12_hits = 0;
        sl.seen_ng12.clear();
        // Isolate current assistant turn only (never triggered by </think> mentioned in user prompt!)
        sl.tc = assistant_turn_has_think_closed(vocab, ptxt, tid_tc);
        sl.eos = false;
        sl.gen.clear();
        sl.t0 = now_s();
        if (sl.smpl) { delete sl.smpl; sl.smpl = nullptr; }
        sl.smpl = new FastSampler(temp, top_p, top_k, seed ^ fnv1a_32(it.id));

        if (v51_on) {
            float z0 = 0.0f;
            membran_v51d_set_step_alphas_3ch(0, &z0, &z0, &z0, 1);
        }
        uint32_t final_phase = sl.tc ? 2u : ((holo_think_onset <= 0 && holo_think_rep_min <= 0) ? 1u : 0u);
        if (!prefill_tokens(ctx, ptoks, sl.seq_id, prefill_batch, true, holo_on, final_phase)) {
            std::fprintf(stderr, "HARD-FAIL: prefill failed for %s\n", it.id.c_str());
            hard_error = true;
            return false;
        }
        const float * lg = llama_get_logits_ith(ctx, -1);
        llama_token tok = sl.smpl->sample(lg, n_vocab);
        sl.cur = tok;
        sl.gen.push_back(tok);
        total_gen_toks++;
        if (llama_vocab_is_eog(vocab, tok)) sl.eos = true;
        else if (tid_tc >= 0 && tok == tid_tc) sl.tc = true;
        else if (sl.tc) sl.ans_toks = 1;
        else sl.think_toks = 1;
        sl.active = true;
        return true;
    };

    auto finish_slot = [&](int s) {
        auto & sl = slots[s];
        const auto & it = items[sl.task_idx];
        double wall = now_s() - sl.t0;
        std::string txt;
        for (llama_token t : sl.gen) txt += detok_piece(vocab, t);
        std::ofstream of(out_dir + "/" + it.id + ".json");
        of << std::fixed << std::setprecision(4)
           << "{\n"
           << "  \"task_id\": \"" << json_escape(it.id) << "\",\n"
           << "  \"holo4s_active\": " << (holo_on ? "true" : "false") << ",\n"
           << "  \"v51d_active\": " << (v51_on ? "true" : "false") << ",\n"
           << "  \"prompt_tokens\": " << sl.prompt_len << ",\n"
           << "  \"gen_tokens\": " << sl.gen.size() << ",\n"
           << "  \"think_tokens\": " << sl.think_toks << ",\n"
           << "  \"post_think_tokens\": " << sl.ans_toks << ",\n"
           << "  \"think_closed\": " << (sl.tc ? "true" : "false") << ",\n"
           << "  \"hit_eos\": " << (sl.eos ? "true" : "false") << ",\n"
           << "  \"slot_wall_s\": " << wall << ",\n"
           << "  \"text\": \"" << json_escape(txt) << "\"\n"
           << "}\n";
        of.close();
        if (sl.smpl) { delete sl.smpl; sl.smpl = nullptr; }
        llama_memory_seq_rm(mem, sl.seq_id, -1, -1);
        if (sl.eos) total_eos++;
        if (sl.tc)  total_tc++;
        sl.active = false;
        done_cnt++;
        std::printf("  [B=%d DONE %zu/%zu %s] gen=%zu th=%d ans=%d tc=%d eos=%d (%.1fs, agg=%.1f tok/s)\n",
                    B, done_cnt, items.size(), it.id.c_str(), sl.gen.size(), sl.think_toks, sl.ans_toks,
                    sl.tc ? 1 : 0, sl.eos ? 1 : 0, wall, (double)total_gen_toks / std::max(0.05, now_s() - t_start));
        std::fflush(stdout);
    };

    auto refill_until_non_eos = [&](int s) {
        while (!hard_error) {
            auto & sl = slots[s];
            if (!sl.active) {
                if (next_idx < items.size()) start_slot(s);
                else break;
                if (hard_error || !sl.active) break;
            }
            if (sl.eos) { finish_slot(s); continue; }
            break;
        }
    };

    for (int s = 0; s < B && !hard_error; ++s) refill_until_non_eos(s);
    const double t_decode_start = now_s();
    const size_t toks_at_decode_start = total_gen_toks;
    const double prefill_s = t_decode_start - t_start;

    llama_batch db = llama_batch_init(B, 0, 1);
    std::vector<int> batch_slots;
    std::vector<uint32_t> batch_phases(B, 3u);
    std::vector<float> a_commit(B, 0.0f), a_dir(B, 0.0f), a_antiloop(B, 0.0f);
    std::vector<const float *> batch_logits(B, nullptr);
    std::vector<llama_token> batch_sampled(B, 0);
    batch_slots.reserve(B);

    while (!hard_error) {
        if (bench_seconds > 0 && (now_s() - t_decode_start) >= (double)bench_seconds) {
            bench_elapsed = true;
            break;
        }
        batch_slots.clear();
        for (int s = 0; s < B; ++s) {
            auto & sl = slots[s];
            if (!sl.active) {
                refill_until_non_eos(s);
                if (hard_error) break;
                if (sl.active) batch_slots.push_back(s);
                continue;
            }
            if (!sl.eos && (sl.pos >= eff_ctx_seq - 2 || active_kv_used() >= eff_ctx - B - 2)) {
                if (continue_on_kv_exhaust) {
                    int worst_s = s;
                    for (int ks = 0; ks < B; ++ks) {
                        if (slots[ks].active && slots[ks].pos > slots[worst_s].pos) worst_s = ks;
                    }
                    finish_slot(worst_s);
                    refill_until_non_eos(worst_s);
                    if (hard_error) break;
                    if (slots[s].active) batch_slots.push_back(s);
                    continue;
                }
                std::fprintf(stderr, "HARD-FAIL: unified KV limit hit on %s\n", items[sl.task_idx].id.c_str());
                hard_error = true;
                break;
            }
            if (sl.eos) {
                finish_slot(s);
                refill_until_non_eos(s);
                if (hard_error) break;
            }
            if (sl.active) batch_slots.push_back(s);
        }
        if (hard_error || batch_slots.empty()) break;

        db.n_tokens = (int)batch_slots.size();
        for (int bi = 0; bi < db.n_tokens; ++bi) {
            auto & sl = slots[batch_slots[bi]];
            db.token[bi]     = sl.cur;
            db.pos[bi]       = sl.pos++;
            db.n_seq_id[bi]  = 1;
            db.seq_id[bi][0] = sl.seq_id;
            db.logits[bi]    = 1;
            if (sl.tc) {
                batch_phases[bi] = 2u;
            } else if (sl.think_toks >= holo_think_onset && sl.rep12_hits >= holo_think_rep_min) {
                batch_phases[bi] = 1u;
            } else {
                batch_phases[bi] = 0u;
            }

            if (v51_on) {
                if (!sl.tc) {
                    float ramp = 1.0f;
                    if (v51_onset > 0) {
                        if (sl.think_toks < v51_onset) ramp = 0.0f;
                        else if (v51_ramp_end > v51_onset && sl.think_toks < v51_ramp_end) {
                            ramp = (float)(sl.think_toks - v51_onset) / (float)(v51_ramp_end - v51_onset);
                        }
                    }
                    a_commit[bi]   = v51_a_commit * ramp;
                    a_dir[bi]      = 0.0f;
                    a_antiloop[bi] = v51_a_antiloop * ramp;
                } else {
                    a_commit[bi]   = 0.0f;
                    a_dir[bi]      = (sl.ans_toks < v51_dir_window) ? v51_a_dir : 0.0f;
                    a_antiloop[bi] = 0.0f;
                }
            }
        }

        if (holo_on) {
            membran_holo4s_set_step(1, batch_phases.data(), db.n_tokens);
            if (membran_holo4s_last_error() != 0) {
                std::fprintf(stderr, "HARD-FAIL: HOLO4S CUDA error %d before decode\n", membran_holo4s_last_error());
                hard_error = true;
                break;
            }
        }
        if (v51_on)  membran_v51d_set_step_alphas_3ch(1, a_commit.data(), a_dir.data(), a_antiloop.data(), db.n_tokens);

        if (llama_decode(ctx, db) != 0 || (holo_on && membran_holo4s_last_error() != 0)) {
            std::fprintf(stderr, "HARD-FAIL: llama_decode or HOLO4S CUDA error (%d) in eval-batch\n", membran_holo4s_last_error());
            hard_error = true;
            break;
        }
        for (int bi = 0; bi < db.n_tokens; ++bi) {
            batch_logits[bi] = llama_get_logits_ith(ctx, bi);
        }

        #pragma omp parallel for schedule(static) if(db.n_tokens > 1)
        for (int bi = 0; bi < db.n_tokens; ++bi) {
            auto & sl = slots[batch_slots[bi]];
            batch_sampled[bi] = sl.smpl->sample(batch_logits[bi], n_vocab);
        }

        for (int bi = 0; bi < db.n_tokens; ++bi) {
            auto & sl = slots[batch_slots[bi]];
            llama_token tok = batch_sampled[bi];
            sl.cur = tok;
            sl.gen.push_back(tok);
            total_gen_toks++;
            if (llama_vocab_is_eog(vocab, tok)) sl.eos = true;
            else if (tid_tc >= 0 && tok == tid_tc) sl.tc = true;
            else if (sl.tc) sl.ans_toks++;
            else {
                sl.think_toks++;
                if (sl.gen.size() >= 12) {
                    if (!sl.seen_ng12.insert(hash_last12(sl.gen)).second) {
                        sl.rep12_hits++;
                    }
                }
            }
        }
        peak_vram = std::max(peak_vram, vram_used_bytes());
    }

    const double t_end = now_s();
    const double wall_s = std::max(1e-6, t_end - t_start);
    const double decode_s = std::max(1e-6, t_end - t_decode_start);
    const double agg_tok_s = (double)total_gen_toks / wall_s;
    const double dec_tok_s = (double)(total_gen_toks - toks_at_decode_start) / decode_s;

    for (int s = 0; s < B; ++s) {
        if (slots[s].smpl) { delete slots[s].smpl; slots[s].smpl = nullptr; }
    }
    llama_batch_free(db);

    uint64_t holo_total_fires = 0;
    std::vector<uint64_t> holo_per_org(std::max(1, holo_k), 0);
    if (holo_on) membran_holo4s_get_telemetry(&holo_total_fires, holo_per_org.data(), holo_k);

    std::ofstream rf(report_json);
    rf << std::fixed << std::setprecision(4)
       << "{\n"
       << "  \"model_path\": \"" << json_escape(model_path) << "\",\n"
       << "  \"holo4s_bin\": \"" << json_escape(holo4s_bin) << "\",\n"
       << "  \"v51d_bin\": \"" << json_escape(v51d_bin) << "\",\n"
       << "  \"batch_size\": " << B << ",\n"
       << "  \"total_ctx\": " << total_ctx << ",\n"
       << "  \"kv_type\": \"" << json_escape(kv_type) << "\",\n"
       << "  \"n_tasks\": " << items.size() << ",\n"
       << "  \"done_tasks\": " << done_cnt << ",\n"
       << "  \"skipped_existing\": " << skipped_existing << ",\n"
       << "  \"bench_elapsed\": " << (bench_elapsed ? "true" : "false") << ",\n"
       << "  \"hard_error\": " << (hard_error ? "true" : "false") << ",\n"
       << "  \"total_gen_toks\": " << total_gen_toks << ",\n"
       << "  \"total_eos\": " << total_eos << ",\n"
       << "  \"total_think_closed\": " << total_tc << ",\n"
       << "  \"prefill_s\": " << prefill_s << ",\n"
       << "  \"decode_s\": " << decode_s << ",\n"
       << "  \"wall_s\": " << wall_s << ",\n"
       << "  \"agg_tok_s\": " << agg_tok_s << ",\n"
       << "  \"dec_tok_s\": " << dec_tok_s << ",\n"
       << "  \"peak_vram_gib\": " << (double)peak_vram / 1073741824.0 << ",\n"
       << "  \"holo4s_total_fires\": " << holo_total_fires << ",\n"
       << "  \"holo4s_per_organ_fires\": [";
    if (holo_on) {
        for (int k = 0; k < holo_k; ++k) {
            if (k) rf << ", ";
            rf << holo_per_org[k];
        }
    }
    rf << "]\n}\n";
    rf.close();

    std::printf("[EVAL-BATCH] done=%zu/%zu gen=%zu eos=%zu agg=%.2f dec=%.2f tok/s peak_vram=%.2f GiB holo_fires=%llu\n",
                done_cnt, items.size(), total_gen_toks, total_eos, agg_tok_s, dec_tok_s,
                (double)peak_vram / 1073741824.0, (unsigned long long)holo_total_fires);

    llama_free(ctx);
    if (v51_on) membran_v51d_unload();
    if (holo_on) membran_holo4s_unload();
    llama_model_free(model);
    llama_backend_free();
    return hard_error ? 1 : 0;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: qwen4_holo4s_tool <capture|verify|eval-batch> [options]\n");
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "capture")    return run_capture(argc, argv);
    if (mode == "verify")     return run_verify(argc, argv);
    if (mode == "eval-batch") return run_eval_batch(argc, argv);
    std::fprintf(stderr, "Unknown mode: %s (expected capture|verify|eval-batch)\n", mode.c_str());
    return 1;
}

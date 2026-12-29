// [MEMBRAN v2 N4 Real Codebase Scale + Hub-Block-Fix Retrieval Benchmark]
//
// Zero toy tests: loads real_gguf_bench.json (8 large real gguf-py packages of 3,000-6,600 tokens +
// 48 real gguf-py source-code blocks totaling ~83,600 tokens + 24 real executable Python tasks +
// 8 irrelevant tasks).
//
// Part 1 (Oracle-Free Native Retrieval over 48 real ~1,700-token blocks, ZERO BM25, ZERO training):
//   Evaluates 7 pre-registered native Q*K scorers:
//     0: L5_384d_raw       (unnormalized Q*K on exact NEOX unrotated slice [64..255] U [320..511])
//     1: L5_384d_cos       (unit-L2 normalized cos(Q, K) on L5 unrotated 384d)
//     2: L5_384d_ccos      (PRE-REGISTERED PRIMARY: corpus mean-centered + L2-norm K on L5 384d)
//     3: L5_384d_ccos_qtop (L5_384d_ccos over top-30% highest cross-block-spread query tokens)
//     4: L5L11_384d_ccos   (mean of L5 + L11 centered cosine on 384d)
//     5: ALL_384d_ccos     (mean of L5 + L11 + L17 + L23 centered cosine on 384d)
//     6: L5_512d_ccos      (control: centered cosine on full 512d including RoPE-rotated dims)
//
// Part 2 (End-to-End Generation, max_gen=1024, crash-safe JSONL + mandatory progress file):
//   Regime A (Large Real Packages, 3,000-6,600 tokens):
//     - A0           : Bolt alone (no doc, kv_base empty)
//     - B_swap       : Wrong 3,000-6,600-token gguf-py package in kv_base (SWA 100% empty)
//     - B_kv_pkg     : Gold 3,000-6,600-token gguf-py package in kv_base ONLY (SWA 100% empty, 0 prompt text)
//     - A_prompt_pkg : Gold 3,000-6,600-token gguf-py package in prompt text (upper bound)
//   Regime B (48-Block Real Codebase Oracle-Free Pull, ~83k tokens in RAM):
//     - B_pull_oracle_blk : Gold ~1,700-token block in kv_base (SWA 100% empty)
//     - B_pull_auto_top1  : Top-1 block by pre-registered L5_384d_ccos in kv_base (SWA 100% empty)
//     - B_pull_auto_top3  : Top-3 blocks by L5_384d_ccos simultaneously in kv_base via kvbase_seq_cp + RoPE K-shift (SWA 100% empty)

#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using json = nlohmann::json;

static const int32_t GLOBAL_LAYERS[4] = { 5, 11, 17, 23 };
static const int HEAD_DIM   = 512;
static const int UNROT_DIM  = 384; // [64..255] U [320..511] exact Gemma-4 NEOX unrotated dims
static const int N_HEAD_Q   = 8;
static const int N_HEAD_KV  = 2;
static const int GQA_GROUP  = N_HEAD_Q / N_HEAD_KV; // 4
static const int N_UBATCH   = 512;

struct kv_item {
    std::string id;
    std::vector<uint8_t> kv_bytes;
    int32_t n_sink         = 0;
    int32_t n_tokens_total = 0;
    int32_t n_tokens_kept  = 0;

    // For retrieval blocks only (empty for large packages):
    // K384_raw[li][hkv]: [n_tokens_kept * 384] contiguous
    std::vector<float> K384_raw[4][N_HEAD_KV];
    std::vector<float> K384_cos_L5[N_HEAD_KV];
    std::vector<float> K384_ccos[4][N_HEAD_KV];
    std::vector<float> K512_raw_L5[N_HEAD_KV];
    std::vector<float> K512_ccos_L5[N_HEAD_KV];
};

static inline void extract_unrot_384(const float * src512, float * dst384) {
    memcpy(dst384,       src512 + 64,  192 * sizeof(float));
    memcpy(dst384 + 192, src512 + 320, 192 * sizeof(float));
}

static inline float dot_vec(const float * __restrict__ a, const float * __restrict__ b, int dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int d = 0;
    for (; d + 3 < dim; d += 4) {
        s0 += a[d]     * b[d];
        s1 += a[d + 1] * b[d + 1];
        s2 += a[d + 2] * b[d + 2];
        s3 += a[d + 3] * b[d + 3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; d < dim; ++d) s += a[d] * b[d];
    return s;
}

static inline void l2_normalize(float * v, int dim) {
    float ss = 0.0f;
    for (int d = 0; d < dim; ++d) ss += v[d] * v[d];
    float inv = 1.0f / std::sqrt(ss + 1e-12f);
    for (int d = 0; d < dim; ++d) v[d] *= inv;
}

static void batch_set_tokens(
        llama_batch_ext * batch,
        const llama_token * tokens,
        int32_t n_tokens,
        llama_pos pos_0,
        bool want_last_logit) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    if (want_last_logit && n_tokens > 0) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
}

// Chunked decode guaranteed <= N_UBATCH per call so every call runs in a single ubatch.
static bool decode_chunked(
        llama_context * ctx,
        const std::vector<llama_token> & toks,
        llama_pos pos_0,
        bool want_final_logit) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int32_t n_tot = (int32_t) toks.size();
    for (int32_t off = 0; off < n_tot; off += N_UBATCH) {
        const int32_t n_cur = std::min<int32_t>(N_UBATCH, n_tot - off);
        const bool is_last  = (off + n_cur == n_tot);
        batch_set_tokens(batch, toks.data() + off, n_cur, pos_0 + off, want_final_logit && is_last);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            llama_batch_ext_free(batch);
            return false;
        }
    }
    llama_batch_ext_free(batch);
    return true;
}

static std::string fmt_prompt(const std::string & user_msg) {
    return "<|turn>user\n" + user_msg + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
}

static kv_item precompute_item(
        llama_model * model,
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::string & id,
        const std::string & text,
        bool capture_keys) {
    kv_item item;
    item.id = id;
    llama_memory_clear(llama_get_memory(ctx), true);
    if (capture_keys) {
        llama_membran_capture_set(model, nullptr, 0, GLOBAL_LAYERS, 4, false);
    } else {
        llama_membran_clear(model);
    }

    const std::string pfx_str = "### Reference Source Code\n";
    std::vector<llama_token> pfx_toks = common_tokenize(vocab, pfx_str, true, true);
    std::vector<llama_token> toks     = common_tokenize(vocab, pfx_str + text, true, true);
    const int32_t n_sink = (int32_t) pfx_toks.size();
    const int32_t n_tot  = (int32_t) toks.size();
    const int32_t n_kept = std::max(0, n_tot - n_sink);

    if (capture_keys) {
        for (int li = 0; li < 4; ++li) {
            for (int h = 0; h < N_HEAD_KV; ++h) {
                item.K384_raw[li][h].reserve((size_t) n_kept * UNROT_DIM);
            }
        }
        for (int h = 0; h < N_HEAD_KV; ++h) {
            item.K512_raw_L5[h].reserve((size_t) n_kept * HEAD_DIM);
        }
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int32_t off = 0; off < n_tot; off += N_UBATCH) {
        const int32_t n_cur = std::min<int32_t>(N_UBATCH, n_tot - off);
        batch_set_tokens(batch, toks.data() + off, n_cur, off, (off + n_cur == n_tot));
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "ERROR: precompute_item '%s' decode failed at off=%d\n", id.c_str(), off);
            llama_batch_ext_free(batch);
            llama_membran_clear(model);
            return item;
        }
        if (capture_keys) {
            for (int li = 0; li < 4; ++li) {
                int64_t ne[4] = {0, 0, 0, 0};
                const float * kp = llama_membran_capture_get_k(model, GLOBAL_LAYERS[li], ne);
                if (!kp || ne[0] != HEAD_DIM || ne[1] != N_HEAD_KV || ne[2] != n_cur) {
                    fprintf(stderr, "ERROR: unexpected K shape on L%d for '%s': [%lld,%lld,%lld] vs n_cur=%d\n",
                            GLOBAL_LAYERS[li], id.c_str(), (long long) ne[0], (long long) ne[1], (long long) ne[2], n_cur);
                    llama_batch_ext_free(batch);
                    llama_membran_clear(model);
                    return item;
                }
                const size_t tok_stride = (size_t) HEAD_DIM * N_HEAD_KV;
                for (int32_t i = 0; i < n_cur; ++i) {
                    if (off + i < n_sink) continue;
                    const float * kt = kp + (size_t) i * tok_stride;
                    for (int h = 0; h < N_HEAD_KV; ++h) {
                        const float * kh = kt + (size_t) h * HEAD_DIM;
                        float tmp384[UNROT_DIM];
                        extract_unrot_384(kh, tmp384);
                        auto & dst = item.K384_raw[li][h];
                        dst.insert(dst.end(), tmp384, tmp384 + UNROT_DIM);
                        if (li == 0) {
                            auto & dst5 = item.K512_raw_L5[h];
                            dst5.insert(dst5.end(), kh, kh + HEAD_DIM);
                        }
                    }
                }
            }
        }
    }
    llama_batch_ext_free(batch);

    // Drop sink tokens from kv_base & serialize kv_base ONLY (L5/11/17/23)
    if (n_sink > 0 && n_sink < n_tot) {
        llama_membran_kvbase_seq_rm(ctx, 0, 0, n_sink);
    }
    const size_t sz = llama_membran_kvbase_get_size(ctx, 0);
    item.kv_bytes.resize(sz);
    const size_t wr = llama_membran_kvbase_get_data(ctx, item.kv_bytes.data(), sz, 0);
    item.kv_bytes.resize(wr);
    item.n_sink         = n_sink;
    item.n_tokens_total = n_tot;
    item.n_tokens_kept  = n_kept;

    llama_membran_clear(model);
    return item;
}

// Inject 1 or more precomputed kv_base items simultaneously into seq_id=0 with exact RoPE K-shift.
// Guarantees kv_swa is 100% empty! Returns pos0 for the user prompt, or -1 on error.
static llama_pos inject_kv_items(llama_context * ctx, const std::vector<const kv_item *> & items) {
    llama_memory_clear(llama_get_memory(ctx), true);
    if (items.empty()) return 0;

    llama_pos cur_pos = 0;
    for (size_t j = 0; j < items.size(); ++j) {
        const kv_item * it = items[j];
        if (!it || it->kv_bytes.empty()) return -1;
        if (j == 0) {
            size_t rd = llama_membran_kvbase_set_data(ctx, it->kv_bytes.data(), it->kv_bytes.size(), 0);
            if (rd == 0) return -1;
            cur_pos = it->n_tokens_total;
        } else {
            size_t rd = llama_membran_kvbase_set_data(ctx, it->kv_bytes.data(), it->kv_bytes.size(), 1);
            if (rd == 0) return -1;
            const llama_pos shift = cur_pos - it->n_sink;
            if (shift != 0) {
                llama_membran_kvbase_seq_add(ctx, 1, -1, -1, shift);
            }
            llama_membran_kvbase_seq_cp(ctx, 1, 0, -1, -1);
            llama_membran_kvbase_seq_rm(ctx, 1, -1, -1);
            cur_pos += it->n_tokens_kept;
        }
    }
    // Strictly keep SWA cache 100% empty!
    llama_membran_kvswa_clear(ctx, true);
    return cur_pos;
}

// Compute unsupervised corpus-mean key vectors and precompute normalized/centered key indices.
static void build_normalized_key_index(std::vector<kv_item> & blocks) {
    // 1. Compute corpus mean per (layer, hkv) for 384d and for L5 512d
    std::vector<double> mu384[4][N_HEAD_KV];
    std::vector<double> mu512_L5[N_HEAD_KV];
    for (int li = 0; li < 4; ++li) {
        for (int h = 0; h < N_HEAD_KV; ++h) mu384[li][h].assign(UNROT_DIM, 0.0);
    }
    for (int h = 0; h < N_HEAD_KV; ++h) mu512_L5[h].assign(HEAD_DIM, 0.0);

    int64_t total_keys = 0;
    for (const auto & b : blocks) {
        total_keys += b.n_tokens_kept;
        for (int li = 0; li < 4; ++li) {
            for (int h = 0; h < N_HEAD_KV; ++h) {
                const float * src = b.K384_raw[li][h].data();
                for (int k = 0; k < b.n_tokens_kept; ++k) {
                    const float * kv = src + (size_t) k * UNROT_DIM;
                    for (int d = 0; d < UNROT_DIM; ++d) mu384[li][h][d] += (double) kv[d];
                }
            }
        }
        for (int h = 0; h < N_HEAD_KV; ++h) {
            const float * src = b.K512_raw_L5[h].data();
            for (int k = 0; k < b.n_tokens_kept; ++k) {
                const float * kv = src + (size_t) k * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) mu512_L5[h][d] += (double) kv[d];
            }
        }
    }
    const double inv_n = 1.0 / std::max<int64_t>(1, total_keys);
    float mu384_f[4][N_HEAD_KV][UNROT_DIM];
    float mu512_f[N_HEAD_KV][HEAD_DIM];
    for (int li = 0; li < 4; ++li) {
        for (int h = 0; h < N_HEAD_KV; ++h) {
            for (int d = 0; d < UNROT_DIM; ++d) mu384_f[li][h][d] = (float) (mu384[li][h][d] * inv_n);
        }
    }
    for (int h = 0; h < N_HEAD_KV; ++h) {
        for (int d = 0; d < HEAD_DIM; ++d) mu512_f[h][d] = (float) (mu512_L5[h][d] * inv_n);
    }

    // 2. Populate K384_cos_L5, K384_ccos[0..3], K512_ccos_L5; free raw K384 for L11/17/23 & K512_raw_L5 to save RAM
    for (auto & b : blocks) {
        const int nk = b.n_tokens_kept;
        for (int li = 0; li < 4; ++li) {
            for (int h = 0; h < N_HEAD_KV; ++h) {
                b.K384_ccos[li][h].resize((size_t) nk * UNROT_DIM);
                if (li == 0) b.K384_cos_L5[h].resize((size_t) nk * UNROT_DIM);
                const float * raw = b.K384_raw[li][h].data();
                for (int k = 0; k < nk; ++k) {
                    const float * src = raw + (size_t) k * UNROT_DIM;
                    float * dst_cc = b.K384_ccos[li][h].data() + (size_t) k * UNROT_DIM;
                    for (int d = 0; d < UNROT_DIM; ++d) dst_cc[d] = src[d] - mu384_f[li][h][d];
                    l2_normalize(dst_cc, UNROT_DIM);
                    if (li == 0) {
                        float * dst_c = b.K384_cos_L5[h].data() + (size_t) k * UNROT_DIM;
                        memcpy(dst_c, src, UNROT_DIM * sizeof(float));
                        l2_normalize(dst_c, UNROT_DIM);
                    }
                }
                if (li > 0) {
                    std::vector<float>().swap(b.K384_raw[li][h]); // free unused raw on L11/17/23
                }
            }
        }
        for (int h = 0; h < N_HEAD_KV; ++h) {
            b.K512_ccos_L5[h].resize((size_t) nk * HEAD_DIM);
            const float * raw = b.K512_raw_L5[h].data();
            for (int k = 0; k < nk; ++k) {
                const float * src = raw + (size_t) k * HEAD_DIM;
                float * dst = b.K512_ccos_L5[h].data() + (size_t) k * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) dst[d] = src[d] - mu512_f[h][d];
                l2_normalize(dst, HEAD_DIM);
            }
            std::vector<float>().swap(b.K512_raw_L5[h]);
        }
    }
}

struct query_vecs {
    int n_tok = 0;
    // Q384_raw_L5: [n_tok, N_HEAD_Q, 384]
    std::vector<float> Q384_raw_L5;
    // Q384_unit[li]: [n_tok, N_HEAD_Q, 384] unit-L2 normalized
    std::vector<float> Q384_unit[4];
    // Q512_unit_L5: [n_tok, N_HEAD_Q, 512] unit-L2 normalized
    std::vector<float> Q512_unit_L5;
};

static query_vecs capture_query(
        llama_model * model,
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::string & user_msg) {
    query_vecs qv;
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_membran_capture_set(model, nullptr, 0, GLOBAL_LAYERS, 4, false);

    const std::string pfx = "<|turn>user\n";
    std::vector<llama_token> pfx_toks = common_tokenize(vocab, pfx, true, true);
    std::vector<llama_token> msg_toks = common_tokenize(vocab, pfx + user_msg, true, true);
    std::vector<llama_token> all_toks = common_tokenize(vocab, fmt_prompt(user_msg), true, true);

    int t_start = (int) pfx_toks.size();
    int t_end   = (int) msg_toks.size();
    if (t_end <= t_start) { t_start = 1; t_end = (int) all_toks.size(); }
    qv.n_tok = t_end - t_start;

    qv.Q384_raw_L5.resize((size_t) qv.n_tok * N_HEAD_Q * UNROT_DIM);
    qv.Q512_unit_L5.resize((size_t) qv.n_tok * N_HEAD_Q * HEAD_DIM);
    for (int li = 0; li < 4; ++li) qv.Q384_unit[li].resize((size_t) qv.n_tok * N_HEAD_Q * UNROT_DIM);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int32_t n_tot = (int32_t) all_toks.size();
    for (int32_t off = 0; off < n_tot; off += N_UBATCH) {
        const int32_t n_cur = std::min<int32_t>(N_UBATCH, n_tot - off);
        batch_set_tokens(batch, all_toks.data() + off, n_cur, off, (off + n_cur == n_tot));
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "ERROR: capture_query failed\n");
            llama_batch_ext_free(batch);
            llama_membran_clear(model);
            qv.n_tok = 0;
            return qv;
        }
        for (int li = 0; li < 4; ++li) {
            int64_t ne[4] = {0, 0, 0, 0};
            const float * qp = llama_membran_capture_get_q(model, GLOBAL_LAYERS[li], ne);
            if (!qp || ne[0] != HEAD_DIM || ne[1] != N_HEAD_Q || ne[2] != n_cur) continue;
            const size_t tok_stride = (size_t) HEAD_DIM * N_HEAD_Q;
            for (int32_t i = 0; i < n_cur; ++i) {
                int pos = off + i;
                if (pos < t_start || pos >= t_end) continue;
                int qt_idx = pos - t_start;
                const float * qt = qp + (size_t) i * tok_stride;
                for (int hq = 0; hq < N_HEAD_Q; ++hq) {
                    const float * qh = qt + (size_t) hq * HEAD_DIM;
                    float * dst_u = qv.Q384_unit[li].data() + ((size_t) qt_idx * N_HEAD_Q + hq) * UNROT_DIM;
                    extract_unrot_384(qh, dst_u);
                    if (li == 0) {
                        float * dst_r = qv.Q384_raw_L5.data() + ((size_t) qt_idx * N_HEAD_Q + hq) * UNROT_DIM;
                        memcpy(dst_r, dst_u, UNROT_DIM * sizeof(float));
                        float * dst_5 = qv.Q512_unit_L5.data() + ((size_t) qt_idx * N_HEAD_Q + hq) * HEAD_DIM;
                        memcpy(dst_5, qh, HEAD_DIM * sizeof(float));
                        l2_normalize(dst_5, HEAD_DIM);
                    }
                    l2_normalize(dst_u, UNROT_DIM);
                }
            }
        }
    }
    llama_batch_ext_free(batch);
    llama_membran_clear(model);
    return qv;
}

// Compute per-token MaxSim (averaged over N_HEAD_Q) between query Q[n_tok, N_HEAD_Q, dim] and block K[hkv][nk, dim].
// Streams K ONCE per KV head while keeping small Q in L1/L2 cache (~100x less RAM bandwidth).
static void score_block_per_token(
        const float * Q, int n_tok,
        const std::vector<float> K_by_hkv[N_HEAD_KV], int nk, int dim,
        std::vector<float> & tok_scores_out) {
    tok_scores_out.assign(n_tok, 0.0f);
    if (nk <= 0 || n_tok <= 0) return;

    std::vector<float> best((size_t) n_tok * N_HEAD_Q, -1e30f);
    for (int hkv = 0; hkv < N_HEAD_KV; ++hkv) {
        const float * K = K_by_hkv[hkv].data();
        const int hq0 = hkv * GQA_GROUP;
        for (int ki = 0; ki < nk; ++ki) {
            const float * kv = K + (size_t) ki * dim;
            for (int t = 0; t < n_tok; ++t) {
                const float * qt = Q + ((size_t) t * N_HEAD_Q + hq0) * dim;
                float * bt = best.data() + (size_t) t * N_HEAD_Q + hq0;
                float v0 = dot_vec(qt + (size_t) 0 * dim, kv, dim);
                float v1 = dot_vec(qt + (size_t) 1 * dim, kv, dim);
                float v2 = dot_vec(qt + (size_t) 2 * dim, kv, dim);
                float v3 = dot_vec(qt + (size_t) 3 * dim, kv, dim);
                if (v0 > bt[0]) bt[0] = v0;
                if (v1 > bt[1]) bt[1] = v1;
                if (v2 > bt[2]) bt[2] = v2;
                if (v3 > bt[3]) bt[3] = v3;
            }
        }
    }
    for (int t = 0; t < n_tok; ++t) {
        double sum_h = 0.0;
        const float * bt = best.data() + (size_t) t * N_HEAD_Q;
        for (int hq = 0; hq < N_HEAD_Q; ++hq) sum_h += (double) bt[hq];
        tok_scores_out[t] = (float) (sum_h / (double) N_HEAD_Q);
    }
}

static std::string run_generate(
        llama_model * model,
        llama_context * ctx,
        const std::string & user_msg,
        const std::vector<const kv_item *> & injected_items,
        int max_gen,
        double & inject_ms_out,
        int & n_gen_out) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    inject_ms_out = 0.0;
    n_gen_out = 0;

    llama_pos pos0 = 0;
    if (!injected_items.empty()) {
        const auto ti0 = std::chrono::steady_clock::now();
        pos0 = inject_kv_items(ctx, injected_items);
        inject_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
        if (pos0 < 0) return "<INJECT_ERR>";
    } else {
        llama_memory_clear(llama_get_memory(ctx), true);
    }

    std::vector<llama_token> ptoks = common_tokenize(vocab, fmt_prompt(user_msg), true, true);
    if (!decode_chunked(ctx, ptoks, pos0, true)) {
        return "<DECODE_ERR>";
    }

    auto argmax = [&](const float * lg) -> llama_token {
        int best = 0;
        float best_v = lg[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (lg[i] > best_v) { best_v = lg[i]; best = i; }
        }
        return (llama_token) best;
    };

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::string out;
    llama_token tok = argmax(llama_get_logits_ith(ctx, -1));
    llama_pos cur_pos = pos0 + (llama_pos) ptoks.size();

    for (int step = 0; step < max_gen; ++step) {
        if (llama_vocab_is_eog(vocab, tok)) break;
        out += common_token_to_piece(ctx, tok);
        n_gen_out = step + 1;
        if (out.find("<turn|>") != std::string::npos) break;
        if (step + 1 >= max_gen) break;
        batch_set_tokens(batch, &tok, 1, cur_pos++, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
        tok = argmax(llama_get_logits_ith(ctx, -1));
    }
    llama_batch_ext_free(batch);
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string bench_json_path = "<membran>/membran_v2/real_gguf_bench.json";
    std::string out_dir         = "<membran>/membran_v2";
    std::string mode            = "all"; // retrieval | scale | pull | all
    std::string load_ret_path;
    int max_gen                 = 1024;
    int n_gpu_layers            = 999;

    for (int i = 1; i < argc; ++i) {
        if      (strcmp(argv[i], "-m") == 0 && i + 1 < argc)              model_path = argv[++i];
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc)         bench_json_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc)           out_dir = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc)          mode = argv[++i];
        else if (strcmp(argv[i], "--load-retrieval") == 0 && i + 1 < argc) load_ret_path = argv[++i];
        else if (strcmp(argv[i], "--max-gen") == 0 && i + 1 < argc)       max_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "-ngl") == 0 && i + 1 < argc)            n_gpu_layers = atoi(argv[++i]);
    }
    if (model_path.empty()) {
        fprintf(stderr, "Usage: %s -m <bolt.gguf> [--bench real_gguf_bench.json] [--out dir] [--mode all|retrieval|scale|pull] [--max-gen 1024]\n", argv[0]);
        return 1;
    }

    // Load benchmark JSON
    std::ifstream bf(bench_json_path);
    if (!bf) { fprintf(stderr, "ERROR: cannot open %s\n", bench_json_path.c_str()); return 1; }
    json bench = json::parse(bf);
    const auto & j_pkgs  = bench.at("packages");
    const auto & j_blks  = bench.at("blocks");
    const auto & j_tasks = bench.at("tasks");
    const auto & j_irrel = bench.at("irrelevant");
    printf("Loaded benchmark '%s': %zu large packages, %zu blocks, %zu tasks, %zu irrelevant\n",
           bench.value("name", "").c_str(), j_pkgs.size(), j_blks.size(), j_tasks.size(), j_irrel.size());
    fflush(stdout);

    // Init model & context (n_ctx=16384, kv_unified=true, n_seq_max=4 for multi-block kv_base pull)
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "ERROR: load model failed\n"); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 16384;
    cparams.n_batch         = N_UBATCH;
    cparams.n_ubatch        = N_UBATCH;
    cparams.n_seq_max       = 4;
    cparams.kv_unified      = true;
    cparams.n_threads       = 6;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ERROR: init context failed\n"); llama_model_free(model); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const bool need_pkgs     = (mode == "all" || mode == "scale");
    const bool need_blks     = (mode == "all" || mode == "retrieval" || mode == "pull");
    const bool need_ret_keys = need_blks && load_ret_path.empty();

    // ---- Step 1: Precompute 8 Large Packages (kv_base ONLY) ----
    std::vector<kv_item> pkgs;
    if (need_pkgs) {
        printf("\n=== Precomputing %zu Large Real gguf-py Packages (kv_base L5/11/17/23 ONLY) ===\n", j_pkgs.size());
        fflush(stdout);
        pkgs.resize(j_pkgs.size());
        const auto t0 = std::chrono::steady_clock::now();
        size_t tot_toks = 0, tot_bytes = 0;
        for (size_t i = 0; i < j_pkgs.size(); ++i) {
            pkgs[i] = precompute_item(model, ctx, vocab, j_pkgs[i]["id"], j_pkgs[i]["text"], false);
            tot_toks  += (size_t) pkgs[i].n_tokens_kept;
            tot_bytes += pkgs[i].kv_bytes.size();
            printf("  [%zu] %-20s: %5d tok kept (sink=%d), kv_base=%.2f MB (%.2f KB/tok)\n",
                   i, pkgs[i].id.c_str(), pkgs[i].n_tokens_kept, pkgs[i].n_sink,
                   pkgs[i].kv_bytes.size() / 1e6,
                   pkgs[i].kv_bytes.size() / (1024.0 * std::max(1, pkgs[i].n_tokens_kept)));
            fflush(stdout);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("Precomputed %zu large packages (%zu tokens, %.2f MB kv_base) in %.1f ms (%.0f tok/s)\n",
               pkgs.size(), tot_toks, tot_bytes / 1e6, ms, tot_toks * 1000.0 / std::max(ms, 1.0));
        fflush(stdout);
    }

    // ---- Step 2: Precompute 48 Real Codebase Blocks + Normalized Key Index ----
    std::vector<kv_item> blocks;
    if (need_blks) {
        printf("\n=== Precomputing %zu Real gguf-py Codebase Blocks (kv_base + K_global L5/11/17/23) ===\n", j_blks.size());
        fflush(stdout);
        blocks.resize(j_blks.size());
        const auto t0 = std::chrono::steady_clock::now();
        size_t tot_toks = 0, tot_kv = 0;
        for (size_t i = 0; i < j_blks.size(); ++i) {
            blocks[i] = precompute_item(model, ctx, vocab, j_blks[i]["id"], j_blks[i]["text"], need_ret_keys);
            tot_toks += (size_t) blocks[i].n_tokens_kept;
            tot_kv   += blocks[i].kv_bytes.size();
        }
        double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        double idx_ms = 0.0;
        if (need_ret_keys) {
            const auto ti0 = std::chrono::steady_clock::now();
            build_normalized_key_index(blocks);
            idx_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
        }
        printf("Indexed %zu blocks (%zu kept tokens, %.2f MB kv_base) in %.1f ms (%.0f tok/s) | Key norm+center: %.1f ms\n",
               blocks.size(), tot_toks, tot_kv / 1e6, pre_ms, tot_toks * 1000.0 / std::max(pre_ms, 1.0), idx_ms);
        fflush(stdout);

        // Self-test multi-block injection + bit-identity after clear()
        {
            std::vector<llama_token> probe = common_tokenize(vocab, fmt_prompt("Hello"), true, true);
            llama_memory_clear(llama_get_memory(ctx), true);
            decode_chunked(ctx, probe, 0, true);
            std::vector<float> base_lg(llama_get_logits_ith(ctx, -1), llama_get_logits_ith(ctx, -1) + n_vocab);

            llama_pos p0 = inject_kv_items(ctx, { &blocks[0], &blocks[1], &blocks[2] });
            bool ok_mb = (p0 > 0) && decode_chunked(ctx, probe, p0, true);
            int bad_lg = 0;
            if (ok_mb) {
                const float * lg = llama_get_logits_ith(ctx, -1);
                for (int i = 0; i < n_vocab; ++i) if (!std::isfinite(lg[i])) bad_lg++;
            }
            llama_memory_clear(llama_get_memory(ctx), true);
            decode_chunked(ctx, probe, 0, true);
            const float * after_lg = llama_get_logits_ith(ctx, -1);
            float max_d = 0.0f;
            for (int i = 0; i < n_vocab; ++i) max_d = std::max(max_d, std::fabs(after_lg[i] - base_lg[i]));
            printf("Multi-block (3 blocks, pos0=%d) self-test: ok=%d bad_logits=%d | post-clear max|dlogit|=%.3e\n",
                   (int) p0, (int) ok_mb, bad_lg, max_d);
            fflush(stdout);
            if (!ok_mb || bad_lg > 0 || max_d > 0.0f) {
                fprintf(stderr, "ERROR: multi-block kv_base self-test FAILED!\n");
                return 2;
            }
        }
    }

    // ---- Step 3: Native Oracle-Free Retrieval over 48 Real Blocks ----
    const int N_SCORERS = 7;
    const char * scorer_names[N_SCORERS] = {
        "L5_384d_raw",
        "L5_384d_cos",
        "L5_384d_ccos",
        "L5_384d_ccos_qtop",
        "L5L11_384d_ccos",
        "ALL_384d_ccos",
        "L5_512d_ccos"
    };

    // Store Top-3 blocks per task from pre-registered primary scorer `L5_384d_ccos` (idx 2)
    std::vector<std::vector<int>> primary_top3(j_tasks.size());
    std::vector<int> primary_rank(j_tasks.size(), -1);

    if (need_blks && !load_ret_path.empty()) {
        std::ifstream rf(load_ret_path);
        if (!rf) { fprintf(stderr, "ERROR: cannot open --load-retrieval %s\n", load_ret_path.c_str()); return 1; }
        json rj = json::parse(rf);
        const std::string psc = rj.value("primary_scorer", "L5_384d_ccos");
        for (size_t qi = 0; qi < j_tasks.size(); ++qi) {
            const auto & d = rj.at("details")[qi].at("scorers").at(psc);
            const auto & t4 = d.at("top4");
            primary_top3[qi] = { t4[0].get<int>(), t4[1].get<int>(), t4[2].get<int>() };
            primary_rank[qi] = d.at("rank").get<int>();
        }
        printf("Loaded precomputed retrieval (%s) for %zu tasks from %s\n", psc.c_str(), j_tasks.size(), load_ret_path.c_str());
        fflush(stdout);
    } else if (need_blks) {
        const size_t n_blk = blocks.size();
        const size_t n_tgt = j_tasks.size();
        const size_t n_irr = j_irrel.size();
        const size_t n_all = n_tgt + n_irr;

        int top1[N_SCORERS] = {0}, top3[N_SCORERS] = {0}, top4[N_SCORERS] = {0};
        double mrr[N_SCORERS] = {0.0};
        std::vector<std::vector<int>> top1_counts(N_SCORERS, std::vector<int>(n_blk, 0));
        double rel_s1[N_SCORERS] = {0}, irr_s1[N_SCORERS] = {0};
        double rel_mg[N_SCORERS] = {0}, irr_mg[N_SCORERS] = {0};
        double score_ms_sum = 0.0;
        const auto t_ret0 = std::chrono::steady_clock::now();

        json ret_details = json::array();

        for (size_t qi = 0; qi < n_all; ++qi) {
            const bool is_tgt = (qi < n_tgt);
            const std::string qid    = is_tgt ? j_tasks[qi]["id"].get<std::string>()     : j_irrel[qi - n_tgt]["id"].get<std::string>();
            const std::string prompt = is_tgt ? j_tasks[qi]["prompt"].get<std::string>() : j_irrel[qi - n_tgt]["prompt"].get<std::string>();
            const int gold_blk       = is_tgt ? j_tasks[qi]["gold_blk"].get<int>()       : -1;

            query_vecs qv = capture_query(model, ctx, vocab, prompt);
            const auto ts0 = std::chrono::steady_clock::now();

            std::vector<float> sc[N_SCORERS];
            for (int m = 0; m < N_SCORERS; ++m) sc[m].assign(n_blk, 0.0f);
            // Keep per-token L5_384d_ccos scores [n_blk][n_tok] for qtop scorer
            std::vector<std::vector<float>> l5_ccos_tok(n_blk);

            #pragma omp parallel for schedule(static)
            for (int bi = 0; bi < (int) n_blk; ++bi) {
                const auto & b = blocks[bi];
                std::vector<float> ts;

                // 0: L5_384d_raw
                score_block_per_token(qv.Q384_raw_L5.data(), qv.n_tok, b.K384_raw[0], b.n_tokens_kept, UNROT_DIM, ts);
                sc[0][bi] = std::accumulate(ts.begin(), ts.end(), 0.0f) / std::max(1, qv.n_tok);

                // 1: L5_384d_cos
                score_block_per_token(qv.Q384_unit[0].data(), qv.n_tok, b.K384_cos_L5, b.n_tokens_kept, UNROT_DIM, ts);
                sc[1][bi] = std::accumulate(ts.begin(), ts.end(), 0.0f) / std::max(1, qv.n_tok);

                // 2: L5_384d_ccos (and save per-token for 3: qtop)
                score_block_per_token(qv.Q384_unit[0].data(), qv.n_tok, b.K384_ccos[0], b.n_tokens_kept, UNROT_DIM, l5_ccos_tok[bi]);
                float s_l5 = std::accumulate(l5_ccos_tok[bi].begin(), l5_ccos_tok[bi].end(), 0.0f) / std::max(1, qv.n_tok);
                sc[2][bi] = s_l5;

                // L11, L17, L23 ccos
                score_block_per_token(qv.Q384_unit[1].data(), qv.n_tok, b.K384_ccos[1], b.n_tokens_kept, UNROT_DIM, ts);
                float s_l11 = std::accumulate(ts.begin(), ts.end(), 0.0f) / std::max(1, qv.n_tok);

                score_block_per_token(qv.Q384_unit[2].data(), qv.n_tok, b.K384_ccos[2], b.n_tokens_kept, UNROT_DIM, ts);
                float s_l17 = std::accumulate(ts.begin(), ts.end(), 0.0f) / std::max(1, qv.n_tok);

                score_block_per_token(qv.Q384_unit[3].data(), qv.n_tok, b.K384_ccos[3], b.n_tokens_kept, UNROT_DIM, ts);
                float s_l23 = std::accumulate(ts.begin(), ts.end(), 0.0f) / std::max(1, qv.n_tok);

                sc[4][bi] = 0.5f * (s_l5 + s_l11);
                sc[5][bi] = 0.25f * (s_l5 + s_l11 + s_l17 + s_l23);

                // 6: L5_512d_ccos
                score_block_per_token(qv.Q512_unit_L5.data(), qv.n_tok, b.K512_ccos_L5, b.n_tokens_kept, HEAD_DIM, ts);
                sc[6][bi] = std::accumulate(ts.begin(), ts.end(), 0.0f) / std::max(1, qv.n_tok);
            }

            // 3: L5_384d_ccos_qtop (top-30% highest cross-block-spread query tokens; purely per-query, zero labels)
            {
                std::vector<std::pair<float, int>> spread(qv.n_tok);
                for (int t = 0; t < qv.n_tok; ++t) {
                    float mx = -1e30f;
                    double sm = 0.0;
                    for (size_t bi = 0; bi < n_blk; ++bi) {
                        float v = l5_ccos_tok[bi][t];
                        if (v > mx) mx = v;
                        sm += v;
                    }
                    spread[t] = { mx - (float) (sm / (double) n_blk), t };
                }
                std::sort(spread.begin(), spread.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
                const int k_tok = std::max(4, (int) std::round(qv.n_tok * 0.30));
                for (size_t bi = 0; bi < n_blk; ++bi) {
                    double sm = 0.0;
                    for (int j = 0; j < k_tok; ++j) sm += l5_ccos_tok[bi][spread[j].second];
                    sc[3][bi] = (float) (sm / (double) k_tok);
                }
            }

            score_ms_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

            json rec = { {"id", qid}, {"gold_blk", gold_blk}, {"n_qtok", qv.n_tok}, {"scorers", json::object()} };
            for (int m = 0; m < N_SCORERS; ++m) {
                std::vector<int> idx(n_blk);
                std::iota(idx.begin(), idx.end(), 0);
                std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[m][a] > sc[m][b]; });

                int rk = -1;
                if (is_tgt) {
                    for (size_t r = 0; r < n_blk; ++r) {
                        if (idx[r] == gold_blk) { rk = (int) r + 1; break; }
                    }
                    if (rk == 1) top1[m]++;
                    if (rk <= 3) top3[m]++;
                    if (rk <= 4) top4[m]++;
                    mrr[m] += 1.0 / (double) rk;
                    top1_counts[m][idx[0]]++;
                    rel_s1[m] += sc[m][idx[0]];
                    rel_mg[m] += (sc[m][idx[0]] - sc[m][idx[1]]);
                    if (m == 2) {
                        primary_top3[qi] = { idx[0], idx[1], idx[2] };
                        primary_rank[qi] = rk;
                    }
                } else {
                    irr_s1[m] += sc[m][idx[0]];
                    irr_mg[m] += (sc[m][idx[0]] - sc[m][idx[1]]);
                }
                rec["scorers"][scorer_names[m]] = {
                    {"rank", rk},
                    {"top4", { idx[0], idx[1], idx[2], idx[3] }},
                    {"top1_score", sc[m][idx[0]]},
                    {"margin", sc[m][idx[0]] - sc[m][idx[1]]}
                };
            }
            ret_details.push_back(rec);
            {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ret0).count();
                int done_q = (int) qi + 1;
                int rest = (int) std::round(((double) (n_all - done_q) * el) / std::max(1, done_q));
                std::ofstream pf(out_dir + "/real_n4_retrieval_progress.json");
                pf << json({{"fertig", done_q}, {"von", (int) n_all},
                            {"prozent", std::round(1000.0 * done_q / (double) n_all) / 10.0},
                            {"restzeit_s", rest}, {"aktuelle_abfrage", qid}}).dump() << "\n";
                printf("  [ret %2d/%2zu] %-30s | qtok=%3d | L5_ccos rk=%2d | %.1f ms (elapsed %.1fs, ETA %ds)\n",
                       done_q, n_all, qid.c_str(), qv.n_tok,
                       is_tgt ? primary_rank[qi] : -1,
                       score_ms_sum / done_q, el, rest);
                fflush(stdout);
            }
        }

        printf("\n=== Native Query Retrieval over 48 Real gguf-py Blocks (~83k tok, ZERO BM25, avg %.1f ms/query) ===\n",
               score_ms_sum / (double) n_all);
        printf("%-18s | %-12s | %-12s | %-12s | %-6s | %-11s | %-19s\n",
               "Scorer", "Top-1 (n=24)", "Top-3 (n=24)", "Top-4 (n=24)", "MRR", "MaxHubTop1", "Margin rel vs irr");
        printf("-------------------+--------------+--------------+--------------+--------+-------------+--------------------\n");
        json ret_summary = json::object();
        for (int m = 0; m < N_SCORERS; ++m) {
            int max_hub = 0, hub_id = -1;
            for (size_t bi = 0; bi < n_blk; ++bi) {
                if (top1_counts[m][bi] > max_hub) { max_hub = top1_counts[m][bi]; hub_id = (int) bi; }
            }
            double r_mg = rel_mg[m] / std::max<size_t>(1, n_tgt);
            double i_mg = irr_mg[m] / std::max<size_t>(1, n_irr);
            double r_s1 = rel_s1[m] / std::max<size_t>(1, n_tgt);
            double i_s1 = irr_s1[m] / std::max<size_t>(1, n_irr);
            printf("%-18s | %2d/%-2zu (%5.1f%%) | %2d/%-2zu (%5.1f%%) | %2d/%-2zu (%5.1f%%) | %.4f | %2d (blk%02d) | %.4f vs %.4f\n",
                   scorer_names[m],
                   top1[m], n_tgt, 100.0 * top1[m] / n_tgt,
                   top3[m], n_tgt, 100.0 * top3[m] / n_tgt,
                   top4[m], n_tgt, 100.0 * top4[m] / n_tgt,
                   mrr[m] / n_tgt, max_hub, hub_id, r_mg, i_mg);
            ret_summary[scorer_names[m]] = {
                {"top1", top1[m]}, {"top3", top3[m]}, {"top4", top4[m]}, {"n", n_tgt},
                {"mrr", mrr[m] / n_tgt}, {"max_hub_top1", max_hub}, {"hub_blk", hub_id},
                {"top1_score_rel", r_s1}, {"top1_score_irr", i_s1},
                {"margin_rel", r_mg}, {"margin_irr", i_mg}
            };
        }
        fflush(stdout);

        json ret_out = {
            {"n_blocks", n_blk},
            {"avg_score_ms", score_ms_sum / (double) n_all},
            {"primary_scorer", "L5_384d_ccos"},
            {"summary", ret_summary},
            {"details", ret_details}
        };
        std::ofstream rf(out_dir + "/real_n4_retrieval.json");
        rf << ret_out.dump(2) << "\n";
        rf.close();
    }

    if (mode == "retrieval") {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    // ---- Step 4: Crash-safe End-to-End Generation for Selected Arms ----
    std::vector<std::string> arms;
    if (mode == "scale") {
        arms = { "A0", "B_swap", "B_kv_pkg", "A_prompt_pkg" };
    } else if (mode == "pull") {
        arms = { "B_pull_oracle_blk", "B_pull_auto_top1", "B_pull_auto_top3" };
    } else {
        arms = { "A0", "B_swap", "B_kv_pkg", "A_prompt_pkg", "B_pull_oracle_blk", "B_pull_auto_top1", "B_pull_auto_top3" };
    }

    const std::string gen_path  = out_dir + "/real_n4_gen.jsonl";
    const std::string prog_path = out_dir + "/real_n4_progress.json";

    // Load already-completed non-empty (id, arm) keys for crash-safe resume
    std::set<std::pair<std::string, std::string>> done_keys;
    {
        std::ifstream existing(gen_path);
        std::string line;
        while (std::getline(existing, line)) {
            if (line.empty()) continue;
            try {
                auto obj = json::parse(line);
                if (!obj.value("raw", "").empty()) {
                    done_keys.insert({ obj.at("id").get<std::string>(), obj.at("arm").get<std::string>() });
                }
            } catch (...) {}
        }
    }

    const int total_runs = (int) (j_tasks.size() * arms.size());
    int done_runs = 0;
    for (size_t ti = 0; ti < j_tasks.size(); ++ti) {
        std::string tid = j_tasks[ti]["id"].get<std::string>();
        for (const auto & arm : arms) {
            if (done_keys.count({ tid, arm })) done_runs++;
        }
    }
    printf("\n=== End-to-End Generation (%zu tasks x %zu arms = %d runs, %d cached, max_gen=%d) ===\n",
           j_tasks.size(), arms.size(), total_runs, done_runs, max_gen);
    fflush(stdout);

    std::ofstream jf(gen_path, std::ios::app);
    const auto t_gen0 = std::chrono::steady_clock::now();
    int newly_done = 0;

    auto write_progress = [&](const std::string & cur_tid, const std::string & cur_arm) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
        double rate = std::max(1, newly_done) / std::max(el, 1e-6);
        int rest = (newly_done > 0) ? (int) std::round((total_runs - done_runs) / rate) : -1;
        std::ofstream pf(prog_path);
        pf << json({
            {"fertig", done_runs},
            {"von", total_runs},
            {"prozent", std::round(1000.0 * done_runs / std::max(1, total_runs)) / 10.0},
            {"restzeit_s", rest},
            {"aktuelle_aufgabe", cur_tid},
            {"aktueller_arm", cur_arm}
        }).dump() << "\n";
    };

    for (size_t ti = 0; ti < j_tasks.size(); ++ti) {
        const auto & tk     = j_tasks[ti];
        const std::string tid    = tk["id"].get<std::string>();
        const std::string prompt = tk["prompt"].get<std::string>();
        const int gold_pkg  = tk["pkg"].get<int>();
        const int swap_pkg  = tk["swap_pkg"].get<int>();
        const int gold_blk  = tk["gold_blk"].get<int>();

        for (const auto & arm : arms) {
            if (done_keys.count({ tid, arm })) continue;
            write_progress(tid, arm);

            std::string user_msg = prompt;
            std::vector<const kv_item *> inj;
            std::vector<int> picked_ids;
            int kv_tokens = 0;

            if (arm == "A0") {
                // empty
            } else if (arm == "B_swap") {
                inj.push_back(&pkgs[swap_pkg]);
                picked_ids.push_back(swap_pkg);
                kv_tokens = pkgs[swap_pkg].n_tokens_kept;
            } else if (arm == "B_kv_pkg") {
                inj.push_back(&pkgs[gold_pkg]);
                picked_ids.push_back(gold_pkg);
                kv_tokens = pkgs[gold_pkg].n_tokens_kept;
            } else if (arm == "A_prompt_pkg") {
                user_msg = "### Reference Source Code\n" + j_pkgs[gold_pkg]["text"].get<std::string>() + "\n### Task\n" + prompt;
                picked_ids.push_back(gold_pkg);
            } else if (arm == "B_pull_oracle_blk") {
                inj.push_back(&blocks[gold_blk]);
                picked_ids.push_back(gold_blk);
                kv_tokens = blocks[gold_blk].n_tokens_kept;
            } else if (arm == "B_pull_auto_top1") {
                int b0 = primary_top3[ti][0];
                inj.push_back(&blocks[b0]);
                picked_ids.push_back(b0);
                kv_tokens = blocks[b0].n_tokens_kept;
            } else if (arm == "B_pull_auto_top3") {
                for (int b_idx : primary_top3[ti]) {
                    inj.push_back(&blocks[b_idx]);
                    picked_ids.push_back(b_idx);
                    kv_tokens += blocks[b_idx].n_tokens_kept;
                }
            }

            const auto tr0 = std::chrono::steady_clock::now();
            double inject_ms = 0.0;
            int n_gen = 0;
            std::string raw = run_generate(model, ctx, user_msg, inj, max_gen, inject_ms, n_gen);
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();

            json rec = {
                {"id", tid},
                {"arm", arm},
                {"gold_pkg", gold_pkg},
                {"gold_blk", gold_blk},
                {"picked_ids", picked_ids},
                {"primary_rank", primary_rank[ti]},
                {"kv_tokens", kv_tokens},
                {"inject_ms", inject_ms},
                {"gen_tokens", n_gen},
                {"total_ms", total_ms},
                {"raw", raw}
            };
            jf << rec.dump() << "\n";
            jf.flush();

            done_runs++;
            newly_done++;
            write_progress(tid, arm);
            printf("  [%3d/%3d] %-30s | %-18s | kv=%4d tok (%.1f ms) | gen=%4d tok | %.1fs\n",
                   done_runs, total_runs, tid.c_str(), arm.c_str(), kv_tokens, inject_ms, n_gen, total_ms / 1000.0);
            fflush(stdout);
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    printf("\nDone! Generation output saved to %s\n", gen_path.c_str());
    return 0;
}

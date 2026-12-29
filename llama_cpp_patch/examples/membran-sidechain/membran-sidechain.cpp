// [MEMBRAN v2] Multi-layer snet-gated Sidechain Reverse-Engineering Engine:
//   --mode capture : Teacher-forced l_out capture for Muster / Schatten / Negatives (+ exact token NLL)
//   --mode nll     : Fast scale sweep of teacher-forced NLL & snet gate stats on held-out + train + controls
//   --mode eval    : Greedy autoregressive generation on 3D tasks + control tasks with kv_base + mside

#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;

static const int32_t N_UBATCH = 512;

struct kv_item {
    std::string id;
    std::vector<uint8_t> kv_bytes;
    int32_t n_sink         = 0;
    int32_t n_tokens_total = 0;
    int32_t n_tokens_kept  = 0;
};

static std::string fmt_prompt(const std::string & user_msg, int no_think = 0) {
    if (no_think == 1) {
        // Official Nemotron-3.5-Bolt-E4B enable_thinking=false template (no <|think|>, no <|channel>thought)
        return "<|turn>user\n" + user_msg + "<turn|>\n<|turn>model\n";
    }
    if (no_think == 2) {
        return "<|turn>user\n" + user_msg + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    }
    return "<|turn>user\n" + user_msg + "<turn|>\n<|turn>model\n<|channel>thought\n";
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

static bool decode_chunked(
        llama_context * ctx,
        const std::vector<llama_token> & toks,
        llama_pos pos_0,
        bool want_final_logit) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const int32_t n_tot = (int32_t) toks.size();
    const int32_t step  = 64;
    for (int32_t off = 0; off < n_tot; off += step) {
        const int32_t n_cur = std::min<int32_t>(step, n_tot - off);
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

static kv_item precompute_kv_pkg(
        llama_model * model,
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::string & id,
        const std::string & text) {
    kv_item item;
    item.id = id;
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_membran_clear(model);

    const std::string pfx_str = "### Reference Source Code\n";
    std::vector<llama_token> pfx_toks = common_tokenize(vocab, pfx_str, true, true);
    std::vector<llama_token> toks     = common_tokenize(vocab, pfx_str + text, true, true);
    const int32_t n_sink = (int32_t) pfx_toks.size();
    const int32_t n_tot  = (int32_t) toks.size();
    const int32_t n_kept = std::max(0, n_tot - n_sink);

    if (!decode_chunked(ctx, toks, 0, true)) {
        fprintf(stderr, "ERROR: precompute_kv_pkg '%s' failed\n", id.c_str());
        return item;
    }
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
    return item;
}

static llama_pos inject_kv(llama_context * ctx, const kv_item * pkg) {
    llama_memory_clear(llama_get_memory(ctx), true);
    if (!pkg || pkg->kv_bytes.empty()) return 0;
    size_t rd = llama_membran_kvbase_set_data(ctx, pkg->kv_bytes.data(), pkg->kv_bytes.size(), 0);
    if (rd == 0) return -1;
    llama_membran_kvswa_clear(ctx, true);
    return pkg->n_tokens_total;
}

static float token_nll(const float * logits, int n_vocab, llama_token target) {
    float mx = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double) (logits[i] - mx));
    }
    double log_z = (double) mx + std::log(sum_exp);
    return (float) (log_z - (double) logits[target]);
}

struct pass_stats {
    int    n_resp_tokens = 0;
    double nll_mean      = 0.0;
    double gate_mean     = 0.0;
    double gate_min      = 0.0;
    double gate_max      = 0.0;
    double gate_zero_frac = 0.0;
    int    n_captured    = 0;
};

// Teacher-force (prompt + target_response), optionally capturing l_out[layers] for [resp_start - tail_pfx .. end)
// and measuring exact cross-entropy NLL over target_response tokens and snet gate[0] stats.
static pass_stats run_teacher_force(
        llama_model * model,
        llama_context * ctx,
        const llama_vocab * vocab,
        const kv_item * pkg,
        const std::string & user_prompt,
        const std::string & target_response,
        const std::vector<int32_t> & cap_layers,
        int tail_pfx,
        bool measure_nll,
        bool measure_gate,
        std::vector<std::ofstream *> & layer_files,
        std::ofstream * target_ids_file = nullptr) {
    pass_stats st;
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int64_t n_embd = llama_model_n_embd(model);

    llama_membran_symb_reset(model);
    llama_pos pos0 = inject_kv(ctx, pkg);
    if (pos0 < 0) {
        fprintf(stderr, "ERROR: inject_kv failed\n");
        return st;
    }

    std::vector<llama_token> ptoks = common_tokenize(vocab, fmt_prompt(user_prompt), true, true);
    std::vector<llama_token> rtoks = common_tokenize(vocab, target_response, false, true);
    const int32_t n_pfx = (int32_t) ptoks.size();
    const int32_t n_rsp = (int32_t) rtoks.size();
    std::vector<llama_token> full;
    full.reserve(ptoks.size() + rtoks.size());
    full.insert(full.end(), ptoks.begin(), ptoks.end());
    full.insert(full.end(), rtoks.begin(), rtoks.end());
    const int32_t n_tot = (int32_t) full.size();
    const int32_t cap_start = std::max<int32_t>(0, n_pfx - tail_pfx);

    double nll_sum = 0.0;
    int nll_cnt = 0;
    double gate_sum = 0.0;
    double gate_mn = 1e9, gate_mx = -1e9;
    int gate_cnt = 0, gate_zero = 0;

    const bool cap_has_last = std::find(cap_layers.begin(), cap_layers.end(), llama_model_n_layer(model) - 1) != cap_layers.end();
    const int32_t ubatch_step = (measure_nll || cap_has_last) ? 64 : N_UBATCH;
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int32_t off = 0; off < n_tot; off += ubatch_step) {
        const int32_t n_cur = std::min<int32_t>(ubatch_step, n_tot - off);
        llama_batch_ext_clear(batch);
        std::vector<int32_t> logit_positions;
        const bool need_all_last = cap_has_last && (off + n_cur > cap_start);
        for (int32_t i = 0; i < n_cur; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, full[off + i]);
            const llama_pos pos = pos0 + off + i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            const int32_t gpos = off + i;
            const bool want_nll = measure_nll && gpos >= n_pfx - 1 && gpos + 1 < n_tot;
            if (want_nll || need_all_last) {
                llama_batch_ext_set_output_logits(batch, i, true);
                if (want_nll) {
                    logit_positions.push_back(i);
                }
            }
        }
        if (!need_all_last && logit_positions.empty() && n_cur > 0) {
            llama_batch_ext_set_output_logits(batch, n_cur - 1, true);
        }

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "ERROR: teacher-force decode failed at off=%d\n", off);
            llama_batch_ext_free(batch);
            return st;
        }

        if (measure_nll && !logit_positions.empty()) {
            for (int32_t i : logit_positions) {
                const int32_t gpos = off + i;
                const float * lg = llama_get_logits_ith(ctx, i);
                if (lg) {
                    nll_sum += (double) token_nll(lg, n_vocab, full[gpos + 1]);
                    nll_cnt++;
                }
            }
        }

        if (measure_gate) {
            int64_t dne[4] = {0, 0, 0, 0};
            const float * dec = llama_membran_snet_get_decisions(model, dne);
            if (dec && dne[0] > 0 && dne[1] == n_cur) {
                const int64_t M = dne[0];
                for (int32_t i = 0; i < n_cur; ++i) {
                    const int32_t gpos = off + i;
                    if (gpos < cap_start) continue;
                    const float raw = dec[(size_t) i * (size_t) M];
                    const float g = std::clamp(raw, 0.0f, 1.0f);
                    gate_sum += (double) g;
                    gate_mn = std::min(gate_mn, (double) g);
                    gate_mx = std::max(gate_mx, (double) g);
                    if (g == 0.0f) gate_zero++;
                    gate_cnt++;
                }
            }
        }

        if (!cap_layers.empty() && off + n_cur > cap_start) {
            const int32_t row_lo = std::max<int32_t>(0, cap_start - off);
            const int32_t row_hi = n_cur;
            const int32_t n_rows_keep = row_hi - row_lo;
            if (n_rows_keep > 0) {
                for (size_t li = 0; li < cap_layers.size(); ++li) {
                    int64_t ne[4] = {0, 0, 0, 0};
                    const float * p = llama_membran_capture_get_lout(model, cap_layers[li], ne);
                    if (!p || ne[0] != n_embd || ne[1] != n_cur) {
                        fprintf(stderr, "ERROR: capture L%d shape=[%lld,%lld] vs [%lld,%d]\n",
                                cap_layers[li], (long long) ne[0], (long long) ne[1], (long long) n_embd, n_cur);
                        llama_batch_ext_free(batch);
                        return st;
                    }
                    layer_files[li]->write(
                        reinterpret_cast<const char *>(p + (size_t) row_lo * (size_t) n_embd),
                        (std::streamsize) ((size_t) n_rows_keep * (size_t) n_embd * sizeof(float)));
                }
                if (target_ids_file) {
                    std::vector<int32_t> tids(n_rows_keep, -1);
                    for (int32_t j = 0; j < n_rows_keep; ++j) {
                        const int32_t gpos = off + row_lo + j;
                        if (gpos >= n_pfx - 1 && gpos + 1 < n_tot) {
                            tids[j] = (int32_t) full[gpos + 1];
                        }
                    }
                    target_ids_file->write(
                        reinterpret_cast<const char *>(tids.data()),
                        (std::streamsize) ((size_t) n_rows_keep * sizeof(int32_t)));
                }
                st.n_captured += n_rows_keep;
            }
        }
    }
    llama_batch_ext_free(batch);

    st.n_resp_tokens  = n_rsp;
    st.nll_mean       = nll_cnt > 0 ? (nll_sum / (double) nll_cnt) : 0.0;
    st.gate_mean      = gate_cnt > 0 ? (gate_sum / (double) gate_cnt) : 0.0;
    st.gate_min       = gate_cnt > 0 ? gate_mn : 0.0;
    st.gate_max       = gate_cnt > 0 ? gate_mx : 0.0;
    st.gate_zero_frac = gate_cnt > 0 ? ((double) gate_zero / (double) gate_cnt) : 0.0;
    return st;
}

static void write_f32_as_f16(std::ofstream & f, const float * src, size_t n) {
    std::vector<ggml_fp16_t> buf(n);
    ggml_fp32_to_fp16_row(src, buf.data(), (int64_t) n);
    f.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize) (n * sizeof(ggml_fp16_t)));
}

// Capture ALL tokens of (bare_prompt + target_response) with ZERO kv_base:
// h16, h23, K22/V22 (SWA shared KV), K23/V23 (Global shared KV), in_ids, tgt_ids + exact llama.cpp NLL.
static pass_stats run_tail_capture(
        llama_model * model,
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::string & user_prompt,
        const std::string & target_response,
        std::ofstream & f_h16,
        std::ofstream & f_h23,
        std::ofstream & f_k22,
        std::ofstream & f_v22,
        std::ofstream & f_k23,
        std::ofstream & f_v23,
        std::ofstream & f_in,
        std::ofstream & f_tgt,
        bool measure_nll) {
    pass_stats st;
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int64_t n_embd = llama_model_n_embd(model);

    llama_membran_symb_reset(model);
    llama_pos pos0 = inject_kv(ctx, nullptr);
    if (pos0 < 0) {
        fprintf(stderr, "ERROR: inject_kv(null) failed\n");
        return st;
    }

    std::vector<llama_token> ptoks = common_tokenize(vocab, fmt_prompt(user_prompt), true, true);
    std::vector<llama_token> rtoks = common_tokenize(vocab, target_response, false, true);
    const int32_t n_pfx = (int32_t) ptoks.size();
    const int32_t n_rsp = (int32_t) rtoks.size();
    std::vector<llama_token> full;
    full.reserve(ptoks.size() + rtoks.size());
    full.insert(full.end(), ptoks.begin(), ptoks.end());
    full.insert(full.end(), rtoks.begin(), rtoks.end());
    const int32_t n_tot = (int32_t) full.size();

    double nll_sum = 0.0;
    int nll_cnt = 0;
    const int32_t ubatch_step = measure_nll ? 64 : N_UBATCH;
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (int32_t off = 0; off < n_tot; off += ubatch_step) {
        const int32_t n_cur = std::min<int32_t>(ubatch_step, n_tot - off);
        llama_batch_ext_clear(batch);
        std::vector<int32_t> logit_positions;
        for (int32_t i = 0; i < n_cur; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, full[off + i]);
            const llama_pos pos = pos0 + off + i;
            llama_batch_ext_set_pos(batch, idx, &pos);
            const int32_t gpos = off + i;
            const bool want_nll = measure_nll && gpos >= n_pfx - 1 && gpos + 1 < n_tot;
            if (want_nll) {
                llama_batch_ext_set_output_logits(batch, i, true);
                logit_positions.push_back(i);
            }
        }
        if (logit_positions.empty() && n_cur > 0) {
            llama_batch_ext_set_output_logits(batch, n_cur - 1, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "ERROR: tail capture decode failed at off=%d\n", off);
            llama_batch_ext_free(batch);
            return st;
        }
        if (measure_nll && !logit_positions.empty()) {
            for (int32_t i : logit_positions) {
                const int32_t gpos = off + i;
                const float * lg = llama_get_logits_ith(ctx, i);
                if (lg) {
                    nll_sum += (double) token_nll(lg, n_vocab, full[gpos + 1]);
                    nll_cnt++;
                }
            }
        }

        int64_t ne16[4], ne23[4], nek22[4], nev22[4], nek23[4], nev23[4];
        const float * p16  = llama_membran_capture_get_lout(model, 16, ne16);
        const float * p23  = llama_membran_capture_get_lout(model, 23, ne23);
        const float * pk22 = llama_membran_capture_get_k(model, 22, nek22);
        const float * pv22 = llama_membran_capture_get_v(model, 22, nev22);
        const float * pk23 = llama_membran_capture_get_k(model, 23, nek23);
        const float * pv23 = llama_membran_capture_get_v(model, 23, nev23);
        if (!p16 || !p23 || !pk22 || !pv22 || !pk23 || !pv23 ||
            ne16[1] != n_cur || ne23[1] != n_cur || nek22[2] != n_cur || nek23[2] != n_cur) {
            fprintf(stderr, "ERROR: tail capture missing/mismatched tensor at off=%d (n_cur=%d)\n", off, n_cur);
            llama_batch_ext_free(batch);
            return st;
        }
        write_f32_as_f16(f_h16, p16,  (size_t) n_cur * (size_t) n_embd);
        write_f32_as_f16(f_h23, p23,  (size_t) n_cur * (size_t) n_embd);
        write_f32_as_f16(f_k22, pk22, (size_t) n_cur * (size_t) nek22[0] * (size_t) nek22[1]);
        write_f32_as_f16(f_v22, pv22, (size_t) n_cur * (size_t) nev22[0] * (size_t) nev22[1]);
        write_f32_as_f16(f_k23, pk23, (size_t) n_cur * (size_t) nek23[0] * (size_t) nek23[1]);
        write_f32_as_f16(f_v23, pv23, (size_t) n_cur * (size_t) nev23[0] * (size_t) nev23[1]);

        std::vector<int32_t> in_ids(n_cur), tgt_ids(n_cur, -1);
        for (int32_t i = 0; i < n_cur; ++i) {
            const int32_t gpos = off + i;
            in_ids[i] = (int32_t) full[gpos];
            if (gpos >= n_pfx - 1 && gpos + 1 < n_tot) {
                tgt_ids[i] = (int32_t) full[gpos + 1];
            }
        }
        f_in.write(reinterpret_cast<const char *>(in_ids.data()),  (std::streamsize) ((size_t) n_cur * sizeof(int32_t)));
        f_tgt.write(reinterpret_cast<const char *>(tgt_ids.data()), (std::streamsize) ((size_t) n_cur * sizeof(int32_t)));
        st.n_captured += n_cur;
    }
    llama_batch_ext_free(batch);
    st.n_resp_tokens = n_rsp;
    st.nll_mean = nll_cnt > 0 ? (nll_sum / (double) nll_cnt) : 0.0;
    return st;
}

struct gen_stats {
    std::string raw;
    int    gen_tokens     = 0;
    double total_ms       = 0.0;
    double inject_ms      = 0.0;
    double gate_mean      = 0.0;
    double gate_zero_frac = 0.0;
};

static gen_stats run_greedy_eval(
        llama_model * model,
        llama_context * ctx,
        const llama_vocab * vocab,
        const kv_item * pkg,
        const std::string & user_prompt,
        int max_gen,
        bool track_gate,
        float temp = 0.0f,
        float top_p = 0.9f,
        int top_k = 20,
        uint32_t seed = 1729,
        int no_think = 0,
        float repeat_penalty = 1.0f,
        int repeat_last_n = 64) {
    gen_stats out;
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const auto t_start = std::chrono::steady_clock::now();

    const auto ti0 = std::chrono::steady_clock::now();
    llama_membran_symb_reset(model);
    llama_pos pos0 = inject_kv(ctx, pkg);
    out.inject_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
    if (pos0 < 0) return out;

    std::vector<llama_token> ptoks = common_tokenize(vocab, fmt_prompt(user_prompt, no_think), true, true);
    if (!decode_chunked(ctx, ptoks, pos0, true)) return out;

    std::mt19937 rng(seed);
    std::vector<llama_token> recent_toks;
    std::vector<float> adj_logits;
    auto sample_tok = [&](const float * lg_in) -> llama_token {
        const float * lg = lg_in;
        if (repeat_penalty > 1.0f && !recent_toks.empty()) {
            adj_logits.assign(lg_in, lg_in + n_vocab);
            const size_t start_i = recent_toks.size() > (size_t) repeat_last_n ? recent_toks.size() - (size_t) repeat_last_n : 0;
            std::set<llama_token> seen(recent_toks.begin() + start_i, recent_toks.end());
            for (llama_token rt : seen) {
                if (rt >= 0 && rt < n_vocab) {
                    if (adj_logits[rt] > 0.0f) adj_logits[rt] /= repeat_penalty;
                    else                       adj_logits[rt] *= repeat_penalty;
                }
            }
            lg = adj_logits.data();
        }
        if (temp <= 0.0f) {
            int best = 0;
            float best_v = lg[0];
            for (int i = 1; i < n_vocab; ++i) {
                if (lg[i] > best_v) { best_v = lg[i]; best = i; }
            }
            return (llama_token) best;
        }
        const int k = std::max(1, std::min(top_k > 0 ? top_k : 40, n_vocab));
        std::vector<std::pair<float, int>> cand;
        cand.reserve(n_vocab);
        for (int i = 0; i < n_vocab; ++i) cand.push_back({ lg[i], i });
        std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                          [](const auto & a, const auto & b) { return a.first > b.first; });
        cand.resize(k);
        float mx = cand[0].first;
        std::vector<double> probs(k);
        double sum = 0.0;
        for (int i = 0; i < k; ++i) {
            probs[i] = std::exp((double) (cand[i].first - mx) / (double) temp);
            sum += probs[i];
        }
        for (int i = 0; i < k; ++i) probs[i] /= sum;
        int keep = 0;
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double) top_p) break;
        }
        std::uniform_real_distribution<double> uni(0.0, cum);
        double u = uni(rng);
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (u <= acc || i + 1 == keep) return (llama_token) cand[i].second;
        }
        return (llama_token) cand[0].second;
    };

    double g_sum = 0.0;
    int g_cnt = 0, g_zero = 0;
    auto record_last_gate = [&]() {
        if (!track_gate) return;
        int64_t dne[4] = {0, 0, 0, 0};
        const float * dec = llama_membran_snet_get_decisions(model, dne);
        if (dec && dne[0] > 0 && dne[1] > 0) {
            const float raw = dec[(size_t) (dne[1] - 1) * (size_t) dne[0]];
            const float g = std::clamp(raw, 0.0f, 1.0f);
            g_sum += (double) g;
            if (g == 0.0f) g_zero++;
            g_cnt++;
        }
    };
    record_last_gate();

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    llama_token tok = sample_tok(llama_get_logits_ith(ctx, -1));
    llama_pos cur_pos = pos0 + (llama_pos) ptoks.size();

    for (int step = 0; step < max_gen; ++step) {
        if (llama_vocab_is_eog(vocab, tok)) break;
        recent_toks.push_back(tok);
        out.raw += common_token_to_piece(ctx, tok);
        out.gen_tokens = step + 1;
        if (out.raw.find("<turn|>") != std::string::npos) break;
        if (step + 1 >= max_gen) break;
        batch_set_tokens(batch, &tok, 1, cur_pos++, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
        record_last_gate();
        tok = sample_tok(llama_get_logits_ith(ctx, -1));
    }
    llama_batch_ext_free(batch);

    out.total_ms       = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    out.gate_mean      = g_cnt > 0 ? (g_sum / (double) g_cnt) : 0.0;
    out.gate_zero_frac = g_cnt > 0 ? ((double) g_zero / (double) g_cnt) : 0.0;
    return out;
}

static std::vector<int32_t> parse_int_list(const std::string & s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

static std::vector<float> parse_float_list(const std::string & s) {
    std::vector<float> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stof(item));
    }
    return out;
}

static std::set<std::string> parse_str_set(const std::string & s) {
    std::set<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.insert(item);
    }
    return out;
}

static void write_progress(const std::string & path, int done, int total, const std::string & cur, double elapsed_s) {
    if (path.empty()) return;
    double pct = total > 0 ? (100.0 * done / total) : 100.0;
    double eta = (done > 0 && done < total) ? (elapsed_s * (total - done) / done) : 0.0;
    json j = {
        {"fertig", done},
        {"von", total},
        {"prozent", std::round(pct * 10.0) / 10.0},
        {"restzeit_s", (int) std::round(eta)},
        {"aktuell", cur}
    };
    std::string tmp = path + ".tmp";
    std::ofstream f(tmp);
    f << j.dump() << "\n";
    f.close();
    fs::rename(tmp, path);
}

static float eval_prompt_gate(
        llama_model * model,
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::string & user_prompt) {
    llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
    llama_membran_mside_set_enabled(model, false, 0.0f, true);
    llama_membran_symb_set_enabled(model, false, 0.0f, true);
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<llama_token> ptoks = common_tokenize(vocab, fmt_prompt(user_prompt, 0), true, true);
    if (!decode_chunked(ctx, ptoks, 0, true)) return 0.0f;
    int64_t dne[4] = {0, 0, 0, 0};
    const float * dec = llama_membran_snet_get_decisions(model, dne);
    if (!dec || dne[0] <= 0 || dne[1] <= 0) return 0.0f;
    const int64_t n_rows = dne[1];
    const int64_t i0 = std::max<int64_t>(0, n_rows - 16);
    double sum = 0.0;
    for (int64_t i = i0; i < n_rows; ++i) {
        sum += std::clamp(dec[(size_t) i * (size_t) dne[0]], 0.0f, 1.0f);
    }
    return (float) (sum / (double) (n_rows - i0));
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string dataset_path;
    std::string kv_pkg_json;
    std::string snet_path;
    std::string lora_path;
    std::string out_dir;
    std::string mode = "capture";      // capture | tokenize | nll | eval
    std::string cap_pass = "all";      // muster | schatten | negatives | all
    std::string layers_str = "16,23,30,38";
    std::string scales_str = "0.0,0.25,0.5,0.75,1.0";
    std::string exclude_str;
    std::string progress_path;
    std::string prompt_prefix_file;
    bool  use_muster_prompt = false;
    int   n_gpu_layers = 999;
    int   n_ctx        = 24576;
    int   tail_pfx     = 8;
    int   max_gen      = 4096;
    int   ctrl_max_gen = 512;
    float mside_scale  = 1.0f;
    bool  mside_gated  = true;
    bool  lora_gated   = true;
    float temp         = 0.0f;
    float top_p        = 0.9f;
    int   top_k        = 20;
    uint32_t seed      = 1729;
    int   no_think     = 0;
    float repeat_penalty = 1.0f;

    for (int i = 1; i < argc; ++i) {
        if      (strcmp(argv[i], "-m") == 0 && i + 1 < argc)             model_path = argv[++i];
        else if (strcmp(argv[i], "--dataset") == 0 && i + 1 < argc)      dataset_path = argv[++i];
        else if (strcmp(argv[i], "--kv-pkg") == 0 && i + 1 < argc)       kv_pkg_json = argv[++i];
        else if (strcmp(argv[i], "--snet") == 0 && i + 1 < argc)         snet_path = argv[++i];
        else if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc)         lora_path = argv[++i];
        else if (strcmp(argv[i], "--lora-gated") == 0 && i + 1 < argc)   lora_gated = atoi(argv[++i]) != 0;
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc)          out_dir = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc)         mode = argv[++i];
        else if (strcmp(argv[i], "--pass") == 0 && i + 1 < argc)         cap_pass = argv[++i];
        else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc)       layers_str = argv[++i];
        else if (strcmp(argv[i], "--scales") == 0 && i + 1 < argc)       scales_str = argv[++i];
        else if (strcmp(argv[i], "--exclude") == 0 && i + 1 < argc)      exclude_str = argv[++i];
        else if (strcmp(argv[i], "--progress") == 0 && i + 1 < argc)     progress_path = argv[++i];
        else if (strcmp(argv[i], "--prompt-prefix") == 0 && i + 1 < argc) prompt_prefix_file = argv[++i];
        else if (strcmp(argv[i], "--use-muster-prompt") == 0 && i + 1 < argc) use_muster_prompt = atoi(argv[++i]) != 0;
        else if (strcmp(argv[i], "--tail-pfx") == 0 && i + 1 < argc)     tail_pfx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-gen") == 0 && i + 1 < argc)      max_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctrl-max-gen") == 0 && i + 1 < argc) ctrl_max_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mside-scale") == 0 && i + 1 < argc)  mside_scale = std::stof(argv[++i]);
        else if (strcmp(argv[i], "--mside-gated") == 0 && i + 1 < argc)  mside_gated = atoi(argv[++i]) != 0;
        else if (strcmp(argv[i], "--n-ctx") == 0 && i + 1 < argc)        n_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc)         temp = std::stof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc)        top_p = std::stof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc)        top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)         seed = (uint32_t) std::stoul(argv[++i]);
        else if (strcmp(argv[i], "--no-think") == 0 && i + 1 < argc)     no_think = atoi(argv[++i]);
        else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) repeat_penalty = std::stof(argv[++i]);
        else if (strcmp(argv[i], "-ngl") == 0 && i + 1 < argc)           n_gpu_layers = atoi(argv[++i]);
    }
    if (model_path.empty() || dataset_path.empty() || out_dir.empty()) {
        fprintf(stderr, "Usage: %s -m <bolt.gguf> --dataset <arch_3d_dataset.json> --out <dir> [--kv-pkg <threejs_kv_bench_clean.json>] [--snet <mside.gguf>] [--mode capture|nll|eval]\n", argv[0]);
        return 1;
    }

    fs::create_directories(out_dir);
    std::ifstream df(dataset_path);
    if (!df) { fprintf(stderr, "ERROR: cannot open %s\n", dataset_path.c_str()); return 1; }
    json ds = json::parse(df);

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "ERROR: load model failed\n"); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = N_UBATCH;
    cparams.n_ubatch        = N_UBATCH;
    cparams.n_seq_max       = 2;
    cparams.kv_unified      = true;
    cparams.n_threads       = 6;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ERROR: init context failed\n"); llama_model_free(model); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int64_t n_embd = llama_model_n_embd(model);

    // Optional Three.js kv_base precompute
    kv_item threejs_kv;
    bool has_kv = false;
    if (!kv_pkg_json.empty()) {
        std::ifstream kf(kv_pkg_json);
        if (!kf) { fprintf(stderr, "ERROR: cannot open kv pkg %s\n", kv_pkg_json.c_str()); return 1; }
        json kbj = json::parse(kf);
        const auto & p0 = kbj.at("packages").at(0);
        threejs_kv = precompute_kv_pkg(model, ctx, vocab, p0.at("id"), p0.at("text"));
        has_kv = !threejs_kv.kv_bytes.empty();
        printf("[KV] Precomputed '%s': %d kept tok (sink=%d, %.2f MB kv_base)\n",
               threejs_kv.id.c_str(), threejs_kv.n_tokens_kept, threejs_kv.n_sink, threejs_kv.kv_bytes.size() / 1e6);
        fflush(stdout);
    }

    auto exclude_ids = parse_str_set(exclude_str);
    auto layers = parse_int_list(layers_str);

    std::string prompt_prefix;
    if (!prompt_prefix_file.empty()) {
        std::ifstream pf(prompt_prefix_file);
        if (!pf) { fprintf(stderr, "ERROR: cannot open prompt prefix %s\n", prompt_prefix_file.c_str()); return 1; }
        std::stringstream ss;
        ss << pf.rdbuf();
        prompt_prefix = ss.str();
    } else if (use_muster_prompt && ds.contains("muster_blueprint")) {
        prompt_prefix = ds.at("muster_blueprint").get<std::string>() + "\n\n";
    }

    // =========================================================================
    // MODE 1: CAPTURE
    // =========================================================================
    if (mode == "capture") {
        auto do_pass = [&](const std::string & pname, bool use_muster, bool load_snet_here, bool is_negatives, bool with_targets = false, bool only_heldout = false) {
            llama_membran_clear(model);
            if (load_snet_here && !snet_path.empty()) {
                if (!llama_membran_snet_load(model, snet_path.c_str())) {
                    fprintf(stderr, "ERROR: failed to load snet %s\n", snet_path.c_str());
                    std::exit(2);
                }
                llama_membran_mside_set_enabled(model, true, mside_scale, mside_gated);
            }
            const std::vector<int32_t> cap_l = is_negatives ? std::vector<int32_t>{ layers[0] } : layers;
            llama_membran_capture_set(model, cap_l.data(), (int32_t) cap_l.size(), nullptr, 0, true);

            std::vector<std::ofstream> owned_files(cap_l.size());
            std::vector<std::ofstream *> file_ptrs(cap_l.size());
            for (size_t li = 0; li < cap_l.size(); ++li) {
                std::string fpath = out_dir + "/" + pname + "_L" + std::to_string(cap_l[li]) + ".f32";
                owned_files[li].open(fpath, std::ios::binary | std::ios::trunc);
                file_ptrs[li] = &owned_files[li];
            }
            std::ofstream tid_file;
            if (with_targets) {
                tid_file.open(out_dir + "/" + pname + "_targets.i32", std::ios::binary | std::ios::trunc);
            }

            json meta = {
                {"pass", pname},
                {"n_embd", n_embd},
                {"layers", cap_l},
                {"tail_pfx", tail_pfx},
                {"items", json::array()}
            };
            int total_rows = 0;

            if (only_heldout) {
                const auto & it = ds.at("heldout_nll_ref");
                std::string id = it.at("id");
                std::string prompt = use_muster ? (prompt_prefix + it.at("bare_prompt").get<std::string>())
                                                : it.at("bare_prompt").get<std::string>();
                std::string resp = it.at("target_response").get<std::string>();
                pass_stats st = run_teacher_force(
                    model, ctx, vocab, has_kv ? &threejs_kv : nullptr,
                    prompt, resp, cap_l, tail_pfx, with_targets, false, file_ptrs, with_targets ? &tid_file : nullptr);
                total_rows += st.n_captured;
                meta["items"].push_back({
                    {"id", id}, {"n_captured", st.n_captured}, {"n_resp", st.n_resp_tokens},
                    {"nll_mean", st.nll_mean}
                });
                printf("[CAPTURE:%s] %-22s rows=%4d nll=%.4f\n", pname.c_str(), id.c_str(), st.n_captured, st.nll_mean);
                fflush(stdout);
            } else if (!is_negatives) {
                for (const auto & it : ds.at("train_monuments")) {
                    std::string id = it.at("id");
                    if (exclude_ids.count(id)) continue;
                    std::string prompt = use_muster
                        ? (prompt_prefix.empty() ? it.at("muster_prompt").get<std::string>() : (prompt_prefix + it.at("bare_prompt").get<std::string>()))
                        : it.at("bare_prompt").get<std::string>();
                    std::string resp   = it.at("target_response").get<std::string>();
                    pass_stats st = run_teacher_force(
                        model, ctx, vocab, has_kv ? &threejs_kv : nullptr,
                        prompt, resp, cap_l, tail_pfx, with_targets, false, file_ptrs, with_targets ? &tid_file : nullptr);
                    total_rows += st.n_captured;
                    meta["items"].push_back({
                        {"id", id}, {"n_captured", st.n_captured}, {"n_resp", st.n_resp_tokens},
                        {"nll_mean", st.nll_mean}
                    });
                    printf("[CAPTURE:%s] %-22s rows=%4d nll=%.4f\n", pname.c_str(), id.c_str(), st.n_captured, st.nll_mean);
                    fflush(stdout);
                }
            } else {
                // Capture negatives BOTH without kv_base and with kv_base so snet gate rejects controls in either setting
                for (int kv_mode = 0; kv_mode < (has_kv ? 2 : 1); ++kv_mode) {
                    const kv_item * cur_kv = (kv_mode == 1) ? &threejs_kv : nullptr;
                    for (const auto & it : ds.at("train_negatives")) {
                        std::string id = it.at("id").get<std::string>() + (kv_mode ? "_withkv" : "_nokv");
                        std::string prompt = it.at("bare_prompt").get<std::string>();
                        std::string resp   = it.at("target_response").get<std::string>();
                        pass_stats st = run_teacher_force(
                            model, ctx, vocab, cur_kv,
                            prompt, resp, cap_l, tail_pfx, false, false, file_ptrs);
                        total_rows += st.n_captured;
                        meta["items"].push_back({{"id", id}, {"n_captured", st.n_captured}});
                        printf("[CAPTURE:%s] %-26s rows=%4d\n", pname.c_str(), id.c_str(), st.n_captured);
                        fflush(stdout);
                    }
                }
            }
            meta["total_rows"] = total_rows;
            std::ofstream mf(out_dir + "/" + pname + "_meta.json");
            mf << meta.dump(2) << "\n";
        };

        if (cap_pass == "muster" || cap_pass == "all")    do_pass("muster", true, false, false);
        if (cap_pass == "schatten" || cap_pass == "all")  do_pass("schatten", false, !snet_path.empty(), false);
        if (cap_pass == "negatives" || cap_pass == "all") do_pass("negatives", false, false, true);
        if (cap_pass == "tokens") {
            do_pass("tokens_train", false, !snet_path.empty(), false, true, false);
            do_pass("tokens_heldout", false, !snet_path.empty(), false, true, true);
            do_pass("negatives", false, false, true, false, false);
        }
        if (cap_pass == "tail") {
            auto do_tail = [&](const std::string & pname, bool only_heldout, bool measure_nll) {
                llama_membran_clear(model);
                const int32_t lout_l[2] = {16, 23};
                const int32_t qkv_l[2]  = {22, 23};
                llama_membran_capture_set(model, lout_l, 2, qkv_l, 2, false);
                std::ofstream f_h16(out_dir + "/" + pname + "_h16.f16", std::ios::binary);
                std::ofstream f_h23(out_dir + "/" + pname + "_h23.f16", std::ios::binary);
                std::ofstream f_k22(out_dir + "/" + pname + "_k22.f16", std::ios::binary);
                std::ofstream f_v22(out_dir + "/" + pname + "_v22.f16", std::ios::binary);
                std::ofstream f_k23(out_dir + "/" + pname + "_k23.f16", std::ios::binary);
                std::ofstream f_v23(out_dir + "/" + pname + "_v23.f16", std::ios::binary);
                std::ofstream f_in (out_dir + "/" + pname + "_in_ids.i32", std::ios::binary);
                std::ofstream f_tgt(out_dir + "/" + pname + "_tgt_ids.i32", std::ios::binary);
                json meta = {
                    {"pass", pname},
                    {"n_embd", llama_model_n_embd(model)},
                    {"items", json::array()}
                };
                int total_rows = 0;
                if (only_heldout) {
                    const auto & it = ds.at("heldout_nll_ref");
                    std::string id = it.at("id");
                    pass_stats st = run_tail_capture(
                        model, ctx, vocab, it.at("bare_prompt"), it.at("target_response"),
                        f_h16, f_h23, f_k22, f_v22, f_k23, f_v23, f_in, f_tgt, true);
                    total_rows += st.n_captured;
                    meta["items"].push_back({
                        {"id", id}, {"n_captured", st.n_captured}, {"n_resp", st.n_resp_tokens},
                        {"nll_mean", st.nll_mean}
                    });
                    printf("[TAIL:%s] %-26s rows=%4d nll=%.4f\n", pname.c_str(), id.c_str(), st.n_captured, st.nll_mean);
                    fflush(stdout);
                } else {
                    for (const auto & it : ds.at("train_monuments")) {
                        std::string id = it.at("id");
                        if (exclude_ids.count(id)) continue;
                        pass_stats st = run_tail_capture(
                            model, ctx, vocab, it.at("bare_prompt"), it.at("target_response"),
                            f_h16, f_h23, f_k22, f_v22, f_k23, f_v23, f_in, f_tgt, measure_nll);
                        total_rows += st.n_captured;
                        meta["items"].push_back({
                            {"id", id}, {"n_captured", st.n_captured}, {"n_resp", st.n_resp_tokens},
                            {"nll_mean", st.nll_mean}
                        });
                        printf("[TAIL:%s] %-26s rows=%4d nll=%.4f\n", pname.c_str(), id.c_str(), st.n_captured, st.nll_mean);
                        fflush(stdout);
                    }
                }
                meta["total_rows"] = total_rows;
                std::ofstream mf(out_dir + "/" + pname + "_meta.json");
                mf << meta.dump(2) << "\n";
            };
            do_tail("tail_heldout", true, true);
            do_tail("tail_train", false, false);
            do_pass("negatives", false, false, true, false, false);
        }
    }

    // =========================================================================
    // MODE 1b: FAST EXACT TOKENIZATION (for Full-Depth L0..L41 LoRA training)
    // =========================================================================
    else if (mode == "tokenize") {
        auto tok_one = [&](const std::string & id, const std::string & prompt, const std::string & resp) -> json {
            std::vector<llama_token> ptoks = common_tokenize(vocab, fmt_prompt(prompt, 0), true, true);
            // Split response at "<channel|>" so we can mask Thought tokens out of CE loss!
            const std::string marker = "<channel|>";
            size_t mpos = resp.find(marker);
            std::vector<llama_token> rtoks;
            int32_t code_start_in_resp = 0;
            if (mpos != std::string::npos) {
                std::string thought_part = resp.substr(0, mpos + marker.size());
                std::string code_part    = resp.substr(mpos + marker.size());
                std::vector<llama_token> t_toks = common_tokenize(vocab, thought_part, false, true);
                std::vector<llama_token> c_toks = common_tokenize(vocab, code_part, false, true);
                code_start_in_resp = (int32_t) t_toks.size();
                rtoks = t_toks;
                rtoks.insert(rtoks.end(), c_toks.begin(), c_toks.end());
            } else {
                rtoks = common_tokenize(vocab, resp, false, true);
            }
            const int32_t n_p = (int32_t) ptoks.size();
            const int32_t n_r = (int32_t) rtoks.size();
            std::vector<int32_t> in_ids;
            std::vector<int32_t> tgt_ids;
            std::vector<int32_t> code_tgt_ids;
            in_ids.reserve(n_p + n_r);
            tgt_ids.reserve(n_p + n_r);
            code_tgt_ids.reserve(n_p + n_r);
            for (int32_t i = 0; i < n_p; ++i) {
                in_ids.push_back((int32_t) ptoks[i]);
                if (i == n_p - 1 && n_r > 0) {
                    tgt_ids.push_back((int32_t) rtoks[0]);
                    code_tgt_ids.push_back(code_start_in_resp == 0 ? (int32_t) rtoks[0] : -1);
                } else {
                    tgt_ids.push_back(-1);
                    code_tgt_ids.push_back(-1);
                }
            }
            for (int32_t i = 0; i < n_r; ++i) {
                in_ids.push_back((int32_t) rtoks[i]);
                if (i + 1 < n_r) {
                    tgt_ids.push_back((int32_t) rtoks[i + 1]);
                    code_tgt_ids.push_back((i + 1 >= code_start_in_resp) ? (int32_t) rtoks[i + 1] : -1);
                } else {
                    tgt_ids.push_back(-1);
                    code_tgt_ids.push_back(-1);
                }
            }
            return {
                {"id", id}, {"n_prompt", n_p}, {"n_resp", n_r},
                {"code_start_in_resp", code_start_in_resp},
                {"in_ids", in_ids}, {"tgt_ids", tgt_ids}, {"code_tgt_ids", code_tgt_ids}
            };
        };
        json out_j = { {"heldout", json::object()}, {"train", json::array()} };
        {
            const auto & h = ds.at("heldout_nll_ref");
            out_j["heldout"] = tok_one(h.at("id"), h.at("bare_prompt"), h.at("target_response"));
        }
        for (const auto & it : ds.at("train_monuments")) {
            std::string id = it.at("id");
            if (exclude_ids.count(id)) continue;
            out_j["train"].push_back(tok_one(id, it.at("bare_prompt"), it.at("target_response")));
        }
        std::ofstream of(out_dir + "/tokens.json");
        of << out_j.dump() << "\n";
        printf("[TOKENIZE] Wrote %s/tokens.json (%zu train + 1 heldout)\n", out_dir.c_str(), out_j["train"].size());
    }

    // =========================================================================
    // MODE 2: NLL & GATE SWEEP
    // =========================================================================
    else if (mode == "nll") {
        llama_membran_clear(model);
        const bool has_snet = !snet_path.empty();
        if (has_snet) {
            if (!llama_membran_snet_load(model, snet_path.c_str())) {
                fprintf(stderr, "ERROR: failed to load snet %s\n", snet_path.c_str());
                return 2;
            }
        }
        llama_adapter_lora * lora = nullptr;
        if (!lora_path.empty()) {
            lora = llama_adapter_lora_init(model, lora_path.c_str());
            if (!lora) {
                fprintf(stderr, "ERROR: failed to load lora %s\n", lora_path.c_str());
                return 2;
            }
            printf("[LORA] Loaded full-depth adapter '%s' (gated=%d)\n", lora_path.c_str(), (int) lora_gated);
        }

        auto scales = parse_float_list(scales_str);
        std::vector<int32_t> no_cap;
        std::vector<std::ofstream *> no_files;
        json results = { {"snet", snet_path}, {"lora", lora_path}, {"gated", lora ? lora_gated : mside_gated}, {"has_prompt_prefix", !prompt_prefix.empty()}, {"sweeps", json::array()} };

        auto apply_for_prompt = [&](const std::string & up, float sc) -> float {
            if (lora) {
                float pg = (lora_gated && has_snet) ? eval_prompt_gate(model, ctx, vocab, up) : 1.0f;
                if (sc != 0.0f && pg > 0.1f) {
                    llama_set_adapters_lora(ctx, &lora, 1, &sc);
                } else {
                    llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
                }
                if (has_snet) {
                    llama_membran_mside_set_enabled(model, false, 0.0f, true);
                    llama_membran_symb_set_enabled(model, false, 0.0f, true);
                }
                return pg;
            }
            if (has_snet) {
                llama_membran_mside_set_enabled(model, sc != 0.0f, sc, mside_gated);
                llama_membran_symb_set_enabled(model, sc != 0.0f, sc, mside_gated);
            }
            return 1.0f;
        };

        for (float sc : scales) {
            json row = { {"scale", sc}, {"heldout", json::object()}, {"train", json::array()}, {"controls", json::array()} };

            // 1. Strictly UNSEEN held-out Aqueduct
            {
                const auto & h = ds.at("heldout_nll_ref");
                std::string hp = prompt_prefix + h.at("bare_prompt").get<std::string>();
                float pg = apply_for_prompt(hp, sc);
                pass_stats st = run_teacher_force(
                    model, ctx, vocab, has_kv ? &threejs_kv : nullptr,
                    hp, h.at("target_response"), no_cap, tail_pfx, true, has_snet && !lora, no_files);
                row["heldout"] = {
                    {"id", h.at("id")}, {"nll", st.nll_mean}, {"n_resp", st.n_resp_tokens},
                    {"gate_mean", lora ? (double) pg : st.gate_mean},
                    {"gate_min", lora ? (double) pg : st.gate_min},
                    {"gate_max", lora ? (double) pg : st.gate_max},
                    {"gate_zero_frac", lora ? (pg <= 0.1f ? 1.0 : 0.0) : st.gate_zero_frac}
                };
            }
            // 2. Train monuments
            for (const auto & it : ds.at("train_monuments")) {
                std::string tp = prompt_prefix + it.at("bare_prompt").get<std::string>();
                float pg = apply_for_prompt(tp, sc);
                pass_stats st = run_teacher_force(
                    model, ctx, vocab, has_kv ? &threejs_kv : nullptr,
                    tp, it.at("target_response"), no_cap, tail_pfx, true, has_snet && !lora, no_files);
                row["train"].push_back({
                    {"id", it.at("id")}, {"nll", st.nll_mean},
                    {"gate_mean", lora ? (double) pg : st.gate_mean},
                    {"gate_zero_frac", lora ? (pg <= 0.1f ? 1.0 : 0.0) : st.gate_zero_frac}
                });
            }
            // 3. Control negatives (must stay gate == 0.000, dNLL == 0.000!)
            for (const auto & it : ds.at("train_negatives")) {
                std::string cp = it.at("bare_prompt").get<std::string>();
                float pg = apply_for_prompt(cp, sc);
                pass_stats st = run_teacher_force(
                    model, ctx, vocab, nullptr,
                    cp, it.at("target_response"), no_cap, tail_pfx, true, has_snet && !lora, no_files);
                row["controls"].push_back({
                    {"id", it.at("id")}, {"nll", st.nll_mean},
                    {"gate_mean", lora ? (double) pg : st.gate_mean},
                    {"gate_zero_frac", lora ? (pg <= 0.1f ? 1.0 : 0.0) : st.gate_zero_frac}
                });
            }

            double c_nll = 0.0, c_zero = 0.0;
            for (const auto & c : row["controls"]) { c_nll += c["nll"].get<double>(); c_zero += c["gate_zero_frac"].get<double>(); }
            c_nll /= std::max<size_t>(1, row["controls"].size());
            c_zero /= std::max<size_t>(1, row["controls"].size());
            printf("[NLL scale=%.2f] heldout_aqueduct=%.4f (gate=%.3f) | colosseum=%.4f (gate=%.3f) | ctrl_nll=%.4f (gate_zero=%.3f)\n",
                   sc,
                   row["heldout"]["nll"].get<double>(), row["heldout"]["gate_mean"].get<double>(),
                   row["train"][0]["nll"].get<double>(), row["train"][0]["gate_mean"].get<double>(),
                   c_nll, c_zero);
            fflush(stdout);
            results["sweeps"].push_back(row);
        }

        std::ofstream of(out_dir + "/nll_sweep.json");
        of << results.dump(2) << "\n";
        if (lora) llama_adapter_lora_free(lora);
    }

    // =========================================================================
    // MODE 3: GREEDY GENERATION EVAL (3D + CONTROLS)
    // =========================================================================
    else if (mode == "eval") {
        auto scales = parse_float_list(scales_str);
        const bool has_snet = !snet_path.empty();
        if (has_snet) {
            llama_membran_clear(model);
            if (!llama_membran_snet_load(model, snet_path.c_str())) {
                fprintf(stderr, "ERROR: failed to load snet %s\n", snet_path.c_str());
                return 2;
            }
        }
        llama_adapter_lora * lora = nullptr;
        if (!lora_path.empty()) {
            lora = llama_adapter_lora_init(model, lora_path.c_str());
            if (!lora) {
                fprintf(stderr, "ERROR: failed to load lora %s\n", lora_path.c_str());
                return 2;
            }
            printf("[LORA] Loaded full-depth adapter '%s' (gated=%d)\n", lora_path.c_str(), (int) lora_gated);
        }
        const auto & t3d   = ds.at("eval_3d_tasks");
        const auto & tctrl = ds.at("control_test_tasks");
        const int total_jobs = (int) scales.size() * (int) (t3d.size() + tctrl.size());
        int done_jobs = 0;
        const auto t0_all = std::chrono::steady_clock::now();

        std::ofstream jf(out_dir + "/eval_gen.jsonl", std::ios::trunc);
        for (float sc : scales) {
            if (!lora && has_snet) {
                llama_membran_mside_set_enabled(model, sc != 0.0f, sc, mside_gated);
                llama_membran_symb_set_enabled(model, sc != 0.0f, sc, mside_gated);
            }
            std::string arm = !prompt_prefix.empty()
                ? "T_code_teacher"
                : ((sc == 0.0f) ? "B_kv_base_only" : ((lora ? "L_gated_lora_s" : "C_kv_plus_mside_s") + std::to_string((int) std::round(sc * 100))));

            for (const auto & tk : t3d) {
                std::string id = tk.at("id");
                write_progress(progress_path, done_jobs, total_jobs, id + ":" + arm,
                               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count());
                std::string p_use = prompt_prefix + tk.at("prompt").get<std::string>();
                float pg = 1.0f;
                if (lora) {
                    pg = (lora_gated && has_snet) ? eval_prompt_gate(model, ctx, vocab, p_use) : 1.0f;
                    if (sc != 0.0f && pg > 0.1f) llama_set_adapters_lora(ctx, &lora, 1, &sc);
                    else                          llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
                    if (has_snet) {
                        llama_membran_mside_set_enabled(model, false, 0.0f, true);
                        llama_membran_symb_set_enabled(model, false, 0.0f, true);
                    }
                }
                gen_stats g = run_greedy_eval(model, ctx, vocab, has_kv ? &threejs_kv : nullptr,
                                              p_use, max_gen, has_snet && !lora, temp, top_p, top_k, seed, no_think, repeat_penalty);
                if (lora) { g.gate_mean = pg; g.gate_zero_frac = (pg <= 0.1f ? 1.0 : 0.0); }
                json rec = {
                    {"id", id}, {"kind", "3d"}, {"arm", arm}, {"scale", sc}, {"gated", lora ? lora_gated : mside_gated},
                    {"gen_tokens", g.gen_tokens}, {"total_ms", g.total_ms}, {"inject_ms", g.inject_ms},
                    {"gate_mean", g.gate_mean}, {"gate_zero_frac", g.gate_zero_frac}, {"raw", g.raw}
                };
                jf << rec.dump() << "\n";
                jf.flush();
                done_jobs++;
                printf("[EVAL %d/%d] %-18s %-20s tok=%4d %.1fs gate=%.3f zero=%.3f\n",
                       done_jobs, total_jobs, id.c_str(), arm.c_str(), g.gen_tokens, g.total_ms / 1000.0, g.gate_mean, g.gate_zero_frac);
                fflush(stdout);
            }
            for (const auto & tk : tctrl) {
                std::string id = tk.at("id");
                write_progress(progress_path, done_jobs, total_jobs, id + ":" + arm,
                               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count());
                std::string p_ctrl = tk.at("prompt").get<std::string>();
                float pg = 0.0f;
                if (lora) {
                    pg = (lora_gated && has_snet) ? eval_prompt_gate(model, ctx, vocab, p_ctrl) : 1.0f;
                    if (sc != 0.0f && pg > 0.1f) llama_set_adapters_lora(ctx, &lora, 1, &sc);
                    else                          llama_set_adapters_lora(ctx, nullptr, 0, nullptr);
                    if (has_snet) {
                        llama_membran_mside_set_enabled(model, false, 0.0f, true);
                        llama_membran_symb_set_enabled(model, false, 0.0f, true);
                    }
                }
                gen_stats g = run_greedy_eval(model, ctx, vocab, nullptr,
                                              p_ctrl, ctrl_max_gen, has_snet && !lora);
                if (lora) { g.gate_mean = pg; g.gate_zero_frac = (pg <= 0.1f ? 1.0 : 0.0); }
                json rec = {
                    {"id", id}, {"kind", "control"}, {"arm", arm}, {"scale", sc}, {"gated", lora ? lora_gated : mside_gated},
                    {"gen_tokens", g.gen_tokens}, {"total_ms", g.total_ms}, {"inject_ms", g.inject_ms},
                    {"gate_mean", g.gate_mean}, {"gate_zero_frac", g.gate_zero_frac}, {"raw", g.raw}
                };
                jf << rec.dump() << "\n";
                jf.flush();
                done_jobs++;
                printf("[EVAL %d/%d] %-18s %-20s tok=%4d %.1fs gate=%.3f zero=%.3f\n",
                       done_jobs, total_jobs, id.c_str(), arm.c_str(), g.gen_tokens, g.total_ms / 1000.0, g.gate_mean, g.gate_zero_frac);
                fflush(stdout);
            }
        }
        write_progress(progress_path, total_jobs, total_jobs, "done",
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_all).count());
        if (lora) llama_adapter_lora_free(lora);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

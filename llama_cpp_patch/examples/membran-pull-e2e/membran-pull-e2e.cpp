// [MEMBRAN v2 N4 Stufe 2] Oracle-Free Native Global-KV Pull over 48 Blocks (Zero BM25, Zero RAG, Zero Training).
//
// Library: 48 blocks in RAM:
//   - 8 target fictional 4-person directory blocks + 16 hard distractor 4-person blocks (identical format!)
//   - 8 target invented veraxkit v4 API blocks     + 16 hard distractor veraxkit v4 API blocks (identical format!)
//
// Offline precompute (once per block):
//   - Run Bolt forward on EPIC-prefixed block -> capture:
//       (1) kv_base blob (L5/11/17/23 ONLY, ~16 KB/token, sink tokens removed)
//       (2) K_global[L5,L11,L17,L23] post-k_norm/RoPE keys ([512, 2, M_b], sink tokens excluded)
//
// Runtime (100% Oracle-Free, 0 BM25, 0 prompt text of any block):
//   1. Prefill question alone (kv_base empty) -> capture Bolt's own Q_global[L5,L11,L17,L23] ([512, 8, P]).
//   2. Score all 48 blocks natively using Bolt's own GQA dot products Q * K:
//        - Compare full 512d vs exact Gemma-4 NEOX unrotated 384d ([64..255] U [320..511])
//        - Compare per-layer (L5, L11, L17, L23) and combined MaxSim over question content tokens
//   3. Pick Top-1 block b* automatically (NO ORACLE!) -> inject kv_base[b*] (kv_swa 100% empty!) -> generate up to 256 tokens.
//   4. STRICT evaluation ONLY on final answer AFTER `<channel|>`!
//   5. Abstention check on 8 irrelevant questions (entities/APIs absent from all 48 blocks).

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

static const int32_t GLOBAL_LAYERS[4] = { 5, 11, 17, 23 };
static const int HEAD_DIM = 512;
static const int N_HEAD_Q = 8;
static const int N_HEAD_KV = 2;
static const int GQA_GROUP = N_HEAD_Q / N_HEAD_KV; // 4

struct lib_block {
    std::vector<uint8_t> kv_bytes;
    int32_t n_tokens_total = 0;
    int32_t n_tokens_kept  = 0;
    // Keys per global layer l=0..3: flat [n_tokens_kept, N_HEAD_KV, HEAD_DIM] (post-k_norm, sink excluded)
    std::vector<float> K[4];
};

struct qa_case {
    std::string id;
    std::string domain; // "fact_T1", "fact_T2", "fact_T3", "api", "irrel"
    int         gold_blk; // -1 for irrelevant
    std::string question;
    std::string expected;
};

static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    if (n_tokens > 0) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
}

static std::string fmt_prompt(const std::string & user_msg) {
    return "<|turn>user\n" + user_msg + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
}

static lib_block precompute_block(
        llama_model * model,
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::string & text) {
    lib_block blk;
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_membran_capture_set(model, nullptr, 0, GLOBAL_LAYERS, 4, false);

    const std::string pfx_str = "### Context\n";
    std::vector<llama_token> pfx_toks = common_tokenize(vocab, pfx_str, true, true);
    std::vector<llama_token> toks     = common_tokenize(vocab, pfx_str + text, true, true);
    const int32_t n_sink = (int32_t) pfx_toks.size();
    const int32_t n_tot  = (int32_t) toks.size();
    const int32_t n_kept = std::max(0, n_tot - n_sink);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    batch_set_tokens(batch, toks.data(), n_tot, 0);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "ERROR: precompute_block decode failed\n");
        llama_batch_ext_free(batch);
        return blk;
    }
    llama_batch_ext_free(batch);

    // Copy captured K_global for positions [n_sink .. n_tot-1]
    for (int li = 0; li < 4; ++li) {
        int64_t ne[4] = {0,0,0,0};
        const float * kp = llama_membran_capture_get_k(model, GLOBAL_LAYERS[li], ne);
        if (!kp || ne[0] != HEAD_DIM || ne[1] != N_HEAD_KV || ne[2] != n_tot) {
            fprintf(stderr, "ERROR: unexpected K shape on L%d: [%lld,%lld,%lld]\n",
                    GLOBAL_LAYERS[li], (long long) ne[0], (long long) ne[1], (long long) ne[2]);
            return blk;
        }
        const size_t stride_tok = (size_t) HEAD_DIM * N_HEAD_KV;
        blk.K[li].assign(kp + (size_t) n_sink * stride_tok, kp + (size_t) n_tot * stride_tok);
    }

    // Drop sink tokens from kv_base & serialize kv_base ONLY
    if (n_sink > 0 && n_sink < n_tot) {
        llama_membran_kvbase_seq_rm(ctx, 0, 0, n_sink);
    }
    const size_t sz = llama_membran_kvbase_get_size(ctx, 0);
    blk.kv_bytes.resize(sz);
    const size_t wr = llama_membran_kvbase_get_data(ctx, blk.kv_bytes.data(), sz, 0);
    blk.kv_bytes.resize(wr);
    blk.n_tokens_total = n_tot;
    blk.n_tokens_kept  = n_kept;

    llama_membran_clear(model);
    return blk;
}

// Compute dot product of q[HEAD_DIM] and k[HEAD_DIM]:
//   unrot_only=false -> all 512 dims
//   unrot_only=true  -> exact Gemma-4 NEOX unrotated 384 dims: [64..255] U [320..511]
static inline float dot_qk(const float * q, const float * k, bool unrot_only) {
    float s = 0.0f;
    if (!unrot_only) {
        for (int d = 0; d < HEAD_DIM; ++d) s += q[d] * k[d];
    } else {
        for (int d = 64; d < 256; ++d) s += q[d] * k[d];
        for (int d = 320; d < 512; ++d) s += q[d] * k[d];
    }
    return s;
}

// Score one block against question queries Q[l][t, hq, d] for t in [t_start, t_end)
// Uses native GQA MaxSim: mean over content tokens t and Q-heads hq of max_{k in block} (q_{t,hq} . k_{k, hq/4})
static float score_block_layer(
        const float * Q_layer, int t_start, int t_end,
        const lib_block & blk, int li, bool unrot_only) {
    const float * K_layer = blk.K[li].data();
    const int n_k = blk.n_tokens_kept;
    if (n_k <= 0 || t_end <= t_start) return -1e9f;

    double total = 0.0;
    const size_t q_tok_stride = (size_t) N_HEAD_Q * HEAD_DIM;
    const size_t k_tok_stride = (size_t) N_HEAD_KV * HEAD_DIM;

    for (int t = t_start; t < t_end; ++t) {
        const float * qt = Q_layer + (size_t) t * q_tok_stride;
        for (int hq = 0; hq < N_HEAD_Q; ++hq) {
            const float * qh = qt + (size_t) hq * HEAD_DIM;
            const int hkv = hq / GQA_GROUP;
            float best = -1e30f;
            for (int ki = 0; ki < n_k; ++ki) {
                const float * kh = K_layer + (size_t) ki * k_tok_stride + (size_t) hkv * HEAD_DIM;
                float v = dot_qk(qh, kh, unrot_only);
                if (v > best) best = v;
            }
            total += (double) best;
        }
    }
    return (float) (total / (double) ((t_end - t_start) * N_HEAD_Q));
}

struct query_capture {
    std::vector<float> Q[4];
    int t_start = 0;
    int t_end   = 0;
    double capture_ms = 0.0;
};

static query_capture capture_question_queries(
        llama_model * model,
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::string & user_msg) {
    query_capture qc;
    const auto t0 = std::chrono::steady_clock::now();

    llama_memory_clear(llama_get_memory(ctx), true);
    llama_membran_capture_set(model, nullptr, 0, GLOBAL_LAYERS, 4, false);

    // Isolate the exact user question token span (exclude boilerplate prefix/suffix)
    const std::string pfx = "<|turn>user\n";
    std::vector<llama_token> pfx_toks = common_tokenize(vocab, pfx, true, true);
    std::vector<llama_token> msg_toks = common_tokenize(vocab, pfx + user_msg, true, true);
    std::vector<llama_token> all_toks = common_tokenize(vocab, fmt_prompt(user_msg), true, true);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    batch_set_tokens(batch, all_toks.data(), (int32_t) all_toks.size(), 0);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "ERROR: capture_question_queries decode failed\n");
        llama_batch_ext_free(batch);
        return qc;
    }
    llama_batch_ext_free(batch);

    qc.t_start = (int) pfx_toks.size();
    qc.t_end   = (int) msg_toks.size();
    if (qc.t_end <= qc.t_start) { qc.t_start = 1; qc.t_end = (int) all_toks.size(); }

    for (int li = 0; li < 4; ++li) {
        int64_t ne[4] = {0,0,0,0};
        const float * qp = llama_membran_capture_get_q(model, GLOBAL_LAYERS[li], ne);
        if (qp && ne[0] == HEAD_DIM && ne[1] == N_HEAD_Q && ne[2] == (int64_t) all_toks.size()) {
            qc.Q[li].assign(qp, qp + (size_t) ne[0] * ne[1] * ne[2]);
        }
    }

    llama_membran_clear(model);
    const auto t1 = std::chrono::steady_clock::now();
    qc.capture_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return qc;
}

static std::string run_generate(
        llama_model * model,
        llama_context * ctx,
        const std::string & user_msg,
        const lib_block * injected_blk,
        int max_gen) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_memory_clear(llama_get_memory(ctx), true);
    llama_pos pos0 = 0;
    if (injected_blk && !injected_blk->kv_bytes.empty()) {
        size_t rd = llama_membran_kvbase_set_data(ctx, injected_blk->kv_bytes.data(), injected_blk->kv_bytes.size(), 0);
        llama_membran_kvswa_clear(ctx, true);
        if (rd == 0) return "<INJECT_ERR>";
        pos0 = injected_blk->n_tokens_total;
    }

    std::vector<llama_token> ptoks = common_tokenize(vocab, fmt_prompt(user_msg), true, true);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    batch_set_tokens(batch, ptoks.data(), (int32_t) ptoks.size(), pos0);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        llama_batch_ext_free(batch);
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

    std::string out;
    llama_token tok = argmax(llama_get_logits_ith(ctx, -1));
    llama_pos cur_pos = pos0 + (llama_pos) ptoks.size();

    for (int step = 0; step < max_gen; ++step) {
        if (llama_vocab_is_eog(vocab, tok)) break;
        out += common_token_to_piece(ctx, tok);
        if (out.find("<turn|>") != std::string::npos) break;
        if (step + 1 >= max_gen) break;
        batch_set_tokens(batch, &tok, 1, cur_pos++);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
        tok = argmax(llama_get_logits_ith(ctx, -1));
    }
    llama_batch_ext_free(batch);
    return out;
}

static std::string extract_final_after_channel(const std::string & raw) {
    const std::string tag = "<channel|>";
    size_t pos = raw.rfind(tag);
    std::string fin = (pos != std::string::npos) ? raw.substr(pos + tag.size()) : raw;
    size_t end = fin.find("<turn|>");
    if (end != std::string::npos) fin = fin.substr(0, end);
    return fin;
}

static std::string to_lower(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static bool check_match(const std::string & answer, const std::string & expected) {
    std::string low = to_lower(answer);
    size_t start = 0;
    while (start <= expected.size()) {
        size_t sep = expected.find('&', start);
        std::string part = (sep == std::string::npos) ? expected.substr(start) : expected.substr(start, sep - start);
        if (!part.empty() && low.find(to_lower(part)) == std::string::npos) return false;
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return true;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); out += b; }
                else out += (char) c;
        }
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string out_dir = "<membran>/membran_v2";
    int n_gpu_layers = 999;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_dir = argv[++i];
        else if (strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) n_gpu_layers = atoi(argv[++i]);
    }
    if (model_path.empty()) {
        fprintf(stderr, "Usage: %s -m <bolt.gguf> [--out dir]\n", argv[0]);
        return 1;
    }

    // ---- 48 Library Blocks: 8 target person + 16 hard distractor person + 8 target API + 16 hard distractor API ----
    std::vector<std::string> blocks = {
        // 0..7: target person blocks
        "Directory records:\n"
        "- Nolan Vektr lives in Lisbon, was born in 1984, works as a botanist, and owns a ferret.\n"
        "- Maren Solvik lives in Prague, was born in 1979, works as a watchmaker, and owns a parrot.\n"
        "- Tarik Brelon lives in Oslo, was born in 1991, works as a cartographer, and owns a gecko.\n"
        "- Freya Lindor lives in Vienna, was born in 1988, works as a glazier, and owns a rabbit.\n",

        "Directory records:\n"
        "- Kaelen Drovak lives in Tokyo, was born in 1993, works as a luthiery apprentice, and owns a turtle.\n"
        "- Soraya Ventis lives in Dublin, was born in 1982, works as a chemist, and owns a cat.\n"
        "- Bram Halsted lives in Athens, was born in 1975, works as a baker, and owns a beagle.\n"
        "- Elina Kormak lives in Warsaw, was born in 1990, works as a tailor, and owns a canary.\n",

        "Directory records:\n"
        "- Orin Pelmar lives in Cairo, was born in 1981, works as an archivist, and owns a falcon.\n"
        "- Tessa Renvik lives in Helsinki, was born in 1987, works as an architect, and owns a husky.\n"
        "- Darian Quelm lives in Madrid, was born in 1994, works as a diver, and owns a terrier.\n"
        "- Nadia Zevros lives in Bern, was born in 1976, works as a jeweler, and owns a tortoise.\n",

        "Directory records:\n"
        "- Soren Alvrik lives in Seoul, was born in 1985, works as an optician, and owns a hedgehog.\n"
        "- Linnea Torvald lives in Rome, was born in 1978, works as a sculptor, and owns a spaniel.\n"
        "- Caelum Bristow lives in Ottawa, was born in 1992, works as a surveyor, and owns a lynx.\n"
        "- Mira Kestrel lives in Brussels, was born in 1980, works as a potter, and owns a finch.\n",

        "Directory records:\n"
        "- Jorin Meldar lives in Stockholm, was born in 1977, works as a locksmith, and owns an owl.\n"
        "- Yara Fenwick lives in Bangkok, was born in 1995, works as a florist, and owns a koi.\n"
        "- Corvus Trelane lives in Lima, was born in 1983, works as a geologist, and owns an alpaca.\n"
        "- Astrid Vornak lives in Lisbon, was born in 1989, works as a violist, and owns a swan.\n",

        "Directory records:\n"
        "- Fenrik Dalmor lives in Athens, was born in 1990, works as a bookbinder, and owns a hound.\n"
        "- Calista Orven lives in Nairobi, was born in 1986, works as a pilot, and owns a chameleon.\n"
        "- Lucian Greystone lives in Dublin, was born in 1974, works as a brewer, and owns a setter.\n"
        "- Vespera Halcyon lives in Tokyo, was born in 1996, works as a weaver, and owns a koi.\n",

        "Directory records:\n"
        "- Aldric Vornis lives in Warsaw, was born in 1982, works as a blacksmith, and owns a raven.\n"
        "- Selene Marvik lives in Prague, was born in 1991, works as a perfumer, and owns a poodle.\n"
        "- Ronan Veldt lives in Vienna, was born in 1980, works as a cooper, and owns a ferret.\n"
        "- Isolde Krayn lives in Madrid, was born in 1988, works as a botanist, and owns a dove.\n",

        "Directory records:\n"
        "- Evander Kolvik lives in Oslo, was born in 1986, works as a clockmaker, and owns a fox.\n"
        "- Thalia Brennor lives in Helsinki, was born in 1973, works as a chandler, and owns a cat.\n"
        "- Cassian Morvel lives in Rome, was born in 1994, works as a glassblower, and owns a gecko.\n"
        "- Freja Durnik lives in Cairo, was born in 1983, works as a mason, and owns a dog.\n",
    };

    // 8..23: 16 hard distractor person blocks (IDENTICAL format, overlapping cities & jobs!)
    const char * d_first[16] = {"Bastian","Corinna","Declan","Elowen","Fabian","Giselle","Henrik","Imogen","Jasper","Katrin","Leander","Malina","Nikolai","Ophelia","Pascal","Quinta"};
    const char * d_last[16]  = {"Kovacs","Delacroix","Vance","Thorne","Morrow","Vanden","Stroud","Perrin","Calder","Rostov","Weyland","Serrano","Bauer","Linden","Moreau","Tanner"};
    const char * d_city[8]   = {"Lisbon","Tokyo","Cairo","Seoul","Stockholm","Athens","Warsaw","Oslo"};
    const char * d_job[8]    = {"botanist","chemist","archivist","optician","locksmith","bookbinder","blacksmith","clockmaker"};
    for (int i = 0; i < 16; ++i) {
        std::string b = "Directory records:\n";
        for (int j = 0; j < 4; ++j) {
            int k = (i * 3 + j * 5) % 16;
            b += "- " + std::string(d_first[(i + j) % 16]) + " " + std::string(d_last[k])
               + " lives in " + d_city[(i + j) % 8] + ", was born in " + std::to_string(1972 + ((i * 7 + j * 3) % 25))
               + ", works as a " + d_job[(i + j * 2) % 8] + ", and owns a cat.\n";
        }
        blocks.push_back(b);
    }

    // 24..31: 8 target veraxkit v4 API blocks
    std::vector<std::string> api_targets = {
        "veraxkit v4 API documentation:\n"
        "To fuse two image frames with phase alignment, call `veraxkit.stitch_frame(src, anchor_mode=\"prism\", stride=7)`.\n"
        "Example: `out = veraxkit.stitch_frame(img, anchor_mode=\"prism\", stride=7)`\n",

        "veraxkit v4 API documentation:\n"
        "To compress a telemetry buffer without loss, call `veraxkit.pack_quanta(buf, codec=\"zelda9\", chunk_kb=64)`.\n"
        "Example: `blob = veraxkit.pack_quanta(data, codec=\"zelda9\", chunk_kb=64)`\n",

        "veraxkit v4 API documentation:\n"
        "To verify a cryptographic mesh signature, call `veraxkit.audit_lattice(key, digest=\"kestrel\", rounds=19)`.\n"
        "Example: `ok = veraxkit.audit_lattice(pub, digest=\"kestrel\", rounds=19)`\n",

        "veraxkit v4 API documentation:\n"
        "To resample an audio stem to a target tempo, call `veraxkit.warp_cadence(stem, kernel=\"banyan\", bpm_lock=128)`.\n"
        "Example: `y = veraxkit.warp_cadence(wav, kernel=\"banyan\", bpm_lock=128)`\n",

        "veraxkit v4 API documentation:\n"
        "To schedule a delayed GPU checkpoint, call `veraxkit.arm_beacon(ctx, policy=\"amber\", grace_ms=450)`.\n"
        "Example: `tok = veraxkit.arm_beacon(engine, policy=\"amber\", grace_ms=450)`\n",

        "veraxkit v4 API documentation:\n"
        "To prune stale routing entries from a graph, call `veraxkit.cull_verges(net, floor_eps=0.037, keep_roots=True)`.\n"
        "Example: `n = veraxkit.cull_verges(g, floor_eps=0.037, keep_roots=True)`\n",

        "veraxkit v4 API documentation:\n"
        "To interpolate missing depth pixels, call `veraxkit.mend_parallax(zmap, solver=\"opal\", passes=5)`.\n"
        "Example: `clean = veraxkit.mend_parallax(depth, solver=\"opal\", passes=5)`\n",

        "veraxkit v4 API documentation:\n"
        "To export a compiled shader bundle, call `veraxkit.seal_carapace(mod, target=\"vulkan14\", strip_dbg=True)`.\n"
        "Example: `bin = veraxkit.seal_carapace(m, target=\"vulkan14\", strip_dbg=True)`\n",
    };
    for (auto & s : api_targets) blocks.push_back(s);

    // 32..47: 16 hard distractor veraxkit v4 API blocks (IDENTICAL header & style!)
    std::vector<std::string> api_distractors = {
        "veraxkit v4 API documentation:\nTo normalize RGB histogram channels, call `veraxkit.balance_luma(img, gamut=\"rec709\", clip=0.02)`.\nExample: `res = veraxkit.balance_luma(pic, gamut=\"rec709\", clip=0.02)`\n",
        "veraxkit v4 API documentation:\nTo split a packet stream into fixed windows, call `veraxkit.slice_conduit(stream, win_ms=25, overlap=0.5)`.\nExample: `chunks = veraxkit.slice_conduit(s, win_ms=25, overlap=0.5)`\n",
        "veraxkit v4 API documentation:\nTo rotate a quaternion camera rig smoothly, call `veraxkit.slerp_gimbal(rig, damping=0.14, steps=12)`.\nExample: `cam = veraxkit.slerp_gimbal(r, damping=0.14, steps=12)`\n",
        "veraxkit v4 API documentation:\nTo deduplicate sparse voxel octrees, call `veraxkit.weld_voxels(grid, tol=1e-4, compact=True)`.\nExample: `v = veraxkit.weld_voxels(octree, tol=1e-4, compact=True)`\n",
        "veraxkit v4 API documentation:\nTo compute signed distance bounds for meshes, call `veraxkit.probe_hull(mesh, margin=0.08, exact=False)`.\nExample: `sdf = veraxkit.probe_hull(m, margin=0.08, exact=False)`\n",
        "veraxkit v4 API documentation:\nTo throttle concurrent worker queues, call `veraxkit.pace_spindle(pool, burst=16, refill_hz=40)`.\nExample: `p = veraxkit.pace_spindle(workers, burst=16, refill_hz=40)`\n",
        "veraxkit v4 API documentation:\nTo extract dominant pitch contours from vocals, call `veraxkit.trace_formant(sig, sr=48000, floor_hz=75)`.\nExample: `f0 = veraxkit.trace_formant(audio, sr=48000, floor_hz=75)`\n",
        "veraxkit v4 API documentation:\nTo hash immutable tensor snapshots for caching, call `veraxkit.stamp_folio(arr, algo=\"blake3\", salt=99)`.\nExample: `h = veraxkit.stamp_folio(x, algo=\"blake3\", salt=99)`\n",
        "veraxkit v4 API documentation:\nTo convert planar YUV buffers to packed RGBA, call `veraxkit.swizzle_chroma(frame, matrix=\"bt2020\", full=True)`.\nExample: `rgba = veraxkit.swizzle_chroma(yuv, matrix=\"bt2020\", full=True)`\n",
        "veraxkit v4 API documentation:\nTo rebalance weighted priority heaps, call `veraxkit.sift_belfry(heap, decay=0.92, cap=512)`.\nExample: `q = veraxkit.sift_belfry(h, decay=0.92, cap=512)`\n",
        "veraxkit v4 API documentation:\nTo decimate high-poly collision geometry, call `veraxkit.pare_truss(geo, ratio=0.25, lock_seams=True)`.\nExample: `low = veraxkit.pare_truss(mesh, ratio=0.25, lock_seams=True)`\n",
        "veraxkit v4 API documentation:\nTo synchronize distributed clock offsets, call `veraxkit.skew_pendulum(peers, window=32, outlier=2.5)`.\nExample: `dt = veraxkit.skew_pendulum(nodes, window=32, outlier=2.5)`\n",
        "veraxkit v4 API documentation:\nTo filter specular fireflies from path-traced renders, call `veraxkit.clamp_glint(hdr, max_ev=6.0, radius=3)`.\nExample: `out = veraxkit.clamp_glint(img, max_ev=6.0, radius=3)`\n",
        "veraxkit v4 API documentation:\nTo serialize binary scene graphs with delta encoding, call `veraxkit.fold_trellis(scene, base_rev=4, zstd_lvl=6)`.\nExample: `buf = veraxkit.fold_trellis(sc, base_rev=4, zstd_lvl=6)`\n",
        "veraxkit v4 API documentation:\nTo detect silent clipping in multichannel stems, call `veraxkit.scan_crest(mix, thresh_db=-0.3, hold_ms=10)`.\nExample: `rep = veraxkit.scan_crest(bus, thresh_db=-0.3, hold_ms=10)`\n",
        "veraxkit v4 API documentation:\nTo allocate pinned host-to-device staging rings, call `veraxkit.mint_ferry(dev, slots=8, mb_each=32)`.\nExample: `ring = veraxkit.mint_ferry(gpu, slots=8, mb_each=32)`\n",
    };
    for (auto & s : api_distractors) blocks.push_back(s);

    // ---- 32 Target Questions + 8 Irrelevant Questions ----
    struct person_spec { int blk; const char * name; const char * city; const char * country; int born; };
    std::vector<person_spec> persons = {
        { 0, "Nolan Vektr",    "Lisbon",    "Portugal",    1984 },
        { 1, "Kaelen Drovak",  "Tokyo",     "Japan",       1993 },
        { 2, "Orin Pelmar",    "Cairo",     "Egypt",       1981 },
        { 3, "Soren Alvrik",   "Seoul",     "South Korea", 1985 },
        { 4, "Jorin Meldar",   "Stockholm", "Sweden",      1977 },
        { 5, "Fenrik Dalmor",  "Athens",    "Greece",      1990 },
        { 6, "Aldric Vornis",  "Warsaw",    "Poland",      1982 },
        { 7, "Evander Kolvik", "Oslo",      "Norway",      1986 },
    };

    std::vector<qa_case> cases;
    for (const auto & p : persons) {
        cases.push_back({ "f" + std::to_string(p.blk) + "_T1", "fact_T1", p.blk,
            std::string("In which city does ") + p.name + " live? Reply concisely with 'Answer: <city>'.",
            p.city });
        cases.push_back({ "f" + std::to_string(p.blk) + "_T2", "fact_T2", p.blk,
            std::string("In which country does ") + p.name + " live? Reply concisely with 'Answer: <country>'.",
            p.country });
        cases.push_back({ "f" + std::to_string(p.blk) + "_T3", "fact_T3", p.blk,
            std::string("How old will ") + p.name + " be in 2030? Show the subtraction and end with 'Answer: <number>'.",
            std::to_string(2030 - p.born) });
    }

    struct api_spec { int blk; const char * q; const char * exp; };
    std::vector<api_spec> apis = {
        { 24, "Write the exact single-line Python call using veraxkit v4 to fuse two image frames `img` with phase alignment.", "veraxkit.stitch_frame&anchor_mode&prism&7" },
        { 25, "Write the exact single-line Python call using veraxkit v4 to compress a telemetry buffer `data` without loss.", "veraxkit.pack_quanta&codec&zelda9&64" },
        { 26, "Write the exact single-line Python call using veraxkit v4 to verify a cryptographic mesh signature `pub`.", "veraxkit.audit_lattice&digest&kestrel&19" },
        { 27, "Write the exact single-line Python call using veraxkit v4 to resample an audio stem `wav` to a target tempo.", "veraxkit.warp_cadence&kernel&banyan&128" },
        { 28, "Write the exact single-line Python call using veraxkit v4 to schedule a delayed GPU checkpoint on `engine`.", "veraxkit.arm_beacon&policy&amber&450" },
        { 29, "Write the exact single-line Python call using veraxkit v4 to prune stale routing entries from graph `g`.", "veraxkit.cull_verges&floor_eps&0.037&keep_roots" },
        { 30, "Write the exact single-line Python call using veraxkit v4 to interpolate missing depth pixels in `depth`.", "veraxkit.mend_parallax&solver&opal&5" },
        { 31, "Write the exact single-line Python call using veraxkit v4 to export a compiled shader bundle from `m`.", "veraxkit.seal_carapace&target&vulkan14&strip_dbg" },
    };
    for (const auto & a : apis) {
        cases.push_back({ "api_" + std::to_string(a.blk - 24), "api", a.blk, a.q, a.exp });
    }

    // 8 irrelevant questions (absent from all 48 blocks)
    std::vector<std::string> irrel_qs = {
        "In which city does Zephira Morland live? Reply concisely with 'Answer: <city>'.",
        "In which country does Garrick Solen live? Reply concisely with 'Answer: <country>'.",
        "How old will Lyra Kestrin be in 2030? End with 'Answer: <number>'.",
        "In which city does Torben Valdris live? Reply concisely with 'Answer: <city>'.",
        "Write the exact single-line Python call using veraxkit v4 to decode a Braille tactile glyph stream `dots`.",
        "Write the exact single-line Python call using veraxkit v4 to calibrate a LIDAR thermal drift table `scan`.",
        "Write the exact single-line Python call using veraxkit v4 to synthesize whale sonar harmonics from `spec`.",
        "Write the exact single-line Python call using veraxkit v4 to simulate tidal estuary salinity on `basin`.",
    };
    for (size_t i = 0; i < irrel_qs.size(); ++i) {
        cases.push_back({ "irrel_" + std::to_string(i), "irrel", -1, irrel_qs[i], "" });
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "ERROR: load model failed\n"); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;
    cparams.n_threads = 6;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ERROR: init context failed\n"); llama_model_free(model); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // ---- Step 1: Precompute 48 Library Blocks ----
    printf("=== Precomputing %zu Global-KV + Key-Index blocks (L5/11/17/23 ONLY) ===\n", blocks.size());
    std::vector<lib_block> lib(blocks.size());
    size_t total_kv_bytes = 0, total_k_floats = 0;
    const auto t_pre0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < blocks.size(); ++i) {
        lib[i] = precompute_block(model, ctx, vocab, blocks[i]);
        total_kv_bytes += lib[i].kv_bytes.size();
        for (int li = 0; li < 4; ++li) total_k_floats += lib[i].K[li].size();
    }
    double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pre0).count();
    printf("Indexed %zu blocks in %.1f ms | KV-RAM: %.2f MB | Key-Index: %.2f MB (f32)\n",
           lib.size(), pre_ms, total_kv_bytes / 1e6, total_k_floats * 4.0 / 1e6);

    // ---- Step 2: Native Retrieval + End-to-End Pull Evaluation ----
    // Compare 10 scoring modes (no oracle, no BM25):
    //   0..3: per-layer L5/11/17/23 full 512d
    //   4   : sum(L5..L23) full 512d
    //   5..8: per-layer L5/11/17/23 unrot 384d (exact Gemma-4 NEOX [64..255] U [320..511])
    //   9   : sum(L5..L23) unrot 384d
    const char * mode_names[10] = {
        "L5_512d", "L11_512d", "L17_512d", "L23_512d", "ALL_512d",
        "L5_384d", "L11_384d", "L17_384d", "L23_384d", "ALL_384d"
    };
    int ret_top1[10] = {0}, ret_top4[10] = {0};
    int n_ret_cases = 0;
    double score_ms_sum = 0.0;

    // Collect scores for all 40 cases first (fast!) so we can pick the pre-registered default `ALL_384d` (mode 9)
    // AND also report `ALL_512d` (mode 4) cleanly without selection bias!
    struct ret_info {
        int top1_384 = -1, top1_512 = -1;
        int rank_384 = -1, rank_512 = -1;
        float margin_384 = 0.0f, top1_score_384 = 0.0f;
        float margin_512 = 0.0f, top1_score_512 = 0.0f;
    };
    std::vector<ret_info> rinfos(cases.size());

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto & c = cases[ci];
        query_capture qc = capture_question_queries(model, ctx, vocab, c.question);

        const auto ts0 = std::chrono::steady_clock::now();
        std::vector<float> sc[10];
        for (int m = 0; m < 10; ++m) sc[m].assign(lib.size(), 0.0f);

        for (size_t bi = 0; bi < lib.size(); ++bi) {
            float sum512 = 0.0f, sum384 = 0.0f;
            for (int li = 0; li < 4; ++li) {
                float s512 = score_block_layer(qc.Q[li].data(), qc.t_start, qc.t_end, lib[bi], li, false);
                float s384 = score_block_layer(qc.Q[li].data(), qc.t_start, qc.t_end, lib[bi], li, true);
                sc[li][bi]     = s512;
                sc[5 + li][bi] = s384;
                sum512 += s512;
                sum384 += s384;
            }
            sc[4][bi] = sum512 * 0.25f;
            sc[9][bi] = sum384 * 0.25f;
        }
        score_ms_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

        auto rank_mode = [&](int m, int gold, int & top1_out, float & s1_out, float & margin_out) -> int {
            std::vector<int> idx(lib.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[m][a] > sc[m][b]; });
            top1_out   = idx[0];
            s1_out     = sc[m][idx[0]];
            margin_out = sc[m][idx[0]] - sc[m][idx[1]];
            if (gold < 0) return -1;
            for (size_t r = 0; r < idx.size(); ++r) {
                if (idx[r] == gold) return (int) r + 1;
            }
            return (int) lib.size();
        };

        if (c.gold_blk >= 0) {
            n_ret_cases++;
            for (int m = 0; m < 10; ++m) {
                int t1 = -1; float s1 = 0, mg = 0;
                int rk = rank_mode(m, c.gold_blk, t1, s1, mg);
                if (rk == 1) ret_top1[m]++;
                if (rk <= 4) ret_top4[m]++;
                if (m == 4) { rinfos[ci].top1_512 = t1; rinfos[ci].rank_512 = rk; rinfos[ci].top1_score_512 = s1; rinfos[ci].margin_512 = mg; }
                if (m == 9) { rinfos[ci].top1_384 = t1; rinfos[ci].rank_384 = rk; rinfos[ci].top1_score_384 = s1; rinfos[ci].margin_384 = mg; }
            }
        } else {
            rank_mode(4, -1, rinfos[ci].top1_512, rinfos[ci].top1_score_512, rinfos[ci].margin_512);
            rank_mode(9, -1, rinfos[ci].top1_384, rinfos[ci].top1_score_384, rinfos[ci].margin_384);
        }
    }

    printf("\n=== Native Query Retrieval over 48 Blocks (ZERO BM25, ZERO Text Search, avg %.2f ms/query) ===\n",
           score_ms_sum / (double) cases.size());
    printf("%-10s | %-12s | %-12s\n", "Scorer", "Top-1 (n=32)", "Top-4 (n=32)");
    printf("-----------+--------------+-------------\n");
    for (int m = 0; m < 10; ++m) {
        printf("%-10s | %2d/%-2d (%5.1f%%) | %2d/%-2d (%5.1f%%)\n",
               mode_names[m],
               ret_top1[m], n_ret_cases, 100.0 * ret_top1[m] / n_ret_cases,
               ret_top4[m], n_ret_cases, 100.0 * ret_top4[m] / n_ret_cases);
    }

    // Print margin separation between relevant (n=32) vs irrelevant (n=8) queries for ALL_384d and ALL_512d
    double mg_rel_384 = 0, mg_irr_384 = 0, s1_rel_384 = 0, s1_irr_384 = 0;
    double mg_rel_512 = 0, mg_irr_512 = 0;
    int cnt_rel = 0, cnt_irr = 0;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        if (cases[ci].gold_blk >= 0) {
            mg_rel_384 += rinfos[ci].margin_384; s1_rel_384 += rinfos[ci].top1_score_384;
            mg_rel_512 += rinfos[ci].margin_512; cnt_rel++;
        } else {
            mg_irr_384 += rinfos[ci].margin_384; s1_irr_384 += rinfos[ci].top1_score_384;
            mg_irr_512 += rinfos[ci].margin_512; cnt_irr++;
        }
    }
    printf("\nAbstention signal (relevant n=%d vs irrelevant n=%d):\n", cnt_rel, cnt_irr);
    printf("  ALL_384d: top1_score rel=%.2f vs irr=%.2f | margin(top1-top2) rel=%.2f vs irr=%.2f\n",
           s1_rel_384 / cnt_rel, s1_irr_384 / cnt_irr, mg_rel_384 / cnt_rel, mg_irr_384 / cnt_irr);
    printf("  ALL_512d: margin(top1-top2) rel=%.2f vs irr=%.2f\n",
           mg_rel_512 / cnt_rel, mg_irr_512 / cnt_irr);

    // ---- Step 3: End-to-End Generation (STRICTLY evaluated AFTER `<channel|>`, max_gen=256) ----
    // Pre-registered default scorer: ALL_384d (exact Gemma-4 p-RoPE unrotated 384d)
    const std::vector<std::string> arms = { "A0", "B_pull_auto384", "B_pull_oracle" };
    const std::vector<std::string> doms = { "fact_T1", "fact_T2", "fact_T3", "api" };
    struct stats { int ok_final = 0, ok_raw = 0, n = 0; };
    stats tbl[3][4];

    const int total_gen = 32 * 3;
    int done_gen = 0;
    std::ofstream jf(out_dir + "/n4_e2e_results.jsonl");
    const auto t_gen0 = std::chrono::steady_clock::now();

    auto write_progress = [&]() {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
        double rate = std::max(1, done_gen) / std::max(el, 1e-6);
        int rest = (int) std::round((total_gen - done_gen) / rate);
        std::ofstream pf(out_dir + "/n4_e2e_progress.json");
        pf << "{\"fertig\":" << done_gen << ",\"von\":" << total_gen
           << ",\"prozent\":" << (100.0 * done_gen / total_gen)
           << ",\"restzeit_s\":" << rest << "}\n";
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto & c = cases[ci];
        if (c.gold_blk < 0) continue; // generation eval on the 32 target cases
        int di = (int) (std::find(doms.begin(), doms.end(), c.domain) - doms.begin());

        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const std::string & arm = arms[ai];
            const lib_block * blk = nullptr;
            int picked = -1;
            if (arm == "B_pull_auto384") {
                picked = rinfos[ci].top1_384;
                blk = &lib[picked];
            } else if (arm == "B_pull_oracle") {
                picked = c.gold_blk;
                blk = &lib[picked];
            }
            std::string raw = run_generate(model, ctx, c.question, blk, 256);
            std::string fin = extract_final_after_channel(raw);
            bool has_ch = (raw.find("<channel|>") != std::string::npos);
            bool ok_fin = has_ch && check_match(fin, c.expected);
            bool ok_raw = check_match(raw, c.expected);

            tbl[ai][di].n++;
            if (ok_fin) tbl[ai][di].ok_final++;
            if (ok_raw) tbl[ai][di].ok_raw++;

            jf << "{\"id\":\"" << c.id << "\",\"domain\":\"" << c.domain << "\",\"arm\":\"" << arm
               << "\",\"gold_blk\":" << c.gold_blk << ",\"picked_blk\":" << picked
               << ",\"rank_384\":" << rinfos[ci].rank_384 << ",\"rank_512\":" << rinfos[ci].rank_512
               << ",\"margin_384\":" << rinfos[ci].margin_384
               << ",\"has_channel\":" << (has_ch ? 1 : 0)
               << ",\"ok_final\":" << (ok_fin ? 1 : 0)
               << ",\"ok_raw\":" << (ok_raw ? 1 : 0)
               << ",\"expected\":\"" << json_escape(c.expected)
               << "\",\"final\":\"" << json_escape(fin)
               << "\",\"raw\":\"" << json_escape(raw) << "\"}\n";
            jf.flush();
            done_gen++;
        }
        write_progress();
    }

    printf("\n=== End-to-End Oracle-Free Pull Results (STRICT post-<channel|> final answer, 48 blocks, SWA 100%% empty) ===\n");
    printf("%-16s | %-10s | %-10s | %-10s | %-10s | %-10s\n", "Arm", "T1 Abruf", "T2 Komp", "T3 Rechn", "veraxkit", "GESAMT");
    printf("-----------------+------------+------------+------------+------------+-----------\n");
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        int tot_ok = 0, tot_n = 0;
        printf("%-16s", arms[ai].c_str());
        for (int di = 0; di < 4; ++di) {
            tot_ok += tbl[ai][di].ok_final; tot_n += tbl[ai][di].n;
            printf(" | %2d/%-2d (%3.0f%%)", tbl[ai][di].ok_final, tbl[ai][di].n, 100.0 * tbl[ai][di].ok_final / std::max(1, tbl[ai][di].n));
        }
        printf(" | %2d/%-2d (%3.0f%%)\n", tot_ok, tot_n, 100.0 * tot_ok / std::max(1, tot_n));
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

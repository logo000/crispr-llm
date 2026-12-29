// [MEMBRAN v2 N4] Native Global-KV-Pull Experiment on Bolt E4B (Gemma-4 ISWA: global layers L5/11/17/23, shared to L41).
//
// Tests whether Bolt E4B reads, composes, and computes over precomputed Global-KV blocks injected EXCLUSIVELY
// into `kv_base` (L5/11/17/23) while `kv_swa` (all local layers) stays 100% EMPTY and ZERO knowledge text is
// present in the prompt!
//
// Paired arms:
//   A0        : Baseline without knowledge (proves zero prior knowledge)
//   A_prompt  : Upper bound with knowledge text directly in prompt
//   B_kv_raw  : Global-KV Pull (kv_base only, kv_swa cleared), raw block
//   B_kv_epic : Global-KV Pull (kv_base only, kv_swa cleared), EPIC sink-fix (first n_sink tokens removed from kv_base)
//   B_swap    : Control: wrong/swapped Global-KV block injected (must drop to baseline)
//   G         : Bit-identity check after clearing memory (must be max|dlogit| == 0.0)

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct kv_blob {
    std::vector<uint8_t> bytes;
    int32_t              n_tokens_total = 0; // next free pos after this block
    int32_t              n_tokens_kept  = 0;
    double               capture_ms     = 0.0;
};

struct qa_case {
    std::string id;
    std::string domain;   // "fact_T1", "fact_T2", "fact_T3", "api"
    int         block_idx;
    int         swap_idx;
    std::string question;
    std::string expected; // exact case-insensitive substring required (or pipe-separated ALL required tokens for API)
};

static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0, bool output_last) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    if (output_last && n_tokens > 0) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
}

static kv_blob precompute_kvbase(
        llama_context * ctx,
        const llama_vocab * vocab,
        const std::string & text,
        bool epic_sink_fix) {
    kv_blob blob;
    const auto t0 = std::chrono::steady_clock::now();

    llama_memory_clear(llama_get_memory(ctx), true);

    std::string full = epic_sink_fix ? ("### Context\n" + text) : text;
    std::vector<llama_token> toks = common_tokenize(vocab, full, true, true);
    int32_t n_sink = 0;
    if (epic_sink_fix) {
        std::vector<llama_token> pfx = common_tokenize(vocab, "### Context\n", true, true);
        n_sink = (int32_t) pfx.size();
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    batch_set_tokens(batch, toks.data(), (int32_t) toks.size(), 0, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "ERROR: precompute_kvbase decode failed\n");
        llama_batch_ext_free(batch);
        return blob;
    }
    llama_batch_ext_free(batch);

    if (epic_sink_fix && n_sink > 0 && n_sink < (int32_t) toks.size()) {
        llama_membran_kvbase_seq_rm(ctx, 0, 0, n_sink);
    }

    const size_t sz = llama_membran_kvbase_get_size(ctx, 0);
    blob.bytes.resize(sz);
    const size_t written = llama_membran_kvbase_get_data(ctx, blob.bytes.data(), sz, 0);
    blob.bytes.resize(written);
    blob.n_tokens_total = (int32_t) toks.size();
    blob.n_tokens_kept  = (int32_t) toks.size() - n_sink;

    const auto t1 = std::chrono::steady_clock::now();
    blob.capture_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return blob;
}

static std::string run_answer(
        llama_model * model,
        llama_context * ctx,
        const std::string & prompt,
        bool add_bos,
        const kv_blob * injected_kv,
        int max_gen,
        double * inject_us_out,
        std::vector<float> * first_logits_out) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_memory_clear(llama_get_memory(ctx), true);

    llama_pos pos0 = 0;
    if (injected_kv && !injected_kv->bytes.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t rd = llama_membran_kvbase_set_data(ctx, injected_kv->bytes.data(), injected_kv->bytes.size(), 0);
        llama_membran_kvswa_clear(ctx, true); // GUARANTEE: SWA cache is 100% empty!
        const auto t1 = std::chrono::steady_clock::now();
        if (inject_us_out) {
            *inject_us_out = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        if (rd == 0) {
            fprintf(stderr, "ERROR: kvbase_set_data failed\n");
            return "<INJECT_ERR>";
        }
        pos0 = injected_kv->n_tokens_total;
    }

    std::vector<llama_token> ptoks = common_tokenize(vocab, prompt, add_bos, true);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    batch_set_tokens(batch, ptoks.data(), (int32_t) ptoks.size(), pos0, true);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "ERROR: prompt decode failed\n");
        llama_batch_ext_free(batch);
        return "<DECODE_ERR>";
    }

    auto argmax = [&](const float * lg) -> llama_token {
        int best = 0;
        float best_v = lg[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (lg[i] > best_v) {
                best_v = lg[i];
                best = i;
            }
        }
        return (llama_token) best;
    };

    const float * lg0 = llama_get_logits_ith(ctx, -1);
    if (first_logits_out) {
        first_logits_out->assign(lg0, lg0 + n_vocab);
    }

    std::string answer;
    llama_token tok = argmax(lg0);
    llama_pos cur_pos = pos0 + (llama_pos) ptoks.size();

    for (int step = 0; step < max_gen; ++step) {
        if (llama_vocab_is_eog(vocab, tok)) break;
        std::string piece = common_token_to_piece(ctx, tok);
        answer += piece;
        if (answer.find("<turn|>") != std::string::npos) break;
        if (step + 1 >= max_gen) break;

        batch_set_tokens(batch, &tok, 1, cur_pos++, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) break;
        const float * lg = llama_get_logits_ith(ctx, -1);
        tok = argmax(lg);
    }

    llama_batch_ext_free(batch);
    return answer;
}

static std::string to_lower(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static bool check_match(const std::string & answer, const std::string & expected) {
    std::string low = to_lower(answer);
    // Support '&'-separated required substrings (e.g. for API calls: "stitch_frame&anchor_mode&prism&7")
    size_t start = 0;
    while (start <= expected.size()) {
        size_t sep = expected.find('&', start);
        std::string part = (sep == std::string::npos) ? expected.substr(start) : expected.substr(start, sep - start);
        if (!part.empty() && low.find(to_lower(part)) == std::string::npos) {
            return false;
        }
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

static std::string fmt_prompt(const std::string & user_msg) {
    return "<|turn>user\n" + user_msg + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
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

    // ---- Dataset: 8 fictional 4-person blocks (T1/T2/T3) + 8 invented veraxkit API blocks ----
    std::vector<std::string> blocks = {
        // 0..7: 4 fictional people per block (1 target + 3 distractors)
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

        // 8..15: 8 completely invented veraxkit API documentation blocks (0% pretraining prior!)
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
        int sw = (p.blk + 1) % 8;
        cases.push_back({ "f" + std::to_string(p.blk) + "_T1", "fact_T1", p.blk, sw,
            std::string("Answer in one short sentence ending with 'Answer: <value>'.\nQuestion: In which city does ") + p.name + " live?",
            p.city });
        cases.push_back({ "f" + std::to_string(p.blk) + "_T2", "fact_T2", p.blk, sw,
            std::string("Answer in one short sentence ending with 'Answer: <value>'.\nQuestion: In which country does ") + p.name + " live?",
            p.country });
        cases.push_back({ "f" + std::to_string(p.blk) + "_T3", "fact_T3", p.blk, sw,
            std::string("Answer in one short sentence showing the subtraction, ending with 'Answer: <number>'.\nQuestion: How old will ") + p.name + " be in 2030?",
            std::to_string(2030 - p.born) });
    }

    struct api_spec { int blk; const char * q; const char * exp; };
    std::vector<api_spec> apis = {
        {  8, "Write the exact single-line Python call using veraxkit v4 to fuse two image frames `img` with phase alignment.", "veraxkit.stitch_frame&anchor_mode&prism&7" },
        {  9, "Write the exact single-line Python call using veraxkit v4 to compress a telemetry buffer `data` without loss.", "veraxkit.pack_quanta&codec&zelda9&64" },
        { 10, "Write the exact single-line Python call using veraxkit v4 to verify a cryptographic mesh signature `pub`.", "veraxkit.audit_lattice&digest&kestrel&19" },
        { 11, "Write the exact single-line Python call using veraxkit v4 to resample an audio stem `wav` to a target tempo.", "veraxkit.warp_cadence&kernel&banyan&128" },
        { 12, "Write the exact single-line Python call using veraxkit v4 to schedule a delayed GPU checkpoint on `engine`.", "veraxkit.arm_beacon&policy&amber&450" },
        { 13, "Write the exact single-line Python call using veraxkit v4 to prune stale routing entries from graph `g`.", "veraxkit.cull_verges&floor_eps&0.037&keep_roots" },
        { 14, "Write the exact single-line Python call using veraxkit v4 to interpolate missing depth pixels in `depth`.", "veraxkit.mend_parallax&solver&opal&5" },
        { 15, "Write the exact single-line Python call using veraxkit v4 to export a compiled shader bundle from `m`.", "veraxkit.seal_carapace&target&vulkan14&strip_dbg" },
    };
    for (const auto & a : apis) {
        int sw = 8 + ((a.blk - 8 + 1) % 8);
        cases.push_back({ "api_" + std::to_string(a.blk - 8), "api", a.blk, sw, a.q, a.exp });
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

    // Bit-identity reference before any KV-Pull
    std::vector<float> lg_ref, lg_after;
    (void) run_answer(model, ctx, fmt_prompt(cases[0].question), true, nullptr, 1, nullptr, &lg_ref);

    // Precompute all Global-KV blobs (raw + epic)
    printf("=== Precomputing %zu Global-KV blocks (L5/11/17/23 ONLY) ===\n", blocks.size());
    std::vector<kv_blob> blobs_raw(blocks.size()), blobs_epic(blocks.size());
    double kb_per_tok_sum = 0.0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        blobs_raw[i]  = precompute_kvbase(ctx, vocab, blocks[i], false);
        blobs_epic[i] = precompute_kvbase(ctx, vocab, blocks[i], true);
        double kb_tok = (double) blobs_raw[i].bytes.size() / 1024.0 / std::max(1, blobs_raw[i].n_tokens_kept);
        kb_per_tok_sum += kb_tok;
    }
    printf("Avg Global-KV blob size: %.2f KB/token (example blk0: %zu bytes for %d tokens, capture %.1f ms)\n",
           kb_per_tok_sum / (double) blocks.size(), blobs_raw[0].bytes.size(), blobs_raw[0].n_tokens_kept, blobs_raw[0].capture_ms);

    // Run paired evaluation across all 5 arms
    const std::vector<std::string> arms = { "A0", "A_prompt", "B_kv_raw", "B_kv_epic", "B_swap" };
    const int total = (int) (cases.size() * arms.size());
    int done = 0;
    double inject_us_sum = 0.0;
    int inject_cnt = 0;

    std::ofstream jf(out_dir + "/n4_results.jsonl");
    const auto t_start = std::chrono::steady_clock::now();

    auto write_progress = [&]() {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        double rate = std::max(1, done) / std::max(el, 1e-6);
        int rest = (int) std::round((total - done) / rate);
        std::ofstream pf(out_dir + "/n4_progress.json");
        pf << "{\"fertig\":" << done << ",\"von\":" << total
           << ",\"prozent\":" << (100.0 * done / total)
           << ",\"restzeit_s\":" << rest << "}\n";
    };

    struct stats { int ok = 0, n = 0; };
    std::vector<std::string> domains = { "fact_T1", "fact_T2", "fact_T3", "api" };
    stats tbl[5][4]; // [arm][domain]

    for (const auto & c : cases) {
        int dom_i = (int) (std::find(domains.begin(), domains.end(), c.domain) - domains.begin());
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const std::string & arm = arms[ai];
            std::string ans;
            double inj_us = 0.0;
            if (arm == "A0") {
                ans = run_answer(model, ctx, fmt_prompt(c.question), true, nullptr, 96, nullptr, nullptr);
            } else if (arm == "A_prompt") {
                ans = run_answer(model, ctx, fmt_prompt(blocks[c.block_idx] + "\n" + c.question), true, nullptr, 96, nullptr, nullptr);
            } else if (arm == "B_kv_raw") {
                ans = run_answer(model, ctx, fmt_prompt(c.question), false, &blobs_raw[c.block_idx], 96, &inj_us, nullptr);
                inject_us_sum += inj_us; inject_cnt++;
            } else if (arm == "B_kv_epic") {
                ans = run_answer(model, ctx, fmt_prompt(c.question), true, &blobs_epic[c.block_idx], 96, &inj_us, nullptr);
                inject_us_sum += inj_us; inject_cnt++;
            } else if (arm == "B_swap") {
                ans = run_answer(model, ctx, fmt_prompt(c.question), true, &blobs_epic[c.swap_idx], 96, &inj_us, nullptr);
                inject_us_sum += inj_us; inject_cnt++;
            }
            bool ok = check_match(ans, c.expected);
            tbl[ai][dom_i].n++;
            if (ok) tbl[ai][dom_i].ok++;

            jf << "{\"id\":\"" << c.id << "\",\"domain\":\"" << c.domain << "\",\"arm\":\"" << arm
               << "\",\"expected\":\"" << json_escape(c.expected)
               << "\",\"ok\":" << (ok ? 1 : 0)
               << ",\"inject_us\":" << inj_us
               << ",\"answer\":\"" << json_escape(ans) << "\"}\n";
            jf.flush();
            done++;
        }
        write_progress();
    }

    // Bit-identity control G after all KV-Pulls
    (void) run_answer(model, ctx, fmt_prompt(cases[0].question), true, nullptr, 1, nullptr, &lg_after);
    float max_dG = 0.0f;
    for (size_t i = 0; i < lg_ref.size(); ++i) {
        max_dG = std::max(max_dG, std::fabs(lg_ref[i] - lg_after[i]));
    }

    printf("\n=== N4 Global-KV-Pull Results (Bolt E4B UD-Q8_K_XL, SWA 100%% empty on B_*) ===\n");
    printf("Control G (bit-identity after clear): max|dlogit| = %.3e\n", max_dG);
    printf("Avg Global-KV inject latency: %.1f us (%.2f KB/token)\n\n",
           inject_cnt > 0 ? inject_us_sum / inject_cnt : 0.0, kb_per_tok_sum / (double) blocks.size());
    printf("%-12s | %-10s | %-10s | %-10s | %-10s | %-10s\n", "Arm", "T1 Abruf", "T2 Komp", "T3 Rechn", "veraxkit", "GESAMT");
    printf("-------------+------------+------------+------------+------------+-----------\n");
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        int tot_ok = 0, tot_n = 0;
        printf("%-12s", arms[ai].c_str());
        for (int di = 0; di < 4; ++di) {
            tot_ok += tbl[ai][di].ok; tot_n += tbl[ai][di].n;
            printf(" | %2d/%-2d (%3.0f%%)", tbl[ai][di].ok, tbl[ai][di].n, 100.0 * tbl[ai][di].ok / std::max(1, tbl[ai][di].n));
        }
        printf(" | %2d/%-2d (%3.0f%%)\n", tot_ok, tot_n, 100.0 * tot_ok / std::max(1, tot_n));
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return (max_dG == 0.0f) ? 0 : 2;
}

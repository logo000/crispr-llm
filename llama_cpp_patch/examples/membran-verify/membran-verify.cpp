// [MEMBRAN v2] Automated Engine Verification:
//   1. Bit-identity: upstream (no membran) vs read-only snet vs zero-write snet (crossing prune_shared L16->L38)
//   2. Bit-identity + Sanity: native capture of l_out (L16, L23, L38) and global Q/K/V (L5, L11, L17, L23)
//   3. Speed & latency benchmark: tok/s without vs with active snet (and host readout µs/token)
//   4. Optional DFlash verification (if --draft <dflash.gguf> is passed)

#include "common.h"
#include "llama.h"
#include "speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct run_result {
    std::vector<llama_token> tokens;
    std::vector<float>       first_logits; // full vocab logits right after prefill
    std::vector<float>       last_logits;  // full vocab logits at last decode step
    double                   decode_ms = 0.0;
    double                   snet_us_avg = 0.0;
    int                      n_gen = 0;
};

static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t n_tokens, llama_pos pos_0) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
}

static run_result run_greedy(
        llama_model * model,
        llama_context * ctx,
        const std::vector<llama_token> & prompt_tokens,
        int n_gen,
        bool measure_snet) {
    run_result out;
    llama_memory_clear(llama_get_memory(ctx), true);

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    batch_set_tokens(batch, prompt_tokens.data(), (int32_t) prompt_tokens.size(), 0);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "ERROR: prefill decode failed\n");
        llama_batch_ext_free(batch);
        return out;
    }

    const float * lg0 = llama_get_logits_ith(ctx, -1);
    out.first_logits.assign(lg0, lg0 + n_vocab);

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

    llama_token tok = argmax(lg0);
    out.tokens.push_back(tok);

    double snet_us_sum = 0.0;
    const auto t0 = std::chrono::steady_clock::now();

    for (int step = 1; step < n_gen; ++step) {
        batch_set_tokens(batch, &tok, 1, (llama_pos) (prompt_tokens.size() + step - 1));
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "ERROR: decode step %d failed\n", step);
            break;
        }
        if (measure_snet) {
            snet_us_sum += llama_membran_snet_last_us(model);
        }
        const float * lg = llama_get_logits_ith(ctx, -1);
        tok = argmax(lg);
        out.tokens.push_back(tok);
        if (step + 1 == n_gen) {
            out.last_logits.assign(lg, lg + n_vocab);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    llama_batch_ext_free(batch);

    out.decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.n_gen = (int) out.tokens.size();
    out.snet_us_avg = (n_gen > 1) ? (snet_us_sum / (double) (n_gen - 1)) : 0.0;
    return out;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return -1.0f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d) || std::isinf(d)) return 1e30f;
        if (d > mx) mx = d;
    }
    return mx;
}

static bool check_finite_and_norm(const char * name, const float * ptr, const int64_t ne[4]) {
    if (!ptr) {
        printf("  [FAIL] %s: nullptr!\n", name);
        return false;
    }
    int64_t n = ne[0] * std::max<int64_t>(1, ne[1]) * std::max<int64_t>(1, ne[2]) * std::max<int64_t>(1, ne[3]);
    double sum2 = 0.0;
    int bad = 0;
    for (int64_t i = 0; i < n; ++i) {
        float v = ptr[i];
        if (!std::isfinite(v)) bad++;
        else sum2 += (double) v * (double) v;
    }
    double rms = std::sqrt(sum2 / std::max<int64_t>(1, n));
    printf("  [%s] %s shape=[%lld,%lld,%lld,%lld] n=%lld rms=%.4f bad=%d\n",
           (bad == 0 && rms > 0.0) ? "OK" : "FAIL",
           name, (long long) ne[0], (long long) ne[1], (long long) ne[2], (long long) ne[3],
           (long long) n, rms, bad);
    return bad == 0 && rms > 0.0;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string snet_path;
    std::string mside_closed_path;
    int n_gen = 32;
    int n_gpu_layers = 999;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--snet") == 0 && i + 1 < argc) snet_path = argv[++i];
        else if (strcmp(argv[i], "--mside-closed") == 0 && i + 1 < argc) mside_closed_path = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) n_gpu_layers = atoi(argv[++i]);
    }
    if (model_path.empty()) {
        fprintf(stderr, "Usage: %s -m <model.gguf> [-n 32] [-ngl 999]\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "ERROR: failed to load model %s\n", model_path.c_str());
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;
    cparams.n_threads = 6;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "ERROR: failed to init context\n");
        llama_model_free(model);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string prompt =
        "<|turn>user\nWrite a short Python function that computes the Fibonacci sequence up to n.<turn|>\n"
        "<|turn>model\n<|thought>\n<thought|>";
    std::vector<llama_token> tokens = common_tokenize(vocab, prompt, true, true);
    printf("=== MEMBRAN v2 Engine Verification ===\n");
    printf("Model: %s\n", model_path.c_str());
    printf("Prompt tokens: %zu, n_gen: %d, n_layer: %d, n_embd: %d\n",
           tokens.size(), n_gen, llama_model_n_layer(model), llama_model_n_embd(model));

    // Warmup
    (void) run_greedy(model, ctx, tokens, 4, false);

    // 1. Baseline (no membran)
    llama_membran_clear(model);
    run_result r_base = run_greedy(model, ctx, tokens, n_gen, false);
    double tps_base = (r_base.n_gen - 1) / (r_base.decode_ms / 1000.0);
    printf("\n[1] Baseline (upstream untouched): %.1f tok/s (%.1f ms for %d tok)\n",
           tps_base, r_base.decode_ms, r_base.n_gen - 1);

    // 2. Read-only null snet at L16 (K=128, M=5)
    bool ok_all = true;
    llama_membran_snet_init_null(model, 16, 16, 128, 5, false);
    run_result r_snet_ro = run_greedy(model, ctx, tokens, n_gen, true);
    float d0_ro = max_abs_diff(r_base.first_logits, r_snet_ro.first_logits);
    float d1_ro = max_abs_diff(r_base.last_logits,  r_snet_ro.last_logits);
    bool tok_ro = (r_base.tokens == r_snet_ro.tokens);
    double tps_ro = (r_snet_ro.n_gen - 1) / (r_snet_ro.decode_ms / 1000.0);
    printf("[2] snet read-only (L16, K=128, M=5): max|dlogit| prefill=%.3e last=%.3e tok_eq=%d | %.1f tok/s | readout=%.1f us/tok\n",
           d0_ro, d1_ro, (int) tok_ro, tps_ro, r_snet_ro.snet_us_avg);
    if (d0_ro != 0.0f || d1_ro != 0.0f || !tok_ro) ok_all = false;

    int64_t sne[4] = {0,0,0,0};
    const float * sdec = llama_membran_snet_get_decisions(model, sne);
    printf("    snet decisions ptr=%p shape=[%lld,%lld] dec[0]=%.4f\n",
           (const void *) sdec, (long long) sne[0], (long long) sne[1], sdec ? sdec[0] : -999.0f);
    if (!sdec || sne[0] != 5) ok_all = false;

    // 3. Zero-init write snet crossing prune_shared (read L16 -> write L38)
    llama_membran_snet_init_null(model, 16, 38, 128, 5, true);
    run_result r_snet_zw = run_greedy(model, ctx, tokens, n_gen, true);
    float d0_zw = max_abs_diff(r_base.first_logits, r_snet_zw.first_logits);
    float d1_zw = max_abs_diff(r_base.last_logits,  r_snet_zw.last_logits);
    bool tok_zw = (r_base.tokens == r_snet_zw.tokens);
    double tps_zw = (r_snet_zw.n_gen - 1) / (r_snet_zw.decode_ms / 1000.0);
    printf("[3] snet zero-write (L16->L38, crosses prune_shared): max|dlogit| prefill=%.3e last=%.3e tok_eq=%d | %.1f tok/s | readout=%.1f us/tok\n",
           d0_zw, d1_zw, (int) tok_zw, tps_zw, r_snet_zw.snet_us_avg);
    if (d0_zw != 0.0f || d1_zw != 0.0f || !tok_zw) ok_all = false;

    // 3b. Multi-layer mside zero-write ungated (L16, L23, L30, L38, rank=32)
    const int32_t mside_layers[] = { 16, 23, 30, 38 };
    llama_membran_mside_init_null(model, 16, mside_layers, 4, 32, 128, 5, false, true);
    run_result r_ms_ug = run_greedy(model, ctx, tokens, n_gen, true);
    float d0_mu = max_abs_diff(r_base.first_logits, r_ms_ug.first_logits);
    float d1_mu = max_abs_diff(r_base.last_logits,  r_ms_ug.last_logits);
    bool tok_mu = (r_base.tokens == r_ms_ug.tokens);
    double tps_mu = (r_ms_ug.n_gen - 1) / (r_ms_ug.decode_ms / 1000.0);
    printf("[3b] mside zero-write ungated (L16,23,30,38, r=32): max|dlogit| prefill=%.3e last=%.3e tok_eq=%d | %.1f tok/s\n",
           d0_mu, d1_mu, (int) tok_mu, tps_mu);
    if (d0_mu != 0.0f || d1_mu != 0.0f || !tok_mu) ok_all = false;

    // 3c. Multi-layer mside zero-write snet-gated (read L16 -> L16, L23, L30, L38, crosses prune_shared)
    llama_membran_mside_init_null(model, 16, mside_layers, 4, 32, 128, 5, true, true);
    run_result r_ms_g = run_greedy(model, ctx, tokens, n_gen, true);
    float d0_mg = max_abs_diff(r_base.first_logits, r_ms_g.first_logits);
    float d1_mg = max_abs_diff(r_base.last_logits,  r_ms_g.last_logits);
    bool tok_mg = (r_base.tokens == r_ms_g.tokens);
    double tps_mg = (r_ms_g.n_gen - 1) / (r_ms_g.decode_ms / 1000.0);
    printf("[3c] mside zero-write snet-gated (L16->L16,23,30,38, r=32): max|dlogit| prefill=%.3e last=%.3e tok_eq=%d | %.1f tok/s\n",
           d0_mg, d1_mg, (int) tok_mg, tps_mg);
    if (d0_mg != 0.0f || d1_mg != 0.0f || !tok_mg) ok_all = false;

    // 4a. Native Capture test (keep_all_rows=false -> MUST be 0.000e+00 bit-identical to baseline!)
    llama_membran_clear(model);
    const int32_t lout_layers[] = { 16, 23, 38 };
    const int32_t qkv_layers[]  = { 5, 11, 17, 23 };
    llama_membran_capture_set(model, lout_layers, 3, qkv_layers, 4, false);

    run_result r_cap_ro = run_greedy(model, ctx, tokens, 4, false);
    float d0_cap_ro = max_abs_diff(r_base.first_logits, r_cap_ro.first_logits);
    printf("\n[4a] Native Capture (keep_all_rows=false): max|dlogit| prefill=%.3e\n", d0_cap_ro);
    if (d0_cap_ro != 0.0f) ok_all = false;

    int64_t ne[4];
    for (int il : lout_layers) {
        char buf[64];
        snprintf(buf, sizeof(buf), "l_out@L%d", il);
        if (!check_finite_and_norm(buf, llama_membran_capture_get_lout(model, il, ne), ne)) ok_all = false;
    }
    for (int il : qkv_layers) {
        char buf[64];
        snprintf(buf, sizeof(buf), "Q_global@L%d", il);
        if (!check_finite_and_norm(buf, llama_membran_capture_get_q(model, il, ne), ne)) ok_all = false;
        snprintf(buf, sizeof(buf), "K_global@L%d", il);
        if (!check_finite_and_norm(buf, llama_membran_capture_get_k(model, il, ne), ne)) ok_all = false;
        snprintf(buf, sizeof(buf), "V_global@L%d", il);
        if (!check_finite_and_norm(buf, llama_membran_capture_get_v(model, il, ne), ne)) ok_all = false;
    }

    // 4b. Native Capture full-prefill test (keep_all_rows=true -> verify all prompt tokens captured on L38 & L5..23)
    llama_membran_capture_set(model, lout_layers, 3, qkv_layers, 4, true);
    llama_memory_clear(llama_get_memory(ctx), true);
    {
        llama_batch_ext * pbatch = llama_batch_ext_init(ctx);
        batch_set_tokens(pbatch, tokens.data(), (int32_t) tokens.size(), 0);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, pbatch) != 0) ok_all = false;
        llama_batch_ext_free(pbatch);
    }
    printf("\n[4b] Native Capture full-prefill (keep_all_rows=true, expect %zu rows on L38 & L5..23):\n", tokens.size());
    const float * l38_all = llama_membran_capture_get_lout(model, 38, ne);
    if (!check_finite_and_norm("prefill l_out@L38", l38_all, ne) || ne[1] != (int64_t) tokens.size()) ok_all = false;
    const float * k23_all = llama_membran_capture_get_k(model, 23, ne);
    if (!check_finite_and_norm("prefill K_global@L23", k23_all, ne) || ne[2] != (int64_t) tokens.size()) ok_all = false;
    const float * v23_all = llama_membran_capture_get_v(model, 23, ne);
    if (!check_finite_and_norm("prefill V_global@L23", v23_all, ne) || ne[2] != (int64_t) tokens.size()) ok_all = false;

    // 5. Optional GGUF snet load test
    if (!snet_path.empty()) {
        llama_membran_clear(model);
        if (!llama_membran_snet_load(model, snet_path.c_str())) {
            printf("\n[5a] FAIL: failed to load snet GGUF '%s'\n", snet_path.c_str());
            ok_all = false;
        } else {
            run_result r_gguf = run_greedy(model, ctx, tokens, n_gen, true);
            float d0_g = max_abs_diff(r_base.first_logits, r_gguf.first_logits);
            float d1_g = max_abs_diff(r_base.last_logits,  r_gguf.last_logits);
            bool tok_g = (r_base.tokens == r_gguf.tokens);
            double tps_g = (r_gguf.n_gen - 1) / (r_gguf.decode_ms / 1000.0);
            printf("\n[5a] GGUF snet '%s': max|dlogit| prefill=%.3e last=%.3e tok_eq=%d | %.1f tok/s | readout=%.1f us/tok\n",
                   snet_path.c_str(), d0_g, d1_g, (int) tok_g, tps_g, r_gguf.snet_us_avg);
            if (d0_g != 0.0f || d1_g != 0.0f || !tok_g) ok_all = false;
        }
    }

    // 5b. Optional non-zero mside GGUF with closed snet gate (must be 0.000e+00 when gated, non-zero when ungated!)
    if (!mside_closed_path.empty()) {
        llama_membran_clear(model);
        if (!llama_membran_snet_load(model, mside_closed_path.c_str())) {
            printf("\n[5b] FAIL: failed to load mside GGUF '%s'\n", mside_closed_path.c_str());
            ok_all = false;
        } else {
            run_result r_closed = run_greedy(model, ctx, tokens, n_gen, true);
            float d0_cl = max_abs_diff(r_base.first_logits, r_closed.first_logits);
            float d1_cl = max_abs_diff(r_base.last_logits,  r_closed.last_logits);
            bool tok_cl = (r_base.tokens == r_closed.tokens);
            double tps_cl = (r_closed.n_gen - 1) / (r_closed.decode_ms / 1000.0);
            printf("\n[5b] GGUF mside NON-ZERO weights, CLOSED gate '%s': max|dlogit| prefill=%.3e last=%.3e tok_eq=%d | %.1f tok/s\n",
                   mside_closed_path.c_str(), d0_cl, d1_cl, (int) tok_cl, tps_cl);
            if (d0_cl != 0.0f || d1_cl != 0.0f || !tok_cl) ok_all = false;

            // Now bypass gate (gated=false) to prove the weights actually fire when open!
            llama_membran_mside_set_enabled(model, true, 1.0f, false);
            run_result r_open = run_greedy(model, ctx, tokens, 4, true);
            float d0_op = max_abs_diff(r_base.first_logits, r_open.first_logits);
            printf("[5c] Same NON-ZERO mside with OPEN (ungated) pass: max|dlogit| prefill=%.3e (expect > 1e-3)\n", d0_op);
            if (d0_op <= 1e-3f) ok_all = false;
        }
    }

    // 6. Return to clean baseline (graph reuse invalidation check)
    llama_membran_clear(model);
    run_result r_after = run_greedy(model, ctx, tokens, n_gen, false);
    float d0_af = max_abs_diff(r_base.first_logits, r_after.first_logits);
    float d1_af = max_abs_diff(r_base.last_logits,  r_after.last_logits);
    bool tok_af = (r_base.tokens == r_after.tokens);
    printf("\n[5] Return to clean baseline after clear(): max|dlogit| prefill=%.3e last=%.3e tok_eq=%d\n",
           d0_af, d1_af, (int) tok_af);
    if (d0_af != 0.0f || d1_af != 0.0f || !tok_af) ok_all = false;

    printf("\nGenerated preview: ");
    for (auto t : r_base.tokens) {
        printf("%s", common_token_to_piece(ctx, t).c_str());
    }
    printf("\n\n=== VERDICT: %s ===\n", ok_all ? "PASS" : "FAIL");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok_all ? 0 : 2;
}

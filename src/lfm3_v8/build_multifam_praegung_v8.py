"""Build Multifamilien-Praegung v8:
  1) Reuses ALL THREE certified organs 100% UNCHANGED (0 training, 0 Host-Edits, 0 new weights):
       - POS_L23 v2 (7a8a46ad)
       - NEG_L23 v7 (3f9dbd69, K=7 spectral-hygiene anchors)
       - TC-Guard v7 (384f5a77, 1-vector post-</think> <tool_call> suppress guard)
  2) Compiles `praegung_dual_v8_run_bin` against frozen raum_takt/libllama.so.1 (9264d751) with the exact
     Forensik-174 (d9af15) Structure-Rewrite-Cooldown CD=250t ONLY on uncommented structure headers
     (`for..in..:`, `while..:`, `def..:`, `input(`, `sys.stdin`) with continuous line-scan after draft_step.
  3) Reuses/copies the 100%-blind, 0-overlap `holdout5_fresh8/split_audit_h5.json` from v7 (never executed in v7).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

SCRIPT = Path(__file__).resolve()
HERE = SCRIPT.parent
BASE = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_port14 import LIB, OUT as PORT
from build_raum_takt import OUT as TAKT
from praegung_e767fc import LLAMA_FROZEN, LFM3_ORIG
from raum_auswahl import raw, require

V2_DIR = BASE / 'data/lfm3_multifam_praegung_v2'
V7_DIR = BASE / 'data/lfm3_multifam_praegung_v7'
OUT = BASE / 'data/lfm3_multifam_praegung_v8'

DUAL_V8_CPP = OUT / 'praegung_dual_v8_driver.cpp'
DUAL_V8_BIN = OUT / 'praegung_dual_v8_run_bin'

POS_V2_BIN = V2_DIR / 'pos_multifam_v2_l23.bin'
POS_V2_EXPECTED_SHA = '7a8a46adf71e4902b44c503535d7daf905d20f24c7bad1138dedde1a2586cd6d'
NEG_V7_BIN = V7_DIR / 'neg_multifam_v7_l23.bin'
NEG_V7_EXPECTED_SHA = '3f9dbd69c7218cb6e0056c688c402c80433e1c59fc0688337eaf5d0edc33f9f0'
TC_GUARD_V7_BIN = V7_DIR / 'tc_guard_v7_l23.bin'
TC_GUARD_V7_EXPECTED_SHA = '384f5a77b2127389dd41539c38a88f4a1f6d121ce500e31565480932d7a31dfb'


def dual_v8_driver_source() -> str:
    return r'''// Native B=8 LFM3-1.7B BF16 Dual-Organ v8 driver (frozen raum_takt/libllama.so.1, 0 Host-Edits):
//   - mode="paired": pairwise-symmetric compacting (8->6->4->2->1) for 100% same-batch 0-ULP A/B evaluation
//   - mode="solo"  : productive zero-padding solo compacting (8->7->6->5->4->3->2->1, padding==0 ALWAYS!)
//   - Forensik-174 Structure-Rewrite-Cooldown CD=250t (uncommented for/while..:/def..:/input/sys.stdin) + v7 fixes + AVX2 speed
#include <cmath>
#include <cstring>
#include <iomanip>
#include <random>
#include <sstream>
#include <unordered_map>
extern "C" void raum_before(unsigned);
extern "C" unsigned raum_after(int *);
#define PORT14_TEST
#include "lfm3_port14.cpp"

namespace raw {
#include "praegung_dual_v8_native.hpp"

struct FastGuard {
    std::unordered_map<uint64_t, Tokens> buckets;
    FastGuard() {
        buckets.max_load_factor(0.7f);
        buckets.reserve(24576);
    }

    static inline uint64_t hash_gram32(const int32_t *p) {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < N; ++i) {
            uint64_t x = uint64_t(uint32_t(p[i])) * 0xbf58476d1ce4e5b9ULL;
            h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h ^ (h >> 33);
    }

    int feed(const Tokens &v) {
        const int n = int(v.size());
        if (n < N) return 0;
        const int32_t *cur = v.data() + (n - N);
        const uint64_t h = hash_gram32(cur);
        auto &seen = buckets[h];
        int match_cnt = 0;
        int match_pos_hits = -1;
        for (auto it = seen.rbegin(); it != seen.rend(); ++it) {
            const int prev_end = *it;
            if (std::memcmp(v.data() + (prev_end - N), cur, size_t(N) * sizeof(int32_t)) != 0) continue;
            const int d = n - prev_end;
            if (3 * d <= n && d >= N && std::equal(v.end() - 3 * d, v.end() - d, v.end() - 2 * d)) {
                return d;
            }
            ++match_cnt;
            if (match_cnt == HITS - 1) match_pos_hits = prev_end;
        }
        seen.push_back(n);
        if (match_cnt >= HITS - 1 && match_pos_hits >= 0 && (n - match_pos_hits + N <= WINDOW)) return -N;
        return 0;
    }
};

struct SlotV8 {
    int task = -1;
    Tokens prompt, output;
    FastGuard guard;
    int pad = 0;
};

static std::string hex_digest(const Digest &d) {
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (unsigned char b : d) os << std::setw(2) << int(b);
    return os.str();
}

static std::vector<std::string> build_vocab_piece_cache(const llama_vocab *vocab) {
    std::vector<std::string> cache(static_cast<size_t>(V));
    char buf[256];
    for (int t = 0; t < V; ++t) {
        int n = llama_token_to_piece(vocab, llama_token(t), buf, sizeof(buf), 0, true);
        if (n <= 0) continue;
        if (n <= int(sizeof(buf))) {
            cache[size_t(t)].assign(buf, size_t(n));
        } else {
            cache[size_t(t)].resize(size_t(n));
            llama_token_to_piece(vocab, llama_token(t), cache[size_t(t)].data(), n, 0, true);
        }
    }
    return cache;
}

static inline int fast_argmax_finite_scalar(const float * __restrict__ p, int n) {
    float best_v = -std::numeric_limits<float>::infinity();
    int best_i = 0;
    uint32_t bad = 0;
    for (int i = 0; i < n; ++i) {
        const float v = p[i];
        uint32_t u;
        std::memcpy(&u, &v, sizeof(u));
        bad |= ((u & 0x7F800000u) == 0x7F800000u);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    return bad ? -1 : best_i;
}

static inline int fast_argmax_finite_avx2(const float * __restrict__ p, int n) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i step16 = _mm256_set1_epi32(16);
    __m256i bad_acc = _mm256_setzero_si256();

    __m256 max0 = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256 max1 = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256i idx0 = _mm256_setzero_si256();
    __m256i idx1 = _mm256_setzero_si256();
    __m256i cur0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    __m256i cur1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);

    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(p + i);
        __m256 v1 = _mm256_loadu_ps(p + i + 8);
        __m256i b0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v0), exp_mask), exp_mask);
        __m256i b1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v1), exp_mask), exp_mask);
        bad_acc = _mm256_or_si256(bad_acc, _mm256_or_si256(b0, b1));

        __m256 c0 = _mm256_cmp_ps(v0, max0, _CMP_GT_OQ);
        __m256 c1 = _mm256_cmp_ps(v1, max1, _CMP_GT_OQ);
        max0 = _mm256_blendv_ps(max0, v0, c0);
        max1 = _mm256_blendv_ps(max1, v1, c1);
        idx0 = _mm256_blendv_epi8(idx0, cur0, _mm256_castps_si256(c0));
        idx1 = _mm256_blendv_epi8(idx1, cur1, _mm256_castps_si256(c1));

        cur0 = _mm256_add_epi32(cur0, step16);
        cur1 = _mm256_add_epi32(cur1, step16);
    }

    if (!_mm256_testz_si256(bad_acc, bad_acc)) return -1;

    alignas(32) float vals[16];
    alignas(32) int32_t idxs[16];
    _mm256_store_ps(vals, max0);
    _mm256_store_ps(vals + 8, max1);
    _mm256_store_si256(reinterpret_cast<__m256i*>(idxs), idx0);
    _mm256_store_si256(reinterpret_cast<__m256i*>(idxs + 8), idx1);

    float best_v = -std::numeric_limits<float>::infinity();
    int best_i = 0;
    for (int k = 0; k < 16; ++k) {
        if (vals[k] > best_v || (vals[k] == best_v && idxs[k] < best_i)) {
            best_v = vals[k]; best_i = idxs[k];
        }
    }
    for (; i < n; ++i) {
        const float v = p[i];
        uint32_t u;
        std::memcpy(&u, &v, sizeof(u));
        if ((u & 0x7F800000u) == 0x7F800000u) return -1;
        if (v > best_v) { best_v = v; best_i = i; }
    }
    return best_i;
}

static void run_v8_unit_tests() {
    // 1) NEW v8 Structure-Rewrite-Cooldown header unit tests (Forensik d9af15)
    check(!LiveDualPraegungV8Organ::is_uncommented_struct_header("    # for k in range(1, M):"), "commented for rejected");
    check(!LiveDualPraegungV8Organ::is_uncommented_struct_header("    # def solve():"), "commented def rejected");
    check(!LiveDualPraegungV8Organ::is_uncommented_struct_header("    # n = int(input())"), "commented input rejected");
    check(!LiveDualPraegungV8Organ::is_uncommented_struct_header("    print(\"Possible\")"), "print NOT a struct header");
    check(!LiveDualPraegungV8Organ::is_uncommented_struct_header("    if freq[1] > 1:"), "if NOT a struct header");
    check(!LiveDualPraegungV8Organ::is_uncommented_struct_header("    exit(0)"), "exit NOT a struct header");
    check(!LiveDualPraegungV8Organ::is_uncommented_struct_header("    for each vertex in tree we check"), "prose for..in rejected");
    check(LiveDualPraegungV8Organ::is_uncommented_struct_header("    for k in range(1, M):"), "for..in..: accepted");
    check(LiveDualPraegungV8Organ::is_uncommented_struct_header("    for k in range(1, M):  # loop"), "for..in..: with inline comment accepted");
    check(LiveDualPraegungV8Organ::is_uncommented_struct_header("    while q:"), "while..: accepted");
    check(LiveDualPraegungV8Organ::is_uncommented_struct_header("def solve():"), "def..: accepted");
    check(LiveDualPraegungV8Organ::is_uncommented_struct_header("    n = int(input())"), "input( accepted");
    check(LiveDualPraegungV8Organ::is_uncommented_struct_header("    data = sys.stdin.read().split()"), "sys.stdin accepted");

    // 2) Continuous scan AFTER draft_step >= 0 + CD=250t cooldown lifecycle
    {
        LiveDualPraegungV8Organ org;
        org.neg_draft_min_step = 100;
        org.neg_post_draft_margin = 400;
        org.neg_rewrite_cooldown = 250;
        org.reset_slot_router();
        org.slot_decode_step[0] = 120;
        org.observe_emitted_token(0, 1, "n = int(input())\n");
        org.observe_emitted_token(0, 2, "for i in range(n):\n");
        org.observe_emitted_token(0, 3, "    print(i)\n");
        check(org.slot_draft_step[0] == 120 && org.slot_last_rewrite_step[0] == 120, "initial draft + rewrite step");
        check(!org.is_in_rewrite_cooldown(0, 600), "outside cooldown at 600");
        // New uncommented rewrite AFTER draft_step >= 0!
        org.slot_decode_step[0] = 700;
        org.observe_emitted_token(0, 4, "    for k in range(1, M):\n");
        check(org.slot_last_rewrite_step[0] == 700, "continuous scan updated last_rewrite_step to 700");
        check(org.is_in_rewrite_cooldown(0, 700) && org.is_in_rewrite_cooldown(0, 949), "cooldown active [700, 950)");
        check(!org.is_in_rewrite_cooldown(0, 950), "cooldown expires at 950");
        // Commented rewrite must NOT refresh cooldown!
        org.slot_decode_step[0] = 960;
        org.observe_emitted_token(0, 5, "    # for k in range(1, M):\n");
        check(org.slot_last_rewrite_step[0] == 700 && !org.is_in_rewrite_cooldown(0, 960), "commented rewrite ignored");
    }

    // 3) Coherent draft + line-start lock + ramp [1.00, 1.25, 1.45] + AVX2 bit-exact + FastGuard
    {
        uint32_t b = 0;
        LiveDualPraegungV8Organ::scan_strict_draft_line("    print(ans)", b);
        check((b & 0x4u) == 0, "print before bit0 ignored");
        LiveDualPraegungV8Organ::scan_strict_draft_line("n = int(input())", b);
        LiveDualPraegungV8Organ::scan_strict_draft_line("    print(\"YES\")", b);
        check((b & 0x4u) == 0, "single YES sentinel");
        LiveDualPraegungV8Organ::scan_strict_draft_line("    print(\"NO\")", b);
        check((b & 0x4u) != 0, "YES+NO pair after bit0 sets bit2");
    }
    {
        LiveDualPraegungV8Organ org;
        org.reset_slot_router();
        org.observe_emitted_token(0, 1, "ok.\n\n   ");
        check(!org.slot_line_has_non_ws[0], "ws-only line start");
        org.observe_emitted_token(0, 2, "#");
        check(org.slot_line_has_non_ws[0], "'#' locks line");
        check(std::fabs(org.ramp_for_fire_index(0) - 1.00f) < 1e-6f &&
              std::fabs(org.ramp_for_fire_index(1) - 1.25f) < 1e-6f &&
              std::fabs(org.ramp_for_fire_index(2) - 1.45f) < 1e-6f, "ramp tiers");
    }
    {
        std::mt19937 rng(20261224);
        std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
        std::vector<float> v(1027);
        for (float &x : v) x = dist(rng);
        v[500] = 30.0f; v[777] = 30.0f;
        check(fast_argmax_finite_avx2(v.data(), int(v.size())) == 500, "avx2 argmax tie");
        check(fast_argmax_finite_avx2(v.data(), int(v.size())) == fast_argmax_finite_scalar(v.data(), int(v.size())), "avx2 matches scalar");
        v[123] = std::numeric_limits<float>::quiet_NaN();
        check(fast_argmax_finite_avx2(v.data(), int(v.size())) == -1, "avx2 NaN");
    }
    {
        auto cmp = [](const Tokens &seq) {
            Guard ref; FastGuard fg; Tokens cur;
            for (int32_t t : seq) {
                cur.push_back(t);
                check(ref.feed(cur) == fg.feed(cur), "FastGuard mismatch");
            }
        };
        Tokens s1; for (int i = 0; i < 100; ++i) s1.push_back(i % 1); cmp(s1);
        Tokens s2; for (int i = 0; i < 1000; ++i) s2.push_back(i % 333); cmp(s2);
    }
}

void run(llama_model *model, const std::vector<TaskInput> &tasks,
         const std::string &pos_path, unsigned pos_mask,
         const std::string &neg_path, unsigned neg_mask,
         const std::string &tc_guard_path,
         int64_t draft_min_step, int64_t post_draft_margin, int64_t rewrite_cooldown,
         uint64_t warmup_hits, float ramp_f1, float ramp_f2, float ramp_f3,
         bool solo_mode, const std::string &dir, bool cpu) {
    auto vocab = llama_model_get_vocab(model);
    check(tasks.size() == B && llama_vocab_n_tokens(vocab) == V, "inputs must have B=8 tasks");
    const auto vocab_pieces = build_vocab_piece_cache(vocab);
    BatchHelper b(512, B);
    LiveDualPraegungV8Organ cap;
    cap.out_dir = dir;
    cap.pos_slot_mask = pos_mask;
    cap.neg_slot_mask = neg_mask;
    cap.neg_draft_min_step = draft_min_step;
    cap.neg_post_draft_margin = post_draft_margin;
    cap.neg_rewrite_cooldown = rewrite_cooldown;
    cap.neg_warmup_hits = warmup_hits;
    cap.neg_ramp_f1 = ramp_f1;
    cap.neg_ramp_f2 = ramp_f2;
    cap.neg_ramp_f3 = ramp_f3;
    cap.neg_force_open_cpu_test = (cpu && draft_min_step == 0);
    cap.load_pos_organ_v2(pos_path);
    cap.load_neg_organ_v8(neg_path, !cpu);
    cap.load_tc_guard_v7(tc_guard_path);
    cap.port = true;

    for (int s = 0; s < B; ++s) {
        const auto &pr = tasks[s].prompt;
        cap.slot_prompt_has_tool_schema[s] =
            (pr.find("<tools>") != std::string::npos || pr.find("<tool_call>") != std::string::npos);
    }

    auto cp = llama_context_default_params();
    int capacity = cpu ? 1024 : C;
    cp.n_ctx = B * capacity;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = B;
    cp.n_outputs_max = 32;
    cp.n_threads = cpu ? 6 : 1;
    cp.n_threads_batch = cpu ? 6 : 8;
    cp.embeddings = false;
    cp.offload_kqv = !cpu;
    cp.swa_full = true;
    cp.kv_unified = false;
    cp.flash_attn_type = cpu ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.cb_eval = LiveDualPraegungV8Organ::hook;
    cp.cb_eval_user_data = &cap;

    llama_context *ctx = nullptr;
    auto open = [&](int n, int size) {
        if (ctx) llama_free(ctx);
        capacity = size;
        cp.n_ctx = n * size;
        cp.n_seq_max = n;
        ctx = llama_init_from_model(model, cp);
        check(ctx && llama_n_ctx_seq(ctx) == uint32_t(capacity), "context");
    };
    open(B, capacity);
    VramTracker vram;
    int64_t step_counter = 0;

    auto decode = [&](bool need_sync_check) {
        cap.begin_step(b.b.n_tokens);
        check(!llama_decode(ctx, b.b), "decode");
        if (need_sync_check) llama_synchronize(ctx);
        if (!cap.prefill && cap.first && cap.pos_loaded) {
            check(cap.pos_hits == 1 && cap.pos_next_hits == 1, "missing Step-0 pos hook");
        }
        if (!cap.prefill && !cap.first && cap.need_neg_hook_this_step) {
            check(cap.neg_hits == 1, "missing decode neg hook");
        }
        if (!cpu && (need_sync_check || (step_counter & 63) == 0)) {
            vram.sample();
            check(vram.peak_gib() > 0 && vram.peak_gib() < 15.3, "memory");
        }
    };

    auto begin = Clock::now();
    std::array<SlotV8, B> initial;
    std::array<Bytes, B> saved;
    std::vector<std::string> slot_ids;
    cap.prefill = true;
    for (int s = 0; s < B; ++s) {
        slot_ids.push_back(tasks[s].id);
        auto &sl = initial[s];
        sl.task = s;
        sl.prompt = tokenize_strict(vocab, tasks[s].prompt);
        int n = int(sl.prompt.size());
        check(n >= 4 && n < capacity && sl.prompt[0] == 124894 && sl.prompt[1] == 124899 &&
              sl.prompt[n - 2] == 124901 && sl.prompt.back() == 124902, "prompt header/footer");
        if (cpu) { sl.prompt.resize(5); n = 5; }
        for (int i = 0; i < n - 1; i += 512) {
            b.clear();
            for (int j = i; j < std::min(i + 512, n - 1); ++j) b.add(sl.prompt[j], j, s, false);
            decode(true);
        }
    }
    cap.prefill = false;
    for (int s = 0; s < B; ++s) saved[s] = snap_strict(ctx, s);
    double prefill = duration<double>(Clock::now() - begin).count();

    auto start = Clock::now(), last = start;
    const std::string mode = solo_mode ? "solo_v8" : "dual_v8";
    cap.active = true;
    if (capacity != C && !cpu) open(B, C);
    auto slots = initial;
    for (int s = 0; s < B; ++s) {
        restore_strict(ctx, s, saved[s]);
        check(snap_strict(ctx, s) == saved[s], "cache restore");
    }
    int done = 0, confirmed = 0, padding = 0;
    int active_pairs = B / 2;
    int active_solo = B;
    bool single_tail = false;
    std::array<uint64_t, B + 1> batch_hist{};

    auto compact_drop_solo = [&](int phys_s) {
        auto mem = llama_get_memory(ctx);
        check(phys_s >= 0 && phys_s < active_solo, "compact_drop_solo bounds");
        llama_memory_seq_rm(mem, phys_s, -1, -1);
        const int last_p = active_solo - 1;
        if (phys_s != last_p) {
            llama_memory_seq_cp(mem, last_p, phys_s, -1, -1);
            llama_memory_seq_rm(mem, last_p, -1, -1);
            slots[phys_s] = std::move(slots[last_p]);
        }
        slots[last_p] = SlotV8{};
        --active_solo;
    };

    auto compact_drop_pair = [&](int p) {
        auto mem = llama_get_memory(ctx);
        const int P = active_pairs;
        check(p >= 0 && p < P && slots[p].task < 0 && slots[p + P].task < 0, "compact_drop_pair bounds");
        llama_memory_seq_rm(mem, p, -1, -1);
        llama_memory_seq_rm(mem, p + P, -1, -1);
        const int last = P - 1;
        if (p != last) {
            if (slots[last].task >= 0) llama_memory_seq_cp(mem, last, p, -1, -1);
            llama_memory_seq_rm(mem, last, -1, -1);
            slots[p] = std::move(slots[last]);
            if (slots[last + P].task >= 0) llama_memory_seq_cp(mem, last + P, p + P, -1, -1);
            llama_memory_seq_rm(mem, last + P, -1, -1);
            slots[p + P] = std::move(slots[last + P]);
        }
        for (int q = 0; q < P - 1; ++q) {
            const int src = P + q, dst = (P - 1) + q;
            if (slots[src].task >= 0) llama_memory_seq_cp(mem, src, dst, -1, -1);
            llama_memory_seq_rm(mem, src, -1, -1);
            slots[dst] = std::move(slots[src]);
        }
        slots[2 * P - 2] = SlotV8{};
        slots[2 * P - 1] = SlotV8{};
        --active_pairs;
    };

    auto progress = [&](bool final) {
        double elapsed = duration<double>(Clock::now() - start).count();
        std::cout << std::setprecision(12)
                  << "{\"mode\":\"" << mode << "\",\"progress\":" << done
                  << ",\"confirmed\":" << confirmed << ",\"padding\":" << padding
                  << ",\"steps\":" << step_counter
                  << ",\"prefill_s\":" << prefill << ",\"elapsed_s\":" << elapsed
                  << ",\"peak_gib\":" << vram.peak_gib()
                  << ",\"tok_s\":" << confirmed / (elapsed + prefill)
                  << ",\"batch_hist\":[";
        for (int k = 1; k <= B; ++k) std::cout << batch_hist[k] << (k < B ? "," : "");
        std::cout << "],\"finished\":" << (final ? "true" : "false") << "}" << std::endl;
        last = Clock::now();
    };
    struct Pending { SlotV8 sl; Bytes state; };
    std::vector<Pending> pending;

    auto step = [&](int n_batch, bool first, int resumed_slot = -1) {
        cap.first = first;
        cap.mask = 0;
        cap.slot_to_out_row.fill(-1);
        cap.row_to_slot.fill(-1);
        check(n_batch > 0 && n_batch <= B, "empty batch");
        int active_cnt = 0;
        unsigned phys_active = 0u;
        b.clear();
        for (int s = 0; s < n_batch; ++s) {
            auto &sl = slots[s];
            if (sl.task >= 0) {
                const int logical_s = (resumed_slot >= 0) ? resumed_slot : sl.task;
                cap.mask |= (1 << logical_s);
                phys_active |= (1u << s);
                cap.row_to_slot[active_cnt] = logical_s;
                cap.slot_to_out_row[logical_s] = s;
                b.add(first ? sl.prompt.back() : sl.output.back(),
                      int(sl.prompt.size() + sl.output.size() - 1), s, true);
                ++active_cnt;
            } else {
                check(!solo_mode, "padding occurred in solo zero-padding mode!");
                if (sl.pad >= capacity) {
                    check(llama_memory_seq_rm(llama_get_memory(ctx), s, -1, -1), "padding reset");
                    sl.pad = 0;
                }
                b.add(llama_vocab_bos(vocab), sl.pad++, s, false);
                ++padding;
            }
        }
        check(active_cnt > 0, "no active slots");
        cap.active_out_count = active_cnt;
        batch_hist[n_batch]++;
        cap.prepare_decode_step();
        const unsigned idle = (!solo_mode && n_batch == B) ? (255u ^ phys_active) : 0u;
        raum_before(idle);
        decode(first);
        if (idle) raum_before(0);
        ++step_counter;

        if (first) {
            cap.verify();
            cap.dump_first_probe(mode);
            if (cap.pos_loaded) {
                std::ofstream jf(dir + "pos_step0.json");
                jf.exceptions(std::ios::badbit | std::ios::failbit);
                jf << "{\n  \"layer\":" << cap.pos_layer << ",\"M\":" << cap.pos_M
                   << ",\"floor\":" << std::setprecision(12) << cap.pos_floor
                   << ",\"pos_slot_mask\":" << cap.pos_slot_mask
                   << ",\"step0_writes\":" << cap.pos_step0_writes << ",\"slots\":[\n";
                for (int s = 0; s < B; ++s) {
                    Digest h_in = digest(cap.pos_in.data() + size_t(s) * D_HOST, D_HOST * 4);
                    Digest h_out = digest(cap.pos_out.data() + size_t(s) * D_HOST, D_HOST * 4);
                    jf << "    {\"slot\":" << s << ",\"id\":\"" << json_escape(tasks[s].id)
                       << "\",\"pos_enabled\":" << ((cap.pos_slot_mask & (1u << s)) ? "true" : "false")
                       << ",\"prompt_tokens\":" << initial[s].prompt.size()
                       << ",\"c\":" << std::setprecision(14) << cap.pos_c[s]
                       << ",\"fired\":" << (cap.pos_fired[s] ? "true" : "false")
                       << ",\"act\":" << cap.pos_act[s]
                       << ",\"rel_delta\":" << cap.pos_rel[s]
                       << ",\"in_sha256\":\"" << hex_digest(h_in)
                       << "\",\"out_sha256\":\"" << hex_digest(h_out) << "\"}"
                       << (s + 1 < B ? ",\n" : "\n");
                }
                jf << "  ]\n}\n";
                jf.flush();
            }
        }

        const float *logits[B]{};
        int winners[B]{};
        for (int s = 0; s < n_batch; ++s) if (slots[s].task >= 0) {
            logits[s] = llama_get_logits_ith(ctx, s);
            check(logits[s], "logits");
        }
        #pragma omp parallel for schedule(static) num_threads(4) if (active_cnt >= 4)
        for (int s = 0; s < n_batch; ++s) if (logits[s]) {
            winners[s] = fast_argmax_finite_avx2(logits[s], V);
        }

        int finished_phys[B];
        int n_finished = 0;
        for (int s = 0; s < n_batch; ++s) if (logits[s]) {
            auto &sl = slots[s];
            const int logical_s = (resumed_slot >= 0) ? resumed_slot : sl.task;
            const int w = winners[s];
            check(w >= 0, "nonfinite logits");
            sl.output.push_back(w);
            cap.observe_emitted_token(logical_s, w, vocab_pieces[size_t(w)]);
            ++confirmed;
            if (cpu) continue;
            const bool eos = llama_vocab_is_eog(vocab, w);
            const int loop = eos ? 0 : sl.guard.feed(sl.output);
            if (!eos && !loop) {
                if (sl.prompt.size() + sl.output.size() < size_t(capacity)) continue;
                check(resumed_slot < 0, "native context before EOS");
                pending.push_back({std::move(sl), snap_strict(ctx, s)});
                finished_phys[n_finished++] = s;
            } else {
                std::cout << "{\"id\":\"" << json_escape(tasks[logical_s].id)
                          << "\",\"mode\":\"" << mode << "\",\"slot\":" << logical_s
                          << ",\"stop\":\"" << (eos ? "eos" : loop > 0 ? "tandem" : "ngram")
                          << "\",\"repeat_period\":" << std::max(0, loop)
                          << ",\"prompt_tokens\":";
                ids(std::cout, sl.prompt);
                std::cout << ",\"gen_tokens\":";
                ids(std::cout, sl.output);
                std::cout << ",\"text\":\"" << json_escape(detok(vocab, sl.output)) << "\"}" << std::endl;
                ++done;
                finished_phys[n_finished++] = s;
                progress(false);
            }
            if (!solo_mode) {
                const int next_pad = b.b.pos[s] + 1;
                sl = SlotV8{};
                sl.pad = next_pad;
            }
        }
        if (resumed_slot >= 0) {
            if (n_finished > 0) slots[0] = SlotV8{};
        } else if (!cpu) {
            if (solo_mode) {
                for (int i = n_finished - 1; i >= 0; --i) compact_drop_solo(finished_phys[i]);
            } else if (single_tail) {
                if (slots[0].task < 0) {
                    llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1);
                    active_pairs = 0; single_tail = false;
                }
            } else {
                for (int p = active_pairs - 1; p >= 0; --p) {
                    if (slots[p].task < 0 && slots[p + active_pairs].task < 0) compact_drop_pair(p);
                }
                if (active_pairs == 1) {
                    auto mem = llama_get_memory(ctx);
                    if (slots[0].task < 0 && slots[1].task >= 0) {
                        llama_memory_seq_rm(mem, 0, -1, -1);
                        llama_memory_seq_cp(mem, 1, 0, -1, -1);
                        llama_memory_seq_rm(mem, 1, -1, -1);
                        slots[0] = std::move(slots[1]); slots[1] = SlotV8{}; single_tail = true;
                    } else if (slots[1].task < 0 && slots[0].task >= 0) {
                        llama_memory_seq_rm(mem, 1, -1, -1); slots[1] = SlotV8{}; single_tail = true;
                    }
                }
            }
        }
        if (first || ((step_counter & 15) == 0 && Clock::now() - last >= seconds(4))) progress(false);
    };

    if (solo_mode) {
        step(active_solo, true);
        if (cpu) {
            step(active_solo, false);
            compact_drop_solo(3); // 8 -> 7
            step(active_solo, false);
            compact_drop_solo(0); // 7 -> 6
            step(active_solo, false);
        } else {
            while (active_solo > 0) step(active_solo, false);
        }
    } else {
        step(2 * active_pairs, true);
        if (cpu) {
            step(2 * active_pairs, false);
            slots[0] = SlotV8{}; slots[4] = SlotV8{};
            compact_drop_pair(0); // 8 -> 6
            step(2 * active_pairs, false);
            const int np = b.b.pos[0] + 1;
            slots[0] = SlotV8{}; slots[0].pad = np;
            step(2 * active_pairs, false);
        } else {
            while (active_pairs > 0) step(single_tail ? 1 : 2 * active_pairs, false);
        }
    }
    if (!cpu && !pending.empty()) {
        open(1, llama_model_n_ctx_train(model));
        for (auto &p_item : pending) {
            const int orig_slot = p_item.sl.task;
            slots[0] = std::move(p_item.sl);
            restore_strict(ctx, 0, p_item.state);
            check(snap_strict(ctx, 0) == p_item.state, "resume");
            while (slots[0].task >= 0) step(1, false, orig_slot);
        }
    }
    if (!cpu) {
        vram.sample();
        check(vram.peak_gib() > 0 && vram.peak_gib() < 15.3, "memory");
    }
    if (cap.neg_loaded) cap.dump_neg_stats(dir + "neg_stats.json", slot_ids);
    progress(true);
    llama_free(ctx);
}
} // namespace raw

int main(int argc, char **argv) try {
    raw::self_test();
    raw::run_v8_unit_tests();

    raw::check(argc == 18,
        "usage: praegung_dual_v8_run_bin <model> <prompts.tsv> <pos_v2.bin|none> <pos_mask_hex> "
        "<neg_v7.bin|none> <neg_mask_hex> <tc_guard_v7.bin|none> <draft_min_step> <post_draft_margin> "
        "<rewrite_cooldown> <warmup_hits> <ramp_f1> <ramp_f2> <ramp_f3> <paired|solo> <dest_dir> <protocol-test|cuda>");
    const unsigned pos_mask = static_cast<unsigned>(std::stoul(argv[4], nullptr, 0));
    const unsigned neg_mask = static_cast<unsigned>(std::stoul(argv[6], nullptr, 0));
    const int64_t draft_min_step = std::stoll(argv[8]);
    const int64_t post_draft_margin = std::stoll(argv[9]);
    const int64_t rewrite_cooldown = std::stoll(argv[10]);
    const uint64_t warmup_hits = std::stoull(argv[11]);
    const float ramp_f1 = std::stof(argv[12]);
    const float ramp_f2 = std::stof(argv[13]);
    const float ramp_f3 = std::stof(argv[14]);
    const bool solo = std::string(argv[15]) == "solo";
    raw::check(solo || std::string(argv[15]) == "paired", "mode must be paired or solo");
    const bool cpu = std::string(argv[17]) == "protocol-test";
    raw::check(cpu || std::string(argv[17]) == "cuda", "device");
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    raw::check(cpu || llama_supports_gpu_offload(), "GPU required");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = cpu ? 0 : -1;
    auto model = llama_model_load_from_file(argv[1], mp);
    raw::check(model, "host");
    std::cout.exceptions(std::ios::failbit | std::ios::badbit);
    raw::run(model, load_tasks_tsv(argv[2]), std::string(argv[3]), pos_mask,
             std::string(argv[5]), neg_mask, std::string(argv[7]), draft_min_step,
             post_draft_margin, rewrite_cooldown, warmup_hits, ramp_f1, ramp_f2, ramp_f3, solo,
             std::string(argv[16]) + "/", cpu);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
'''


def build_all_v8() -> dict[str, Any]:
    print("LFM3 GPU-only: Dieser alte Startweg ist gesperrt. Kein CPU-Fallback.", file=__import__("sys").stderr)
    raise SystemExit(78)
    t0 = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    require(LLAMA_FROZEN.exists() and POS_V2_BIN.exists() and NEG_V7_BIN.exists() and TC_GUARD_V7_BIN.exists(),
            'frozen libllama or pos_v2/neg_v7/tc_guard_v7 missing')
    require(raw.sha(POS_V2_BIN) == POS_V2_EXPECTED_SHA, 'pos_v2 sha mismatch')
    require(raw.sha(NEG_V7_BIN) == NEG_V7_EXPECTED_SHA, 'neg_v7 sha mismatch')
    require(raw.sha(TC_GUARD_V7_BIN) == TC_GUARD_V7_EXPECTED_SHA, 'tc_guard_v7 sha mismatch')

    # Copy the 100%-blind, never-run holdout5_fresh8 split audit from v7
    v7_h5 = V7_DIR / 'holdout5_fresh8/split_audit_h5.json'
    require(v7_h5.exists(), 'v7 split_audit_h5.json missing')
    (OUT / 'holdout5_fresh8').mkdir(parents=True, exist_ok=True)
    v8_h5 = OUT / 'holdout5_fresh8/split_audit_h5.json'
    shutil.copy2(v7_h5, v8_h5)

    DUAL_V8_CPP.write_text(dual_v8_driver_source(), encoding='utf-8')
    subprocess.run([
        'g++', '-O3', '-march=native', '-ffp-contract=off', '-fopenmp', '-std=c++17',
        '-Wall', '-Wextra', '-Wno-deprecated-declarations',
        '-I' + str(HERE), '-I' + str(PORT), '-Iengine/include', '-Iengine/ggml/include',
        str(DUAL_V8_CPP),
        '-L' + str(LIB), '-Wl,-rpath,' + str(TAKT) + ':' + str(LIB), '-Wl,--no-as-needed',
        str(LLAMA_FROZEN), '-lggml', '-lggml-base', '-ldl', '-lcrypto', '-lcudart',
        '-o', str(DUAL_V8_BIN),
    ], cwd=BASE, check=True)
    res = {
        'seconds': round(time.monotonic() - t0, 3),
        'frozen_libllama_sha256': raw.sha(LLAMA_FROZEN),
        'engine_lfm3_untouched_sha256': raw.sha(LFM3_ORIG),
        'pos_v2_reused_unchanged_sha256': raw.sha(POS_V2_BIN),
        'neg_v7_reused_unchanged_sha256': raw.sha(NEG_V7_BIN),
        'tc_guard_v7_reused_unchanged_sha256': raw.sha(TC_GUARD_V7_BIN),
        'split_audit_h5_sha256': raw.sha(v8_h5),
        'dual_v8_cpp_sha256': raw.sha(DUAL_V8_CPP),
        'dual_v8_hpp_sha256': raw.sha(HERE / 'praegung_dual_v8_native.hpp'),
        'dual_v8_bin_sha256': raw.sha(DUAL_V8_BIN),
    }
    raw.save(OUT / 'build_v8.json', res)
    print('Built praegung_dual_v8_run_bin:', json.dumps(res, indent=2), flush=True)
    return res


if __name__ == '__main__':
    build_all_v8()

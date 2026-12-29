// Dual-Organ v8 Structure-Rewrite-Cooldown (CD=250t) + Spectral-Hygiene K=7 NEG
// + Closed-Form 1-Vector Post-</think> <tool_call> Guard + AVX2/FP32 Pinned Fast-Path Native Plug-In
// (LFM3-1.7B BF16, frozen raum_takt/libllama.so.1, 0 Host-Edits, 0 Training, lfm3.cpp untouched):
//   1) Positive Organ v2 (unchanged pos_multifam_v2_l23.bin 7a8a46ad, M=5 exact analytical competitor gate, Step 0 ONLY).
//   2) Negative Organ v7 (unchanged neg_multifam_v7_l23.bin 3f9dbd69, K=7 spectral-hygiene anchors, WTA)
//      + Forensik-173 & Forensik-174 (d9af15) lossless rules:
//      - Line-start lock `!slot_line_has_non_ws` (blocks '#</think>' AND cuts ~90% of post-gate GPU syncs)
//      - Coherent draft detector (bit1 trailing ':', bit2 only after bit0, YES/NO & POSSIBLE/IMPOSSIBLE pair-branch,
//        fenced draft-scan in <think> with strict !slot_in_code NEG block, margin=400, warmup=2, ramp [1.00, 1.25, 1.45])
//      - NEW v8 Structure-Rewrite-Cooldown (CD=250t, Forensik d9af15):
//        Continuous line-scan inside <think> EVEN AFTER slot_draft_step >= 0 updates `slot_last_rewrite_step`
//        ONLY on UNCOMMENTED Python structure headers: `for..in..:`, `while..:`, `def..:`, `input(`, `sys.stdin`
//        (explicitly NOT on comments `# ...`, `print(...)`, `if ...:`, `return`, `exit(...)`).
//        During [slot_last_rewrite_step, slot_last_rewrite_step + neg_rewrite_cooldown), NEG stays ask=false
//        (0 GPU overhead), protecting active algorithm rewrites like 04a65c3b4be1 @17859..18084!
//   3) Closed-form 1-Vector Post-</think> <tool_call> Guard (unchanged tc_guard_v7_l23.bin 384f5a77):
//      At EXACTLY step == end_think_step + 1 when neg_fires > 0 and prompt lacks tool schema; 0-ULP on normal tasks.
#pragma once
#include <immintrin.h>
#include <cstdlib>

struct LiveDualPraegungV8Organ : Capture {
    bool prefill = false, active = false, first = false;
    bool need_neg_hook_this_step = false;
    bool use_cuda_pinned = false;
    int mask = 0;
    int active_out_count = 0;
    unsigned step_neg_open_mask = 0u;
    unsigned step_tc_guard_mask = 0u;
    std::array<int, B> row_to_slot{};
    std::array<int, B> slot_to_out_row{};
    std::string out_dir;

    // --- Positive Organ v2 (Step 0 ONLY, unchanged FP64 path for 100% bit-exact Step 0) ---
    bool pos_loaded = false;
    int pos_layer = -1;
    int pos_M = 0;
    unsigned pos_slot_mask = 0xFFu;
    std::string pos_name, pos_next_name;
    double pos_floor = 0.05, pos_clamp = 1.0;
    std::vector<double> pos_W;
    std::array<double, D_HOST> pos_v{};
    int pos_hits = 0, pos_next_hits = 0, pos_step0_writes = 0;
    std::vector<float> pos_in, pos_out, pos_next_out;
    std::array<double, B> pos_c{}, pos_act{}, pos_rel{};
    std::array<bool, B> pos_fired{};

    // --- Negative Organ v8 (unchanged neg_multifam_v7_l23.bin K=7 + CD=250t struct-rewrite cooldown) ---
    bool neg_loaded = false;
    int neg_layer = -1;
    int neg_K = 0;
    unsigned neg_slot_mask = 0x0Fu;
    int64_t neg_draft_min_step = 2500;
    int64_t neg_post_draft_margin = 400;
    int64_t neg_rewrite_cooldown = 250;
    uint64_t neg_warmup_hits = 2;
    float neg_ramp_f1 = 1.00f;
    float neg_ramp_f2 = 1.25f;
    float neg_ramp_f3 = 1.45f;
    bool neg_force_open_cpu_test = false; // ONLY used when cpu && draft_min_step == 0 in CPU protocol-test!
    std::string neg_name;
    double neg_floor = 0.65, neg_clamp = 1.15;
    float neg_floor_f32 = 0.65f, neg_clamp_f32 = 1.15f;
    std::vector<double> neg_W;
    std::vector<double> neg_V;
    float *neg_W_f32 = nullptr;      // 32-byte aligned [neg_K * D_HOST]
    float *neg_V_f32 = nullptr;      // 32-byte aligned [neg_K * D_HOST]
    float *neg_buf_host = nullptr;   // pinned (CUDA) or aligned (CPU) [B * D_HOST]
    float *neg_out_host = nullptr;   // pinned (CUDA) or aligned (CPU) [D_HOST]
    int neg_hits = 0;
    uint64_t neg_hook_skipped_ask_false = 0;
    uint64_t neg_hook_executed = 0;
    uint64_t neg_d2h_rows_copied = 0;
    uint64_t neg_d2h_rows_saved = 0;

    // --- Closed-Form 1-Vector Post-</think> <tool_call> Guard (step == end_think_step + 1 ONLY) ---
    bool tc_loaded = false;
    int tc_layer = -1;
    int tc_M = 0;
    double tc_floor = -0.5, tc_scale = 5.0;
    float tc_floor_f32 = -0.5f;
    float *tc_W_f32 = nullptr;       // 32-byte aligned [tc_M * D_HOST]: u_125019 - u_normal_m
    float *tc_v_f32 = nullptr;       // 32-byte aligned [D_HOST]: -tc_scale * u_125019 / ||u_125019||
    std::array<bool, B> slot_prompt_has_tool_schema{};
    std::array<uint64_t, B> tc_guard_checks{}, tc_guard_fires{};
    std::array<double, B> tc_guard_c_min{}, tc_guard_rel{};

    // Per-slot causal strict Post-Draft + Structure-Rewrite-Cooldown state
    std::array<int64_t, B> slot_decode_step{};
    std::array<int64_t, B> slot_draft_step{};
    std::array<int64_t, B> slot_last_rewrite_step{};
    std::array<int64_t, B> slot_gate_open_step{};
    std::array<int64_t, B> slot_end_think_step{};
    std::array<uint32_t, B> slot_draft_bits{};
    std::array<bool, B> slot_seen_end_think{};
    std::array<bool, B> slot_in_code{};
    std::array<bool, B> slot_line_has_non_ws{};
    std::array<uint8_t, B> slot_bt_run{};
    std::array<std::string, B> slot_line_buf{};
    std::array<uint64_t, B> neg_visits{}, neg_obs_hits{}, neg_fires{};
    std::array<std::array<uint64_t, 3>, B> neg_fires_by_tier{};
    std::array<uint64_t, B> neg_skipped_pre_gate{}, neg_skipped_post_think{}, neg_skipped_code{};
    std::array<uint64_t, B> neg_skipped_midline{}, neg_skipped_cooldown{}, neg_skipped_warmup{};
    std::array<int64_t, B> neg_first_obs_step{}, neg_first_fire_step{}, neg_last_fire_step{};
    std::array<double, B> neg_max_c{}, neg_sum_rel{};
    std::vector<uint64_t> neg_entry_fires;

    ~LiveDualPraegungV8Organ() {
        free_neg_buffers();
        free_tc_buffers();
    }

    void free_neg_buffers() {
        if (neg_W_f32) { std::free(neg_W_f32); neg_W_f32 = nullptr; }
        if (neg_V_f32) { std::free(neg_V_f32); neg_V_f32 = nullptr; }
        if (neg_buf_host) {
            if (use_cuda_pinned) cudaFreeHost(neg_buf_host);
            else std::free(neg_buf_host);
            neg_buf_host = nullptr;
        }
        if (neg_out_host) {
            if (use_cuda_pinned) cudaFreeHost(neg_out_host);
            else std::free(neg_out_host);
            neg_out_host = nullptr;
        }
    }

    void free_tc_buffers() {
        if (tc_W_f32) { std::free(tc_W_f32); tc_W_f32 = nullptr; }
        if (tc_v_f32) { std::free(tc_v_f32); tc_v_f32 = nullptr; }
    }

    static float *alloc_aligned_f32(size_t count) {
        size_t bytes = ((count * sizeof(float) + 31u) / 32u) * 32u;
        void *ptr = nullptr;
        check(posix_memalign(&ptr, 32, bytes) == 0 && ptr != nullptr, "posix_memalign f32 failed");
        return static_cast<float *>(ptr);
    }

    void reset_slot_router() {
        slot_decode_step.fill(0);
        slot_draft_step.fill(-1);
        slot_last_rewrite_step.fill(-1);
        slot_gate_open_step.fill(-1);
        slot_end_think_step.fill(-1);
        slot_draft_bits.fill(0);
        slot_seen_end_think.fill(false);
        slot_in_code.fill(false);
        slot_line_has_non_ws.fill(false);
        slot_bt_run.fill(0);
        for (auto &s : slot_line_buf) { s.clear(); s.reserve(256); }
        neg_visits.fill(0);
        neg_obs_hits.fill(0);
        neg_fires.fill(0);
        for (auto &t : neg_fires_by_tier) t.fill(0);
        neg_skipped_pre_gate.fill(0);
        neg_skipped_post_think.fill(0);
        neg_skipped_code.fill(0);
        neg_skipped_midline.fill(0);
        neg_skipped_cooldown.fill(0);
        neg_skipped_warmup.fill(0);
        neg_first_obs_step.fill(-1);
        neg_first_fire_step.fill(-1);
        neg_last_fire_step.fill(-1);
        neg_max_c.fill(-1e30);
        neg_sum_rel.fill(0.0);
        tc_guard_checks.fill(0);
        tc_guard_fires.fill(0);
        tc_guard_c_min.fill(0.0);
        tc_guard_rel.fill(0.0);
        neg_hook_skipped_ask_false = 0;
        neg_hook_executed = 0;
        neg_d2h_rows_copied = 0;
        neg_d2h_rows_saved = 0;
        if (neg_K > 0) neg_entry_fires.assign(size_t(B) * size_t(neg_K), 0);
    }

    static inline std::string trim_lower(const std::string &s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
        std::string out;
        out.reserve(b - a);
        for (size_t i = a; i < b; ++i) {
            char c = s[i];
            if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
            out.push_back(c);
        }
        return out;
    }

    static inline bool is_int_literal(const std::string &s) {
        if (s.empty()) return false;
        size_t i = (s[0] == '-') ? 1 : 0;
        if (i >= s.size()) return false;
        for (; i < s.size(); ++i) if (s[i] < '0' || s[i] > '9') return false;
        return true;
    }

    static inline bool is_ident_char(char ch) {
        return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
               (ch >= '0' && ch <= '9') || ch == '_';
    }

    static inline bool is_python_loop_header(const std::string &ln) {
        size_t end = ln.find('#');
        if (end == std::string::npos) end = ln.size();
        while (end > 0 && (ln[end - 1] == ' ' || ln[end - 1] == '\t' || ln[end - 1] == '\r')) --end;
        if (end < 6 || ln[end - 1] != ':') return false;
        const size_t pf = ln.find("for ");
        if (pf != std::string::npos && pf < end) {
            const size_t pi = ln.find(" in ", pf + 4);
            if (pi != std::string::npos && pi + 4 < end) return true;
        }
        const size_t pw = ln.find("while ");
        if (pw != std::string::npos && pw + 6 < end) return true;
        return false;
    }

    // NEW v8 (Forensik d9af15): Strictly uncommented Python structure headers ONLY:
    //   `for ... in ...:`, `while ...:`, `def ...:`, `input(`, `sys.stdin`
    // Explicitly REJECTS comments (`# ...`), `print(...)`, `if ...:`, `return`, `exit(...)`!
    static inline bool is_uncommented_struct_header(const std::string &ln) {
        size_t start = 0;
        while (start < ln.size() && (ln[start] == ' ' || ln[start] == '\t' || ln[start] == '\r')) ++start;
        if (start >= ln.size() || ln[start] == '#') return false; // commented line -> ignore!
        size_t end = ln.find('#', start);
        if (end == std::string::npos) end = ln.size();
        while (end > start && (ln[end - 1] == ' ' || ln[end - 1] == '\t' || ln[end - 1] == '\r')) --end;
        if (end - start < 5) return false;
        const std::string code = ln.substr(start, end - start);
        if (code.find("sys.stdin") != std::string::npos || code.find("input(") != std::string::npos) return true;
        if (code.back() == ':') {
            if (code.rfind("def ", 0) == 0) return true;
            if (is_python_loop_header(code)) return true;
        }
        return false;
    }

    static inline void scan_prints_in_line(const std::string &ln, uint32_t &bits) {
        size_t pos = 0;
        while ((pos = ln.find("print(", pos)) != std::string::npos) {
            const size_t p = pos;
            pos = p + 6;
            if (p > 0 && is_ident_char(ln[p - 1])) continue;
            const size_t close = ln.find(')', pos);
            const std::string inner = (close != std::string::npos) ? ln.substr(pos, close - pos) : ln.substr(pos);
            const std::string arg = trim_lower(inner);
            if (arg.empty() || is_int_literal(arg)) continue;
            bool pure_quoted = false;
            if (arg.size() >= 2 && (arg.front() == '"' || arg.front() == '\'') && arg.back() == arg.front()) {
                const char q = arg.front();
                if (arg.find(q, 1) == arg.size() - 1) pure_quoted = true;
            }
            if (pure_quoted) {
                const std::string unq = trim_lower(arg.substr(1, arg.size() - 2));
                if (unq == "yes") bits |= (1u << 3);
                else if (unq == "no") bits |= (1u << 4);
                else if (unq == "possible") bits |= (1u << 5);
                else if (unq == "impossible") bits |= (1u << 6);
                else if (unq.empty() || is_int_literal(unq)) {
                } else {
                    bits |= (1u << 2);
                }
            } else {
                bits |= (1u << 2);
            }
        }
        if (((bits & (1u << 3)) && (bits & (1u << 4))) ||
            ((bits & (1u << 5)) && (bits & (1u << 6)))) {
            bits |= (1u << 2);
        }
    }

    static inline void scan_strict_draft_line(const std::string &ln, uint32_t &bits) {
        if (ln.size() < 5) return;
        if (ln.find("sys.stdin") != std::string::npos || ln.find("input(") != std::string::npos) bits |= (1u << 0);
        if (is_python_loop_header(ln)) bits |= (1u << 1);
        if ((bits & (1u << 0)) && ln.find("print(") != std::string::npos) {
            scan_prints_in_line(ln, bits);
        }
    }

    static inline void update_fence_and_line_state(
        const std::string &piece, uint8_t &bt_run, bool &in_code, bool &line_has_non_ws
    ) {
        for (char ch : piece) {
            if (ch == '\n') {
                line_has_non_ws = false;
                bt_run = 0;
            } else {
                if (ch != ' ' && ch != '\t' && ch != '\r') line_has_non_ws = true;
                if (ch == '`') {
                    if (++bt_run == 3) {
                        in_code = !in_code;
                        bt_run = 0;
                    }
                } else {
                    bt_run = 0;
                }
            }
        }
    }

    inline void observe_emitted_token(int slot_id, int32_t tok_id, const std::string &piece) {
        if (slot_seen_end_think[slot_id]) return;
        if (tok_id == 124902) { // </think>
            slot_seen_end_think[slot_id] = true;
            slot_end_think_step[slot_id] = slot_decode_step[slot_id];
            return;
        }
        update_fence_and_line_state(piece, slot_bt_run[slot_id], slot_in_code[slot_id], slot_line_has_non_ws[slot_id]);

        // Continuous line-scan inside <think> BOTH before AND after slot_draft_step >= 0!
        auto &lb = slot_line_buf[slot_id];
        for (char ch : piece) {
            if (ch == '\n') {
                if (slot_draft_step[slot_id] < 0) {
                    scan_strict_draft_line(lb, slot_draft_bits[slot_id]);
                    if (slot_decode_step[slot_id] >= neg_draft_min_step && (slot_draft_bits[slot_id] & 0x7u) == 0x7u) {
                        slot_draft_step[slot_id] = slot_decode_step[slot_id];
                    }
                }
                if (is_uncommented_struct_header(lb)) {
                    slot_last_rewrite_step[slot_id] = slot_decode_step[slot_id];
                }
                lb.clear();
            } else if (lb.size() < 256) {
                lb.push_back(ch);
            }
        }
    }

    static inline float dot_f32_avx2(const float * __restrict__ x, const float * __restrict__ w) {
        static_assert(D_HOST % 32 == 0, "D_HOST must be multiple of 32");
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int j = 0; j < D_HOST; j += 32) {
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(x + j),      _mm256_load_ps(w + j)));
            s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(x + j + 8),  _mm256_load_ps(w + j + 8)));
            s2 = _mm256_add_ps(s2, _mm256_mul_ps(_mm256_loadu_ps(x + j + 16), _mm256_load_ps(w + j + 16)));
            s3 = _mm256_add_ps(s3, _mm256_mul_ps(_mm256_loadu_ps(x + j + 24), _mm256_load_ps(w + j + 24)));
        }
        __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        __m128 hi = _mm256_extractf128_ps(sum, 1);
        __m128 lo = _mm256_castps256_ps128(sum);
        __m128 s128 = _mm_add_ps(lo, hi);
        s128 = _mm_hadd_ps(s128, s128);
        s128 = _mm_hadd_ps(s128, s128);
        return _mm_cvtss_f32(s128);
    }

    static inline float sq_norm_f32_avx2(const float * __restrict__ x) {
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
        for (int j = 0; j < D_HOST; j += 32) {
            __m256 a0 = _mm256_loadu_ps(x + j),      a1 = _mm256_loadu_ps(x + j + 8);
            __m256 a2 = _mm256_loadu_ps(x + j + 16), a3 = _mm256_loadu_ps(x + j + 24);
            s0 = _mm256_add_ps(s0, _mm256_mul_ps(a0, a0));
            s1 = _mm256_add_ps(s1, _mm256_mul_ps(a1, a1));
            s2 = _mm256_add_ps(s2, _mm256_mul_ps(a2, a2));
            s3 = _mm256_add_ps(s3, _mm256_mul_ps(a3, a3));
        }
        __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        __m128 hi = _mm256_extractf128_ps(sum, 1);
        __m128 lo = _mm256_castps256_ps128(sum);
        __m128 s128 = _mm_add_ps(lo, hi);
        s128 = _mm_hadd_ps(s128, s128);
        s128 = _mm_hadd_ps(s128, s128);
        return _mm_cvtss_f32(s128);
    }

    static inline void axpy_norm_f32_avx2(
        const float * __restrict__ x, const float * __restrict__ v,
        float eff_act, float * __restrict__ y, double &delta_sq, double &base_sq
    ) {
        const __m256 va = _mm256_set1_ps(eff_act);
        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
        __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
        for (int j = 0; j < D_HOST; j += 16) {
            __m256 x0 = _mm256_loadu_ps(x + j), x1 = _mm256_loadu_ps(x + j + 8);
            __m256 y0 = _mm256_add_ps(x0, _mm256_mul_ps(va, _mm256_load_ps(v + j)));
            __m256 y1 = _mm256_add_ps(x1, _mm256_mul_ps(va, _mm256_load_ps(v + j + 8)));
            _mm256_storeu_ps(y + j, y0);
            _mm256_storeu_ps(y + j + 8, y1);
            __m256 df0 = _mm256_sub_ps(y0, x0), df1 = _mm256_sub_ps(y1, x1);
            d0 = _mm256_add_ps(d0, _mm256_mul_ps(df0, df0));
            d1 = _mm256_add_ps(d1, _mm256_mul_ps(df1, df1));
            b0 = _mm256_add_ps(b0, _mm256_mul_ps(x0, x0));
            b1 = _mm256_add_ps(b1, _mm256_mul_ps(x1, x1));
        }
        auto hsum = [](__m256 a, __m256 b) -> double {
            __m256 s = _mm256_add_ps(a, b);
            __m128 hi = _mm256_extractf128_ps(s, 1);
            __m128 lo = _mm256_castps256_ps128(s);
            __m128 s128 = _mm_add_ps(lo, hi);
            s128 = _mm_hadd_ps(s128, s128);
            s128 = _mm_hadd_ps(s128, s128);
            return double(_mm_cvtss_f32(s128));
        };
        delta_sq = hsum(d0, d1);
        base_sq = hsum(b0, b1);
    }

    inline float ramp_for_fire_index(uint64_t f_idx) const {
        if (f_idx == 0) return neg_ramp_f1;
        if (f_idx == 1) return neg_ramp_f2;
        return neg_ramp_f3;
    }

    void load_pos_organ_v2(const std::string &path) {
        if (path == "none") {
            pos_loaded = false; pos_layer = -1; pos_M = 0;
            pos_name.clear(); pos_next_name.clear(); return;
        }
        std::ifstream f(path, std::ios::binary);
        check(bool(f), "cannot open pos_v2 organ: " + path);
        int32_t hdr[2] = {-1, 0};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        f.read(reinterpret_cast<char*>(&pos_floor), sizeof(pos_floor));
        f.read(reinterpret_cast<char*>(&pos_clamp), sizeof(pos_clamp));
        check(bool(f) && hdr[0] >= 0 && hdr[0] <= 23 && hdr[1] >= 1 && hdr[1] <= 32, "invalid pos_v2 header");
        pos_layer = int(hdr[0]); pos_M = int(hdr[1]);
        pos_W.resize(size_t(pos_M) * D_HOST);
        f.read(reinterpret_cast<char*>(pos_W.data()), pos_W.size() * sizeof(double));
        f.read(reinterpret_cast<char*>(pos_v.data()), D_HOST * sizeof(double));
        check(bool(f) && f.peek() == std::ifstream::traits_type::eof(), "pos_v2 organ size mismatch");
        for (double x : pos_W) check(std::isfinite(x), "non-finite pos_W");
        for (double x : pos_v) check(std::isfinite(x), "non-finite pos_v");
        pos_name = "l_out-" + std::to_string(pos_layer);
        pos_next_name = (pos_layer < 23) ? ("l_out-" + std::to_string(pos_layer + 1)) : "result_norm";
        pos_loaded = true;
    }

    void load_neg_organ_v8(const std::string &path, bool cuda_pinned) {
        free_neg_buffers();
        use_cuda_pinned = cuda_pinned;
        if (path == "none") {
            neg_loaded = false; neg_layer = -1; neg_K = 0; neg_name.clear();
            reset_slot_router(); return;
        }
        std::ifstream f(path, std::ios::binary);
        check(bool(f), "cannot open neg organ: " + path);
        int32_t hdr[2] = {-1, 0};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        f.read(reinterpret_cast<char*>(&neg_floor), sizeof(neg_floor));
        f.read(reinterpret_cast<char*>(&neg_clamp), sizeof(neg_clamp));
        check(bool(f) && hdr[0] >= 0 && hdr[0] <= 23 && hdr[1] >= 1 && hdr[1] <= 64, "invalid neg header");
        neg_layer = int(hdr[0]); neg_K = int(hdr[1]);
        neg_floor_f32 = float(neg_floor);
        neg_clamp_f32 = float(neg_clamp);
        neg_W.resize(size_t(neg_K) * D_HOST);
        neg_V.resize(size_t(neg_K) * D_HOST);
        f.read(reinterpret_cast<char*>(neg_W.data()), neg_W.size() * sizeof(double));
        f.read(reinterpret_cast<char*>(neg_V.data()), neg_V.size() * sizeof(double));
        check(bool(f) && f.peek() == std::ifstream::traits_type::eof(), "neg organ size mismatch");
        neg_W_f32 = alloc_aligned_f32(neg_W.size());
        neg_V_f32 = alloc_aligned_f32(neg_V.size());
        for (size_t i = 0; i < neg_W.size(); ++i) {
            check(std::isfinite(neg_W[i]) && std::isfinite(neg_V[i]), "non-finite neg W/V");
            neg_W_f32[i] = float(neg_W[i]);
            neg_V_f32[i] = float(neg_V[i]);
        }
        if (use_cuda_pinned) {
            check(cudaMallocHost(reinterpret_cast<void**>(&neg_buf_host), size_t(B) * D_HOST * sizeof(float)) == cudaSuccess,
                  "cudaMallocHost neg_buf_host");
            check(cudaMallocHost(reinterpret_cast<void**>(&neg_out_host), size_t(D_HOST) * sizeof(float)) == cudaSuccess,
                  "cudaMallocHost neg_out_host");
        } else {
            neg_buf_host = alloc_aligned_f32(size_t(B) * D_HOST);
            neg_out_host = alloc_aligned_f32(size_t(D_HOST));
        }
        neg_name = "l_out-" + std::to_string(neg_layer);
        neg_loaded = true;
        reset_slot_router();
    }

    void load_tc_guard_v7(const std::string &path) {
        free_tc_buffers();
        if (path == "none") {
            tc_loaded = false; tc_layer = -1; tc_M = 0; return;
        }
        std::ifstream f(path, std::ios::binary);
        check(bool(f), "cannot open tc_guard_v7: " + path);
        int32_t hdr[2] = {-1, 0};
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        f.read(reinterpret_cast<char*>(&tc_floor), sizeof(tc_floor));
        f.read(reinterpret_cast<char*>(&tc_scale), sizeof(tc_scale));
        check(bool(f) && hdr[0] == neg_layer && hdr[1] >= 1 && hdr[1] <= 32, "invalid tc_guard header/layer");
        tc_layer = int(hdr[0]); tc_M = int(hdr[1]);
        tc_floor_f32 = float(tc_floor);
        std::vector<double> Wd(size_t(tc_M) * D_HOST);
        std::vector<double> vd(D_HOST);
        f.read(reinterpret_cast<char*>(Wd.data()), Wd.size() * sizeof(double));
        f.read(reinterpret_cast<char*>(vd.data()), D_HOST * sizeof(double));
        check(bool(f) && f.peek() == std::ifstream::traits_type::eof(), "tc_guard size mismatch");
        tc_W_f32 = alloc_aligned_f32(Wd.size());
        tc_v_f32 = alloc_aligned_f32(D_HOST);
        for (size_t i = 0; i < Wd.size(); ++i) {
            check(std::isfinite(Wd[i]), "non-finite tc_W");
            tc_W_f32[i] = float(Wd[i]);
        }
        for (size_t i = 0; i < D_HOST; ++i) {
            check(std::isfinite(vd[i]), "non-finite tc_v");
            tc_v_f32[i] = float(vd[i]);
        }
        tc_loaded = true;
    }

    inline bool is_gate_open_for_slot(int k_slot, int64_t step_idx) const {
        if (neg_force_open_cpu_test) return true;
        if (slot_draft_step[k_slot] < 0) return false;
        return step_idx >= (slot_draft_step[k_slot] + neg_post_draft_margin);
    }

    inline bool is_in_rewrite_cooldown(int k_slot, int64_t step_idx) const {
        if (neg_force_open_cpu_test || neg_rewrite_cooldown <= 0) return false;
        return (slot_last_rewrite_step[k_slot] >= 0) &&
               (step_idx < (slot_last_rewrite_step[k_slot] + neg_rewrite_cooldown));
    }

    void prepare_decode_step() {
        need_neg_hook_this_step = false;
        step_neg_open_mask = 0u;
        step_tc_guard_mask = 0u;
        if (prefill || first || !neg_loaded || !active) return;
        for (int r = 0; r < active_out_count; ++r) {
            const int k_slot = row_to_slot[r];
            if (!(neg_slot_mask & (1u << k_slot))) continue;
            slot_decode_step[k_slot]++;
            neg_visits[k_slot]++;
            const int64_t step_idx = slot_decode_step[k_slot];
            if (slot_seen_end_think[k_slot]) {
                if (tc_loaded && neg_fires[k_slot] > 0 && !slot_prompt_has_tool_schema[k_slot] &&
                    slot_end_think_step[k_slot] >= 0 && step_idx == (slot_end_think_step[k_slot] + 1)) {
                    step_tc_guard_mask |= (1u << k_slot);
                    need_neg_hook_this_step = true;
                } else {
                    neg_skipped_post_think[k_slot]++;
                }
            } else if (slot_in_code[k_slot]) {
                neg_skipped_code[k_slot]++;
            } else if (!is_gate_open_for_slot(k_slot, step_idx)) {
                neg_skipped_pre_gate[k_slot]++;
            } else {
                if (slot_gate_open_step[k_slot] < 0) slot_gate_open_step[k_slot] = step_idx;
                if (is_in_rewrite_cooldown(k_slot, step_idx)) {
                    neg_skipped_cooldown[k_slot]++;
                } else if (slot_line_has_non_ws[k_slot] && !neg_force_open_cpu_test) {
                    neg_skipped_midline[k_slot]++;
                } else {
                    step_neg_open_mask |= (1u << k_slot);
                    need_neg_hook_this_step = true;
                }
            }
        }
        if (!need_neg_hook_this_step) {
            neg_hook_skipped_ask_false++;
        }
    }

    void begin_step(int rows) {
        pos_hits = 0; pos_next_hits = 0; neg_hits = 0;
        if (first) {
            pos_step0_writes = 0;
            pos_c.fill(0.0); pos_act.fill(0.0); pos_rel.fill(0.0); pos_fired.fill(false);
            pos_in.clear(); pos_out.clear(); pos_next_out.clear();
            begin(rows, false);
        } else {
            exp_T = rows; enabled = true;
        }
    }

    void dump_first_probe(const std::string &mode) const {
        if (!pos_loaded) return;
        check(first && pos_in.size() == size_t(B * D_HOST) && pos_out.size() == size_t(B * D_HOST) &&
              pos_next_out.size() == size_t(B * D_HOST), "incomplete Step-0 pos probe");
        std::ofstream f(out_dir + "pos_probe_" + mode + ".f32", std::ios::binary);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        const auto bytes = B * D_HOST * sizeof(float);
        f.write(reinterpret_cast<const char*>(pos_in.data()), bytes);
        f.write(reinterpret_cast<const char*>(pos_out.data()), bytes);
        f.write(reinterpret_cast<const char*>(pos_next_out.data()), bytes);
        f.flush();
    }

    void apply_pos_step0(ggml_tensor *t) {
        check(first && !prefill && pos_loaded && exp_T == B &&
              ggml_is_contiguous(t) && t->type == GGML_TYPE_F32 &&
              t->ne[0] == D_HOST && ggml_nelements(t) == D_HOST * B, "pos Step-0 geometry");
        pos_in.resize(size_t(B * D_HOST));
        ggml_backend_tensor_get(t, pos_in.data(), 0, ggml_nbytes(t));
        pos_out = pos_in;

        for (int s = 0; s < B; ++s) {
            const float *x = &pos_in[size_t(s) * D_HOST];
            double sq_sum = 0.0;
            for (int j = 0; j < D_HOST; ++j) sq_sum += double(x[j]) * double(x[j]);
            const double inv_rms = 1.0 / std::sqrt(sq_sum / double(D_HOST) + 1e-5);
            double c_min = 1e30;
            for (int m = 0; m < pos_M; ++m) {
                const double *wm = &pos_W[size_t(m) * D_HOST];
                double dot = 0.0;
                for (int j = 0; j < D_HOST; ++j) dot += double(x[j]) * wm[j];
                const double cm = dot * inv_rms;
                check(std::isfinite(cm), "non-finite pos c_m");
                if (cm < c_min) c_min = cm;
            }
            pos_c[s] = c_min;
            if (!active || !(mask & (1 << s)) || !(pos_slot_mask & (1u << s)) || !(c_min > pos_floor)) {
                pos_fired[s] = false; pos_act[s] = 0.0; pos_rel[s] = 0.0; continue;
            }
            const double act = (pos_clamp <= 1.0) ? pos_clamp : std::min(pos_clamp, std::max(1.0, c_min));
            std::array<float, D_HOST> y{};
            double delta = 0.0;
            for (int j = 0; j < D_HOST; ++j) {
                const float yj = float(double(x[j]) + act * pos_v[j]);
                y[j] = yj;
                const double d = double(yj) - double(x[j]);
                delta += d * d;
            }
            const size_t row_bytes = size_t(D_HOST) * sizeof(float);
            const size_t row_off = size_t(s) * row_bytes;
            ggml_backend_tensor_set(t, y.data(), row_off, row_bytes);
            std::array<float, D_HOST> verify{};
            ggml_backend_tensor_get(t, verify.data(), row_off, row_bytes);
            check(!std::memcmp(verify.data(), y.data(), row_bytes), "pos readback drift");
            std::copy(verify.begin(), verify.end(), pos_out.begin() + size_t(s) * D_HOST);
            pos_fired[s] = true; pos_act[s] = act; pos_rel[s] = std::sqrt(delta / sq_sum);
            pos_step0_writes++;
        }
    }

    void apply_neg_decode(ggml_tensor *t) {
        const int n_batch = exp_T;
        const int n_out = active_out_count;
        const int64_t t_rows = (t->ne[0] == D_HOST) ? (ggml_nelements(t) / int64_t(D_HOST)) : -1;
        check(!prefill && !first && neg_loaded && need_neg_hook_this_step && n_out > 0 && n_out <= B &&
              ggml_is_contiguous(t) && t->type == GGML_TYPE_F32 && t->ne[0] == D_HOST &&
              (t_rows == int64_t(n_out) || t_rows == int64_t(n_batch)), "neg v8 compacted decode geometry");
        const bool packed_rows = (t_rows == int64_t(n_out));

        const unsigned active_hook_mask = step_neg_open_mask | step_tc_guard_mask;
        int open_slots[B];
        int open_rows[B];
        int n_open = 0;
        int min_row = int(t_rows), max_row = -1;
        for (int r = 0; r < n_out; ++r) {
            const int k_slot = row_to_slot[r];
            if (!(active_hook_mask & (1u << k_slot))) continue;
            const int tensor_row = packed_rows ? r : slot_to_out_row[k_slot];
            check(tensor_row >= 0 && tensor_row < int(t_rows), "neg v8 tensor_row bounds");
            open_slots[n_open] = k_slot;
            open_rows[n_open] = tensor_row;
            ++n_open;
            if (tensor_row < min_row) min_row = tensor_row;
            if (tensor_row > max_row) max_row = tensor_row;
        }
        check(n_open > 0, "neg v8 n_open == 0");

        neg_hook_executed++;
        const size_t row_bytes = size_t(D_HOST) * sizeof(float);
        const int span_rows = max_row - min_row + 1;
        neg_d2h_rows_copied += uint64_t(span_rows);
        neg_d2h_rows_saved += uint64_t(int(t_rows) - span_rows);
        ggml_backend_tensor_get(t, neg_buf_host, size_t(min_row) * row_bytes, size_t(span_rows) * row_bytes);

        for (int i = 0; i < n_open; ++i) {
            const int k_slot = open_slots[i];
            const int tensor_row = open_rows[i];
            const float *x = neg_buf_host + size_t(tensor_row - min_row) * D_HOST;

            if (step_tc_guard_mask & (1u << k_slot)) {
                const float sq_sum = sq_norm_f32_avx2(x);
                const float inv_rms = 1.0f / std::sqrt(sq_sum / float(D_HOST) + 1e-5f);
                float c_min = 1e30f;
                for (int m = 0; m < tc_M; ++m) {
                    const float cm = dot_f32_avx2(x, tc_W_f32 + size_t(m) * D_HOST) * inv_rms;
                    check(std::isfinite(cm), "non-finite tc_guard c_m");
                    if (cm < c_min) c_min = cm;
                }
                tc_guard_checks[k_slot]++;
                tc_guard_c_min[k_slot] = double(c_min);
                if (c_min > tc_floor_f32) {
                    double delta_sq = 0.0, base_sq = 0.0;
                    axpy_norm_f32_avx2(x, tc_v_f32, 1.0f, neg_out_host, delta_sq, base_sq);
                    check(std::isfinite(delta_sq) && std::isfinite(base_sq) && base_sq > 0.0, "non-finite tc_guard out");
                    ggml_backend_tensor_set(t, neg_out_host, size_t(tensor_row) * row_bytes, row_bytes);
                    tc_guard_fires[k_slot]++;
                    tc_guard_rel[k_slot] = std::sqrt(delta_sq / base_sq);
                }
                continue;
            }

            const int64_t step_idx = slot_decode_step[k_slot];
            check(!slot_seen_end_think[k_slot] && !slot_in_code[k_slot] &&
                  !is_in_rewrite_cooldown(k_slot, step_idx) &&
                  (!slot_line_has_non_ws[k_slot] || neg_force_open_cpu_test), "neg v8 invariant violated");

            int best_e = -1;
            float best_c = -1e30f;
            for (int e = 0; e < neg_K; ++e) {
                const float c = dot_f32_avx2(x, neg_W_f32 + size_t(e) * D_HOST);
                check(std::isfinite(c), "non-finite neg c");
                if (double(c) > neg_max_c[k_slot]) neg_max_c[k_slot] = double(c);
                if (c > neg_floor_f32 && c > best_c) { best_c = c; best_e = e; }
            }
            if (best_e < 0) continue;

            neg_obs_hits[k_slot]++;
            if (neg_first_obs_step[k_slot] < 0) neg_first_obs_step[k_slot] = step_idx;
            if (neg_obs_hits[k_slot] < neg_warmup_hits) {
                neg_skipped_warmup[k_slot]++;
                continue;
            }

            const uint64_t f_idx = neg_fires[k_slot];
            const int tier = (f_idx == 0) ? 0 : ((f_idx == 1) ? 1 : 2);
            const float base_act = std::min(neg_clamp_f32, std::max(0.0f, best_c));
            const float eff_act = base_act * ramp_for_fire_index(f_idx);

            double delta_sq = 0.0, base_sq = 0.0;
            axpy_norm_f32_avx2(x, neg_V_f32 + size_t(best_e) * D_HOST, eff_act, neg_out_host, delta_sq, base_sq);
            check(std::isfinite(delta_sq) && std::isfinite(base_sq) && base_sq > 0.0, "non-finite neg output");

            ggml_backend_tensor_set(t, neg_out_host, size_t(tensor_row) * row_bytes, row_bytes);
            neg_entry_fires[size_t(k_slot) * size_t(neg_K) + size_t(best_e)]++;
            neg_fires_by_tier[k_slot][tier]++;
            neg_fires[k_slot]++;
            if (neg_first_fire_step[k_slot] < 0) neg_first_fire_step[k_slot] = step_idx;
            neg_last_fire_step[k_slot] = step_idx;
            neg_sum_rel[k_slot] += std::sqrt(delta_sq / base_sq);
        }
    }

    static bool hook(ggml_tensor *t, bool ask, void *ud) {
        auto &c = *static_cast<LiveDualPraegungV8Organ*>(ud);
        if (!t || !c.enabled) return false;
        if (!c.first) {
            if (!c.need_neg_hook_this_step) return false;
            if (c.neg_name == t->name) {
                if (ask) return true;
                check(c.neg_hits == 0, "duplicate neg hit");
                c.apply_neg_decode(t);
                c.neg_hits++;
                return true;
            }
            return false;
        }
        if (c.prefill) return false;
        if (!std::strcmp(t->name, "lfm3_return-14") || !std::strcmp(t->name, "lfm3_pre_ffn-14")) {
            throw std::runtime_error("FORBIDDEN: legacy hook fired during multifam v8 run!");
        }
        if (c.pos_loaded) {
            if (c.pos_name == t->name) {
                if (ask) return true;
                check(c.pos_hits == 0, "duplicate pos hit");
                c.apply_pos_step0(t);
                c.pos_hits++;
                if (c.pos_layer == 14) { c.s2_l14 = c.pos_out; c.hits[2]++; c.rows[2] = t->ne[1]; }
                else if (c.pos_layer == 20) { c.s3_l20 = c.pos_out; c.hits[3]++; c.rows[3] = t->ne[1]; }
                return true;
            }
            if (c.pos_next_name == t->name) {
                if (ask) return true;
                check(c.pos_next_hits == 0 && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                      ggml_nelements(t) == D_HOST * c.exp_T, "pos next probe geometry");
                c.pos_next_out.resize(size_t(D_HOST * c.exp_T));
                ggml_backend_tensor_get(t, c.pos_next_out.data(), 0, ggml_nbytes(t));
                c.pos_next_hits++;
                if (c.pos_layer + 1 == 14) { c.s2_l14 = c.pos_next_out; c.hits[2]++; c.rows[2] = t->ne[1]; }
                else if (c.pos_layer + 1 == 20) { c.s3_l20 = c.pos_next_out; c.hits[3]++; c.rows[3] = t->ne[1]; }
                else if (c.pos_next_name == "result_norm") { c.s5_norm = c.pos_next_out; c.hits[5]++; c.rows[5] = t->ne[1]; }
                return true;
            }
            return Capture::hook(t, ask, static_cast<Capture*>(&c));
        }
        return false;
    }

    void dump_neg_stats(const std::string &path, const std::vector<std::string> &slot_ids) const {
        std::ofstream f(path);
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f << "{\n  \"version\":\"v8\",\"neg_layer\":" << neg_layer << ",\"neg_K\":" << neg_K
          << ",\"neg_floor\":" << std::setprecision(12) << neg_floor
          << ",\"neg_clamp\":" << neg_clamp
          << ",\"neg_draft_min_step\":" << neg_draft_min_step
          << ",\"neg_post_draft_margin\":" << neg_post_draft_margin
          << ",\"neg_rewrite_cooldown\":" << neg_rewrite_cooldown
          << ",\"blind_fallback_disabled\":true"
          << ",\"neg_warmup_hits\":" << neg_warmup_hits
          << ",\"line_start_lock_enabled\":true"
          << ",\"coherent_draft_bit1_colon_bit2_after_bit0\":true"
          << ",\"continuous_struct_rewrite_scan_after_draft\":true"
          << ",\"yes_no_pair_branch_rule\":true"
          << ",\"fenced_draft_scan_in_think\":true"
          << ",\"neg_injection_blocked_in_code\":true"
          << ",\"ramp_tiers\":[" << neg_ramp_f1 << "," << neg_ramp_f2 << "," << neg_ramp_f3 << "]"
          << ",\"tc_guard_loaded\":" << (tc_loaded ? "true" : "false")
          << ",\"tc_guard_M\":" << tc_M << ",\"tc_guard_floor\":" << tc_floor << ",\"tc_guard_scale\":" << tc_scale
          << ",\"avx2_fp32_fast_path\":true"
          << ",\"cuda_pinned_staging\":" << (use_cuda_pinned ? "true" : "false")
          << ",\"wta\":true"
          << ",\"hook_skipped_ask_false\":" << neg_hook_skipped_ask_false
          << ",\"hook_executed\":" << neg_hook_executed
          << ",\"d2h_rows_copied\":" << neg_d2h_rows_copied
          << ",\"d2h_rows_saved\":" << neg_d2h_rows_saved
          << ",\"slots\":[\n";
        for (int s = 0; s < B; ++s) {
            const double mean_rel = neg_fires[s] ? (neg_sum_rel[s] / double(neg_fires[s])) : 0.0;
            f << "    {\"slot\":" << s << ",\"id\":\"" << slot_ids[s]
              << "\",\"neg_enabled\":" << ((neg_slot_mask & (1u << s)) ? "true" : "false")
              << ",\"visits\":" << neg_visits[s]
              << ",\"draft_bits\":" << slot_draft_bits[s]
              << ",\"draft_step\":" << slot_draft_step[s]
              << ",\"last_rewrite_step\":" << slot_last_rewrite_step[s]
              << ",\"gate_open_step\":" << slot_gate_open_step[s]
              << ",\"end_think_step\":" << slot_end_think_step[s]
              << ",\"obs_hits\":" << neg_obs_hits[s]
              << ",\"fires\":" << neg_fires[s]
              << ",\"fires_by_tier\":[" << neg_fires_by_tier[s][0] << ","
              << neg_fires_by_tier[s][1] << "," << neg_fires_by_tier[s][2] << "]"
              << ",\"skipped_pre_gate\":" << neg_skipped_pre_gate[s]
              << ",\"skipped_cooldown\":" << neg_skipped_cooldown[s]
              << ",\"skipped_midline\":" << neg_skipped_midline[s]
              << ",\"skipped_warmup\":" << neg_skipped_warmup[s]
              << ",\"skipped_post_think\":" << neg_skipped_post_think[s]
              << ",\"skipped_code\":" << neg_skipped_code[s]
              << ",\"first_obs_step\":" << neg_first_obs_step[s]
              << ",\"first_fire_step\":" << neg_first_fire_step[s]
              << ",\"last_fire_step\":" << neg_last_fire_step[s]
              << ",\"max_c\":" << std::setprecision(14) << (neg_obs_hits[s] || neg_hook_executed ? (neg_max_c[s] > -1e20 ? neg_max_c[s] : 0.0) : 0.0)
              << ",\"mean_rel_when_fired\":" << mean_rel
              << ",\"tc_guard_checks\":" << tc_guard_checks[s]
              << ",\"tc_guard_fires\":" << tc_guard_fires[s]
              << ",\"tc_guard_c_min\":" << tc_guard_c_min[s]
              << ",\"tc_guard_rel\":" << tc_guard_rel[s]
              << ",\"entry_fires\":[";
            for (int e = 0; e < neg_K; ++e) {
                f << neg_entry_fires[size_t(s) * size_t(neg_K) + size_t(e)] << (e + 1 < neg_K ? "," : "");
            }
            f << "]}" << (s + 1 < B ? ",\n" : "\n");
        }
        f << "  ]\n}\n";
        f.flush();
    }
};

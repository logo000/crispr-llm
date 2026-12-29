# LFM3-1.7B Multifamily Imprinting `v8` — Architecture & 40-Family Benchmark

## 1. Overview

`LFM3-1.7B-BF16` is kept **100 % frozen** (`0` weight edits, `0` engine `lfm3.cpp` edits, `0` training/backprop). Three lightweight gradient-free organs attach at layer 23 (`l_out-23`) via a native C++ `cb_eval` fast-path (`ask = false`):

1. **`POS-L23 v2`**: 5-competitor min-margin step-0 gate switching `TO_SOLVE` vs `OTHER` (`30/30` and `0/10` = `100.0 %` switching precision).
2. **`NEG-L23 v7`**: `K = 7` prose-stall anchors with `u_et` orthogonal to `<tool_call>` and `<|im_end|>` (`<= 5.55e-16`), controlled by a coherent draft detector, `YES/NO` branch rule, `post_draft_margin = 400`, `warmup = 2`, line-start lock (`!slot_line_has_non_ws`), `CD = 250t` cooldown, and ramp `[1.00, 1.25, 1.45]`.
3. **`TC-Guard v7`**: 1-vector post-`</think>` `<tool_call>` guard (`1/17` targeted recovery vs `16/16` `0-ULP` silence on normal tasks).

---

## 2. 40-Family Unseen Benchmark Results

Evaluated across `5` disjoint unseen 8-task stages (`40` families, `865` unit tests, `0` family overlap, `88/88` sandbox runs with `0` diffs):

| Stage (`8` families each) | `POS_ONLY` Tokens | `POS+NEG v8` Tokens | Token Delta | Clean Algorithmic PASS | Silent `0-ULP` | Causal Fires |
|---|---:|---:|---:|---|---:|---:|
| `smoke8` | `79,445` | `71,669` | `-7,776` (`-9.79 %`) | `6/8 -> 6/8` | `4/4` | `4/4` |
| `holdout2` | `107,599` | `97,495` | `-10,104` (`-9.39 %`) | `8/8 -> 8/8` | `4/4` | `4/4` |
| `holdout3` | `72,490` | `60,739` | `-11,751` (`-16.21 %`) | `8/8 -> 8/8` | `3/3` | `5/5` |
| `holdout4` | `113,005` | `101,142` | `-11,863` (`-10.50 %`) | `6/8 -> 6/8` | `5/5` | `3/3` |
| `holdout5` | `117,408` | `111,254` | `-6,154` (`-5.24 %`) | `5/8 -> 5/8` | `7/7` | `1/1` |
| **Total (`40` families)** | **`489,947`** | **`442,299`** | **`-47,648` (`-9.73 %`)** | **`33/40` (`82.5 %`) vs `20/40` (`50.0 %`) raw** | **`23/23`** | **`17/17`** |

- **Regressions:** `0/33` algorithmic PASSes lost, `0/778` unit tests lost.
- **EOS Completion:** `40/40` EOS (`POS_ONLY` had `39/40` due to 1 `ngram` loop fixed by `TC-Guard v7`).
- **Solo (`B=1`) Throughput Record:** `11.438 ms/step` = **`308.18 tok/s`**, `padding = 0`, peak `12.203 GiB` VRAM, `8/8` EOS.
- **Zone Distribution (`POS_NEG v8`):** `PHASE1 = 40t`, `PROSE = 428,659t`, `CODE = 13,600t`.

---

## 3. Native C++ Runtime & Startup Self-Tests

Source files in `src/lfm3_v8/`:
- `build_multifam_praegung_v8.py` — offline organ builder
- `praegung_dual_v8_native.hpp` — native C++ header with AVX2 argmax, `cb_eval` fast-path, and gate cascade
- `praegung_dual_v8_driver.cpp` — standalone runtime driver

Every startup runs 6 mandatory self-tests:
1. `uncommented_struct_header_filters_comments_print_if_exit_prose`
2. `continuous_scan_after_draft_step_refreshes_cd250_and_expires`
3. `coherent_draft_bit2_only_after_bit0_yes_no_pair`
4. `line_start_lock_and_ramp_1.00_1.25_1.45`
5. `avx2_argmax_bitexact_vs_scalar`
6. `fastguard_equiv_vs_raw_guard`

---

## 4. Documented Limitations

- **Nominal vs. Strict Clean Count:** `35/40` nominal includes `2` sample-hardcoding cases (`2805`, `19b8`, present identically in both `POS_ONLY` and `POS_NEG`), hence `33/40` (`82.5 %`) is the strict algorithmic score.
- **Batch-Compaction Drift Warning:** Dynamic batch compaction (`B=8 -> 1`) combined with `LLAMA_FLASH_ATTN_TYPE_AUTO` causes floating-point rounding drift across untouched slots whenever another slot terminates at a different step. Always validate production stability in fixed solo mode (`B=1`).
- **Scope:** `v8` reliably suppresses thinking stalls and stabilizes tool/code formatting, but does not synthesize missing complex algorithms absent from the frozen `1.7B` base model.

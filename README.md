# Membran Prägung — Gradient-Free Live Activation Imprinting

Gradient-free, closed-form activation imprinting (**Prägung**) for frozen LLMs without weight edits, backpropagation, or LoRA fine-tuning.  
This repository publishes the core algorithms, C++/Python reference implementations, and verified benchmark results across **Gemma-4-E2B**, **Qwen-3.5-4B**, **Qwen-4**, and **LFM3-1.7B**, together with documented failure modes and proven boundaries.

---

## Core Mechanism

Instead of updating host weights, **Prägung** computes closed-form orthogonal nullspace projections (`P_null` / Cholesky least-squares) against a prose/control covariance basis so that interventions fire selectively on matched internal activation keys while leaving unrelated prompts bit-identical (`0.0` logit drift):

1. **Nullspace Key-Value & Suppress/Contrast Imprinting:** Solves for minimal residual-stream or post-norm activation deltas orthogonal to protected control subspaces.
2. **Native C++ Floor & Margin Gates:** Fast-path gating (`cb_eval` / native C++ runtime) ensures `0.0` overhead/drift on non-matching states.
3. **Dark-Space Orthogonal Carrier (`V42` / `V48` / `V50`):** High-capacity fact storage and selective sub-millisecond unlearning in the orthogonal complement of top prose/history directions.

---

## Verified Benchmark Results

### 1. Qwen-3.5-4B — Correction Matrix (`S0`–`S3` / `HOLO` / `N5`) & Dark-Space (`V42`–`V50`)

#### A. Live Token-Switch Correction Matrix (Three.js r170 3D Scenes & Null Controls)

| Stage / Organ | Keys (`K`) | Footprint & Imprint Speed | 3D Render Result | Control / Null-Prompt Drift |
|---|---:|---|---|---|
| `S0` Baseline | 0 | — | `3/6` 0-error renders (`T01 think_on`: 22,713-char loop, 0 HTML) | `C01..C03` cached (`125.7–146.7 tok/s`) |
| `S3 HOLO v1.2` (`qwen35_matrix_fixes`) | 8 | `368.0 KiB`, `1.86 ms/fix` | `4/6` 0-error renders (`T01 think_on` FAIL -> PASS, 22,713 -> 6,047 chars) | `3/3` `C01..C03` bit-identical (`0.0`), `23/23` null prompts `0.0` |
| `S3 HOLO v1.3` (`qwen35_matrix_v13`) | 13 | `598.0 KiB`, `3.39 ms/fix` | Fixes `Q10`/`Q11b`; exposes cross-orthogonalization flaw on same-target keys | `3/3` `C01..C03` `0.0`, `324` null keys `max_diff = 0.0` |
| `S3 HOLO v1.4` (`qwen35_matrix_v14`) | 14 | `644.0 KiB`, `2.20 ms/fix` | `2/3` `think_on` 0-error (`Q13`/`Q14` fixed; `Q15`/`Q16` visual limits logged) | `3/3` `C01..C03` `0.0`, `24/24` null prompts (`302` keys) `0.0` |
| `N5 v4` / `N5 v5` Hygiene Reflexes | 13 / 15 | `3.5 ms/fix` (`v4`), `2.46 ms/fix` median (`v5`) | Universal reflexes without testset strings | `24/24` null prompts `max_logit_diff = 0.000000000e+00` |
| Phase 11/12 Combined (`N5 v5` + `GFM-0.2` + Clamped CFG) | 15 + 12 masks | Combined runtime | `4/4` Core + `2/2` OOD (`6/6` `js_errors=0`) vs `2/4` without CFG | `0/3` false pulls on `C01..C03`, `24/24` null prompts `0.0` |

#### B. Qwen-3.5-4B Dark-Space Scaling (`V42` / `V48` / `V50`)

| Milestone | Capacity | Imprint / Unlearning Time | Control / Drift |
|---|---:|---|---|
| `V42` / `V48` Dark-Space Scaling | `N = 500` / `N = 2,000` | Closed-form orthogonal nullspace storage | Coexistence & zero prose degradation verified (`docs/qwen35_darkspace_paper_v1_abnahme.json`) |
| `V50` Dark-Space Fact Memory | `N = 5,000` facts | `0.841 s` (Rev 1.8) / `19.04 s` (V50) | Selective unlearning of `1,000/5,000` facts in `0.9398 ms` at `0.0` drift |

---

### 2. Gemma-4-E2B (Origin) & Qwen-4 Holo4s

| Model / Variant | Key Timing & Metric | Verified Finding |
|---|---|---|
| **Gemma-4-E2B** (`live_imprint.py`) | Core imprint `0.76 ms` (`val 0.21–0.23 ms`, `solve 0.5 ms`, `append 0.05–0.07 ms`); `218–220 ms` median incl. 3× key forward | Cleanest non-circular early live-imprint recipe; always-on ungated weight adapters fail on KKT front (`0/1,080` held-out operating points). |
| **Qwen-4 Holo4s** (`H1` / `H2` / `H4`) | `H1` (`K=16`): `61.62 ms` (`3.85 ms/fix`, `318.55 tok/s` @ `B=8`); `H2` (`K=31`): `1,525.65 ms` (`49.22 ms/fix`, `0.07%` fire rate); `H4` (`K=32`): `215.13 ms` (`6.72 ms/fix`) | Fast local switches verified; open multi-step code-taste on Val-15 remained neutral (`H4`: `2W/2L/11T`, `H2-v3`: NO-GO). |

---

### 3. LFM3-1.7B — Multifamily Imprinting `v8` (3-Organ Native C++ Runtime)

Frozen `LFM3-1.7B-BF16` with `0` host/engine weight edits and three gradient-free organs on layer 23:
- **`POS-L23 v2`**: 5-competitor min-margin gate (`30/30` `TO_SOLVE`, `0/10` `OTHER` — `100.0 %` switching precision).
- **`NEG-L23 v7`**: `K=7` prose anchors orthogonal to `<tool_call>` / `<|im_end|>` (`<= 5.55e-16`), with coherent draft detector, `CD=250t` cooldown, and ramp `[1.00, 1.25, 1.45]`.
- **`TC-Guard v7`**: 1-vector post-`</think>` `<tool_call>` protection.

| Benchmark (`40` disjoint unseen families) | Algorithmic PASS | Einzeltests | Regressions | Token Delta | Throughput |
|---|---:|---:|---:|---:|---:|
| Raw Baseline (no imprinting) | `20/40` (`50.0 %`) | — | — | — | — |
| `POS_ONLY` | `33/40` (`82.5 %`) | `778/865` | — | `489,947` | `39/40` EOS |
| `POS + NEG + TC-Guard v8` | **`33/40` (`82.5 %`)** (`35/40` nominal incl. 2 HC) | **`778/865`** | **`0/33` PASS, `0/778` tests** | **`-47,648t` (`-9.73 %`)** | **`308.18 tok/s` solo (`B=1`, `11.438 ms/step`)**, `40/40` EOS |

---

## Documented Boundaries & Negative Evidence

- **Local token switches do not synthesize missing algorithms:** Imprinting reliably unlocks latent capabilities, breaks thinking loops, and fixes local API/formatting traps, but does not invent absent global algorithms (e.g., `O(N^3)` interval DP or global 3D geometry topology).
- **Dynamic batch-compaction drift:** Running dynamic `B=8 -> 1` compaction with `LLAMA_FLASH_ATTN_TYPE_AUTO` introduces floating-point rounding drift across untouched slots whenever another slot finishes earlier/later. Production evaluation and deployment must be verified at fixed solo batch (`B=1`).
- **Quantization scale mismatch:** `BF16` activation keys do not transfer 1:1 to `Q4` without native refitting.
- **No always-on ungated weight adapters:** Ungated adapters collapse under the KKT silence trade-off.

---

## Repository Structure

```text
docs/
  membran_praegung_master_v1.json          # Sanitized consolidated master specification & measurements
  M1_KAPAZITAET.md                         # Capacity & mathematical foundations
  qwen35_matrix.json                       # Qwen-3.5-4B correction matrix (Q01–Q16)
  qwen35_phase11_12_abnahme.json           # Qwen-3.5-4B Phase 11/12 combined verification
  qwen35_darkspace_paper_v1_abnahme.json   # Qwen-3.5-4B Dark-Space V42/V48/V50 verification
  qwen4_holo4s_h1_report.json              # Qwen-4 Holo4s H1 report
  qwen4_holo4s_h2_report.json              # Qwen-4 Holo4s H2 report
src/
  gemma4/                                  # Live/instant imprint & behavior organ scripts
  qwen35/                                  # HOLO v1.2–v1.4, N5 v4/v5, Post-Norm & Dark-Space V42/V48
  qwen4/                                   # Holo4s Python + C++ runtime tool
  lfm3_v8/                                 # LFM3 v8 builder, native C++ header & driver
```

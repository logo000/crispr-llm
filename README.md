# Membran Prägung — Gradient-Free Live Activation Imprinting

**Gradient-free, closed-form activation imprinting (*Prägung*) for frozen LLMs — zero weight edits, zero backpropagation, zero LoRA fine-tuning, and bit-exact (`0-ULP`) silence on non-target inputs.**

This repository publishes the mathematical foundations, reference Python/C++ implementations, and verified benchmark results across **Gemma-4-E2B**, **Qwen-3.5-4B**, **Qwen-4**, and **LFM3-1.7B**, together with an honest account of proven boundaries and failure modes.

---

## Architecture Overview

```mermaid
flowchart LR
    P["Frozen LLM Forward Pass (0 Weight Edits)"] --> L["Target Layer l_out (e.g. L23 / Post-Norm)"]
    L --> G{"Native C++ Floor & Margin Gate"}
    G -- "No Match (g = 0)" --> S["Bit-Exact 0-ULP Pass-Through"]
    G -- "Match (g > 0)" --> N["Nullspace Projection P_null (Orthogonal to Prose & Control Tokens)"]
    N --> M["Suppress / Contrast / Dark-Space Delta"]
    M --> O["Updated Residual Stream h' = h + g * delta_h"]
```

- **Full Mathematics:** [docs/MATHEMATICS.md](docs/MATHEMATICS.md) & [docs/M1_KAPAZITAET.md](docs/M1_KAPAZITAET.md)
- **Qwen-3.5-4B Benchmarks (`HOLO` / `N5` / `Dark-Space V42–V50`):** [docs/QWEN35_4B_BENCHMARKS.md](docs/QWEN35_4B_BENCHMARKS.md)
- **LFM3-1.7B `v8` Architecture & 40-Family Report:** [docs/LFM3_V8_ARCHITECTURE.md](docs/LFM3_V8_ARCHITECTURE.md)
- **Build & Reproduction Guide:** [docs/REPRODUCTION.md](docs/REPRODUCTION.md)

---

## Headline Verified Results

### 1. Qwen-3.5-4B — Correction Matrix (`HOLO` / `N5`) & Dark-Space Scaling (`V42`–`V50`)

| Line / Experiment | Scale / Keys | Imprint / Unlearn Time | Key Result | Control / Null Drift |
|---|---:|---|---|---|
| `S3 HOLO v1.2` (`qwen35_matrix_fixes`) | `K = 8` (`368 KiB`) | `1.86 ms/fix` | `4/6` 0-error 3D renders (vs `3/6` `S0` base; `T01` loop 22.7k -> 6.0k chars) | `3/3` controls & `23/23` null prompts `0.0` |
| `S3 HOLO v1.4` (`qwen35_matrix_v14`) | `K = 14` (`644 KiB`) | `2.20 ms/fix` | `2/3` `think_on` 0-error (`Q01/Q03/Q10/Q13/Q14` fixed) | `3/3` controls & `24/24` null (`302` keys) `0.0` |
| `N5 v5` Universal Hygiene Reflexes | `K = 15` | `2.46 ms/fix` median | Universal reflexes without testset strings | `24/24` null prompts `max_logit_diff = 0.0` |
| Phase 11/12 Combined (`N5 v5` + `GFM-0.2` + CFG) | `15 + 12` masks | Combined runtime | `6/6` 0-error 3D renders (`4/4` Core + `2/2` OOD; `2/4` without CFG) | `0/3` false pulls, `24/24` null `0.0` |
| `V50` Dark-Space Fact Memory | `N = 5,000` facts | `0.841 s` (Rev 1.8) / `19.04 s` (V50) | Selective unlearning `1,000/5,000` in **`0.9398 ms`** | **`0.0` drift** on remaining facts & prose |

### 2. Gemma-4-E2B & Qwen-4 Holo4s

| Model / Line | Timing | Key Result & Boundary |
|---|---|---|
| **Gemma-4-E2B** (`live_imprint.py`) | `0.76 ms` core solve (`218–220 ms` median incl. 3× key forward) | Cleanest non-circular live-imprint recipe; ungated always-on weight adapters fail on KKT front (`0/1,080` held-out points). |
| **Qwen-4 Holo4s** (`H1` / `H2` / `H4`) | `H1`: `3.85 ms/fix` (`318.55 tok/s` @ `B=8`); `H2`: `49.22 ms/fix` (`0.07 %` fire); `H4`: `6.72 ms/fix` | Fast local switches verified; open multi-step code-taste on Val-15 neutral (`H4`: `2W/2L/11T`). |

### 3. LFM3-1.7B — Multifamily Imprinting `v8` (40 Unseen Families)

| Configuration (`LFM3-1.7B-BF16`, `0` weight edits) | Strict Algorithmic PASS | Unit Tests | Regressions | Token Delta | Solo (`B=1`) Throughput |
|---|---:|---:|---:|---:|---:|
| Raw Baseline | `20/40` (`50.0 %`) | — | — | — | — |
| `POS + NEG + TC-Guard v8` | **`33/40` (`82.5 %`)** (`35/40` nominal incl. 2 HC) | **`778/865`** | **`0/33` PASS, `0/778` tests** | **`-47,648t` (`-9.73 %`)** | **`308.18 tok/s`** (`11.438 ms/step`, `40/40` EOS) |

---

## Proven Boundaries & Negative Evidence

1. **Unlocks latent capability — does not invent missing algorithms:** Live imprinting breaks thinking loops, stabilizes formatting/API calls, and stores facts cleanly, but cannot synthesize absent global algorithms (e.g., `O(N^3)` interval DP or global 3D geometry topology).
2. **Dynamic batch-compaction drift:** `B=8 -> 1` dynamic compaction with `LLAMA_FLASH_ATTN_TYPE_AUTO` causes rounding drift on untouched slots whenever another slot terminates early/late. Always verify production stability in fixed solo mode (`B=1`).
3. **Quantization transfer:** `BF16` activation keys do not transfer 1:1 to `Q4` without native refitting (`~10x` scale shift).
4. **Always-on ungated adapters fail:** Strict gating is required to preserve zero drift on non-target inputs.

---

## Repository Layout

```text
README.md                                         # Overview & verified benchmark summary
LICENSE                                           # MIT License
docs/
  MATHEMATICS.md                                  # Nullspace, Suppress/Contrast, Dark-Space & v8 math
  QWEN35_4B_BENCHMARKS.md                         # Full Qwen-3.5-4B HOLO, N5, Phase 11/12 & V50 report
  LFM3_V8_ARCHITECTURE.md                         # LFM3-1.7B v8 3-organ architecture & 40-family results
  REPRODUCTION.md                                 # Compilation, self-tests & reproduction checklist
  M1_KAPAZITAET.md                                # Capacity theory & mathematical notes
data/reports/
  membran_praegung_master_v1.json                 # Consolidated sanitized master JSON
  qwen35_matrix.json                              # Qwen-3.5-4B Q01–Q16 matrix
  qwen35_phase11_12_abnahme.json                  # Qwen-3.5-4B Phase 11/12 verification
  qwen35_darkspace_paper_v1_abnahme.json          # Qwen-3.5-4B Dark-Space verification
  qwen4_holo4s_h1_report.json                     # Qwen-4 Holo4s H1 report
  qwen4_holo4s_h2_report.json                     # Qwen-4 Holo4s H2 report
src/
  gemma4/                                         # Live/instant imprint & behavior organ scripts
  qwen35/                                         # HOLO v1.2–v1.4, N5 v4/v5, Post-Norm & Dark-Space V42/V48
  qwen4/                                          # Holo4s Python + C++ runtime tool
  lfm3_v8/                                        # LFM3 v8 builder, native C++ header & driver
```

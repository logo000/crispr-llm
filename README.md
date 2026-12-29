# CRISPR-LLM

> **Note:** This research is being published openly as-is rather than left in a drawer. There is no further time to maintain or expand it — if any of these implementations, measurements, or negative results help someone else, great; if not, that is fine too.

**Gradient-free surgical activation editing, Dark-Space fact memory, context/KV extensions, and modular sidechain cassettes for frozen LLMs — zero weight edits, zero backpropagation, and bit-exact (`0-ULP`) silence on untouched inputs.**

This repository consolidates the core algorithms, Python/C++ reference implementations, and verified benchmark results across **Gemma-4-E2B**, **Qwen-3.5-4B**, **Qwen-4**, and **LFM3-1.7B**, alongside an explicit record of proven boundaries and negative evidence.

---

## Five Research Pillars

```mermaid
flowchart TB
    H["Frozen LLM (0 Weight Edits, 0 Backprop)"] --> A["1. Surgical Activation Imprinting<br/>(HOLO / N5 / LFM3 v8)"]
    H --> B["2. Dark-Space Fact Memory<br/>(V24-V50, 5K Facts, 0.94ms Unlearn)"]
    H --> C["3. Context & KV Extensions<br/>(BasinKV, Exact KV Proof, Continuous Batch)"]
    H --> D["4. Sidechain Cassettes<br/>(15-Domain & Typed .pyi Banks)"]
    H --> E["5. Guided Feature Masks (GFM)<br/>(Future-Mask Plausibility-Clamped CFG)"]
```

| Pillar | Directory | Key Capabilities & Verified Numbers |
|---|---|---|
| **1. Surgical Activation Imprinting** | `src/{gemma4,qwen35,qwen4,lfm3_v8}/` | Closed-form nullspace token switches (`0.76 ms` core solve on Gemma-4; `1.86–2.46 ms/fix` on Qwen-3.5-4B; `33/40 = 82.5 %` vs `50.0 %` base & `308.18 tok/s` solo on LFM3-1.7B `v8` at `0` regressions). |
| **2. Dark-Space Fact Memory & Unlearning** | `src/darkspace/` | Orthogonal complement fact storage scaling from `N=500` (`V42`) and `N=2,000` (`V48`) to `N=5,000` facts (`V50`, `0.841 s` imprint), with selective unlearning of `1,000/5,000` facts in **`0.9398 ms`** at **`0.0` drift**. |
| **3. Context & KV Extensions** | `src/context_kv/` | Exact KV-cache equivalence proofs (`eval_n4_exact_kv_proof.py`), BasinKV N4 benchmarking (`membran_v11_3_basinkv_n4_bench_a100.py`), `V51c/d` calibration/C++ patches, and continuous batching (`apply_continuous_batch_3000tps_patch.py`). |
| **4. Sidechain Cassettes & Domain Banks** | `src/cassettes/` | Modular sidechain cassette compilers (`cassette_v2_compiler.py`), 15-domain sidechain banks (`compile_15domain_sidechain_bank_v5.py`), typed `.pyi` sidechains (`compile_typed_pyi_sidechains.py`), and LFM3 cassettes (`compile_lfm3_cassettes_v54.py`). |
| **5. Guided Feature Masks & Future-Mask CFG** | `src/future_mask_gfm/` | 2-loop config router + 12-module primitive mask bank + plausibility-clamped future-mask CFG (`6/6` 0-error 3D renders including `2/2` OOD vs `2/4` without CFG, `24/24` null prompts `0.0` drift). |

---

## Documentation

- [docs/MATHEMATICS.md](docs/MATHEMATICS.md) — Nullspace Cholesky solver, Suppress/Contrast modes, Dark-Space `P_null` projection, and LFM3 `v8` 3-organ equations
- [docs/QWEN35_4B_BENCHMARKS.md](docs/QWEN35_4B_BENCHMARKS.md) — Full Qwen-3.5-4B `S0`–`S3` HOLO `v1.2–v1.4`, `N5 v4/v5`, Phase 11/12 CFG, and `V42`–`V50` Dark-Space results
- [docs/DARKSPACE_AND_CONTEXT.md](docs/DARKSPACE_AND_CONTEXT.md) — Dark-Space atlas (`V24`–`V50`), BasinKV / Exact KV proofs, sidechain cassettes, and Future-Mask GFM
- [docs/LFM3_V8_ARCHITECTURE.md](docs/LFM3_V8_ARCHITECTURE.md) — LFM3-1.7B `v8` native C++ runtime, 6 startup unit tests, and 40-family unseen benchmark
- [docs/REPRODUCTION.md](docs/REPRODUCTION.md) — Compilation flags, prerequisites, and verification checklist

---

## Headline Verified Benchmarks

### Qwen-3.5-4B (`HOLO` / `N5` / `Phase 11–12` / `V50 Dark-Space`)

| Experiment | Scale / Keys | Speed | Measured Result | Control / Null Drift |
|---|---:|---|---|---|
| `S3 HOLO v1.2` | `K = 8` (`368 KiB`) | `1.86 ms/fix` | `4/6` 0-error 3D renders (`3/6` base; `T01` loop 22.7k -> 6.0k chars) | `3/3` controls & `23/23` null `0.0` |
| `S3 HOLO v1.4` | `K = 14` (`644 KiB`) | `2.20 ms/fix` | `2/3` `think_on` 0-error (`Q01/Q03/Q10/Q13/Q14` fixed) | `3/3` controls & `24/24` null `0.0` |
| `N5 v5` Hygiene Reflexes | `K = 15` | `2.46 ms/fix` | Universal reflexes without testset strings | `24/24` null `max_logit_diff = 0.0` |
| Phase 11/12 (`N5 v5` + `GFM-0.2` + CFG) | `15 + 12` masks | Combined | `6/6` 0-error 3D renders (`4/4` Core + `2/2` OOD; `2/4` w/o CFG) | `0/3` false pulls, `24/24` null `0.0` |
| `V50` Dark-Space Memory | `N = 5,000` facts | `0.841 s` imprint | Selective unlearning `1,000/5,000` in **`0.9398 ms`** | **`0.0` drift** on remaining facts & prose |

### LFM3-1.7B (`v8` 3-Organ Native C++, 40 Disjoint Unseen Families)

| Configuration (`0` Weight Edits) | Strict Algorithmic PASS | Unit Tests | Regressions | Token Delta | Solo (`B=1`) Speed |
|---|---:|---:|---:|---:|---:|
| Raw Baseline | `20/40` (`50.0 %`) | — | — | — | — |
| `POS + NEG + TC-Guard v8` | **`33/40` (`82.5 %`)** (`35/40` nominal) | **`778/865`** | **`0/33` PASS, `0/778` tests** | **`-47,648t` (`-9.73 %`)** | **`308.18 tok/s`** (`40/40` EOS) |

---

## Proven Boundaries & Negative Evidence

1. **Unlocks latent capability — does not invent missing algorithms:** Surgical activation editing breaks loops, fixes local API/formatting traps, and stores/unlearns facts cleanly, but cannot synthesize absent global algorithms (e.g., `O(N^3)` interval DP or global 3D geometry topology).
2. **Dynamic batch-compaction drift:** Dynamic `B=8 -> 1` compaction with `LLAMA_FLASH_ATTN_TYPE_AUTO` introduces floating-point rounding drift across untouched slots when another slot finishes earlier/later. Validate production stability in fixed solo mode (`B=1`).
3. **Quantization scale shift:** `BF16` activation keys do not transfer 1:1 to `Q4` without native refitting (`~10x` scale mismatch).
4. **Always-on ungated adapters fail:** Ungated adapters collapse under the KKT silence trade-off (`0/1,080` held-out operating points).

---

## License

MIT License — see [LICENSE](LICENSE).

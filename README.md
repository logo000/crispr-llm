# CRISPR-LLM

**CRISPR-LLM explores how to correct recurring mistakes and keep facts up to date without retraining a language model.**

An [*imprint*](docs/MATHEMATICS.md) is a correction you can switch on and off.
When the model's internal signals (its *activations*) match a chosen pattern,
the imprint changes what the model is likely to write next.
The model's weights stay unchanged.

## What is this useful for?

- **Get a model out of a loop.** In [one HTML task](docs/QWEN35_4B_BENCHMARKS.md#2-stage-progression-s0-baseline-to-s3-holo-v14),
  Qwen3.5-4B produced 22,713 characters of repetitive text and no HTML.
  With the correction enabled, it produced a page that passed the rendering
  test. The same experiment found no change on three control prompts.
- **Remove outdated facts selectively.** If a support number changes, you
  want to remove the old number and keep the rest of the directory.
  The [V50 memory test](docs/QWEN35_4B_BENCHMARKS.md#4-dark-space-scaling-v42--v48--v50)
  found no measurable change in 4,000 entries after removing 1,000 others.
  This works on facts added through imprinting. The model retains what it
  learned during pretraining.

A new prompt can still trigger an unintended correction. Test both the
behavior you want to change and the responses you want to preserve.

> **Note:** This research is being published openly as-is rather than left in a drawer. There is no further time to maintain or expand it — if any of these implementations, measurements, or negative results help someone else, great; if not, that is fine too.

---

## Quickstart

Try selective removal with Python and NumPy. The [demo](examples/minimal_nullspace_imprint.py)
uses synthetic data, so you can run it without downloading a model.

```bash
python3 examples/minimal_nullspace_imprint.py
```

The demo stores 500 associations and removes 100. Two lines show how closely
the retrieved vectors still match their original targets, on average.

- `Remaining 400 recall cos` should be close to **1**. The retained entries still match.
- `Unlearned 100 mean cos` should be close to **0**. The removed entries show little
  average alignment with their old targets.

For the implementation details, see [gradient-free activation editing](docs/MATHEMATICS.md),
[modular sidechain cassettes](src/cassettes) and [long-context experiments](docs/CONTEXT_EXTENSION.md).

---

## Headline Verified Benchmarks (`0` Host Weight Edits, `0` Backprop)

### 1. Public SOTA, SWE-bench Lite & 1M-Scale Memory (`Qwen3.5-4B`)

| Benchmark / System | Scale | Measured Result | Control / Harm |
|---|---|---|---:|
| **Public SOTA (`V19`/`V20`, `n=144`)** | GSM8K-48 + MATH-500-48 + ARC-C-48 | `60.42 %` -> **`79.17 %`** (`V19`) -> **`81.25 %`** (`V20`: GSM8K **`93.75 %`**, ARC-C **`100.0 %`**) | `0.000 pp` (`V19`) / `-0.147 pp` (`V20`) |
| **SWE-bench Lite (`V22`, `n=32`, no oracle)** | Official `princeton-nlp/SWE-bench_Lite` | Valid diff `78.12 %` -> **`96.88 %`** (`+18.76 pp`), `tok_f1 +64.1 %`, think `-56.0 %` | **`0.000 pp`** PY harm |
| **12-Arm Causal XOR Proof (`V11.4`, `n=200`)** | Single-pass frozen `Qwen3.5-4B` | `ARM_5 = 100.0 %`, counterfactual flip `100.0 %`, OOD `100.0 %` vs linear `2.0 %` | `AUROC = 1.0`, `p <= 1.99e-59` |
| **`V14` 0-Backprop vs 60h SFT** | `427/427` tensors forensics | `2.3 s` sidechain closes **`54.2 %` of 60h-SFT HTML gap** (`PPL 4.61 -> 3.94`) | Frozen weights |
| **`V11.1` 1M SplitProtoVault** | **`1,048,576` prototypes** | **`122.35 MB` VRAM**, **`0.2501 ms` CUDAGraph**, `56.86 GB/s` hot-swap | Exact lookup |
| **`V11.3` 1M BasinKV (WHT-INT4)** | **1M-token context** | **`8.86 GB` RAM**, **`153.26 MB` active VRAM**, **`18/20` vs `17/20` BF16** | `73.22 %` PCIe overlap |
| **`V50` Dark-Space Fact Memory** | **`5,000` facts** | `0.841 s` imprint; selective unlearning `1,000/5,000` in **`0.9398 ms`** | **`0.0` drift** |
| **HOLO / N5 / Phase 11–12 (`Qwen3.5-4B`)** | `K=8..15` (`1.86–2.46 ms/fix`) | `4/6` (`HOLO v1.2`), `6/6` 0-error 3D renders w/ `GFM-0.2 + CFG` (`2/4` w/o CFG) | `24/24` null `0.0` |

### 2. LFM3-1.7B (`v8` 3-Organ Native C++, 40 Disjoint Unseen Families)

| Configuration (`0` Weight Edits) | Strict Algorithmic PASS | Unit Tests | Regressions | Token Delta | Solo (`B=1`) Speed |
|---|---:|---:|---:|---:|---:|
| Raw Baseline | `20/40` (`50.0 %`) | — | — | — | — |
| `POS + NEG + TC-Guard v8` | **`33/40` (`82.5 %`)** (`35/40` nominal) | **`778/865`** | **`0/33` PASS, `0/778` tests** | **`-47,648t` (`-9.73 %`)** | **`308.18 tok/s`** (`40/40` EOS) |

---

## Documentation & Code Map

- **Context Extension (Exact N4 Host-KV & 1M-Token BasinKV):** [docs/CONTEXT_EXTENSION.md](docs/CONTEXT_EXTENSION.md)
- **Output / Generation Extension & Patched `llama.cpp` Engine:** [docs/OUTPUT_EXTENSION_AND_ENGINE.md](docs/OUTPUT_EXTENSION_AND_ENGINE.md)
- **Patched `llama.cpp` Engine Hooks:** [llama_cpp_patch/README.md](llama_cpp_patch/README.md) (`+717/-3` unified patch against `8e23278`, `llama-membran.{cpp,h}`, `llama-qwen35-{gfm,loop}.{cpp,h}`, and `5` native C++ tools)
- **Runnable Demo:** [examples/minimal_nullspace_imprint.py](examples/minimal_nullspace_imprint.py)
- **Mathematics:** [docs/MATHEMATICS.md](docs/MATHEMATICS.md) & [docs/M1_KAPAZITAET.md](docs/M1_KAPAZITAET.md)
- **Dark-Space, 1M BasinKV, SplitProtoVault & Public SOTA:** [docs/DARKSPACE_AND_CONTEXT.md](docs/DARKSPACE_AND_CONTEXT.md)
- **Qwen-3.5-4B HOLO / N5 / Phase 11–12:** [docs/QWEN35_4B_BENCHMARKS.md](docs/QWEN35_4B_BENCHMARKS.md)
- **LFM3-1.7B `v8` Architecture:** [docs/LFM3_V8_ARCHITECTURE.md](docs/LFM3_V8_ARCHITECTURE.md)
- **Build & Reproduction:** [docs/REPRODUCTION.md](docs/REPRODUCTION.md)
- **Raw Verification JSONs:** `data/reports/`
- **Reference Lab Scripts:** `src/{gemma4,qwen35,qwen4,lfm3_v8,darkspace,context_kv,cassettes,future_mask_gfm}/` *(sanitized research scripts; adapt path placeholders `<membran>` / `<home>` to your local environment)*

---

## Proven Boundaries & Negative Evidence

1. **Unlocks latent capability — does not invent missing algorithms:** Surgical activation editing breaks loops, fixes local API/formatting traps, and stores/unlearns facts cleanly, but cannot synthesize absent global algorithms.
2. **Dynamic batch-compaction drift:** `B=8 -> 1` dynamic compaction with `LLAMA_FLASH_ATTN_TYPE_AUTO` introduces floating-point rounding drift across untouched slots when another slot terminates early/late. Always validate stability in fixed solo mode (`B=1`).
3. **Quantization transfer:** `BF16` activation keys do not transfer 1:1 to `Q4` without native refitting (`~10x` scale shift).
4. **Always-on ungated adapters fail:** Ungated adapters collapse under the KKT silence trade-off (`0/1,080` held-out operating points).

---

## License

MIT License — see [LICENSE](LICENSE).

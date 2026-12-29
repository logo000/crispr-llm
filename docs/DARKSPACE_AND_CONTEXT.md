# Dark-Space Memory, 1M-Token BasinKV, SplitProtoVault & Public SOTA Benchmarks

All numbers below are directly verified from `data/reports/qwen35_darkspace_paper_v1_abnahme.json` (frozen `Qwen/Qwen3.5-4B`, `0` host weight edits, `0` backpropagation).

---

## 1. 12-Arm Single-Pass Causal Proof (`V11.4`, `n = 200`)

Single-pass XOR-conjunction causal proof on frozen `Qwen/Qwen3.5-4B` (`weights SHA-256 identical`):

| Experimental Arm | Accuracy / Metric | Role |
|---|---:|---|
| `ARM_5` (Full Chain `A -> B1 -> B2 -> B3`) | **`100.0 %` (`200/200`)** | Full causal chain |
| `ARM_7A` (Same-Delta C Transplant) | **`100.0 %`** | Transplant sufficiency |
| `ARM_7B` (Counterfactual C Swap) | **`100.0 %` counterfactual flip** | Counterfactual causality |
| `ARM_8B` (Cross-Composition OOD) | **`100.0 %`** | No memorization / OOD generalization |
| `ARM_6` (Linear Additive Patch Falsifier) | `2.0 %` (`4/200`) | Falsifies naive linear patching |
| `ARM_8C` (Mediation Clamp Ablator) | `2.0 %` (`4/200`) | Confirms mediation |
| `ARM_8A` (Control) | `0.0 %` | Negative control |
| **Statistics** | **`Gate AUROC = 1.00000`**, **`McNemar p <= 1.99e-59`** | `10/10` pre-registered gates pass |

---

## 2. Official Public Benchmarks (`V19` / `V20` / `V22`, `0` Backprop)

### A. GSM8K / MATH-500 / ARC-Challenge (`n = 144`, `max_new_tokens = 2048`)

| Configuration | Macro Avg (`n=144`) | Highlights | Python Harm Gate |
|---|---:|---|---:|
| Base `Qwen3.5-4B` | `60.42 %` (`87/144`) | Baseline | `0.000 pp` |
| `V19` (`B_think_commit`) | **`79.17 %` (`114/144`, `+18.75 pp`)** | `MATH-500`: `52.08 %` (`2.08x` base) | **`0.000 pp`** |
| `V20` (`+2.546 MiB` Rank-64 `27B -> 4B` iface) | **`81.25 %` (`117/144`, `+20.83 pp`)** | `GSM8K`: **`93.75 %`**, `ARC-Challenge`: **`100.00 %`** | `-0.147 pp` |

### B. Official `princeton-nlp/SWE-bench_Lite` (`V22`, `n = 32`, No Oracle File Hint)

| Configuration | Valid Diff Rate | Token Edit F1 | Line F1 | Mean Think Tokens | Python Harm |
|---|---:|---:|---:|---:|---:|
| `ARM_0` Base `4B` | `78.12 %` (`25/32`) | `0.1600` | `0.0287` | `763.1` | `0.000 pp` |
| `ARM_1` (`B_think_commit`) | **`96.88 %` (`31/32`, `+18.76 pp`)** | **`0.2625` (`+64.1 %`)** | **`0.0498` (`+73.5 %`)** | **`335.6` (`-56.0 %`)** | **`0.000 pp`** |

*(Honest negative finding: adding the `V20` 27B interface in `ARM_2` dropped `file_loc@1` from `56.25 %` to `46.88 %` and `line_f1` to `0.0156`.)*

### C. `V14` DeltaW Forensics (0-Backprop vs 60h SFT)
- Comparing `ccore/Qwen3.5-4B-3D-Coder` minus `Qwen/Qwen3.5-4B` (`427/427` tensors, `global_rel_fro = 0.045365`): `lm_head`/`embed_tokens` have `r_eff = 8.27` (`56.55 %` combined energy) vs `L13–L19 mlp.gate_proj` `r_eff = 1178.9–1258.3`.
- A **`2.3 s` `0-backprop` sidechain** closes **`54.2 %` of the 60h-SFT HTML gap** (`PPL 4.6072 -> 3.9367`, HTML accuracy `84.980 % -> 89.317 %` vs `92.981 %` for 60h-SFT).

---

## 3. 1-Million-Scale Memory & Context Extension (`V11.1` / `V11.3` / `V50`)

| System | Scale | Footprint & Speed | Accuracy / Drift |
|---|---|---|---|
| **`V11.1` 1M SplitProtoVault** | **`1,048,576` prototypes** | **`122.35 MB` VRAM**, **`0.2501 ms` CUDAGraph**, `56.86 GB/s` hot-swap | Exact sparse prototype lookup |
| **`V11.3` 1M BasinKV (WHT-INT4)** | **1M-token context** | **`8.86 GB` RAM**, **`153.26 MB` active VRAM**, `73.22 %` PCIe overlap | **`18/20` vs `17/20` BF16** |
| **`V16` Cross-Gen Tri-Donor** | `16,376` unseen tokens, `6` domains | Closed-form | Val PPL `4.5594 -> 4.0521`, `<think>` PPL `31.98 -> 22.91`, `0.000 pp` PY harm |
| **`V42` / `V48` / `V50` Dark-Space** | `500` / `2,000` / **`5,000` facts** | `0.841 s` imprint (Rev 1.8), **`0.9398 ms`** selective unlearning (`1,000/5,000`) | **`0.0` drift** on remaining facts & prose |

---

## 4. Reference Implementations in This Repository

- **Standalone Runnable Demo:** `examples/minimal_nullspace_imprint.py` (NumPy, runs in `< 1 s`, demonstrates `P_null` Dark-Space imprint + exact Schur-complement selective unlearning).
- **Dark-Space (`src/darkspace/`):** `V24` sequential atlas, `V25` two-phase control, `V26` L1 tail gate, `V28` adaptive commitment, `V40` on-policy commit gate, `V42` `N=500`, `V48` `N=2000`.
- **Context/KV (`src/context_kv/`):** `eval_n4_exact_kv_proof.py`, `membran_v11_3_basinkv_n4_bench_a100.py`, `apply_continuous_batch_3000tps_patch.py`, `apply_v51d_cpp_patch.py`, `calibrate_lfm3_v51c.py`.
- **Sidechain Cassettes (`src/cassettes/`):** `cassette_v2_compiler.py`, `compile_15domain_sidechain_bank_v5.py`, `compile_typed_pyi_sidechains.py`, `compile_lfm3_cassettes_v54.py`.
- **Guided Feature Masks (`src/future_mask_gfm/`):** `gfm_n1_build_and_verify.py`, `gfm_n2_role_imprint_and_ablation.py`, `run_gfm_n4_n5_full.py`, `exp03/08b/15`.

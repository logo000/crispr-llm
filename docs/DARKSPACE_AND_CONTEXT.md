# Dark-Space Memory, Context/KV Extensions, Sidechain Cassettes & GFM

## 1. Dark-Space Fact Memory & Control (`src/darkspace/`)

The Dark-Space research line explores high-capacity, gradient-free storage in the orthogonal complement of principal prose/history covariance directions (`P_null`):

- `membran_v24_darkspace_atlas_sequential.py` — Sequential Dark-Space atlas mapping across layers.
- `membran_v25_twophase_darkspace_control.py` — Two-phase Dark-Space gating and control separation.
- `membran_v26_l1_tail_darkspace_gate.py` — Tail-readout L1 gating for sparse Dark-Space activation.
- `membran_v28_adaptive_darkspace_commitment.py` — Adaptive commitment thresholds.
- `membran_v40_onpolicy_darkspace_commit_gate.py` — On-policy Dark-Space commitment gating.
- `membran_v42_darkspace_scaling_n500_and_coexistence.py` — Scaling to `N = 500` facts with coexistence checks.
- `membran_v48_darkspace_scaling_n2000.py` — Scaling to `N = 2,000` facts (`V50` extends to `N = 5,000` facts in `0.841 s` with selective unlearning of `1,000/5,000` facts in `0.9398 ms` at `0.0` drift; verified in `data/reports/qwen35_darkspace_paper_v1_abnahme.json`).

---

## 2. Context & KV-Cache Extensions (`src/context_kv/`)

- `eval_n4_exact_kv_proof.py` — Exact KV-cache equivalence verification for N4 runs.
- `membran_v11_3_basinkv_n4_bench_a100.py` — BasinKV N4 long-context memory benchmark.
- `apply_continuous_batch_3000tps_patch.py` — High-throughput continuous-batching patch.
- `apply_v51d_cpp_patch.py` & `calibrate_lfm3_v51c.py` — Native C++ `V51c/d` calibration and patch tooling.

---

## 3. Modular Sidechain Cassettes (`src/cassettes/`)

Sidechain cassettes compile domain-specific modules that attach cleanly without editing host model weights:

- `cassette_v2_compiler.py` — General cassette v2 compiler.
- `compile_15domain_sidechain_bank_v5.py` — 15-domain sidechain bank compiler.
- `compile_typed_pyi_sidechains.py` — Typed `.pyi` API-stub sidechain compiler.
- `compile_lfm3_cassettes_v54.py` — LFM3 cassette compiler (`v54`).

---

## 4. Guided Feature Masks & Future-Mask CFG (`src/future_mask_gfm/`)

- `gfm_n1_build_and_verify.py`, `gfm_n2_role_imprint_and_ablation.py`, `run_gfm_n4_n5_full.py` — Guided Feature Mask (`GFM`) build, parity audit, and combined `N4`/`N5` evaluation (`6/6` 0-error 3D renders in Phase 11/12 when combined with plausibility-clamped future-mask CFG vs `2/4` without CFG).
- `exp03_self_future_coupling.py`, `exp08b_unified_multidomain_proof.py`, `exp15_grand_unified_15task_eval.py` — Self-future coupling, unified multidomain proof, and 15-task evaluation scripts.

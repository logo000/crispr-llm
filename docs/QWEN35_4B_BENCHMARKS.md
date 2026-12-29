# Qwen-3.5-4B Benchmarks — Correction Matrix (`HOLO` / `N5`) & Dark-Space (`V42`–`V50`)

## 1. Model & Scope Clarification

- **Target Model:** `Qwen3.5-4B-MTP-Q8_0` (hybrid DeltaNet + Attention architecture, distinct from `Qwen3-4B`).
- **Purpose of Imprinting:** Surgical, gradient-free local token switches and fact memory with `0.0` drift on untouched controls — **not** a claim of general coding-capability gains or a flat "+20 % overall" claim.

---

## 2. Stage Progression: `S0` Baseline to `S3 HOLO v1.4`

Evaluated on Three.js r170 3D scene generation (`T01`–`T03`, `think_on` / `think_off`) with strict control prompts (`C01`–`C03`) and `23–24` foreign null prompts.

| Stage | Architecture / Organ | Footprint & Imprint Time | 3D Render Results | Control & Null-Prompt Drift |
|---|---|---|---|---|
| `S0` Baseline | Frozen `Qwen3.5-4B` | — | `3/6` 0-error renders (`T01 think_on`: 22,713-char loop, 0 HTML; `T03`: 2× JS crash `Q04`/`Q05`) | `C01..C03` cached (`125.7–146.7 tok/s`) |
| `S1a` Receptor | `R1` DeltaNet (`55.52 MiB`) / `R2` Hybrid (`253.15 MiB`) | — | `1/6` (`R1`), `2/6` (`R2`); breaks `Q01` loop (`-81.7 %` / `-83.9 %`), `4/6` JS/API errors remain | Insufficient as standalone fix |
| `S2` V1 | 20-layer sidechain without KL | — | `0/6` to `1/6` (unregulated pass-0 norm damage) | `3/3` `C01..C03` bit-identical |
| `S3 HOLO v1.2` | `qwen35_matrix_fixes` (`K=8`) | `368.0 KiB`, `1.86 ms/fix` | **`4/6` 0-error renders** (`T01 think_on`: FAIL -> PASS, 22,713 -> 6,047 chars; `Q03` fixed) | `3/3` `C01..C03` `0.000000e+00` (`130.1–148.0 tok/s`), `23/23` null `0.0` |
| `S3 HOLO v1.3` | `qwen35_matrix_v13` (`K=13`) | `598.0 KiB`, `3.39 ms/fix` | Fixes `Q10` & `Q11b`; revealed harmful cross-orthogonalization between same-target keys | `3/3` `C01..C03` `0.0`, `324` null keys `max_diff = 0.0` |
| `S3 HOLO v1.4` | `qwen35_matrix_v14` (`K=14`) | `644.0 KiB`, `2.20 ms/fix` | **`2/3` `think_on` 0-error** (`T01` 0 err, `T03` 0 err; `Q13`/`Q14` fixed; `T02` 1 duplicate `const` err) | `3/3` `C01..C03` `0.0` (`128.2–145.8 tok/s`), `24/24` null (`302` keys) `0.0` |

### Matrix Coverage (`Q01`–`Q16`)
- **Fixed (`5`):** `Q01`, `Q03`, `Q10`, `Q13`, `Q14`
- **In Progress (`2`):** `Q07`, `Q08`
- **Open (`9`):** `Q02`, `Q04`, `Q05`, `Q06`, `Q09`, `Q11`, `Q12`, `Q15`, `Q16`

---

## 3. Universal `N5` Reflexes & Phase 11/12 Combined CFG Ablation

- **`N5 v4` (`K=13`):** `3.5 ms/fix`, universal hygiene reflexes without testset strings.
- **`N5 v5` (`K=15`):** `2.46 ms/fix` median, `max_logit_diff = 0.000000000e+00` across `24/24` null prompts.
- **Phase 11/12 Causal Ablation** (important: `6/6` is a **combined** result of `N5 v5` + `GFM-0.2` 2-loop config router + 12-module primitive mask bank + Plausibility-Clamped Future-Mask CFG `omega=0.75, alpha=1.8`, **not** `N5` alone):

| Arm | Core-4 3D (`T01..T04`) | OOD Zero-Shot 3D (`T08`, `T10`) | Controls (`C01..C03` & 24 Null) |
|---|---|---|---|
| `arm11a` (Passive 2-loop, no CFG) | `2/4` (`T01` fail, `T02` ok, `T03` 1 JS err, `T04` ok) | — | `0` false pulls |
| `arm11b` (`N5 v5` + `GFM-0.2` + Clamped CFG) | **`4/4`** (`js_errors = 0` on all 4) | **`2/2`** (Suspension Bridge, Japanese Pagoda) -> **`6/6` total** | `0/3` false pulls, `24/24` null `0.0` |

*(Note: Separate scoreboard rows `MC_BAL64 27->34/64`, `MC_THINK16 7->11/16`, and `MATH_EVAL12 0->3/12` stem from closed-form LoRA operators `P5`/`P6`/`p8`, not from HOLO/N5 token imprinting.)*

---

## 4. Dark-Space Scaling (`V42` / `V48` / `V50`)

| Version | Stored Facts (`N`) | Imprint Time | Selective Unlearning | Prose / Control Drift |
|---|---:|---|---|---|
| `V42` | `500` | Sub-second closed-form | — | Coexistence verified, `0.0` prose drift |
| `V48` | `2,000` | Closed-form scaling | — | Verified in `src/qwen35/membran_v48_darkspace_scaling_n2000.py` |
| `V50` | `5,000` | `0.841 s` (Rev 1.8) / `19.04 s` (V50) | **`1,000 / 5,000` in `0.9398 ms`** | **`0.0` drift** on remaining facts & prose |

---

## 5. Proven Boundaries

1. Local token switches do **not** solve global 3D geometry/topology design (`Q15`, `Q16`) or deep scope/architecture bugs (`Q04`, `Q09`, `Q11`).
2. `BF16` activation keys do not transfer 1:1 to `Q4` quantization (`10x` scale mismatch; native `Q4` refit required).
3. Always-on ungated weight adapters fail on the KKT silence front (`0/1,080` held-out operating points).

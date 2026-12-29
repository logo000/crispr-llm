# Build & Reproduction Guide

## Prerequisites

- **GPU:** NVIDIA CUDA-capable GPU (`>= 16 GiB` VRAM recommended for `LFM3-1.7B-BF16` and `Qwen3.5-4B-Q8_0`)
- **Compiler:** `g++` (C++17, OpenMP, AVX2) + CUDA Toolkit (`libcudart`)
- **Inference Engine:** Unmodified `llama.cpp` (`libllama.so.1`, `libggml`, `libggml-base`)
- **Python:** Python `3.10+` with `torch`, `numpy`, `scipy`

Model weights (`.gguf`) and binary organ files (`.bin`, `.holo`) are intentionally excluded from this repository.

---

## 1. Gemma-4-E2B Live Imprinting (`src/gemma4/`)

- `live_imprint.py` — Cleanest non-circular live-imprint pipeline (`0.76 ms` core solve, `218–220 ms` median incl. key forward).
- `instant_imprint.py`, `late_holo7.py`, `behavior_imprint_organ.py` — Early prototypes and behavior-organ experiments.

## 2. Qwen-3.5-4B Correction Matrix & Dark-Space (`src/qwen35/`)

- **HOLO Correction Matrix:** `qwen35_instant_imprint.py` (`v1.2`), `qwen35_instant_imprint_v13.py`, `qwen35_instant_imprint_v14.py`
- **Universal Hygiene Reflexes:** `build_n5_v4_hygiene.py`, `phase11_build_n5_v5.py`
- **Dark-Space Scaling (`V9` / `V42` / `V48`):** `membran_v9_2_postnorm_lab.py`, `membran_v42_darkspace_scaling_n500_and_coexistence.py`, `membran_v48_darkspace_scaling_n2000.py`

*(Note: Path placeholders such as `<membran>` and `<home>` in the sanitized scripts should be pointed to your local model/workspace directory before running.)*

## 3. Qwen-4 Holo4s (`src/qwen4/`)

- `imprint_holo4s.py` — Organ builder for 4-stream Holo4s.
- `qwen4_holo4s_tool.cpp` — Native C++ inference tool.

## 4. LFM3-1.7B `v8` Native C++ Runtime (`src/lfm3_v8/`)

### Compile `praegung_dual_v8_driver.cpp`
```bash
g++ -O3 -march=native -ffp-contract=off -fopenmp -std=c++17 \
  -Wall -Wextra -Wno-deprecated-declarations \
  -I src/lfm3_v8 \
  -I <llama.cpp>/include \
  -I <llama.cpp>/ggml/include \
  src/lfm3_v8/praegung_dual_v8_driver.cpp \
  -L <llama.cpp>/build/bin \
  -Wl,--no-as-needed -lllama -lggml -lggml-base -ldl -lcrypto -lcudart \
  -o praegung_dual_v8_run_bin
```

### Build Organs
```bash
python3 src/lfm3_v8/build_multifam_praegung_v8.py
```

### Verification Checklist
- Confirm all 6 startup unit tests pass on binary launch.
- Verify `0-ULP` bit-equality on silent control slots in solo mode (`B=1`).
- Inspect raw generated code for sample-hardcoding before reporting pass rates.

# Patched `llama.cpp` Hooks (`CRISPR-LLM` Engine Layer)

Exact patchset and native C++ modules against upstream [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) commit **`8e23278c7c36f4429fb237467d50e2935a91e655`** (`15` modified files, `+717 / -3` lines).

## Contents

- `llama_cpp_8e23278.patch` — Unified diff adding hooks to:
  - `include/llama.h`, `src/llama-context.{cpp,h}`, `src/llama-model.{cpp,h}`
  - `src/llama-kv-cache.{cpp,h}`, `src/llama-kv-cache-iswa.cpp`, `src/llama-memory-hybrid.cpp`, `src/llama-memory-recurrent.cpp`
  - `src/models/gemma4.cpp` (`+298`), `src/models/qwen35.cpp` (`+121`), `src/models/lfm3.cpp` (`+10`)
- `src/` — New native engine modules:
  - `llama-membran.{cpp,h}` — Core activation imprinting & sidechain hook engine
  - `llama-qwen35-gfm.{cpp,h}` — Qwen-3.5 Guided Feature Mask (`GFM`) runtime
  - `llama-qwen35-loop.{cpp,h}` — Qwen-3.5 loop-imprint runtime
- `examples/` — Native C++ tools & benchmarks:
  - `membran-kvpull/`, `membran-pull-e2e/`, `membran-real-bench/`, `membran-sidechain/`, `membran-verify/`

## How to Apply & Build

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 8e23278c7c36f4429fb237467d50e2935a91e655

# Apply engine patch and copy new modules + examples
git apply /path/to/crispr-llm/llama_cpp_patch/llama_cpp_8e23278.patch
cp /path/to/crispr-llm/llama_cpp_patch/src/* src/
cp -r /path/to/crispr-llm/llama_cpp_patch/examples/* examples/

# Build with CUDA
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

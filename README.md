# lfm3-cuda: Native Blackwell (`sm_120a`) CUDA Engine for LFM3-1.7B + DSpark

Purpose-built CUDA 13.5 (`sm_120a`) inference engine and OpenAI-compatible HTTP server for [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) with [`rasyosef/LFM3-1.7B-DSpark`](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark) speculative decoding on NVIDIA Blackwell consumer GPUs.

On an **RTX 5070 12 GB** (`517 GB/s` D2D bandwidth, Ryzen 7 7800X3D, Windows 11), **lfm3-cuda v4.2** reaches **1,747 tok/s** on multi-step math, **1,539 tok/s** on chat (**4.1 ms TTFT**, **38.5 ms wall**), **1,039–1,114 tok/s** on 4-turn agent tool loops, **501.0 GB/s** sustained NVFP4 GEMM bandwidth (**97.0%** of hardware D2D roofline), and **2.86 GiB** process VRAM at **128K context** (`KLD 0.000139`, `64/64` exact greedy match vs FP16).

- **Benchmark & optimization hub:** [`Sypher760-gif/local-llm-optimizations`](https://github.com/Sypher760-gif/local-llm-optimizations)
- **MoE Blackwell contributions:** [`Sypher760-gif/basalt`](https://github.com/Sypher760-gif/basalt)
- **Mobile runtime comparison (iPhone 17 Pro Metal vs `llama.cpp`):** [`Sypher760-gif/iphone-llm-runtime`](https://github.com/Sypher760-gif/iphone-llm-runtime)

---

## Measured Progression (RTX 5070 12 GB, `128K` Context)

Hello, Math, 4-Turn Tool Loop, JSON Extract, and `8K`/`16K` long-context numbers below come directly from the staged raw JSON runs in [`benchmarks/`](benchmarks/) (`temp=0.1, top_k=50, repeat_penalty=1.0, seed=42`). Process VRAM (`2.86 GiB` / `2.43 GiB`), `64`-token KV KLD vs FP16, `501.0 GB/s` GEMM bandwidth, and `32K`/`64K` warm decode rows are reported engineering measurements from standalone profiler/eval runs on the same RTX 5070 12 GB setup (see [`benchmarks/profile_v4_final.txt`](benchmarks/profile_v4_final.txt) for raw `pos=128..65,500` round and GQA kernel timings).

| Metric / Workload | Vulkan `Q8_0` (`32K` baseline) | Patched `llama.cpp` `Q5_K_M` + DSpark | `lfm3-cuda` v1 `FP16` KV (`LinK6`) | **`lfm3-cuda` v4.2 `Q8_32` KV + `DeepTree8` (Default)** | `v4.2` `Q8_32` (`DeepTree16`) | `v4.2` `NVFP4` KV (`DeepTree8`) |
|---|---:|---:|---:|---:|---:|---:|
| **Process / GPU VRAM** | `3,933 MiB` (`32K`) | `5,345 MiB` (`128K`) | `~5.88 GiB` | **`~2.86 GiB`** (`3,986 MiB` total) | `~2.86 GiB` | **`~2.43 GiB`** (`3,557 MiB` total) |
| **KV KLD vs FP16** (`64`-tok) | `0.000000` | — | `0.000000` (`64/64`) | **`0.000139`** (`64/64` exact) | `0.000139` (`64/64`) | `0.000207` (`47/64`) |
| **Hello** (TTFT / Wall / Srv t/s) | `40 ms / 470 ms / 231` | `28.7 ms / 173 ms / 632` | `18.7 ms / 69.7 ms / 1,209` | **`4.1 ms / 38.5 ms / 1,539`** | `15.6 ms / 57.3 ms / 1,359` | `4.8 ms / 54.4 ms / 1,302` |
| **Math 3/3** (med srv t/s) | `3/3` (`226`) | `3/3` (`809`) | `3/3` (`1,408`) | **`3/3` (`1,747`)** | `3/3` (`1,733`) | `3/3` (`1,717`) |
| **4-Turn Tool Loop** (wall / med) | `1,850 ms / 222` | `798 ms / 508` | `580 ms / 856` | **`406.5 ms / 1,039`** | **`382.0 ms / 1,114`** | `399.2 ms / 1,065` |
| **JSON Extract** | `PASS` (`225`) | `PASS` (`741`) | `PASS` (`1,369`) | **`PASS` (`1,360`)** | `FAIL` *(1536 think cap)* | `FAIL` *(1536 think cap)* |
| **8K Cold PP / Warm Decode** | `— / 216` | `— / 605` | `11.9K / 794` | **`20.7K / 917`** | **`20.8K / 908`** | **`20.8K / 1,017`** |
| **16K Cold PP / Warm Decode** | `— / 208` | `— / 590` | `9.5K / 588` | **`18.0K / 904`** | **`18.1K / 798`** | **`18.2K / 893`** |
| **32K / 64K Warm Decode** | — | — | — | **`805 / 576`** | `665 / 521` | `724 /` **`637`** |

> Peak linear greedy mode (`SpecMode=5`, `K=7` on v1 `FP16`) reached **1,338.9 t/s** median Math (**1,605.1 srv / 1,651.7 cli tok/s** on the fastest Math prompt `bottles`) and **905.5 t/s** Hello ([`eval_sm120_lin7.json`](benchmarks/eval_sm120_lin7.json)).

---

## Microsecond Speculative-Round Breakdown (`profile_v4_final.txt`)

Measured per-round (`LinK6`, `M=7`, PDL enabled, Split-K=3 enabled) from [`benchmarks/profile_v4_final.txt`](benchmarks/profile_v4_final.txt):

| Context Position | `FP16` KV Round (`7×FullGQA`) | **`Q8_32` KV Round (`7×FullGQA`)** | `FP8_32` KV Round (`7×FullGQA`) | `NVFP4` KV Round (`7×FullGQA`) |
|---:|---:|---:|---:|---:|
| `pos = 128` | `2,461.0 µs` (`38.6 µs`) | **`2,439.1 µs` (`30.9 µs`)** | `2,437.1 µs` (`28.9 µs`) | `2,439.1 µs` (`30.5 µs`) |
| `pos = 8,192` | `2,910.0 µs` (`346.5 µs`) | **`2,786.1 µs` (`230.1 µs`)** | `2,782.1 µs` (`224.6 µs`) | `2,776.6 µs` (`186.6 µs`) |
| `pos = 16,384` | `3,188.9 µs` (`614.6 µs`) | **`2,975.3 µs` (`400.9 µs`)** | `2,966.0 µs` (`392.8 µs`) | `2,946.5 µs` (`375.6 µs`) |
| `pos = 65,500` | `4,884.9 µs` (`2,351.6 µs`) | **`4,045.2 µs` (`1,514.5 µs`)** | `4,013.1 µs` (`1,477.4 µs`) | `3,935.0 µs` (`1,357.4 µs`, **3.94×** vs v1) |

---

## Architecture & Kernel Design

### 1. Blackwell `sm_120a` W4A4 Block-Scaled NVFP4 GEMM ([`src/nvfp4_kernels.cuh`](src/nvfp4_kernels.cuh))
- Uses `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3` (`E2M1` activations and weights with block-16 `UE4M3` micro-scales, packed offline by [`tools/pack_lfm3.py`](tools/pack_lfm3.py) into `1,728.5 MB`).
- **Zero-SHMEM `__ldg` `W=1` GEMM:** At speculative verify batch sizes (`M <= 8`), staging weights through shared memory adds latency and register pressure. Streaming packed tiles directly via `__ldg` (`1 warp/block`) reaches **501.0 GB/s** (**97.0%** of RTX 5070 D2D bandwidth).
- **Split-K=3 SM-balanced `N=2048` GEMMs:** `ffn_dn`, `wo`, `conv_out`, `dsp_fc`, `dsp_wo`, and `dsp_ffn_dn` emit `384 CTAs = 8.00 waves` exact on 48 SMs instead of `2.67` waves, saving `92 µs/round` with `KLD 0.00000000` when paired with `fused_post_res_next_norm_quant_kernel<3>`.

### 2. Partial-RoPE-Aligned KV Cache (`Q8_32`, `FP8_32`, `NVFP4`, `Q8K+NVFP4V`) ([`src/lfm3_ops.cuh`](src/lfm3_ops.cuh))
- LFM3 uses `partial_rotary_factor = 0.5` NeoX RoPE, producing **40–245× dynamic-range gaps** between rotated 32-dim blocks (`[0..31]`, `[64..95]`) and NoPE blocks (`[32..63]`, `[96..127]`).
- Aligning per-block-32 scales (`Q8_32` / `FP8_32`, `136 B/head`, zero-SHMEM warp writes, keeping the 8 tiny `cap=512` SWA layers in `FP16`) cuts 128K process VRAM from **5.88 GiB → 2.86 GiB** at `KLD 0.000139` (`64/64` exact greedy match vs FP16).

### 3. 2-Head-Packed `BK=32` Tensor Core FlashDecoding-M GQA ([`src/lfm3_ops.cuh`](src/lfm3_ops.cuh))
- `gqa_flash_splitk_packed2h_kernel` packs `2 Q-heads × 8 tokens = 16 rows` into one `mma.m16n8k16` tile (`64` threads/CTA, `17.4 KB` SMEM, `n_sp = 48` → `192 CTAs = 4.00 CTAs/SM` exact) with stride-136 bank-conflict-free SMEM and `__any_sync` alpha-rescale skipping, speeding up 64K attention **3.53× (`Q8_32`) / 3.94× (`NVFP4`)**.

### 4. CUDA 13.5 Conditional `WHILE` Graph, PDL & Split-V Top-K Sampler ([`src/lfm3_api.cu`](src/lfm3_api.cu), [`src/lfm3_engine.cu`](src/lfm3_engine.cu))
- **Hardware PDL (`griddepcontrol`):** Overlaps producer RMSNorm/SwiGLU with dependent GEMM weight prefetches.
- **Persistent Conditional `WHILE` Graph:** `DSpark Inject` → `4-layer DSpark` → `32K Markov Head + d2t` → `24-layer Target Verify` → `128K lm_head` → `Exact Strided Split-V Top-K Gumbel-Max Sampler` (`22.3 µs`) → `O(1) ShortConv/KV rollback`, terminating immediately on EOS without wasted rounds or graph re-capture (`d_max_gen`, `d_temp`, `d_topk`, `d_seed` live in device memory).
- **`DeepTree8` (`SpecMode=3`) & Server TTFT Fix ([`server/lfm3_fast_server.py`](server/lfm3_fast_server.py)):** Top-2 branching at depth 1 inside `M_TILES=1` (`M=8`) plus streaming SSE parsing fixes and `TCP_NODELAY` cut Hello TTFT from **18.7 ms → 4.1 ms**.

---

## Key Rejected Paths & Compiler Traps

| Alternative / Bug | Measured Impact | Why Rejected / Fix |
|---|---|---|
| `NVFP4-W4A16` (`m16n8k16`) & `MXFP4-W4A8` (`mxf8f6f4`) | `277 GB/s` (`3.42 ms`) & `239 GB/s` (`3.78 ms`) | `mxf4nvf4` `W4A4` (`501 GB/s`) is `1.66–1.84×` faster on RTX 5070 silicon |
| Block-16 Hadamard rotation (`H16`) | `0.91–0.95×` worse relative error | Block-16 NVFP4 already isolates local outliers cleanly |
| `BK=32, n_sp=24` / `BK=16, n_sp=96` GQA | `2,612 µs` / `+194 µs` vs `1,357 µs` @ 64K | Too few warps/SM vs excessive split-K combine barrier cost |
| CUDA 13.5 `mma_m16n8k64_nvf4` `=f` asm constraint | `+80 µs/round` overhead | Changed accumulator constraints from output-only `=f` to read-modify-write `"+f"` |
| `nvcc` Markov tile loop unroll-by-2 | `0/63` tree drafts accepted | Added `#pragma unroll 1` (`51/12` accepted) |
| Warp shuffle `top3_insert` duplicate lanes | Duplicate top-3 indices | Guard `if (idx < 0 || idx == i0 || idx == i1 || idx == i2) return;` |

---

## Repository Layout

- [`src/nvfp4_kernels.cuh`](src/nvfp4_kernels.cuh) — `sm_120a` `mxf4nvf4` GEMMs, fused norm/quant, SwiGLU+quant, Split-K=3 kernels
- [`src/lfm3_ops.cuh`](src/lfm3_ops.cuh) — Partial-RoPE KV quantization, 2-head-packed FlashDecoding-M Split-K GQA, ShortConv, Split-V Top-K sampler
- [`src/lfm3_engine.cu`](src/lfm3_engine.cu) — Full 24-layer LFM3 + 4-layer DSpark CUDA graph runtime & KV/checkpoint management
- [`src/lfm3_api.cu`](src/lfm3_api.cu) — C DLL wrapper + CUDA 13.5 device-side conditional `WHILE` loop
- [`server/lfm3_fast_server.py`](server/lfm3_fast_server.py) — OpenAI-compatible HTTP/SSE server (`/health`, `/props`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`)
- [`tools/pack_lfm3.py`](tools/pack_lfm3.py) — Offline GGUF (`LFM3-1.7B-Q8_0.gguf` + `LFM3-1.7B-DSpark-Q8_0.gguf`) → `.nvf4` packer
- [`scripts/build.ps1`](scripts/build.ps1) — Windows CUDA `sm_120a` shared-library build script
- [`patches/llama-cpp-lfm3-sm120-dspark.patch`](patches/llama-cpp-lfm3-sm120-dspark.patch) — Phase-1 `llama.cpp` `sched_alt` + GPU 32K Markov head patch (`225 → 809 t/s`)
- [`benchmarks/`](benchmarks/) — Raw JSON evals and `profile_v4_final.txt`

---

## Quickstart (Windows + NVIDIA Blackwell `sm_120a`)

### Prerequisites
- NVIDIA Blackwell GPU (`sm_120a`, e.g., RTX 5070 / 5090 / RTX PRO 6000)
- CUDA Toolkit 13.5 (tested) + Visual Studio C++ x64 Native Tools build environment
- Python 3.10+ with `numpy`, `jinja2`, `tokenizers`

### 1. Build `lfm3_cuda.dll`
From an **x64 Native Tools Command Prompt for VS** (so `cl.exe` is on `PATH`, and with `nvcc` on `PATH` or `CUDA_BIN_DIR` / `CUDA_PATH` set):
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build.ps1
```

### 2. Pack weights and place tokenizer assets
Download the Q8_0 GGUF weights and tokenizer/template assets:
- Target GGUF: [`LFM3-1.7B-Q8_0.gguf`](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/main/LFM3-1.7B-Q8_0.gguf) (`LiquidAI/LFM3-1.7B-GGUF`)
- DSpark GGUF: [`LFM3-1.7B-DSpark-Q8_0.gguf`](https://huggingface.co/rasyosef/LFM3-1.7B-DSpark-GGUF/blob/main/LFM3-1.7B-DSpark-Q8_0.gguf) (`rasyosef/LFM3-1.7B-DSpark-GGUF`)
- Tokenizer & chat template (`tokenizer.json`, `chat_template.jinja`): [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B)

Place `tokenizer.json` and `chat_template.jinja` under `models/`, then run:
```powershell
mkdir models -Force
python tools/pack_lfm3.py `
  --target path\to\LFM3-1.7B-Q8_0.gguf `
  --dspark path\to\LFM3-1.7B-DSpark-Q8_0.gguf `
  --out models\lfm3-1.7b-sm120.nvf4
```

### 3. Run the server
```powershell
python server/lfm3_fast_server.py --port 8091 --ctx-size 131072 --kv-type q8 --spec-mode 3
```
Flags:
- `--kv-type`: `q8` (default `Q8_32`, `~2.86 GiB`, `KLD 0.000139`), `fp8`, `nvfp4` (`~2.43 GiB`), `q8k4v`, `fp16`
- `--spec-mode`: `0` (nospec), `1` (Linear `K=5`), `2` (Linear `K=6`), `3` (`DeepTree8`, default), `4` (`DeepTree16`), `5` (Linear `K=7`)

## License & Attribution

MIT License — see [`LICENSE`](LICENSE).

[`patches/llama-cpp-lfm3-sm120-dspark.patch`](patches/llama-cpp-lfm3-sm120-dspark.patch) is a Phase-1 reference patch developed against a `llama.cpp` fork with LFM3 + DSpark (`src/models/dspark.cpp`, `src/models/dflash.cpp`) support; upstream `llama.cpp` is Copyright (c) 2023-2024 The ggml authors under the [MIT License](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE).

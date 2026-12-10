# Phase 1 notes: wamos

## Results

"Environment" = the file name in `environments/`.

| Date | Environment | What version (short) | Baseline (ms) | Mine (ms) | Speedup | PASS? |
|---|---|---|---|---|---|---|
| 12-08 | wamos-nitro-an515-58 | v1: 128x128 tiles, 8x8 per thread, prefetch, gate fused, warp-per-row + no-atomic column sums (3 kernels) | 75.447 | 8.342 | 9.04x | PASS (5/5) |
| 12-08 | colab-t4 | v1 (same code) | 74.026 | 8.831 | 8.38x | PASS (5/5) |

**Best result so far:** wamos-nitro-an515-58 (RTX 3050 Laptop), **8.342 ms, 9.04x**, PASS 5/5 (runs 8.311 to 8.472 ms; max rel err 9.84e-06). Log: [`logs/run-20261208-172215.txt`](logs/run-20261208-172215.txt)

On the common Colab T4: **8.831 ms, 8.38x**, PASS 5/5 (runs 8.785 to 8.919 ms). Same GPU type as the other Phase 1 results: haikal 12.51 ms (5.42x), dy_seo 16.968 ms (4.34x), so the gain comes mainly from the code.

Compiler report (`-Xptxas -v`): matmul_gate_kernel 126 registers, 8.3 KB shared memory, **0 spills**; rownorm_partial_kernel 80 registers, 32 KB shared; finish_columns_kernel 38 registers.

## What I did, per stage

### Stage 1: matrix multiply

- **Shared-memory tiling, 128x128 output tile per block, k-step 8.** Each block loads a 128x8 tile of X and an 8x128 tile of W into shared memory once, and all 128x128 outputs reuse it. The naive kernel re-reads every X/W value from DRAM for each output.
- **8x8 register blocking.** Each of the 256 threads computes 64 outputs in registers. Per k step it reads 8 X values and 8 W values from shared memory and does 64 multiply-adds (each value reused 8 times).
- **Split 4+4 layout.** A thread's 8 rows (and 8 columns) are two groups of 4 that are 64 apart. Threads reading a shared tile row then read consecutive addresses (no bank conflicts), and the final stores of a warp are contiguous.
- **float4 loads and stores; X tile stored transposed with +4 padding** (so each thread reads its rows as one float4, and the transposed store has no bank conflicts).
- **Register prefetch.** The next tile is loaded from DRAM into registers while the current tile is being multiplied, hiding memory latency.

### Stage 2: gate

- Fused into the matmul: applied to the 64 results in registers right before storing, so Y is never written to or read back from DRAM (saves 64 MB write + 64 MB read).

### Stage 3: row normalize

- One warp per row: each lane reads 8 float4 (coalesced), the row max is found with 5 `__shfl_xor_sync` steps, and the row is scaled by `1 / max` while still in registers. R is never stored.

### Stage 4: column sum

- Each block (64 rows) keeps per-column partial sums in registers, combines its 8 warps in shared memory and writes 1024 partial sums. A small last kernel adds the 256 partial rows and **overwrites** `out`: no memset, no atomics, same result every run.

### Fusion (combining kernels)

- Number of kernels in my `run()`: 3 (no memset). Naive: 5 kernels + memset.

## What didn't work (and why I think so)

- Nothing yet: v1 passed on its first run on both GPUs. Slower or failed tuning experiments (see below) will be listed here.

## Team comparison on Colab T4 (12-08)

All files built and timed in the same Colab session (notebook step 6, 5 runs each, median):

| Code | Result | Time (ms) | Speedup | Baseline (ms) | Min-max (ms) | Max rel err |
|---|---|---|---|---|---|---|
| **wamos** (`(W)main.cu`) | PASS | **8.908** | **8.35x** | 74.366 | 8.900 to 8.946 | 9.89e-06 |
| `main (1).cu` (unlabeled; same error value as wamos, probably a second copy of it) | PASS | 9.165 | 8.17x | 74.856 | 9.157 to 9.180 | 9.89e-06 |
| haikal (`(H)main.cu`) | PASS | 13.709 | 5.32x | 72.998 | 13.693 to 13.721 | 9.55e-06 |
| dy_seo (`(S).cu`) | PASS | 17.185 | 4.31x | 74.095 | 17.087 to 17.199 | 9.95e-06 |

On the same GPU, wamos is about 1.5x faster than haikal and 1.9x faster than dy_seo. ziyun and zhaoanni were not included in this run.

## Code vs device

- Same code, two GPUs: RTX 3050 Laptop 9.04x, Colab T4 8.38x. The laptop gives a slightly higher speedup.
- Same GPU (Colab T4), different code: mine 8.831 ms / 8.908 ms, haikal 12.51 ms / 13.709 ms, dy_seo 16.968 ms / 17.185 ms (their own runs / the side-by-side run above). Most of the gain comes from the code (bigger 128x128 tiles, 8x8 outputs per thread, register prefetch).

## Things I'd like to try next

- Tune tile sizes on my GPU (e.g. 128x64, BK = 16) and check register spills (`-Xptxas -v` output in the log).
- Double buffering with `cp.async` (Ampere).
- Compute the row max inside kernel 1 to save one pass over Z.

## Sources and AI tools used

- Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog": tiling, register blocking, vectorized loads.
- Mark Harris, "Optimizing Parallel Reduction in CUDA": warp-level reductions.
- NVIDIA CUDA C++ Programming Guide: shared memory, warp shuffle functions.
- Ideas from teammates' Phase 1 code: dy_seo (no-atomic partial sums + final kernel that overwrites `out`), haikal (warp-per-row with float4).
- Claude (Anthropic): wrote this v1 `main.cu`, the run scripts and this NOTES draft, based on my GPU (RTX 3050 Laptop) and the repo rules. I need to read it, run it, and be able to explain it.

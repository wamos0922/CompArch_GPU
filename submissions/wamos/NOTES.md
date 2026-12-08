# Phase 1 notes: wamos

## Results

"Environment" = the file name in `environments/`.

| Date | Environment | What version (short) | Baseline (ms) | Mine (ms) | Speedup | PASS? |
|---|---|---|---|---|---|---|
| 12-08 | wamos-nitro-an515-58 | v1: 128x128 tiles, 8x8 per thread, prefetch, gate fused, warp-per-row + no-atomic column sums (3 kernels) | 75.447 | 8.342 | 9.04x | PASS (5/5) |
| | colab-t4 | v1 | | | | |

**Best result so far:** wamos-nitro-an515-58 (RTX 3050 Laptop), **8.342 ms, 9.04x**, PASS 5/5 (runs 8.311 to 8.472 ms; max rel err 9.84e-06). Log: [`logs/run-20261208-172215.txt`](logs/run-20261208-172215.txt)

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

-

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

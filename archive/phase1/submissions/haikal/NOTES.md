# Phase 1 notes: haikal

Fill this in as you go. It's used in the comparison meeting, for your personal report, and for the presentation.

## Results

Add a row every time you measure something meaningful. "Environment" = the file name in `environments/` (e.g. `colab-t4`, `haikal-nitro-v`).

| Date | Environment | What version (short) | Baseline (ms) | Mine (ms) | Speedup | PASS? |
|---|---|---|---|---|---|---|
| 12-06 | colab-t4 | naive (unchanged); baseline taken from the v1 run, naive not run separately | 67.797 | 67.797 (= baseline) | 1.00x | PASS |
| 12-06 | colab-t4 | v1: 2 kernels (matmul+gate fused, rownorm+colsum fused) | 67.797 | 12.51 | 5.42x | PASS |

**Best result so far:** colab-t4 (Tesla T4), 12.51 ms, 5.42x, PASS (median of 5 runs; run times 12.501 to 12.519 ms)

## What I did, per stage

For each stage: the technique, why it should be faster, and the time effect if you know it
(e.g. from timing with only that change, or from a profiler). So far only the whole v1 was timed (baseline 67.797 ms to 12.51 ms); the effect of each single change is not measured separately.

### Stage 1: matrix multiply

- **Shared-memory tiling, 64x64 output tile per block, K step 8.** The naive kernel reads a row of X and a column of W from DRAM for every output element (about 2x1024 loads per output). With tiling, a block loads each X/W tile once into shared memory and all 64x64 outputs reuse it, so DRAM traffic drops by roughly the tile size.
- **Register blocking 4x4.** Each thread computes 16 outputs and keeps the sums in registers. Per k step it reads 4 values of X and 4 of W from shared memory and does 16 FMAs, so every shared-memory value is reused 4 times.
- **Memory access details.** W tile loaded with `float4` (coalesced); X tile stored transposed in shared memory so each thread reads its 4 rows as one `float4`; `+4` padding on that array to avoid bank conflicts on the transposed store.

### Stage 2: gate

- **Fused into the matmul epilogue.** After a thread finishes its 4x4 sums it applies `z = y / (1 + exp(-(y + b[j])))` directly and writes Z (as `float4`). Y is never written to DRAM or read back (saves a 64 MB write + 64 MB read, and one kernel launch).

### Stage 3: row normalize

- **One warp per row.** The 32 lanes read the row with consecutive `float4` loads (coalesced), 8 `float4` per lane, kept in registers. The row max of |Z| is a warp-shuffle reduction (`__shfl_xor_sync`), no shared memory. The row is read from DRAM once for both the max and the normalization.
- Same `1e-12` floor as the naive code. R is never stored: normalizing is `Z * (1/max)` applied while summing.

### Stage 4: column sum

- Each lane keeps the running sums of its 32 columns in registers across the rows its warp handles (8 rows per warp, 64 rows per block). The 8 warps of a block are combined through shared memory (32 KB), then **one `atomicAdd` per column per block**: 256 blocks x 1024 = 262,144 atomics instead of 16.7 million in the naive version.

### Fusion (combining kernels)

- Number of kernels in my `run()`: 2 (+ 1 `cudaMemsetAsync` for `out`). The naive version has 5 kernels + the memset.
- Kernel 1 = stages 1+2, kernel 2 = stages 3+4. This is the "2 kernels" idea from the README.

## What didn't work (and why I think so)

- Nothing yet: v1 passed on the first Colab run. Failed or slower attempts will go here.

## Things I'd like to try next

- Profile or time the kernels separately (e.g. the Nsight Systems cell in the Colab notebook) to see how the 12.51 ms splits between kernel 1 and kernel 2. The matmul is 2 x 16384 x 1024 x 1024 = 34.4 GFLOP, so 12.51 ms is about 2.7 TFLOPS: there should be room left.
- If the matmul is still the bottleneck: larger tiles (e.g. 128x128 with 8x8 per thread), `float4` loads for the X tile, double buffering of the shared-memory tiles, tile-size tuning.
- Check the effect of `K2_ROWS` (rows per block in kernel 2) on the number of atomics vs parallelism.

## Sources and AI tools used

The course requires citing everything: blogs, papers, code, AI tools (what you asked / used it for).

- Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog": shared-memory tiling and 2D register blocking ideas.
- Mark Harris, "Optimizing Parallel Reduction in CUDA": warp-level reductions (row max, column sum).
- NVIDIA CUDA C++ Programming Guide: shared memory, warp shuffle functions, atomic functions.
- Claude (Anthropic AI assistant): wrote the first draft of `main.cu` (v1, 2 fused kernels) and this NOTES.md structure from the repo templates, and checked the index mapping of both kernels with a small CPU emulation (not run on a GPU). I still need to read and understand the code and run it myself before relying on it.

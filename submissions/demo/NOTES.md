# Phase 1 notes: demo

> **EXAMPLE ONLY.** This shows what a filled-in `NOTES.md` looks like. The times are made up, and there is no `main.cu` in this folder. Your own notes go in `submissions/<your-name>/NOTES.md` (copied from `_template`).

## Results

| Date | Environment | What version (short) | Baseline (ms) | Mine (ms) | Speedup | PASS? |
|---|---|---|---|---|---|---|
| 12-04 | colab-t4 | naive (unchanged) | 120.4 | 120.1 | 1.00x | PASS |
| 12-04 | colab-t4 | matmul: 32x32 shared-memory tiling | 120.6 | 48.2 | 2.50x | PASS |
| 12-04 | colab-t4 | + gate with float4 | 120.2 | 46.9 | 2.56x | PASS |
| 12-05 | colab-t4 | + row max: one warp per row | 120.5 | 44.0 | 2.74x | PASS |
| 12-05 | colab-t4 | + column sum: per-block partial sums | 120.3 | 41.5 | 2.90x | PASS |
| 12-05 | colab-t4 | matmul: 64x64 tiles, 4x4 per thread | 120.4 | 19.8 | 6.08x | PASS |
| 12-05 | demo-nitro-v | same code as above | 150.6 | 21.0 | 7.17x | PASS |

**Best result so far:** demo-nitro-v, 21.0 ms, 7.17x (on colab-t4: 19.8 ms, 6.08x)

## What I did, per stage

### Stage 1: matrix multiply

- **32x32 shared-memory tiling.** Each block loads a 32x32 tile of X and W into shared memory, syncs, and multiplies from shared memory. Each value is read from DRAM once per tile instead of once per output, so DRAM traffic drops about 32x. 120 → 48 ms.
- **Register blocking 4x4.** 64x64 tile per block, each thread computes a 4x4 block of outputs in registers. Every value loaded from shared memory is reused 4 times. 41.5 → 19.8 ms (biggest jump).

### Stage 2: gate

- `float4` loads/stores, each thread does 4 elements in the same row (one `b` index calculation per 4 elements). Small gain (about 1.3 ms) because it was already only a small part of the total.

### Stage 3: row normalize

- One **warp per row** instead of one thread per row: the 32 lanes read consecutive addresses (coalesced), max with `__shfl_xor_sync`. Max and divide in the same kernel, so Z is read once.

### Stage 4: column sum

- Each block handles 128 rows and keeps per-column partial sums in registers, then does one `atomicAdd` per column: about 131 thousand atomics instead of 16.7 million.

### Fusion (combining kernels)

- Number of kernels in my `run()`: 4 (matmul, gate, rownorm, colsum) + memset
- Not fused yet. Next: apply the gate inside the matmul before storing.

## What didn't work (and why I think so)

- 32x32 tiles with 2x2 per thread were **slower** than 16x16 tiles with 4x4 per thread: too many registers → fewer warps per SM.
- Doing the column sum with shared-memory atomics first didn't help: per-thread register sums were simpler and faster.

## Things I'd like to try next

- Fuse the gate into the matmul (saves writing Y and reading it again: 64 MB each).
- Fuse row normalize and column sum into one kernel.
- 8x8 outputs per thread, `float4` loads in the matmul.

## Sources and AI tools used

- Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance": kernels 3–5 for tiling and register blocking.
- NVIDIA CUDA C++ Programming Guide: warp shuffle functions.
- ChatGPT: asked to explain why 2D register blocking reduces shared-memory reads. Code written by me.

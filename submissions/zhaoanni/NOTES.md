# Phase 1 notes: <your name>

Fill this in as you go. It's used in the comparison meeting, for your personal report, and for the presentation.

## Results

Add a row every time you measure something meaningful. "Environment" = the file name in `environments/` (e.g. `colab-t4`, `haikal-nitro-v`).

| Date | Environment | What version (short) | Baseline (ms) | Mine (ms) | Speedup | PASS? |
|---|---|---|---|---|---|---|
| 12-05 | colab-t4 | naive (unchanged) | 66.282 | 66.375 | 1.00x | PASS |
| 12-07 | colab-t4 | column sum | 67.592 | 46.786 | 1.44x | PASS |
| 12-07 | colab-t4 | matrix multiply | 65.422 | 43.896 | 1.49x | PASS |
| 12-07 | colab-t4 | gate | 65.57 | 65.618 | 1.0x | PASS |
| 12-07 | colab-t4 | row normalize | 65.657 | 65.959 | 1.0x | PASS |
| 12-07 | colab-t4 | row normalize | 65.478 | 65.083 | 1.01x | PASS |
| | | | | | | |

**Best result so far:** _environment, time, speedup_

## What I did, per stage

For each stage: the technique, why it should be faster, and the time effect if you know it
(e.g. from timing with only that change, or from a profiler).

### Stage 1: matrix multiply

- Technique: Tiled matrix multiplication with `_shared_` memory. Each block loads a 16×16 tile of X and W into fast shared memory and reuses it for dot-product computation.
- Why it improves speed: Reduces repeated global memory access. Shared memory has much lower latency than global memory, improving memory bandwidth utilization.

### Stage 2: gate

- Optimized the gate kernel only. Replaced modulo `e % D` with bitwise `e & (D - 1)` for faster column index calculation. The formula remains unchanged, preserving the correct output.

### Stage 3: row normalize

- Optimized the row normalize kernel. Moved the denominator calculation to a temporary variable to reduce redundant computation. The normalization formula remains unchanged to preserve correct output.

### Stage 4: column sum

- Technique: Use `_shared_` memory to perform block-level reduction. Data is loaded with a stride pattern, followed by binary tree reduction to reduce global memory traffic.
- Why it improves speed: Global memory has high latency, while shared memory is much faster. Storing data within a block in shared memory cuts repeated accesses to global memory.
- Performance: Baseline = 67.529 ms, my implementation = 46.786 ms, speedup = 1.44x, result verified as PASS.

### Fusion (combining kernels)

- Number of kernels in my `run(4)`:
- We fuse row normalization and column sum into one kernel. We remove the intermediate global array R, cut global memory traffic and one kernel launch. The calculation result stays identical.

## What didn't work (and why I think so)

- Fusing gate and row normalization directly was not feasible. The row maximum reduction must finish first before normalization, so these two stages have a data dependency that prevents simple fusion.

## Things I'd like to try next

- Optimize the GEMM kernel with tiling to reduce global memory access.
- Replace atomicAdd column summation with a parallel reduction kernel for better performance.

## Sources and AI tools used

The course requires citing everything: blogs, papers, code, AI tools (what you asked / used it for).

- AI tool: Doubao. Used for CUDA code modification, performance optimization guidance and writing the report text.

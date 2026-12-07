# Phase 1 notes: <your name>

Fill this in as you go. It's used in the comparison meeting, for your personal report, and for the presentation.

## Results

Add a row every time you measure something meaningful. "Environment" = the file name in `environments/` (e.g. `colab-t4`, `haikal-nitro-v`).

| Date | Environment | What version (short) | Baseline (ms) | Mine (ms) | Speedup | PASS? |
|---|---|---|---|---|---|---|
| 12—06 |colab-t4 |V0 original, previous Colab run | 67.128 ms|67.056 ms | 1.00x | PASS |
| 12—06 |colab-t4 |S1A: shared memory, K=16 only  | 67.179 ms|49.312 ms |1.36x | PASS |
| 12—06 |colab-t4 |S1B: two output rows per thread, K=16 only |66.442 ms |36.169 ms | 1.84x | PASS |
| 12—06 |colab-t4 |S1C: two output rows per thread, K=32 only |67.006 ms |34.056 ms | 1.97x | PASS |
| 12—06 |colab-t4 |S1E: 64*64 register-tiled GEMM, BK=16 | 65.624 ms|17.477 ms | 3.75x | PASS |
| 12—06 |colab-t4 |S2: vector gate only |66.185 ms |66.206 ms | 1.0x | PASS |
| 12—06 |colab-t4 |S3: block row normalization only |66.372 ms |65.541 ms | 1.01x | PASS |
| 12—06 |colab-t4 |S4: grouped column sum only |67.086 ms |67.012 ms | 1.0x | PASS  | 
| 12—06 |colab-t4 |C: combined, separate kernels|66.406 ms| 16.941 ms | 3.92x | PASS |
**Best result so far:** Best result. Version C ran in 16.941 ms on Colab T4 and passed the correctness check. Compared with its 66.406 ms baseline, it achieved a 3.92× speedup

## What I did, per stage

For each stage: the technique, why it should be faster, and the time effect if you know it
(e.g. from timing with only that change, or from a profiler).

### Stage 1: matrix multiply

- What I changed.In S1A, I used shared memory to store tiles of X and W. In S1B, I let each thread compute two outputs. In S1C, I increased BK from 16 to 32. In S1E, I used a 64 × 64 output tile with BK = 16, and each thread computed 4 × 4 outputs.
- Why it could be faster. Shared memory lets threads reuse input values. Register tiling lets each thread reuse those values across several outputs.
- What I measured. With only GEMM changed, the total runtime was 49.312 ms for S1A, 36.169 ms for S1B, 34.056 ms for S1C, and 17.477 ms for S1E.

### Stage 2: gate

- What I changed. I used float4 to read and write four consecutive values at once. I kept the original gate formula and used scalar reads and writes when the addresses were not aligned.
- Why it could be faster. Vectorized access can reduce the number of memory instructions, although each element still needs its own exponential calculation. 
- What I measured. The total runtime changed from 66.185 ms to 66.206 ms, giving 1.00×.


### Stage 3: row normalize

- What I changed. I assigned one block to each row. The threads first find the maximum absolute value together, then use it to normalize the row in the same kernel.
- Why it could be faster. The threads share the work, and combining the two operations saves one kernel launch. 
- What I measured. The total runtime decreased from 66.372 ms to 65.541 ms, giving 1.01×.

### Stage 4: column sum

- What I changed. Each thread sums 32 rows in the same column before calling atomicAdd. I kept the original step that clears the output buffer.
- Why it could be faster. Adding a subtotal once per group reduces the theoretical number of atomic updates to 1/32 of the original count. 
- What I measured. The total runtime changed from 67.086 ms to 67.012 ms, giving 1.00×.

### Fusion (combining kernels)

- Number of kernels in my `run()`:Version C uses four compute kernels, down from five in the original program. 
The reduction comes from combining the two row-normalization operations into one kernel. In C, GEMM still writes Y, and the gate reads it in a separate kernel. Version F would combine GEMM and gating. My results table reports C.

## What didn't work (and why I think so)

Nothing yet.

## Things I'd like to try next

I would compare the 64 × 64 and 128 × 128 GEMM tiles in the same T4 session with BK fixed at 16. Then I would vary BK and record the median and range of the runtimes. If profiling is available, I would use Nsight Systems to measure each stage separately.

## Sources and AI tools used

The course requires citing everything: blogs, papers, code, AI tools (what you asked / used it for).

[1] Simon Böhm, How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog.

[2] Justin Luitjens and Rajeshwari Devaramani, CUDA Pro Tip: Increase Performance with Vectorized Memory Access.

[3] Justin Luitjens, Faster Parallel Reductions on Kepler.

[4] Andy Adinets, CUDA Pro Tip: Optimized Filtering with Warp-Aggregated Atomics.

I used ChatGPT to find technical references, help check my code, and revise this report.

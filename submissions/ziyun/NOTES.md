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
**Best result so far:** _environment, time, speedup_

## What I did, per stage

For each stage: the technique, why it should be faster, and the time effect if you know it
(e.g. from timing with only that change, or from a profiler).

### Stage 1: matrix multiply

-

### Stage 2: gate

-

### Stage 3: row normalize

-

### Stage 4: column sum

-

### Fusion (combining kernels)

- Number of kernels in my `run()`:
-

## What didn't work (and why I think so)

-

## Things I'd like to try next

-

## Sources and AI tools used

The course requires citing everything: blogs, papers, code, AI tools (what you asked / used it for).

-

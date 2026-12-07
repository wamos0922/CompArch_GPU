# Phase 1 notes: <your name>

Fill this in as you go. It's used in the comparison meeting, for your personal report, and for the presentation.

## Results

Add a row every time you measure something meaningful. "Environment" = the file name in `environments/` (e.g. `colab-t4`, `haikal-nitro-v`).

| Date | Environment | What version (short) | Baseline (ms) | Mine (ms) | Speedup | PASS? |
|---|---|---|---|---|---|---|
| 12-04 | colab-t4 | naive (unchanged) |67.056 ms |67.128 ms | 1.00x | PASS |
| 12—06 |colab-t4 |V0 original, previous Colab run | | | | |
| 12—06 |colab-t4 |S1A: shared memory, K=16 only | | | | |
| 12—06 |colab-t4 |S1B: two output rows per thread, K=16 only | | | | |
| 12—06 |colab-t4 |S1C: two output rows per thread, K=32 only | | | | |
| 12—06 |colab-t4 |S2: vector gate only | | | | |
| 12—06 |colab-t4 |S3: block row normalization only | | | | |
| 12—06 |colab-t4 |S4: grouped column sum only | | | | |
| 12—06 |colab-t4 |C: combined, separate kernels| | | | |
| 12—06 |colab-t4 |F: combined, GEMM and gate fused | | | | |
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

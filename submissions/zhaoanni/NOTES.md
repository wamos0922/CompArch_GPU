# Phase 1 notes: <your name>

Fill this in as you go. It's used in the comparison meeting, for your personal report, and for the presentation.

## Results

Add a row every time you measure something meaningful. "Environment" = the file name in `environments/` (e.g. `colab-t4`, `haikal-nitro-v`).

| Date | Environment | What version (short) | Baseline (ms) | Mine (ms) | Speedup | PASS? |
|---|---|---|---|---|---|---|
| 12-05 | colab-t4 | naive (unchanged) | 66.282 | 66.375 | 1.00x | PASS |
| 12-07 | colab-t4 | reduce | 67.592 | 46.786 | 1.44x | PASS |
| | | | | | | |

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

-- Technique: Use `__shared__` memory to perform block-level reduction. Data is loaded with a stride pattern, followed by binary tree reduction to reduce global memory traffic.
- Why it improves speed: Global memory has high latency, while shared memory is much faster. Storing data within a block in shared memory cuts repeated accesses to global memory.
- Performance: Baseline = 67.529 ms, my implementation = 46.786 ms, speedup = 1.44x, result verified as PASS.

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

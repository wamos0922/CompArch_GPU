# Phase 1 notes: dy_seo

## Team language

Reports, explanatory notes, new code comments, and PR descriptions are written in English. At the user's explicit request, the original scaffold comments in main.cu are preserved verbatim, including their Korean text.

## Latest local rerun by dy_seo

On 2026-12-04, dy_seo directly executed `scripts\run.bat dy_seo 3` and supplied the terminal output in chat. This is an additional measurement session, not another implementation change.

| Run | Baseline (ms) | Submission (ms) | Speedup | Max relative error | Check |
|---|---|---|---|---|---|
| 1 | 83.741 | 16.447 | 5.09x | 9.84e-6 | PASS |
| 2 | 84.535 | 16.565 | 5.10x | 9.78e-6 | PASS |
| 3 | 84.805 | 16.553 | 5.12x | 9.78e-6 | PASS |

**Median submission: 16.553 ms; median baseline: 84.535 ms; median reported paired speedup: 5.10x; 3/3 PASS.**
Use this latest user-run session in the submission summary. Earlier local experiments remain below for traceability.
Both baseline and submission times decreased relative to the earlier session; this does not establish an additional code optimization. Clock, power, and concurrent-load conditions for this rerun were not reported, so the cause is not assigned.
Compiler warning #221-D came from the unchanged course harness's INFINITY conversion; compilation completed and all correctness checks passed.
Evidence: [transcribed user terminal output](logs/08-local-user-rerun.txt).

## Earlier local optimization experiments

Measurement date: 2026-12-04. Environment: `dy_seo-desktop` (GTX 1660 SUPER).
Each version was executed three times using the repository's run script. Each execution reports the official harness's median of 10 measurements after two warm-up calls.
The times below are the medians of the three execution results. Speedup is the **median of the three reported baseline / yours ratios, paired within each execution**.
Baselines from other versions or sessions were not used to calculate speedups. These are end-to-end pipeline timings, not per-stage timings.

| Date | Environment | Version | Baseline (ms) | Mine (ms) | Speedup | PASS? |
|---|---|---|---|---|---|---|
| 2026-12-04 | dy_seo-desktop | Original template | 143.318 | 145.103 | 0.98x | 3/3 |
| 2026-12-04 | dy_seo-desktop | 64x64 shared-memory tiling + 4x4 register blocking | 132.330 | 27.630 | 4.79x | 3/3 |
| 2026-12-04 | dy_seo-desktop | Above + gate fusion + parallel row normalization | 132.372 | 25.573 | 5.16x | 3/3 |
| 2026-12-04 | dy_seo-desktop | Above + fused normalization/partial sums + removal of atomics (current) | 133.645 | 25.818 | 5.20x | 3/3 |

Individual executions of the final implementation in the earlier local session:

| Run | Baseline (ms) | Mine (ms) | Speedup | Max relative error |
|---|---|---|---|---|
| 1 | 134.128 | 25.818 | 5.20x | 9.78e-6 |
| 2 | 133.534 | 26.088 | 5.12x | 9.84e-6 |
| 3 | 133.645 | 25.424 | 5.26x | 9.78e-6 |

Original output: [logs](logs/). Earlier final-implementation results: [03-fused-partial-reduction.txt](logs/03-fused-partial-reduction.txt).
Colab T4: **final named run complete, 5/5 PASS, 16.968 ms, 4.34x**. See the final session below. Local speedups must not be presented as T4 results.
The logs preserve the original tool output. The localized Korean linker message means "Creating library ... and object ..."; benchmark results and correctness checks are already in English.

## Final Phase 1 Colab T4 result

The final supplied notebook uses the correct label **dy_seo**. All five executions passed.
Use this session for the Phase 1 team comparison; retain the earlier session below as experiment history.

| Run | Baseline (ms) | Submission (ms) | Check |
|---|---|---|---|
| 1 | 73.090 | 16.793 | PASS |
| 2 | 73.579 | 16.789 | PASS |
| 3 | 73.597 | 16.968 | PASS |
| 4 | 74.280 | 16.986 | PASS |
| 5 | 74.305 | 17.060 | PASS |

**Median submission: 16.968 ms; median baseline: 73.597 ms; reported speedup: 4.34x; 5/5 PASS.**
The observed submission-time range was 16.789-17.060 ms.
The notebook computes speedup as median(baseline) / median(submission), using the five executions from this session.

Evidence: [original completed notebook](evidence/colab-t4-2026-12-04.ipynb) and [extracted stdout](logs/07-colab-t4-final.txt).
The notebook was preserved byte-for-byte, including the unrelated interruption in the later team-comparison upload cell.
No source-hash output is required by the repository's Phase 1 instructions. Recording a source/harness hash is an optional reproducibility improvement, not a submission prerequisite.

Team comparison line:

```text
dy_seo | Tesla T4 | 16.968 ms | 4.34x | PASS | runs 5
```

## Earlier Colab T4 session (experiment history)

Received on 2026-12-04 in `GPU_kernel_test (1).ipynb`. These are stored notebook outputs from the user's run, not a new run performed during import.
Environment: [dy_seo-colab-t4](../../environments/dy_seo-colab-t4.md). Extracted stdout: [06-colab-t4.txt](logs/06-colab-t4.txt).

| Run | Baseline (ms) | Uploaded code (ms) | Check |
|---|---|---|---|
| 1 | 68.007 | 15.889 | PASS |
| 2 | 68.194 | 15.785 | PASS |
| 3 | 68.595 | 15.911 | PASS |
| 4 | 68.767 | 16.118 | PASS |
| 5 | 68.728 | 15.999 | PASS |

- Median time: **15.911 ms**; median baseline: **68.595 ms**; notebook-reported speedup: **4.31x**; **5/5 PASS**.
- Observed time range: 15.785-16.118 ms.
- The notebook calculates speedup as median(baseline) / median(yours). This differs from the median of paired speedups used in the local summary above; the recorded 4.31x preserves the notebook's method.
- This earlier session used the label `your-name`. The final session above corrects it to `dy_seo`. Earlier raw output is preserved.
- The upload cell completed and the benchmark succeeded. However, the notebook does not embed the uploaded source or its SHA-256, so an exact match to the local submission has not been verified. In Colab, run `!sha256sum /content/work/main.cu` and compare it with the local source hash in Validation details if exact cross-GPU source provenance is needed. This is optional and is not a Phase 1 submission requirement.
- The notebook downloads the official course repository at runtime, but does not record its commit or judge.cuh hash. Harness identity across the local and Colab runs is therefore not verified.
- Per-run numerical error values are not printed in the saved benchmark output; only PASS status is available. No exact error value is inferred.
- A later cell for uploading teammates' files was interrupted with KeyboardInterrupt while waiting for input. This did not invalidate the completed personal benchmark. Team comparison was not completed.
- The notebook contains no executed memory-check or profiling output, so those checks remain pending.

## What I did, per stage

### Stage 1: matrix multiply

- One 16x16 thread block computes a 64x64 output tile. Each thread keeps 4x4 = 16 FP32 accumulators in registers.
- The kernel processes the K dimension in chunks of 16, reusing X and W tiles in shared memory. This reduces repeated global-memory reads by output threads.
- The X tile is stored transposed, with a shared-memory row width of 65 to reduce bank conflicts associated with a stride of 64. The reduction in conflicts has not been quantified with a profiler.
- The accumulation order along K is preserved, using FP32 fmaf. No Tensor Cores or lower-precision formats are used.

### Stage 2: gate

- The kernel computes y / (1 + expf(-(y+b))) while the matrix-product accumulator is still in a register, then stores Z.
- This removes the global-memory write/read of Y and one separate gate kernel launch.
- The implementation uses expf and is compiled without --use_fast_math.

### Stage 3: row normalize

- A block of 256 threads reads one row of 1024 values, with four values per thread.
- Warp shuffles compute a maximum per warp. The eight warp maxima are stored in shared memory and reduced again to obtain the row maximum.
- All 32 lanes of each warp participate in the shuffles. The first barrier protects the write/read of warp maxima; the second protects shared-memory reuse for the next row.
- The denominator is clamped to max(row_max, 1e-12f), as in the original. Its reciprocal is computed and multiplied into each value.

### Stage 4: column sum

- Each block processes 16 consecutive rows and accumulates partial sums for 1024 columns in registers.
- Instead of storing the full normalized R array, the kernel stores a 1024x1024 array of partial sums.
- The final kernel uses eight warps per block to combine partial sums for 32 adjacent columns. Every out element is overwritten exactly once.
- This removes the original 16,777,216 per-element atomicAdd operations and the memset of out.
- Changing the FP32 summation order and using reciprocal multiplication increases numerical error, but the measured error remains within the official 1e-3 tolerance.

### Fusion and correctness

- The final run() launches **three kernels**: matrix multiply + gate, normalization + partial sums, and final column summation.
- The team's eventual two-kernel target has not been reached. The three-kernel design avoids requiring a grid-wide barrier or racing output initialization against atomic updates.
- Workspace use: 16,777,216 floats for Z + 1,048,576 for partial sums = 17,825,792 floats (68 MiB), within the allowed 50,348,032 floats.
- Every Z and partial-sum element is written before use on each call, and out is fully overwritten. No previous-call results are reused. The official check with NaN-poisoned workspace and output passes.
- The implementation targets the fixed N=16384, D=1024 shape. static_assert checks the tiling and workspace requirements.
- run() performs no dynamic allocation and calls no external CUDA computation library, naive_* function, or baseline_run.

## What didn't work (and limitations)

- The first build attempt failed because the order of shell PATH setup overwrote the Visual Studio cl path. Setting the CUDA path before calling vcvars64.bat resolved this. The system-wide PATH was not changed.
- The partial-sum version had a slightly higher absolute median time than its predecessor (25.573 -> 25.818 ms). The paired baseline also changed, so these measurements do not establish an isolated performance benefit from this change. The removal of atomics and reduction in intermediate storage follow directly from the implementation.
- Baseline timings varied between executions. This GPU also drives the display; other applications were not all closed, and clocks were not fixed.
- Per-stage profiling is still pending. In addition to the official input, zero-input and identity-matrix/mixed-sign cases passed comparison with independent CPU calculations. These tests are not a formal proof for all inputs.
- The shared judge.cuh produces compiler warning #221-D for its INFINITY conversion. The shared file was not modified.
- The speedup is not attributed to Hacker's Delight bit tricks. The implemented improvements use CUDA data reuse, parallel reduction, and kernel fusion.

## Things I'd like to try next

1. Share the completed Phase 1 code, final T4 results, local results, and environment records for the comparison meeting.
2. Compare GEMM tile sizes and row-group sizes under consistent measurement conditions.
3. Profile individual stages to identify the remaining bottleneck.
4. Use branch phase1/dy_seo for team review, with main as the PR target. The user authorized publication on 2026-12-04.

## Reproduce locally

In the x64 Native Tools Command Prompt for VS 2022:

```bat
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d C:\Users\ehddb\projects\CompArch_GPU
scripts\run.bat dy_seo 3
```

Compiler flags: nvcc -O3 -arch=native -lineinfo -Xcompiler /wd4819 -I course.
Record both timings and PASS status. In Colab, use Option A to upload the personal main.cu file.

## Validation details

- Measured main.cu before the comment-only restoration, SHA-256: `21DE4F71738AF56F6EBCD6D54CA19D4DAB0DBF65E93D380D325B473F06D95B97`.
- Current main.cu with original scaffold comments restored, SHA-256: `23130BFE8867A06891DBFD05BE1F0B6149CF37B09DA6E429C735691BA27B1B58`.
- All original scaffold comments were verified as present. The executable token sequence is identical to the measured implementation; only comments and whitespace changed. No additional GPU benchmark was needed for this documentation-only edit.
- Official correctness checks: three PASS results for each of four versions. All three final-version checks passed with NaN-poisoned buffers.
- The memory-check command below targets the three custom kernels in the final correctness call. It skips 36 matching launches: 12 calls (two warm-ups + 10 measurements) x three kernels. Instrumented timings are not performance measurements.
- An initial memory check that also instrumented the baseline was interrupted because of its long runtime, then replaced by the filtered command below. An interrupted check is not reported as a pass.

```bat
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\compute-sanitizer\compute-sanitizer.exe" --tool memcheck --error-exitcode 1 --kernel-name kns=gemm_gate_kernel --kernel-name kns=normalize_partial_kernel --kernel-name kns=finish_columns_kernel --launch-skip 36 --launch-count 3 submissions\dy_seo\main.exe
```

Memory-check status: **incomplete**. The filtered run also failed to finish after several minutes and was interrupted. This does not establish that there are no memory errors or that the check passed. Log: [04-memcheck.txt](logs/04-memcheck.txt).

Additional independent correctness checks: [05-edge-cases.txt](logs/05-edge-cases.txt).

- X=W=b=0: all 1024 output elements were exactly zero; 2/2 PASS.
- W=identity, X[i,j]=(i%7-3)*0.25+(j%13-6)*0.0625, b[j]=(j%5-2)*0.125: using Y=X, the CPU independently computed the gate, normalization, and column sums. Maximum relative error: 8.066e-7; 2/2 PASS.
- Output and workspace were poisoned with NaNs before every call. The same allocated buffers were reused with different inputs, and repeated calls were tested for each case.
- A separate local harness tested the submission without changing main.cu. It is stored as .validation/edge_cases.cu in the original coursework workspace, outside this team repository; it is not part of the submission source.

## Sources and AI tools used

- Team repository submissions/_template/main.cu: starter code and FP32 operation order.
- Team README.md, AGENTS.md, and course/judge.cuh: assignment constraints, input shape, workspace size, timing method, and correctness criterion. Course files were read only.
- OpenAI Codex (2026-12-04): checked the environment; authored shared-memory/register tiling, gate fusion, warp reduction, and partial-sum kernels; performed local builds and measurements; documented the results; translated the personal notes and environment record into English; imported both user-supplied Colab sessions; and prepared the Phase 1 handoff package at the user's request. This implementation was AI-authored. The submitter needs to review and be able to explain its design, indexing, and synchronization.
- [NVIDIA CUDA C++ Best Practices Guide 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html): reference for the earlier discussion of optimization approaches; no external kernel implementation was copied.
- Henry S. Warren Jr., Hacker's Delight, 2nd ed.: its potential relevance was discussed, but no specific code or algorithm from the book was directly ported into these kernels.

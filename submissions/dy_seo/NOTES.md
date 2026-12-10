# Phase 1 notes: dy_seo

## Team language

Reports, explanatory notes, new code comments, and PR descriptions are written in English. At the user's explicit request, the original scaffold comments in main.cu are preserved verbatim, including their Korean text.

## Current result: T4 optimization, 2026-12-10

**Tesla T4: 9.911 ms, baseline 68.094 ms, 6.87x, 5/5 PASS.**
dy_seo ran the updated main.cu in the existing Colab notebook and supplied the output in chat. No new notebook was created. Speedup is median(baseline) / median(submission).

| Run | Baseline (ms) | Submission (ms) | Check |
|---|---|---|---|
| 1 | 67.700 | 9.884 | PASS |
| 2 | 67.773 | 9.911 | PASS |
| 3 | 68.112 | 9.896 | PASS |
| 4 | 68.094 | 10.090 | PASS |
| 5 | 68.315 | 10.094 | PASS |

Submission range: 9.884-10.094 ms. Evidence: [user-supplied Colab output](logs/09-colab-t4-20261210.txt).
Compared with the previous named T4 session (16.968 ms), the recorded time is 41.6% lower, or 1.71x faster. These were different Colab sessions with different baselines, not a controlled same-session A/B measurement. Individual optimization contributions, including XOR addressing, have not been isolated.

### Current implementation

| Area | Previous implementation | Current implementation |
|---|---|---|
| GEMM output tile | 64x64 | 128x64 |
| FP32 accumulators per thread | 4x4 (16) | 8x4 (32) |
| K tile | 16 | 8 |
| Loads/stores | Scalar floats | float4 accesses and next-tile register prefetch |
| Shared X layout | Transpose with padding | Transpose with XOR permutation |
| Row maximum | Whole block per row, two barriers per row | One warp per row, XOR shuffle reduction |
| Rows per partial-sum block | 16 | 64, handled by four warps |
| Partial sums | 1024x1024 floats (4 MiB) | 256x1024 floats (1 MiB) |
| Total workspace used | 68 MiB | 65 MiB |

Three hand-written kernels remain: GEMM + gate, normalization + partial sums, and final column sums. The code uses FP32 fmaf and expf without fast-math, stores neither Y nor R, requires no atomics or output memset, and allocates nothing inside run(). All required intermediate and output values are written on every call.

The X address transformation is `row ^ ((k & 7u) << 2)`. For each k it is a bijection of the 128 rows, preserves the two lowest bits for aligned float4 groups, and separates the two k groups of cooperative X stores across shared-memory banks. This applies bit/index transformation ideas from Hacker's Delight; it is not a CUDA algorithm copied from the book. Constant shifts/masks alone are not claimed as a speedup. Register prefetch uses ordinary loads, without Ampere cp.async or Tensor Cores.

### Validation of the current implementation

- Local CUDA 12.9.86 compilation/linking for sm_75 succeeded. Registers/shared memory: GEMM 101 / 6 KiB; normalization 81 / 16 KiB; final sum 45 / 1 KiB. All three kernels have zero spill loads/stores. See [build log](logs/10-build-sm75-20261210.txt). These statistics are from Windows, not Colab's compiler.
- CPU layout/numerical models checked XOR bijection, float4 alignment, cooperative-store bank mapping, output coverage, random/zero/identity GEMM, zero/tiny/mixed-sign normalization, and final summation. See [CPU check output](logs/11-cpu-model-20261210.txt). These model checks do not execute CUDA kernels or establish freedom from GPU races. Their log predates the user's Colab results.
- The current local host has Intel integrated graphics and no available NVIDIA GPU. Actual GPU correctness evidence is the user's five Colab PASS results above; the assistant did not execute those runs.
- The Colab output omits exact numerical errors, source/harness hashes, compiler version and driver version; none are inferred. Local source SHA-256: `21f2770aea809aa08596707284ae998482e17d604f47a1bc270cae9c44507c02`. A byte-for-byte match to the uploaded source was not independently checked.
- GPU edge-case tests and Compute Sanitizer have not been run on this revision. GPU edge-case results later in this document belong to the December 4 implementation.
- Next checks: old/new code in the same T4 session, per-kernel profiling, and GPU memory/race checking. Continue using the existing Colab notebook.

Team comparison line (not sent automatically):

```text
dy_seo | Tesla T4 | 9.911 ms | 6.87x | PASS | runs 5
```

The following sections preserve December 4 implementation and measurement history, superseded by the current result above.

## Historical local rerun, 2026-12-04

On 2026-12-04, dy_seo directly executed `scripts\run.bat dy_seo 3` and supplied the terminal output in chat. This is an additional measurement session, not another implementation change.

| Run | Baseline (ms) | Submission (ms) | Speedup | Max relative error | Check |
|---|---|---|---|---|---|
| 1 | 83.741 | 16.447 | 5.09x | 9.84e-6 | PASS |
| 2 | 84.535 | 16.565 | 5.10x | 9.78e-6 | PASS |
| 3 | 84.805 | 16.553 | 5.12x | 9.78e-6 | PASS |

**Median submission: 16.553 ms; median baseline: 84.535 ms; median reported paired speedup: 5.10x; 3/3 PASS.**
This is the latest local run of the December 4 implementation, not a measurement of the current T4 revision. Earlier experiments remain below for traceability.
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
| 2026-12-04 | dy_seo-desktop | Above + fused normalization/partial sums + removal of atomics (December 4 version) | 133.645 | 25.818 | 5.20x | 3/3 |

Individual executions of the final implementation in the earlier local session:

| Run | Baseline (ms) | Mine (ms) | Speedup | Max relative error |
|---|---|---|---|---|
| 1 | 134.128 | 25.818 | 5.20x | 9.78e-6 |
| 2 | 133.534 | 26.088 | 5.12x | 9.84e-6 |
| 3 | 133.645 | 25.424 | 5.26x | 9.78e-6 |

Original output: [logs](logs/). Earlier final-implementation results: [03-fused-partial-reduction.txt](logs/03-fused-partial-reduction.txt).
Colab T4: **final named run complete, 5/5 PASS, 16.968 ms, 4.34x**. See the final session below. Local speedups must not be presented as T4 results.
The logs preserve the original tool output. The localized Korean linker message means "Creating library ... and object ..."; benchmark results and correctness checks are already in English.

## Historical named Colab T4 result, 2026-12-04

The final supplied notebook uses the correct label **dy_seo**. All five executions passed.
This was the named comparison result before the December 10 update. Retain it and the earlier session below as experiment history.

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

## December 4 implementation, per stage (historical)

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

## December 4 limitations (historical)

- The first build attempt failed because the order of shell PATH setup overwrote the Visual Studio cl path. Setting the CUDA path before calling vcvars64.bat resolved this. The system-wide PATH was not changed.
- The partial-sum version had a slightly higher absolute median time than its predecessor (25.573 -> 25.818 ms). The paired baseline also changed, so these measurements do not establish an isolated performance benefit from this change. The removal of atomics and reduction in intermediate storage follow directly from the implementation.
- Baseline timings varied between executions. This GPU also drives the display; other applications were not all closed, and clocks were not fixed.
- Per-stage profiling is still pending. In addition to the official input, zero-input and identity-matrix/mixed-sign cases passed comparison with independent CPU calculations. These tests are not a formal proof for all inputs.
- The shared judge.cuh produces compiler warning #221-D for its INFINITY conversion. The shared file was not modified.
- The speedup is not attributed to Hacker's Delight bit tricks. The implemented improvements use CUDA data reuse, parallel reduction, and kernel fusion.

## December 4 next steps (historical)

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

## December 4 validation details (historical)

- Measured main.cu before the comment-only restoration, SHA-256: `21DE4F71738AF56F6EBCD6D54CA19D4DAB0DBF65E93D380D325B473F06D95B97`.
- December 4 main.cu with original scaffold comments restored, SHA-256: `23130BFE8867A06891DBFD05BE1F0B6149CF37B09DA6E429C735691BA27B1B58`.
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
- Henry S. Warren Jr., [Hacker's Delight, 2nd ed.](https://www.informit.com/store/hackers-delight-9780133085037), Chapters 2, 7 and 10: bit operations, index transformations and constant division. December 4: discussed only. December 10: applied these ideas to unsigned index decomposition and the XOR shared-X permutation. No book implementation was copied and no isolated performance gain is claimed for bit tricks.
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/): shared-memory bank behavior for the December 10 changes.
- Team submissions: haikal's warp-per-row reduction and wamos's vectorized GEMM/register prefetch informed the December 10 revision. This version uses a 128x64 tile, XOR shared-X layout and four warps per reduction block, retaining dy_seo's no-atomic final reduction.
- OpenAI Codex (2026-12-10): reviewed code and references; authored the T4-oriented changes; compiled for sm_75; checked CPU layout/numerical models; and documented user-supplied results. Colab execution was performed by dy_seo. The submitter should be able to explain indexing, synchronization and numerical behavior.

# Individual submission: dy_seo

Updated 2026-12-10. Current Colab Tesla T4 result: **9.911 ms, 6.87x over baseline, 5/5 PASS**. This is dy_seo's individual implementation, not the team's final integrated submission.

## Files to review

- [main.cu](main.cu): complete FP32 implementation of all four stages.
- [NOTES.md](NOTES.md): current implementation, validation, historical experiments, limitations, and source/AI disclosure.
- [Desktop environment](../../environments/dy_seo-desktop.md) and [Colab T4 environment](../../environments/dy_seo-colab-t4.md).
- [Latest Colab output](logs/09-colab-t4-20261210.txt): user-supplied results from the existing notebook; no new notebook was created.
- [Historical notebook](evidence/colab-t4-2026-12-04.ipynb): December 4 results for the previous implementation.
- [Measurement logs](logs/): original local tool output and extracted Colab output.

## Results for the comparison meeting

| Environment | Baseline median (ms) | Submission median (ms) | Reported speedup | Official correctness checks |
|---|---|---|---|---|
| Current, 2026-12-10 Colab Tesla T4 | 68.094 | 9.911 | 6.87x | 5/5 PASS |
| Previous, 2026-12-04 Colab Tesla T4 | 73.597 | 16.968 | 4.34x | 5/5 PASS |
| Previous, 2026-12-04 GTX 1660 SUPER | 84.535 | 16.553 | 5.10x | 3/3 PASS |

Colab speedup is the ratio of medians; the historical local figure is the median of paired speedups. The new recorded T4 time is 41.6% lower (1.71x faster), but the sessions differ, so this is not a controlled same-session A/B comparison. The current revision has not been benchmarked on the GTX 1660 SUPER. The latest T4 output was supplied by dy_seo in chat.

## Implementation overview

The pipeline uses three custom CUDA kernels:

1. Matrix multiply and gate: 128x64 output tiles, 8x4 FP32 accumulators per thread, K step 8, float4 accesses and next-tile register prefetch. Shared X uses `row ^ ((k & 7u) << 2)` to preserve vector alignment and distribute cooperative stores across banks. Gate is applied before storing Z.
2. Row normalization and partial column sums: one warp per row, four warps per block, 64 rows per block. Warp shuffles find maxima without a block barrier per row; values stay in registers while normalized and accumulated.
3. Final column sums: combine partial sums and overwrite every output element without atomics or an output memset.

The implementation uses FP32 fmaf/expf, no fast-math, no external kernel library, and no allocation inside run(). It uses 65 MiB of workspace (64 MiB for Z and 1 MiB for partial sums), writes required values on every call, and uses neither Tensor Cores nor Ampere cp.async. The course files are unchanged.

Hacker's Delight inspired the bit/index transformations; the XOR CUDA layout is an application of those ideas, not copied book code. Data reuse, vectorization, prefetch and reduction changes were introduced together, so no individual contribution has been measured. References, teammate inspirations and AI assistance are disclosed in NOTES.md.

## Validation and remaining work

- Local CUDA 12.9.86 compilation/linking for sm_75 succeeded; all three custom kernels report zero spills. See [build log](logs/10-build-sm75-20261210.txt).
- [CPU layout/numerical models](logs/11-cpu-model-20261210.txt) passed. These are not GPU execution, memory checking or race detection.
- dy_seo supplied five official Colab PASS results. Exact errors and source/harness hashes were not printed; a byte-identical uploaded-source match was not independently checked. The local source hash is recorded in NOTES.md.
- The current local host has no available NVIDIA GPU. Earlier local GPU edge-case results apply only to the previous implementation.
- Same-session old/new comparison, per-stage profiling and Compute Sanitizer remain pending for this revision. The earlier interrupted sanitizer run is not a pass.
- AI assistance is disclosed in NOTES.md. The submitter should review the code and be ready to explain data reuse, synchronization, reduction order, and numerical tolerance.

## Reproduce and share

Use the existing Colab notebook with a Tesla T4 runtime and upload this revision's main.cu. No new notebook is required. Execute the existing five-run cell and record PASS status, submission time and the baseline from that session. The official harness remains unchanged.

Windows, from the x64 Native Tools Command Prompt for VS 2022:

```bat
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
scripts\run.bat dy_seo 3
```

Linux or Colab command line, from the repository root:

```bash
nvcc -O3 -arch=native -lineinfo -I course -o /tmp/dy_seo_main submissions/dy_seo/main.cu
/tmp/dy_seo_main
```

GitHub destination for this update: **phase1/dy_seo only**.

Suggested team update (not sent):

> dy_seo | Tesla T4 | 9.911 ms | 6.87x | PASS | runs 5

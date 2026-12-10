# Phase 1 submission: dy_seo

This package contains the individual Phase 1 implementation and experiment record for the December 5 team comparison. It is not the team's final Phase 2 submission or final presentation.

## Files to review

- [main.cu](main.cu): complete FP32 implementation of all four stages.
- [NOTES.md](NOTES.md): implementation rationale, local experiments, both Colab sessions, correctness results, limitations, and source/AI disclosure.
- [Desktop environment](../../environments/dy_seo-desktop.md) and [Colab T4 environment](../../environments/dy_seo-colab-t4.md).
- [Final Colab notebook](evidence/colab-t4-2026-12-04.ipynb): original completed notebook supplied by dy_seo.
- [Measurement logs](logs/): original local tool output and extracted Colab output.

## Results for the comparison meeting

| Environment | Baseline median (ms) | Submission median (ms) | Reported speedup | Official correctness checks |
|---|---|---|---|---|
| Colab Tesla T4, final named session | 73.597 | 16.968 | 4.34x | 5/5 PASS |
| Local GTX 1660 SUPER, latest user-run session | 84.535 | 16.553 | 5.10x | 3/3 PASS |

The Colab speedup is the ratio of medians; the local summary uses the median of paired per-execution speedups. Compare results on the same GPU and under the same conditions. The latest local result was supplied by dy_seo as pasted terminal output; earlier local results remain in NOTES.md. The earlier T4 session is retained in NOTES.md and was not substituted for the final named session.

## Implementation overview

The pipeline uses three custom CUDA kernels:

1. Matrix multiply and gate: a 64x64 output tile per block, 4x4 register accumulators per thread, shared-memory reuse, and gate computation before storing Z.
2. Row normalization and partial column sums: warp reductions find row maxima, and each block accumulates 16 rows without storing the full normalized array.
3. Final column sums: combine partial sums and overwrite every output element without atomics or an output memset.

The implementation uses FP32 only, no external kernel library, and no allocation inside run(). It uses 68 MiB of the provided workspace and writes required intermediate values on every call. The course files are unchanged.

## Validation and remaining work

- Official local and final Colab correctness checks passed. Additional zero-input and identity/mixed-sign tests passed twice each.
- The local Compute Sanitizer run was interrupted and is recorded as incomplete, not as a pass. Per-stage profiling and the optional two-kernel design are future improvements.
- Source/hash provenance was not printed in the Colab notebook; it is not required by the repository's Phase 1 instructions. The local source hash is retained in NOTES.md.
- The final notebook's later KeyboardInterrupt occurred while waiting for teammate-file uploads. The personal benchmark had already completed.
- AI assistance is disclosed in NOTES.md. The submitter should review the code and be ready to explain data reuse, synchronization, reduction order, and numerical tolerance.

## Reproduce and share

This archive preserves repository-relative paths. Copy its submissions/dy_seo and environments/dy_seo-*.md files into a checkout of the team repository. The unchanged official harness and run scripts come from that checkout.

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

GitHub target: branch phase1/dy_seo, PR base main.

Suggested team update (not sent):

> My Phase 1 implementation is ready for review. On Colab Tesla T4, it achieved 16.968 ms versus a 73.597 ms baseline (4.34x), with all five runs passing. On my GTX 1660 SUPER, the final implementation achieved a median 16.553 ms and a median paired speedup of 5.10x in my latest local rerun, with all three runs passing. The code uses shared-memory/register tiling, gate fusion, and fused normalization with partial column sums. Notes, environment details, logs, and AI-use disclosure are included.

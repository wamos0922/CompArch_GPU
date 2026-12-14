# References and AI tools

The course requires citing everything we used: blogs, papers, code and AI tools. Add a line whenever you use something.

## Course

- 26-2 Computer Architecture, Final Project slides: "GPU Kernel Optimization"
- Official course repo (`judge.cuh`, naive `main.cu`): https://github.com/hyuaisl/carch2026f

## Articles and code

| Source | Used by | Used for |
|---|---|---|
| Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance": https://siboehm.com/articles/22/CUDA-MMM | all | Tiling, register blocking, vectorized loads (v1 ≈ Kernel 6), Kernel 9 (tuning), Kernel 10 (warp tiling) |
| salykova, "SGEMM on NVIDIA GPUs": https://salykova.github.io/sgemm-gpu | P2, P3 | Warp tiling, shared-memory double buffering, cp.async lessons |
| Philip Fabianek, "cuda-gemm-from-scratch" (FP32 kernels 1–6 only): https://github.com/philipfabianek/cuda-gemm-from-scratch | P2 | FP32 warptiling reference |
| Alex Armbruster, "How To Write A Fast Matrix Multiplication From Scratch With Tensor Cores" (double-buffering idea only): https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html | P3 | Double buffering, swizzling idea |
| Mark Harris, "Optimizing Parallel Reduction in CUDA" | v1 | Warp-level reductions (row max, column sums) |
| NVIDIA CUDA C++ Programming Guide | all | Shared memory, warp shuffle, cp.async |
| Team v1 implementation by wamos: [`versions/v1_base.cu`](../versions/v1_base.cu), main commit `96836a0`; P4 task in [`docs/ROLES.md`](ROLES.md) | dy_seo (P4) | Direct base for `v2_bk16.cu`; retained compute/gate/reduction pipeline and changed BK plus tile loading |
| Team [v1](../versions/v1_base.cu) and [v5](../versions/v5_warptile_bk16.cu) at `162a22b`, plus the course harness in [judge.cuh](../course/judge.cuh) | dy_seo (P4) | Original controls, thread and warp mappings, K2/K3 reduction code and end-to-end validation for the Dec 13 sweep |
| Team [v5](../versions/v5_warptile_bk16.cu), [v6](../versions/v6_combined.cu), [P4 sweep](../versions/p4/sweep.cuh) and [judge](../course/judge.cuh) at `ecf8834` | dy_seo (P4) | Dec 14 v6 tuning, original controls, loader mapping, gate and reduction variants, end-to-end verification |

## AI tools

| Tool | Used by | What for |
|---|---|---|
| Claude (Anthropic) | wamos | Phase 1 code (v1), repo setup, explanations, meeting guide |
| Claude (Anthropic) | haikal | Phase 1 first draft |
| OpenAI Codex | dy_seo | Phase 1 code; Phase 2 P4 BK16 load mapping, implementation, local validation, alternating benchmark automation, and results documentation (Dec 10, 2026) |
| Claude (Anthropic) | haikal (P2) | v3 warp tiling: wrote the warp-tile indexing in `versions/v3_warptile.cu` from v1 following Boehm Kernel 10, and checked it with a CPU emulation (every output written once, matches reference); explained the shared-memory traffic reduction |
| Claude (Anthropic) | wamos (P1) | v5 partial combine: merged v2 BK16 tile loading into v3 warp tiling in `versions/v5_warptile_bk16.cu`; result interpretation (Turing vs Ampere), PR reviews, presentation notes (Dec 10–11, 2026) |
| Claude (Anthropic) | wamos (P1) | v6 final combine: rewrote P3 double buffering in `versions/v6_combined.cu` (register prefetch + two shared buffers + one `__syncthreads` per tile) on top of v5; reviewed v4; Dec 14 laptop result tables (Dec 12–14, 2026) |
| OpenAI Codex | dy_seo (P4) | Dec 13 sweep script, CUDA variants, index coverage checks, local GPU runs, log analysis and results table |
| OpenAI Codex | dy_seo (P4) | Dec 14 v6 parameterization, index checks, CUDA builds, local benchmarks, occupancy query and results analysis |

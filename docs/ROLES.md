# Phase 2 roles

Base code: [`versions/v1_base.cu`](../versions/v1_base.cu) (= `src/main.cu` at the start). It is at the level of Boehm's "Kernel 6": 128×128 tiles, 8×8 outputs per thread, `float4` loads, transposed X tile, register prefetch, gate fused, 3 kernels.

Everyone: build and time with `scripts\run.bat <file.cu>` (Windows) or `./scripts/run.sh <file.cu>`, every version must print **PASS**, add a row to [`results/RESULTS.md`](../results/RESULTS.md), cite sources in [`REFERENCES.md`](REFERENCES.md).

## Timeline

```
Dec 10   P1 setup ─┐
Dec 11            ├─ P5 measures v1 (time per kernel) ──┐
                  ├─ P4 v2 (BK 16) ──────────────────────┤
Dec 12            ├─ P2 v3 (warp tiling) ─────────────────┤
                  └─ P3 v4 (double buffering) ────────────┤
Dec 13                                                   P1 merges → v5
Dec 14                                                   P4 final tuning on v5
Dec 15                                                   P5 charts · P1 final timing · CODE FREEZE
Dec 16                                                   rehearsal + personal reports
Dec 17                                                   presentation
```

---

## P1: Lead + integration · Wam

- Set up Phase 2 (this layout), explain the base code to the team.
- Review pull requests, time every version officially on the RTX 3050 Laptop (plugged in, Performance mode).
- Merge the best of v2, v3 and v4 into **`versions/v5_combined.cu`**, then copy it to `src/main.cu`.
- Keep `results/RESULTS.md` complete, assemble the slides.
- **Due:** v5 Dec 13, final timing + code freeze Dec 15.

## P2: Warp tiling (Kernel 10) · Haikal

- **What:** today each warp's 32 threads compute results scattered over the whole 128×128 tile. With warp tiling, each warp owns its own compact sub-tile (e.g. 32×64 per warp, 8 warps per block) and its threads loop over small pieces inside it. Shared-memory reads stay local, registers are reused better.
- **Where:** the compute loop of `matmul_gate_kernel` (the `for k` loop that reads `As`/`Bs`) and the epilogue indexing (which rows/cols each thread stores).
- **Deliver:** `versions/v3_warptile.cu` = v1 + warp tiling, PASS + timed.
- **Due:** Dec 12.
- **Read:**
  - Boehm, Kernel 10 (warptiling): https://siboehm.com/articles/22/CUDA-MMM
  - Fabianek, kernel 6 (FP32 warptiling only, skip kernels 7–13): https://github.com/philipfabianek/cuda-gemm-from-scratch
  - salykova, warp tiling section: https://salykova.github.io/sgemm-gpu
- **Watch:** register count in the build log (`-Xptxas -v`): no spills.

## P3: Double buffering · Aino

- **What:** today the block loads a tile, waits, computes, waits, loads the next one. With two shared-memory buffers, the next tile is written into buffer B while buffer A is being computed: one `__syncthreads()` per step instead of two.
  - Version A: register-based (works on the T4 and the laptop). **Do this first.**
  - Version B (optional): `cp.async` (Ampere only = laptop; it does NOT exist on the T4, keep a fallback).
- **Where:** the loading part of the k loop in `matmul_gate_kernel` (`As`/`Bs` arrays, `a_next`/`b_next`, the two `__syncthreads()`).
- **Deliver:** `versions/v4_doublebuf.cu` = v1 + double buffering, PASS + timed.
- **Due:** Dec 12.
- **Read:**
  - salykova, shared memory double buffering: https://salykova.github.io/sgemm-gpu
  - alexarmbr, double buffering step only (skip tensor cores / FP16): https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html
- **Watch:** in salykova's tests, adding `cp.async` alone to a 128×128 tile made it **slower**. Measure, and keep the slower version too (it's a "failed attempt and why").

## P4: Tuning · So Deung Yon

- **What:** find the fastest settings for our GPU.
  1. **v2 (quick):** `BK = 16` instead of 8 (fewer loop steps and syncs). Adjust the tile-loading mapping so each thread still loads the right elements.
  2. **Sweep on v1, then again on v5:** tile 128×128 / 128×64 / 64×128, BK 8 / 16, `__launch_bounds__(256,1)` vs `(256,2)`, and the warp-tile size once v3/v5 exist.
  3. **Small extras:** `expf` → `__expf` in the gate; merge kernel 3 into kernel 2.
- **Where:** the constants at the top of `matmul_gate_kernel` (`BM, BN, BK, TM, TN`), `__launch_bounds__`, the load mapping.
- **Deliver:** `versions/v2_bk16.cu` + a sweep table in `results/RESULTS.md` ("why these numbers" slide).
- **Due:** v2 Dec 11, final sweep on v5 Dec 14.
- **Read:** Boehm, Kernel 9 (autotuning): https://siboehm.com/articles/22/CUDA-MMM

## P5: Measurement + evidence · Luna

- **What:** prove what each change did.
  1. **Dec 11:** time per kernel of v1 with Nsight Systems (`nsys profile` → kernel summary). Tell the team how much of 8.3 ms is kernel 1 vs kernels 2+3.
  2. For every version: `nsys` time per kernel, `ncu` (memory/compute throughput, achieved occupancy, shared-memory bank conflicts), `compute-sanitizer --tool memcheck` and `racecheck`.
  3. Run every version on Colab T4 too (same GPU as the other teams).
  4. Charts for the slides: time per version, speedup per version, time per kernel.
- **Deliver:** profiler results in `results/logs/`, charts, a short summary in `results/RESULTS.md`.
- **Due:** v1 breakdown Dec 11, all versions + charts Dec 15.

---

## Rules for everyone

- One file per version; keep slower ones too.
- FP32 only, no libraries (no cuBLAS/CUTLASS), no tensor cores / FP16 / TF32.
- Every version must PASS and be timed on the same GPU. Official numbers: RTX 3050 Laptop. Comparison: Colab T4.
- Own branch + pull request; never push to `main`.
- Cite every source and AI tool; be able to explain your own change.

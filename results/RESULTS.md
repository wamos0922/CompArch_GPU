# Results

One row per measurement (slower and failed attempts too). Raw outputs: [`logs/`](logs/).
Speedup = baseline time / your time, from the same run on the same GPU.

**Official measuring conditions (RTX 3050 Laptop):** plugged in, NitroSense Performance mode, games/launchers/browser closed, laptop cooled down. Without these the same code ran 9.0–9.8 ms (baseline 84 ms) on Dec 10, so always compare versions measured in the same session.

## Phase 2 versions

| Version | File | Who | GPU | Baseline (ms) | Time (ms, median) | Speedup | PASS | What changed / notes | Log |
|---|---|---|---|---|---|---|---|---|---|
| v1 | `versions/v1_base.cu` | wamos | RTX 3050 Laptop | 75.447 | **8.342** | **9.04x** | 5/5 | Phase 1 base: 128×128 tiles, 8×8/thread, float4, prefetch, gate fused, 3 kernels | [log](logs/v1_base-laptop-20261208.txt) |
| v1 | `versions/v1_base.cu` | wamos | Colab T4 | 74.026 | 8.831 | 8.38x | 5/5 | same code | — |
| v1 | `src/main.cu` (= v1) | Wam | RTX 3050 Laptop, Dec 10 | 73.816 | **8.258** | **8.96x** | 5/5 | **Phase 2 reference**: plugged in, Performance mode, other apps closed (runs 8.197 to 8.449 ms) | [log](logs/main-WAM-LAPTOP-20261210-180451.txt) |
| v1 | `versions/v1_base.cu` | dy_seo (P4 measurement) | GTX 1660 SUPER, Dec 10 | 88.535 | 8.132 | 10.98x | 15/15 | BK8 local reference; game closed, pooled 5 + 10 alternating pairs | [batch 1](logs/p4-bk8-vs-bk16-GTX1660SUPER-20261210-200931.txt), [batch 2](logs/p4-bk8-vs-bk16-GTX1660SUPER-20261210-201011.txt) |
| v2 | `versions/v2_bk16.cu` | dy_seo (P4 measurement) | GTX 1660 SUPER, Dec 10 | 89.321 | 8.023 | 10.94x | 15/15 | BK16, two float4 loads per input/thread; no consistent advantage across batches; game closed, pooled 5 + 10 alternating pairs | [batch 1](logs/p4-bk8-vs-bk16-GTX1660SUPER-20261210-200931.txt), [batch 2](logs/p4-bk8-vs-bk16-GTX1660SUPER-20261210-201011.txt) |
| v1 | `versions/v1_base.cu` | Haikal | Colab T4, Dec 10 | 68.843 | 8.379 | 8.22x | 5/5 | same session as v3 below, for a fair comparison (runs 8.318 to 8.446 ms). Re-run right after: median 8.656 ms, 8.20x (runs 6.46 outlier, then 8.558 to 8.751): run-to-run noise on Colab is ~0.3 ms | Colab output |
| v3 | `versions/v3_warptile.cu` | Haikal | Colab T4, Dec 10 | 68.910 | 8.411 | 8.19x | 5/5 | warp tiling (Kernel 10): 8 warps as 4×2, each owns a 32×64 sub-tile, threads 4×8 inside it with 2×2 pieces of 4×4. Same 8×8 outputs/thread, loads and gate as v1; a warp reads 384 B of shared memory per k instead of 576 B. **Same time as v1 within noise** (runs 8.207 to 8.432 ms). Re-run right after v1's re-run: median 8.683 ms, 8.24x (v1: 8.656 ms, 8.20x; runs 6.775 outlier, others 8.662 to 8.9). In both sessions v3 − v1 ≈ +0.03 ms, well under the ~0.3 ms noise: shared-memory reads were not the bottleneck in v1 | Colab output |
| v4 | `versions/v4_doublebuf.cu` | Aino | Tesla T4 | 66.22 | 8.379 | 7.9x | 5/5| double buffering/Implemented register‑style shared memory double buffering (Version A, works on T4). Two shared buffers As0/Bs0 and As1/Bs1 are used. While the block computes on the active buffer, the next tile is prefetched into the standby buffer. Buffer roles swap each k iteration. Row normalization and reduction kernels remain the same. Validation passed. | Colab output |
| v4 | `versions/v4_doublebuf.cu` | Aino | Tesla T4 | 68.052 | 8.247 | 8.25x | 5/5| Matrix multiplication optimized with shared memory tiling | Colab output |
| v1 | `versions/v1_base.cu` | Wam | RTX 3050 Laptop, Dec 11 | 74.505 | 8.350 | 8.93x | 5/5 | same session as v2/v3/v5 below (runs 8.316 to 8.549 ms) | [log](logs/v1_base-WAM-LAPTOP-20261211-232827.txt) |
| v2 | `versions/v2_bk16.cu` | Wam (P4 code) | RTX 3050 Laptop, Dec 11 | 73.492 | 7.862 | 9.34x | 5/5 | BK16 on Ampere: −0.49 ms vs v1 (128 regs, 0 spills; runs 7.558 to 7.946 ms) | [log](logs/v2_bk16-WAM-LAPTOP-20261211-233038.txt) |
| v3 | `versions/v3_warptile.cu` | Wam (P2 code) | RTX 3050 Laptop, Dec 11 | 73.672 | 8.238 | 8.96x | 5/5 | warp tiling on Ampere: −0.11 ms vs v1 (124 regs; runs 8.056 to 8.499 ms). On Colab T4 it gave no gain | [log](logs/v3_warptile-WAM-LAPTOP-20261211-233100.txt) |
| v5 | `versions/v5_warptile_bk16.cu` | Wam | RTX 3050 Laptop, Dec 11 | 73.586 | **7.730** | **9.51x** | 5/5 | **Partial combine: P2 warp tiling (v3) + P4 BK16 (v2) only. P3 double buffering NOT included yet (waiting for v4).** −0.62 ms (−7.4%) vs v1 in the same session. 127 regs, 16640 B smem, 0 spills (runs 7.593 to 7.943 ms) | [log](logs/v5_warptile_bk16-WAM-LAPTOP-20261211-233213.txt) |
| v1 | `versions/v1_base.cu` | Wam | Colab T4, Dec 10 | 67.899 | 8.471 | 8.02x | 5/5 | same Colab session as the T4 v2/v3/v5 rows below | Colab output |
| v2 | `versions/v2_bk16.cu` | Wam (P4 code) | Colab T4, Dec 10 | 68.682 / 68.662 | 8.153 / 8.197 | 8.42x / 8.38x | 5/5 each | two runs in the same session (an earlier session: 8.224 ms, 8.35x). BK16 beats v1 on T4 too | Colab output |
| v3 | `versions/v3_warptile.cu` | Wam (P2 code) | Colab T4, Dec 10 | 69.489 / 69.486 | 8.307 / 8.430 | 8.37x / 8.24x | 5/5 each | two runs (earlier session: 8.448 ms, 8.18x). Warp tiling: no clear gain on Turing (T4) | Colab output |
| v5 | `versions/v5_warptile_bk16.cu` | Wam | Colab T4, Dec 10 | 69.489 / 70.398 | 8.207 / 8.340 | 8.47x / 8.44x | 5/5 each | partial combine P2 + P4 (no P3 yet). Two runs (earlier session: 8.213 ms, 8.41x). Same as v2 within noise on T4 | Colab output |
| v6 | `versions/v6_combined.cu` | Wam | | | | | | final combine: v5 + P3 double buffering (v4), after v4 is merged | |

## Time per kernel (P5, from nsys)

| Version | GPU | matmul_gate_kernel | rownorm_partial_kernel | finish_columns_kernel | Total |
|---|---|---|---|---|---|
| naive | RTX 3050 Laptop | 79.342 ms |2.354 ms|0.447 ms | 82.143 ms |
| naive | T4 |73.160 ms |1.448 ms|0.435 ms | 75.044 ms |

| Version | GPU | matmul_gate_kernel | rownorm_partial_kernel | finish_columns_kernel | Total |
|---|---|---|---|---|---|
| v1 | RTX 3050 Laptop |7.802 ms |0.400 ms|0.007 ms | 8.210 ms |
| v1 | T4 |7.235450 ms |0.264526 ms |0.006910 ms | 7.506886 ms |

## Tuning sweep (P4)

| Tile (BM×BN) | BK | Threads | launch_bounds | Registers | Time (ms) | Speedup | Notes |
|---|---|---|---|---|---|---|---|
| 128×128 | 8 | 256 | (256,2) | 126 | 8.342 | 9.04x | v1 |
| 128×128 | 8 | 256 | (256,2) | 119 | 8.132 | 10.98x | GTX 1660 SUPER, 15 runs, 8320 B K1 shared memory, no spills; v1_base |
| 128×128 | 16 | 256 | (256,2) | 128 | 8.023 | 10.94x | GTX 1660 SUPER, 15 runs, 16640 B K1 shared memory, no spills; v2_bk16 |

### P4 BK16 local comparison — Dec 10, 2026

**Change:** `v2_bk16.cu` starts from wamos's `v1_base.cu` at main commit `96836a0`.
Only BK and its input-tile loading are changed in executable code; the 128×128 output tile, 8×8 outputs/thread, 256 threads, `(256,2)` launch bounds, FP32 math, gate, and kernels 2/3 are retained.

- BK 8 → 16 reduces K-loop iterations from 128 to 64, and dynamic block-wide barrier calls in K1 from 256 to 128 per block.
- Each thread loads two `float4` vectors from X and two from W. Vector index `tid + q*256` (`q=0,1`) maps to X `(row=index/4, k=(index%4)*4)` and W `(k=index/32, col=(index%32)*4)`. This covers each tile element exactly once; loads and vector stores stay aligned.
- K1 shared memory increases from 8,320 to 16,640 bytes/block. The sm_75 compiler reports 119 → 128 registers/thread, with **zero spill loads/stores and zero stack frame** in both versions. These are compiler resource reports, not profiler measurements of occupancy or stalls.
- BK16 does not halve arithmetic or total input elements loaded across the full K dimension. Fewer barriers can help, but resource use and instruction scheduling can offset that benefit; this experiment does not establish a particular bottleneck.

**Method:** GTX 1660 SUPER (sm_75, 22 SMs, 6 GB), driver 621.47, CUDA runtime/toolkit 12.9, Windows WDDM. Both files built by `scripts\run.bat` using the same flags (`-O3 -arch=native -lineinfo -Xptxas -v -Xcompiler /wd4819`). The game was closed before both measurement batches. Other desktop apps remained open. Executables ran sequentially in alternating v1/v2 then v2/v1 order. The official harness performs 2 warmups and 10 timed calls per process and checks a fresh call with poisoned output/workspace. The table below summarizes the reported process times, not individual kernel timings.

| Measurement batch | v1 median (ms) | v2 median (ms) | v1 range (ms) | v2 range (ms) | PASS per version | Log |
|---|---|---|---|---|---|---|
| 1 (5 alternating pairs) | 8.4860 | 8.3860 | 7.922–8.962 | 7.682–10.054 | 5/5 | [log](logs/p4-bk8-vs-bk16-GTX1660SUPER-20261210-200931.txt) |
| 2 (10 alternating pairs) | 7.9200 | 8.0085 | 7.862–8.622 | 7.685–8.884 | 10/10 | [log](logs/p4-bk8-vs-bk16-GTX1660SUPER-20261210-201011.txt) |
| All post-game runs pooled | 8.132 | 8.023 | 7.862–8.962 | 7.682–10.054 | 15/15 | Both logs above |

**Interpretation:** pooled time decreases by 1.34% (1.014x v1/v2), but batch 1 favors BK16 and batch 2 favors BK8. Run-to-run variation is larger than this difference. BK16 is correct, but there is **no consistent speed advantage demonstrated on this GPU**. Keep it as the P4 attempt for subsequent tuning; no replacement of the team's main implementation is justified by these data alone. Official RTX 3050 Laptop and Colab T4 comparisons remain pending.

Maximum reported relative error across the 30 post-game runs: 9.89e-06, below tolerance 1e-3. The Phase 2 and sweep table speedups are medians of same-process naive-baseline/time ratios; they are not ratios of independently summarized medians and are not BK16-vs-BK8 speedups. The earlier RTX 3050 row is a different GPU and must not be directly compared with these local times.

Reproduce the build and five-run checks from the repo root (close the game first):

```bat
scripts\run.bat versions\v1_base.cu 5
scripts\run.bat versions\v2_bk16.cu 5
```

For an order-balanced comparison, use the built `build\v1_base.exe` and `build\v2_bk16.exe` sequentially, reversing their order on alternate pairs; retain every output. The saved comparison logs contain the exact execution order and GPU telemetry before each process. No sanitizer or Nsight profiling was performed in this P4 experiment.

## Phase 1 (archive, Colab T4 side-by-side on Dec 8)

| Member | Time (ms) | Speedup | Notes |
|---|---|---|---|
| wamos | 8.908 | 8.35x | became v1 |
| haikal | 13.709 | 5.32x | 64×64, 4×4/thread, 2 kernels |
| dy_seo | 17.185 | 4.31x | 64×64, 4×4/thread, scalar loads |
| ziyun | — | — | notes: 11.499 ms for a 128×128 version not on the branch |
| zhaoanni | 43.896 (own run) | 1.49x | 16×16 tiling, stages 2–4 naive |

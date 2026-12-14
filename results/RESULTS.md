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
| v4 | `versions/v4_doublebuf.cu` | Aino | | | | | | double buffering | |
| v1 | `versions/v1_base.cu` | Wam | RTX 3050 Laptop, Dec 11 | 74.505 | 8.350 | 8.93x | 5/5 | same session as v2/v3/v5 below (runs 8.316 to 8.549 ms) | [log](logs/v1_base-WAM-LAPTOP-20261211-232827.txt) |
| v2 | `versions/v2_bk16.cu` | Wam (P4 code) | RTX 3050 Laptop, Dec 11 | 73.492 | 7.862 | 9.34x | 5/5 | BK16 on Ampere: −0.49 ms vs v1 (128 regs, 0 spills; runs 7.558 to 7.946 ms) | [log](logs/v2_bk16-WAM-LAPTOP-20261211-233038.txt) |
| v3 | `versions/v3_warptile.cu` | Wam (P2 code) | RTX 3050 Laptop, Dec 11 | 73.672 | 8.238 | 8.96x | 5/5 | warp tiling on Ampere: −0.11 ms vs v1 (124 regs; runs 8.056 to 8.499 ms). On Colab T4 it gave no gain | [log](logs/v3_warptile-WAM-LAPTOP-20261211-233100.txt) |
| v5 | `versions/v5_warptile_bk16.cu` | Wam | RTX 3050 Laptop, Dec 11 | 73.586 | **7.730** | **9.51x** | 5/5 | **Partial combine: P2 warp tiling (v3) + P4 BK16 (v2) only. P3 double buffering NOT included yet (waiting for v4).** −0.62 ms (−7.4%) vs v1 in the same session. 127 regs, 16640 B smem, 0 spills (runs 7.593 to 7.943 ms) | [log](logs/v5_warptile_bk16-WAM-LAPTOP-20261211-233213.txt) |
| v1 | `versions/v1_base.cu` | Wam | Colab T4, Dec 10 | 67.899 | 8.471 | 8.02x | 5/5 | same Colab session as the T4 v2/v3/v5 rows below | Colab output |
| v2 | `versions/v2_bk16.cu` | Wam (P4 code) | Colab T4, Dec 10 | 68.682 / 68.662 | 8.153 / 8.197 | 8.42x / 8.38x | 5/5 each | two runs in the same session (an earlier session: 8.224 ms, 8.35x). BK16 beats v1 on T4 too | Colab output |
| v3 | `versions/v3_warptile.cu` | Wam (P2 code) | Colab T4, Dec 10 | 69.489 / 69.486 | 8.307 / 8.430 | 8.37x / 8.24x | 5/5 each | two runs (earlier session: 8.448 ms, 8.18x). Warp tiling: no clear gain on Turing (T4) | Colab output |
| v5 | `versions/v5_warptile_bk16.cu` | Wam | Colab T4, Dec 10 | 69.489 / 70.398 | 8.207 / 8.340 | 8.47x / 8.44x | 5/5 each | partial combine P2 + P4 (no P3 yet). Two runs (earlier session: 8.213 ms, 8.41x). Same as v2 within noise on T4 | Colab output |
| v1 | `versions/v1_base.cu` | Wam | RTX 3050 Laptop, Dec 14 (Performance mode) | 68.923 / 68.894 | 7.463 / 7.474 | 9.22x / 9.22x | 5/5 each | **Dec 14 final comparison**: v1→v6 run twice in alternating order (round 1 / round 2), NitroSense Performance mode, plugged in, apps closed | [r1](logs/v1_base-WAM-LAPTOP-20261214-000049.txt), [r2](logs/v1_base-WAM-LAPTOP-20261214-000158.txt) |
| v2 | `versions/v2_bk16.cu` | Wam (P4 code) | RTX 3050 Laptop, Dec 14 (Performance mode) | 68.921 / 68.819 | 7.097 / 7.081 | 9.71x / 9.68x | 5/5 each | BK16: −0.38 ms (−5%) vs v1 | [r1](logs/v2_bk16-WAM-LAPTOP-20261214-000100.txt), [r2](logs/v2_bk16-WAM-LAPTOP-20261214-000210.txt) |
| v3 | `versions/v3_warptile.cu` | Wam (P2 code) | RTX 3050 Laptop, Dec 14 (Performance mode) | 68.921 / 68.743 | 7.499 / 7.530 | 9.17x / 9.18x | 5/5 each | warp tiling alone: same as v1 (+0.05 ms, noise) | [r1](logs/v3_warptile-WAM-LAPTOP-20261214-000112.txt), [r2](logs/v3_warptile-WAM-LAPTOP-20261214-000221.txt) |
| v4 | `versions/v4_doublebuf.cu` (from `p3/zhaoanni-doublebuffer`) | Wam (P3 code) | RTX 3050 Laptop, Dec 14 (Performance mode) | 68.918 / 68.931 | 8.328 / 8.321 | 8.28x / 8.28x | 5/5 each | double buffering as in v4: **+0.86 ms (11% slower) than v1**. The next tile is loaded into the spare shared buffer before the math, so the math waits for the global loads (v1 overlapped them via register prefetch). 123 regs, 16640 B smem | [r1](logs/v4_doublebuf-WAM-LAPTOP-20261214-000123.txt), [r2](logs/v4_doublebuf-WAM-LAPTOP-20261214-000233.txt) |
| v5 | `versions/v5_warptile_bk16.cu` | Wam | RTX 3050 Laptop, Dec 14 (Performance mode) | 68.787 / 68.944 | 7.108 / 7.059 | 9.69x / 9.72x | 5/5 each | P2 + P4: same as v2 within noise | [r1](logs/v5_warptile_bk16-WAM-LAPTOP-20261214-000135.txt), [r2](logs/v5_warptile_bk16-WAM-LAPTOP-20261214-000244.txt) |
| **v6** | `versions/v6_combined.cu` | Wam | RTX 3050 Laptop, Dec 14 (Performance mode) | 68.884 / 68.832 | **7.102 / 7.078** | **9.69x / 9.73x** | 5/5 each | **Final combine: P2 warp tiling + P4 BK16 + P3 double buffering** (rewritten: next tile loaded into registers during the math, stored into the other shared buffer afterwards, ONE `__syncthreads` per tile instead of two). −0.38 ms (−5%) vs v1; tied with v2/v5 but the tightest range (6.99–7.19 ms). 127 regs, 33280 B smem, 0 spills. Colab T4 Dec 12: 8.248 / 8.128 ms, 8.52x / 8.50x | [r1](logs/v6_combined-WAM-LAPTOP-20261214-000146.txt), [r2](logs/v6_combined-WAM-LAPTOP-20261214-000256.txt) |
| v4 / v6 | Colab T4, Dec 12 (same sessions) | Wam | Colab T4, Dec 12 | — | v4 8.531 / 8.525; v6 8.248 / 8.128 | v4 8.05x / 7.96x; v6 8.52x / 8.50x | 5/5 each | same two sessions: v1 8.12x / 8.17x, v2 8.69x / 8.49x, v3 8.38x / 8.31x, v5 8.36x / 8.53x. v4 is the slowest on T4 too | Colab output |
| v5 | `versions/v5_warptile_bk16.cu` | dy_seo (P4) | GTX 1660 SUPER, Dec 14 | 86.817 | 7.842 | 11.06x | 12/12 | Original v5, balanced confirmation | [log](logs/p4-v6-GTX1660SUPER-20261214.txt) |
| v6 | `versions/v6_combined.cu` | dy_seo (P4) | GTX 1660 SUPER, Dec 14 | 86.897 | 8.153 | 10.58x | 12/12 | Original v6, balanced confirmation | [log](logs/p4-v6-GTX1660SUPER-20261214.txt) |
| v6 P4 | `versions/p4/v6_tuned.cu` | dy_seo (P4) | GTX 1660 SUPER, Dec 14 | 88.161 | 7.701 | 11.22x | 12/12 | 128×128, BK8, 32×64, b1 + fusion, balanced confirmation | [log](logs/p4-v6-GTX1660SUPER-20261214.txt) |
| v1 | `versions/v1_base.cu` | Wam | RTX 3050 Laptop, Dec 14 16:49 (Performance mode) | 67.879 / 68.653 | 7.353 / 7.309 | 9.25x / 9.37x | 5/5 each | **Laptop check of P4's v6 tuning**: v1, v5, v6, v6_tuned, v6_tuned_nofuse run twice in alternating order (round 1 / round 2) | [r1](logs/v1_base-WAM-LAPTOP-20261214-164952.txt), [r2](logs/v1_base-WAM-LAPTOP-20261214-165049.txt) |
| v5 | `versions/v5_warptile_bk16.cu` | Wam | RTX 3050 Laptop, Dec 14 16:49 (Performance mode) | 67.996 / 68.282 | **6.965 / 7.003** | **9.90x / 9.75x** | 5/5 each | fastest in both rounds on the laptop | [r1](logs/v5_warptile_bk16-WAM-LAPTOP-20261214-165003.txt), [r2](logs/v5_warptile_bk16-WAM-LAPTOP-20261214-165102.txt) |
| v6 | `versions/v6_combined.cu` | Wam | RTX 3050 Laptop, Dec 14 16:49 (Performance mode) | 69.246 / 68.289 | 7.078 / 7.090 | 9.72x / 9.63x | 5/5 each | BK16, 33280 B smem: on Ampere 2 blocks/SM still fit | [r1](logs/v6_combined-WAM-LAPTOP-20261214-165015.txt), [r2](logs/v6_combined-WAM-LAPTOP-20261214-165114.txt) |
| v6 P4 | `versions/p4/v6_tuned.cu` | Wam | RTX 3050 Laptop, Dec 14 16:49 (Performance mode) | 68.170 / 68.332 | 7.202 / 7.276 | 9.47x / 9.40x | 5/5 each | P4 default (BK8, (256,1), K2+K3 fused with atomics): **+0.15 ms slower than v6 on the laptop** | [r1](logs/v6_tuned-WAM-LAPTOP-20261214-165027.txt), [r2](logs/v6_tuned-WAM-LAPTOP-20261214-165125.txt) |
| v6 P4 nofuse | `versions/p4/v6_tuned_nofuse.cu` | Wam | RTX 3050 Laptop, Dec 14 16:49 (Performance mode) | 68.693 / 68.330 | 7.273 / 7.233 | 9.41x / 9.47x | 5/5 each | same, kernels 2+3 separate (no atomics, `P4_FUSE 0`): +0.17 ms slower than v6. **Conclusion: BK8 helps on Turing (1660 SUPER / T4: 64 KB smem per SM, v6 BK16 fits only 1 block/SM) but not on Ampere (RTX 3050: 100 KB per SM, v6 already fits 2 blocks/SM).** 124 regs, 16640 B smem, 0 spills | [r1](logs/v6_tuned_nofuse-WAM-LAPTOP-20261214-165038.txt), [r2](logs/v6_tuned_nofuse-WAM-LAPTOP-20261214-165136.txt) |
| v1 | `versions/v1_base.cu` | Wam | RTX 3050 Laptop, Dec 14 16:53 rerun (Performance mode) | 68.261 / 67.958 | 7.360 / 7.327 | 9.28x / 9.27x | 5/5 each | rounds 3 / 4 of the laptop check (same order as above) | [r3](logs/v1_base-WAM-LAPTOP-20261214-165310.txt), [r4](logs/v1_base-WAM-LAPTOP-20261214-165822.txt) |
| v5 | `versions/v5_warptile_bk16.cu` | Wam | RTX 3050 Laptop, Dec 14 16:53 rerun (Performance mode) | 68.356 / 67.905 | **6.894 / 6.970** | **9.90x / 9.74x** | 5/5 each | sub-7 ms; 4-round average 6.96 ms | [r3](logs/v5_warptile_bk16-WAM-LAPTOP-20261214-165322.txt), [r4](logs/v5_warptile_bk16-WAM-LAPTOP-20261214-165833.txt) |
| v6 | `versions/v6_combined.cu` | Wam | RTX 3050 Laptop, Dec 14 16:53 rerun (Performance mode) | 68.500 / 67.990 | **6.910 / 6.950** | **9.89x / 9.78x** | 5/5 each | sub-7 ms; 4-round average 7.01 ms → **v5 and v6 tied within noise** | [r3](logs/v6_combined-WAM-LAPTOP-20261214-165749.txt), [r4](logs/v6_combined-WAM-LAPTOP-20261214-165844.txt) |
| v6 P4 | `versions/p4/v6_tuned.cu` | Wam | RTX 3050 Laptop, Dec 14 16:53 rerun (Performance mode) | 68.387 / 68.052 | 7.166 / 7.139 | 9.57x / 9.58x | 5/5 each | still +0.2 ms slower than v6 | [r3](logs/v6_tuned-WAM-LAPTOP-20261214-165800.txt), [r4](logs/v6_tuned-WAM-LAPTOP-20261214-165855.txt) |
| v6 P4 nofuse | `versions/p4/v6_tuned_nofuse.cu` | Wam | RTX 3050 Laptop, Dec 14 16:53 rerun (Performance mode) | 67.943 / 68.138 | 7.177 / 7.224 | 9.46x / 9.44x | 5/5 each | still +0.25 ms slower than v6: BK8 does not help on Ampere (confirmed in 4/4 rounds) | [r3](logs/v6_tuned_nofuse-WAM-LAPTOP-20261214-165811.txt), [r4](logs/v6_tuned_nofuse-WAM-LAPTOP-20261214-165906.txt) |

## Time per kernel (P5, from nsys)

| Version | GPU | matmul_gate_kernel | rownorm_partial_kernel | finish_columns_kernel | Total | notes|
|---|---|---|---|---|---|---|
| naive | RTX 3050 Laptop | 79.342 ms |2.354 ms|0.447 ms | 82.143 ms | [log](logs/main-WAM-LAPTOP-20261210-180451.txt) |
| naive | T4 |73.160 ms |1.448 ms|0.435 ms | 75.044 ms | [log](logs/base_T4_nsys_20261210.txt)|

In the naive table, `matmul_gate` is `naive_gemm` + `naive_gate`,
`rownorm_partial` is `naive_rowmax` + `naive_rownorm`, and
`finish_columns` is `naive_colsum`.

| **Version** | **GPU** | **matmul_gate_kernel** | **rownorm_partial_kernel** | **finish_columns_kernel** | **Total** | 
|---|---|---:|---:|---:|---:|
| v1 | RTX 3050 Laptop | 6.754 ms | 0.360 ms | 0.007 ms | 7.121 ms | 
| v1 | Colab T4 | 7.839 ms | 0.263 ms | 0.007 ms | 8.109 ms | 
| v2 | RTX 3050 Laptop | 6.536 ms | 0.361 ms | 0.007 ms | 6.904 ms | 
| v2 | Colab T4 | 7.599 ms | 0.264 ms | 0.007 ms | 7.870 ms | 
| v3 | RTX 3050 Laptop | 6.326 ms | 0.359 ms | 0.007 ms | 6.691 ms | 
| v3 | Colab T4 | 7.844 ms | 0.263 ms | 0.007 ms | 8.114 ms | 
| v4 | RTX 3050 Laptop | 7.687 ms | 0.360 ms | 0.007 ms | 8.054 ms | 
| v4 | Colab T4 | 8.198 ms | 0.265 ms | 0.007 ms | 8.470 ms | 
| v5 | RTX 3050 Laptop | 6.325 ms | 0.363 ms | 0.007 ms | 6.694 ms | 
| v5 | Colab T4 | 7.929 ms | 0.264 ms | 0.007 ms | 8.200 ms | 
| v6 | RTX 3050 Laptop | 6.675 ms | 0.360 ms | 0.007 ms | 7.042 ms | 
| v6 | Colab T4 | 7.959 ms | 0.265 ms | 0.007 ms | 8.231 ms | 

**Version notes**
- **v1 (Base):** Reference version for the v1–v6 comparison.
- **v2 (BK16, P4):** Sets the GEMM tile size along the K dimension to 16.
- **v3 (Warp tiling, P2):** Assigns each warp a sub-tile of the GEMM output.
- **v4 (Double buffering, P3):** Uses two buffers to overlap loading the next tile with computing the current tile.
- **v5 (v2 + v3):** Combines BK=16 with warp tiling.
- **v6 (Final):** Combines BK=16, warp tiling, and double buffering.

All kernel times are averages per launch. On Colab T4, GPU clock
variation contributed to a spread in `matmul_gate_kernel` timings
(7.235 ms average, 7.827 ms median, 5.957 ms minimum).

![v1 Kernel Time Breakdown by GPU](figures/Kernel_Time_Breakdown.webp)

*Figure 1. v1 Kernel Time Breakdown by GPU.*

![Naive vs. v1 Kernel Time by Stage](figures/Kernel_Time_Comparison.webp)

*Figure 2. Naive vs. v1 Kernel Time by Stage.*

![Per-Kernel Execution Time Across Versions on the RTX 3050 Laptop GPU](figures/RTX_3050_Laptop_Kernel_Time_Heatmap.webp)

*Figure 3. Per-Kernel Execution Time Across Versions on the RTX 3050 Laptop GPU.*

![Benchmark Speedup by Version on the RTX 3050 Laptop GPU](figures/RTX_3050_Laptop_Speedup_by_Version.webp)

*Figure 4. Benchmark Speedup by Version on the RTX 3050 Laptop GPU.*

![Benchmark Speedup Across GPUs](figures/Speedup_Across_GPUs.webp)

*Figure 5. Benchmark Speedup Across GPUs.*

![v6 Tuning Comparison on the RTX 3050 Laptop GPU](figures/RTX_3050_Laptop_v6_Tuning_Comparison.png)

*Figure 6. v6 Tuning Comparison on the RTX 3050 Laptop GPU.*

**Figure 1. v1 Kernel Time Breakdown by GPU**  
The chart shows how the total profiled kernel time for v1 is distributed across its three kernels. GEMM and gating (K1) account for 94.8% of kernel time on the RTX 3050 Laptop GPU and 96.7% on the Colab T4. K1 is therefore the main target for further optimization.

**Figure 2. Kernel Time by Stage for Naive and v1**  
The chart compares the profiled execution times of two groups of operations: GEMM and gating, and row normalization and column summation. The GEMM and gating stage achieves an 11.75× speedup on the RTX 3050 Laptop GPU and a 9.33× speedup on the Colab T4. The remaining operations achieve speedups of 7.63× and 6.97×, respectively.

**Figure 3. Per-Kernel Execution Time Across Versions on the RTX 3050 Laptop GPU**  
Each cell shows the measured kernel time in milliseconds. The color indicates the percentage change relative to the same kernel in v1. Most of the variation occurs in K1. In v4, K1 takes 13.8% longer than in v1, and v4 records the highest total kernel time at 8.054 ms.

**Figure 4. Benchmark Speedup by Version on the RTX 3050 Laptop GPU**  
Each bar shows the average speedup relative to Naive across two benchmark rounds. The dashed line marks the v1 reference of 9.22×. The v4 attempt records the lowest speedup at 8.28×, while the final version, v6, reaches 9.71×.

**Figure 5. Benchmark Speedup Across GPUs**  
Each point shows the average of two benchmark speedups relative to the Naive implementation on the same GPU. Both GPUs record their lowest speedup at v4. On the Colab T4, v2 shows the highest measured speedup at 8.59×. The final version, v6, reaches 9.71× on the RTX 3050 Laptop GPU and 8.51× on the Colab T4.

**Figure 6. v6 Tuning Comparison on the RTX 3050 Laptop GPU**

This figure compares the median K1 execution time and the average end-to-end runtime of `v6`, `v6_tuned`, and `v6_tuned_nofuse`. In the Nsight Systems profile, `v6_tuned` has a lower median K1 time than `v6` (6.183 ms vs. 6.269 ms). However, its end-to-end runtime is higher in the benchmark (7.24 ms vs. 7.08 ms). The comparison shows why we evaluate individual kernel timings alongside overall runtime.

| Version | GPU | matmul_gate_kernel | rownorm_partial_kernel | finish_columns_kernel | Total |
|---|---|---|---|---|---|
| v4 | RTX 3050 Laptop, Dec 14 (Performance mode) | 7.726 ms | 0.360 ms | 0.007 ms | 8.093 ms |
| v6 | RTX 3050 Laptop, Dec 14 (Performance mode) | 6.273 ms | 0.360 ms | 0.007 ms | 6.640 ms |

Median of 13 kernel launches (nsys), Wam. Profiles: [v4](profiles/v4_doublebuf-WAM-LAPTOP-20261214-000319_kernels.txt), [v6](profiles/v6_combined-WAM-LAPTOP-20261214-000310_kernels.txt). Not directly comparable with the Dec 10–11 laptop profiles (taken before switching to Performance mode); the end-to-end table above is the fair comparison.

## Tuning sweep (P4)

| Tile (BM×BN) | BK | Threads | launch_bounds | Registers | Time (ms) | Speedup | Notes |
|---|---|---|---|---|---|---|---|
| 128×128 | 8 | 256 | (256,2) | 126 | 8.342 | 9.04x | v1 |
| 128×128 | 8 | 256 | (256,2) | 119 | 8.132 | 10.98x | GTX 1660 SUPER, 15 runs, 8320 B K1 shared memory, no spills; v1_base |
| 128×128 | 16 | 256 | (256,2) | 128 | 8.023 | 10.94x | GTX 1660 SUPER, 15 runs, 16640 B K1 shared memory, no spills; v2_bk16 |

### P4 · v5 vs v6 on GTX 1660 SUPER · Dec 14, 2026 · dy_seo

**Final comparison.** The fastest v6 candidate in the confirmation used **128×128, BK8, 32×64, b1 + fusion** and took **7.701 ms**. This was 5.55% less time than v6 and 1.80% less time than v5 in the same 12 rounds. It beat original v6 in 10/12 rounds and original v5 in 10/12. Fusion reduced the median by 0.033 ms vs the same BK8 candidate with separate reductions, but won only 6/12 head-to-head rounds. The v5 and tuned v6 ranges overlap. Treat this as a local result and validate the settings on the target GPU before changing the team default.

| Configuration | Naive ms | Median ms | Range ms | vs naive | Regs | Shared B | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128×128, BK8, 32×64, b1 + fusion | 88.161 | 7.701 | 7.598–8.390 | 11.22× | 124 | 16,640 | 12/12 |
| 128×128, BK8, 32×64, b1 | 89.138 | 7.734 | 7.574–8.061 | 11.34× | 124 | 16,640 | 12/12 |
| Original v5 | 86.817 | 7.842 | 7.741–8.417 | 11.06× | 126 | 16,640 | 12/12 |
| 128×128, BK16, 32×64, b2 + no padding | 87.440 | 7.846 | 7.778–8.749 | 11.06× | 127 | 32,768 | 12/12 |
| 128×128, BK8, 64×32, b2 | 86.154 | 7.936 | 7.761–8.036 | 10.93× | 124 | 16,640 | 12/12 |
| Original v6 | 86.897 | 8.153 | 8.102–8.622 | 10.58× | 128 | 33,280 | 12/12 |

**What changed.** Original v6 uses two shared buffers to overlap loads with computation. With BK16 and four padding floats, K1 uses 33,280 bytes per block. Two blocks exceed the 65,536 bytes available per SM by 1,024 bytes. Reducing BK to 8 doubles the number of K steps but cuts the shared memory per block in half. The selected settings use 16,640 bytes and allow up to two blocks per SM instead of one. Other changes can affect timing too. These are CUDA occupancy limits. I did not profile actual occupancy. All tested K1 builds had zero spill stores and loads.

**Method.** I built the original [v5](../versions/v5_warptile_bk16.cu) and [v6](../versions/v6_combined.cu) at `ecf8834` and the [P4 variant](../versions/p4/v6_tuned.cu) with CUDA 12.9 on Windows (sm_75, driver 621.47). Each process used the unchanged course judge with two warmups, ten timed calls and a fresh correctness check. I took the median of the reported end-to-end times and the median of the per-process naive/time ratios. Configuration labels give block tile, BK, warp tile and the second argument of `__launch_bounds__(256,b)`. Resource columns refer to K1 per thread (registers) and per block (shared bytes).

I screened 24 configurations, then tested three gate/reduction options and two unpadded layouts. I retained the two fastest grid entries and the fastest variant from each follow-up. In the 12 fresh confirmation rounds each of the six binaries ran twice in every position. I ran one benchmark process at a time. I kept all measurements, including outliers. The three checks of the rebuilt default passed separately (median 7.573 ms). **186/186 PASS**, maximum relative error **9.89e-06** (limit 1e-3). [Run log and build settings](logs/p4-v6-GTX1660SUPER-20261214.txt).

<details>
<summary>Original comparison, all 29 tuning trials and reproduction commands</summary>

**Initial comparison.** I alternated which original ran first over six rounds. These results are separate from the final comparison.

| Configuration | Naive ms | Median ms | Range ms | vs naive | Regs | Shared B | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original v5 | 87.900 | 7.748 | 7.581–7.885 | 11.39× | 126 | 16,640 | 6/6 |
| Original v6 | 88.489 | 7.985 | 7.927–8.535 | 10.97× | 128 | 33,280 | 6/6 |

**Grid.** Three shuffled rounds per entry, including original controls. The P4 file keeps the v6 double buffer and the register prefetch. For a 64×8 input tile, 128 threads each load one float4 and all 256 threads reach the barrier. Smaller output tiles reduce reuse and increase the number of blocks. The best rectangular tile took 8.979 ms, slower than the best square tile (7.690 ms).

| Configuration | Naive ms | Median ms | Range ms | vs naive | Regs | Shared B | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128×128, BK8, 32×64, b1 | 88.672 | 7.690 | 7.686–8.148 | 11.25× | 124 | 16,640 | 3/3 |
| 128×128, BK8, 64×32, b2 | 86.099 | 7.742 | 7.730–8.150 | 11.11× | 124 | 16,640 | 3/3 |
| Original v5 | 85.894 | 7.775 | 7.702–7.817 | 11.07× | 126 | 16,640 | 3/3 |
| 128×128, BK8, 64×32, b1 | 89.093 | 7.999 | 7.626–8.072 | 11.26× | 122 | 16,640 | 3/3 |
| 128×128, BK16, 32×64, b2 | 86.108 | 8.136 | 8.100–8.691 | 10.55× | 128 | 33,280 | 3/3 |
| 128×128, BK16, 64×32, b1 | 86.002 | 8.192 | 8.162–8.204 | 10.50× | 130 | 33,280 | 3/3 |
| 128×128, BK8, 32×64, b2 | 85.909 | 8.397 | 7.712–8.432 | 10.61× | 125 | 16,640 | 3/3 |
| Original v6 | 86.742 | 8.492 | 7.794–8.530 | 10.30× | 128 | 33,280 | 3/3 |
| 128×128, BK16, 64×32, b2 | 88.108 | 8.568 | 8.057–8.749 | 10.28× | 128 | 33,280 | 3/3 |
| 128×128, BK16, 32×64, b1 | 89.892 | 8.609 | 8.254–8.820 | 10.43× | 132 | 33,280 | 3/3 |
| 64×128, BK16, 32×32, b2 | 86.144 | 8.979 | 8.857–9.583 | 9.59× | 91 | 25,088 | 3/3 |
| 128×64, BK16, 32×32, b2 | 86.021 | 9.290 | 9.230–10.403 | 9.18× | 91 | 25,088 | 3/3 |
| 64×128, BK8, 32×32, b1 | 86.071 | 9.378 | 9.319–9.489 | 9.16× | 86 | 12,544 | 3/3 |
| 64×128, BK8, 32×32, b2 | 89.164 | 9.522 | 9.352–10.115 | 9.36× | 86 | 12,544 | 3/3 |
| 128×64, BK16, 32×32, b1 | 86.579 | 9.549 | 9.156–9.550 | 9.30× | 89 | 25,088 | 3/3 |
| 128×64, BK8, 32×32, b1 | 89.133 | 9.827 | 9.691–10.494 | 8.70× | 86 | 12,544 | 3/3 |
| 128×64, BK8, 32×32, b2 | 86.151 | 9.836 | 9.830–10.277 | 8.70× | 86 | 12,544 | 3/3 |
| 64×128, BK16, 32×32, b1 | 85.982 | 10.174 | 8.829–10.632 | 9.30× | 89 | 25,088 | 3/3 |
| 64×128, BK16, 16×64, b1 | 87.980 | 10.253 | 10.105–10.808 | 8.49× | 89 | 25,088 | 3/3 |
| 64×128, BK16, 16×64, b2 | 86.114 | 10.303 | 10.207–10.812 | 8.36× | 93 | 25,088 | 3/3 |
| 128×64, BK16, 16×64, b2 | 88.583 | 10.664 | 10.599–11.204 | 8.31× | 92 | 25,088 | 3/3 |
| 64×128, BK8, 16×64, b2 | 86.214 | 10.893 | 10.619–12.159 | 7.91× | 84 | 12,544 | 3/3 |
| 128×64, BK8, 16×64, b2 | 86.018 | 11.103 | 11.071–11.113 | 7.77× | 86 | 12,544 | 3/3 |
| 64×128, BK8, 16×64, b1 | 88.499 | 11.138 | 10.916–11.329 | 7.94× | 84 | 12,544 | 3/3 |
| 128×64, BK16, 16×64, b1 | 89.295 | 11.309 | 11.247–12.013 | 7.70× | 91 | 25,088 | 3/3 |
| 128×64, BK8, 16×64, b1 | 87.330 | 11.712 | 11.085–12.559 | 7.61× | 86 | 12,544 | 3/3 |

**Gate and reduction.** Three rounds per entry on the fastest grid configuration. The fast gate uses `__expf`. Fusion replaces K3 with FP32 atomic additions in K2 and clears the output on each timed call. Atomic accumulation order may vary.

| Configuration | Naive ms | Median ms | Range ms | vs naive | Regs | Shared B | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128×128, BK8, 32×64, b1 + fusion | 89.687 | 7.628 | 7.570–8.095 | 11.83× | 124 | 16,640 | 3/3 |
| 128×128, BK8, 32×64, b1 + `__expf` | 87.687 | 7.634 | 7.504–7.707 | 11.56× | 124 | 16,640 | 3/3 |
| 128×128, BK8, 32×64, b1 + fusion + `__expf` | 88.283 | 7.698 | 7.597–8.018 | 11.47× | 124 | 16,640 | 3/3 |
| 128×128, BK8, 32×64, b1 | 89.150 | 7.936 | 7.582–8.027 | 11.42× | 124 | 16,640 | 3/3 |

**Padding.** Three rounds per entry. Removing the four extra floats in the shared X stride allows two 32 KiB allocations to fit per SM at BK16, but changes shared-memory access patterns.

| Configuration | Naive ms | Median ms | Range ms | vs naive | Regs | Shared B | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128×128, BK16, 32×64, b2 + no padding | 90.645 | 7.834 | 7.784–8.154 | 11.63× | 127 | 32,768 | 3/3 |
| 128×128, BK16, 64×32, b2 + no padding | 89.806 | 7.919 | 7.485–7.953 | 11.34× | 128 | 32,768 | 3/3 |
| Original v6 | 88.577 | 8.116 | 7.754–8.121 | 11.09× | 128 | 33,280 | 3/3 |

**Reproduction.** The P4 default fuses K2 and K3. To reproduce the close runner-up, compile the same file with `-DP4_FUSE=0`. Run the defaults below from the repository root with CUDA 12.9 on PATH. The log gives the complete compiler definitions for each trial. For the balanced comparison, build once per configuration and follow the logged `confirm` order.

```bat
scripts\run.bat versions\v5_warptile_bk16.cu 12
scripts\run.bat versions\v6_combined.cu 12
scripts\run.bat versions\p4\v6_tuned.cu 12
```

</details>

### P4 tuning on GTX 1660 SUPER · Dec 13, 2026 · dy_seo

**Original v1 vs original v5.** In the five-run confirmation, v5 took **7.890 ms** versus **8.045 ms** for v1, a **1.93%** reduction in median end-to-end time. Both passed 5/5. The fastest experimental variant in this round (`__expf`) was 0.003 ms behind v5. The ranges overlap.

**Selection for the team.** Keep the original v5 settings on this GPU (128×128, BK16, warp 32×64, `__launch_bounds__(256,2)`). In a second five-run comparison using the original loader, v5 had the lowest median of the eight v5 configurations at 7.919 ms. Original v1 took 7.997 ms. The runner-up took 7.947 ms with (256,1), a gap of just 0.028 ms. These small differences and overlapping ranges favor retaining the current implementation. Repeat the check on the RTX 3050 Laptop before generalizing to the official GPU.

| Implementation | Block | BK | Warp | Launch bounds | Confirmation median (ms) | PASS |
|---|---|---:|---|---|---:|---:|
| [Original v1](../versions/v1_base.cu) | 128×128 | 8 | — | (256,2) | 8.045 | 5/5 |
| [Original v5](../versions/v5_warptile_bk16.cu) | 128×128 | 16 | 32×64 | (256,2) | 7.890 | 5/5 |
| [Best v1 layout from screening](../versions/p4/v1_128x128_k8_b1.cu) | 128×128 | 8 | — | (256,1) | 7.970 | 5/5 |
| [Best v5 layout from screening](../versions/p4/v5_128x128_k8_b1_w32x64.cu) | 128×128 | 8 | 32×64 | (256,1) | 7.950 | 5/5 |
| Same v5 candidate + `__expf` | 128×128 | 8 | 32×64 | (256,1) | 7.893 | 5/5 |
| Same v5 candidate + K2/K3 fusion | 128×128 | 8 | 32×64 | (256,1) | 8.213 | 5/5 |
| Same v5 candidate + both | 128×128 | 8 | 32×64 | (256,1) | 7.902 | 5/5 |

**Why these settings**

- The 128×128 block won the screen in both layouts. The fastest rectangular block took 9.190 ms. With 256 threads, the rectangles produce 32 outputs per thread instead of 64 and reduce reuse of one input across the block. Their lower register use did not offset the observed time cost.
- The [shared P4 kernel](../versions/p4/sweep.cuh) generalizes the input loader. A 64×8 input tile has just 128 float4 vectors, so half the threads load it and all threads synchronize. A 128×16 tile requires two vectors per thread. The v1 layout uses a 16×16 thread grid. The v5 layout assigns a compact output tile to each of eight warps.
- The generalized loader changed compiler behavior. At the original v5 settings it used 128 registers/thread and spilled 112 bytes in each direction, versus 126 registers and zero spills in the original. Its 9.474 ms screen result therefore cannot isolate the effect of BK16. The direct check below varies only BK, WM, WN and the minimum blocks in the original v5 source.
- The fusion experiment clears the output inside each timed call and performs one FP32 atomic add per output column per K2 block. Removing the final kernel still cost 0.263 ms versus the same candidate with separate reductions. Atomic addition order may vary. The fast exponential uses `__expf` only in the gate.

**Measurement.** GTX 1660 SUPER (sm_75), CUDA 12.9, driver 621.47, Windows. A local experiment runner compiled the variants with `nvcc -O3 -arch=native -lineinfo -Xptxas -v -Xcompiler /wd4819`, then ran one process at a time in shuffled order (seed 1213). Each process used the course harness with two warmups and ten timed calls, followed by a fresh correctness check. Tables use the median of the reported process times. Speedup uses the median of same-process naive/time ratios. K1 registers, spill stores and shared memory come from ptxas. All **194** process checks passed with maximum relative error **9.89e-06** (limit 1e-3).

**Reproduce from the repository root.** Run each configuration with the team runner. On Windows, for example,

```bat
scripts\run.bat versions\v1_base.cu 5
scripts\run.bat versions\v5_warptile_bk16.cu 5
scripts\run.bat versions\p4\v5_128x128_k8_b1_w32x64.cu 5
```

On Linux or Colab, use `bash scripts/run.sh versions/p4/v5_128x128_k8_b1_w32x64.cu 5`. Each [P4 configuration](../versions/p4/) includes `sweep.cuh` from the same directory. Use three runs for screening and five fresh runs for confirmation. To match the original order, build each file once and run the executables sequentially in the order of the `RUN` entries in the logs below.

For each `direct_` row, copy [original v5](../versions/v5_warptile_bk16.cu) into a separate file. Keep the 128×128 block and set `BK` from `k`, the second argument of `__launch_bounds__(K1_THREADS, b)` from `b`, and `WM` and `WN` from `w`. For example, `direct_128x128_k8_b1_w64x32` uses BK 8, minimum blocks 1 and a 64×32 warp tile. Run each copy five times alongside the two original controls.

<details>
<summary>36 P4 configurations and two original controls · 3 runs each</summary>

[Screen and confirmation log](logs/p4-sweep-GTX1660SUPER-20261213.txt)

| Configuration | Reg/thread | Spill stores (B) | Shared (B) | Naive (ms) | Time (ms) | Range (ms) | vs naive | Max rel. error | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original_v1 | 119 | 0 | 8320 | 89.762 | 8.090 | 8.042–9.946 | 10.73× | 9.84e-06 | 3/3 |
| original_v5 | 126 | 0 | 16640 | 87.332 | 7.882 | 7.710–8.957 | 11.01× | 9.84e-06 | 3/3 |
| v1_128x128_k16_b1 | 138 | 0 | 16640 | 86.856 | 8.231 | 8.209–8.390 | 10.48× | 9.89e-06 | 3/3 |
| v1_128x128_k16_b2 | 128 | 0 | 16640 | 86.189 | 8.103 | 8.012–8.241 | 10.63× | 9.84e-06 | 3/3 |
| v1_128x128_k8_b1 | 121 | 0 | 8320 | 86.737 | 7.974 | 7.912–8.077 | 10.90× | 9.84e-06 | 3/3 |
| v1_128x128_k8_b2 | 121 | 0 | 8320 | 87.959 | 8.026 | 7.854–8.757 | 10.75× | 9.89e-06 | 3/3 |
| v1_128x64_k16_b1 | 93 | 0 | 12544 | 88.881 | 9.838 | 9.438–10.155 | 9.03× | 9.72e-06 | 3/3 |
| v1_128x64_k16_b2 | 93 | 0 | 12544 | 87.343 | 9.873 | 9.572–10.877 | 8.85× | 9.78e-06 | 3/3 |
| v1_128x64_k8_b1 | 83 | 0 | 6272 | 88.057 | 10.188 | 10.069–10.200 | 8.69× | 9.84e-06 | 3/3 |
| v1_128x64_k8_b2 | 80 | 0 | 6272 | 89.434 | 9.941 | 9.897–9.950 | 9.03× | 9.89e-06 | 3/3 |
| v1_64x128_k16_b1 | 93 | 0 | 12544 | 89.229 | 10.386 | 10.379–10.434 | 8.60× | 9.84e-06 | 3/3 |
| v1_64x128_k16_b2 | 93 | 0 | 12544 | 89.264 | 10.475 | 10.386–12.246 | 8.31× | 9.84e-06 | 3/3 |
| v1_64x128_k8_b1 | 82 | 0 | 6272 | 87.026 | 10.991 | 10.850–11.519 | 7.94× | 9.72e-06 | 3/3 |
| v1_64x128_k8_b2 | 84 | 0 | 6272 | 87.509 | 11.207 | 10.893–11.504 | 7.81× | 9.84e-06 | 3/3 |
| v5_128x128_k16_b1_w32x64 | 138 | 0 | 16640 | 89.359 | 8.384 | 8.202–8.838 | 10.29× | 9.84e-06 | 3/3 |
| v5_128x128_k16_b1_w64x32 | 137 | 0 | 16640 | 87.429 | 8.262 | 8.253–9.707 | 10.58× | 9.84e-06 | 3/3 |
| v5_128x128_k16_b2_w32x64 | 128 | 112 | 16640 | 88.643 | 9.474 | 9.362–9.890 | 9.23× | 9.89e-06 | 3/3 |
| v5_128x128_k16_b2_w64x32 | 128 | 0 | 16640 | 86.105 | 8.142 | 8.112–8.470 | 10.56× | 9.84e-06 | 3/3 |
| v5_128x128_k8_b1_w32x64 | 119 | 0 | 8320 | 86.492 | 7.849 | 7.831–7.979 | 11.04× | 9.84e-06 | 3/3 |
| v5_128x128_k8_b1_w64x32 | 114 | 0 | 8320 | 87.802 | 8.086 | 8.059–8.524 | 10.70× | 9.89e-06 | 3/3 |
| v5_128x128_k8_b2_w32x64 | 119 | 0 | 8320 | 87.019 | 7.989 | 7.828–8.532 | 10.86× | 9.78e-06 | 3/3 |
| v5_128x128_k8_b2_w64x32 | 114 | 0 | 8320 | 87.833 | 7.932 | 7.928–8.058 | 11.08× | 9.89e-06 | 3/3 |
| v5_128x64_k16_b1_w16x64 | 98 | 0 | 12544 | 93.369 | 11.216 | 10.734–11.394 | 8.19× | 9.89e-06 | 3/3 |
| v5_128x64_k16_b1_w32x32 | 95 | 0 | 12544 | 89.077 | 9.740 | 9.535–9.799 | 9.15× | 9.84e-06 | 3/3 |
| v5_128x64_k16_b2_w16x64 | 98 | 0 | 12544 | 89.529 | 11.059 | 10.665–11.092 | 8.30× | 9.84e-06 | 3/3 |
| v5_128x64_k16_b2_w32x32 | 95 | 0 | 12544 | 87.413 | 9.691 | 9.662–10.016 | 8.93× | 9.89e-06 | 3/3 |
| v5_128x64_k8_b1_w16x64 | 82 | 0 | 6272 | 89.338 | 11.351 | 11.345–12.064 | 7.62× | 9.84e-06 | 3/3 |
| v5_128x64_k8_b1_w32x32 | 81 | 0 | 6272 | 89.011 | 10.077 | 10.014–10.699 | 8.57× | 9.84e-06 | 3/3 |
| v5_128x64_k8_b2_w16x64 | 84 | 0 | 6272 | 86.348 | 11.293 | 11.215–11.551 | 7.65× | 9.84e-06 | 3/3 |
| v5_128x64_k8_b2_w32x32 | 82 | 0 | 6272 | 89.293 | 10.589 | 10.096–10.647 | 8.44× | 9.89e-06 | 3/3 |
| v5_64x128_k16_b1_w16x64 | 93 | 0 | 12544 | 90.085 | 10.932 | 10.398–10.950 | 8.28× | 9.84e-06 | 3/3 |
| v5_64x128_k16_b1_w32x32 | 91 | 0 | 12544 | 89.364 | 9.352 | 9.203–9.471 | 9.56× | 9.84e-06 | 3/3 |
| v5_64x128_k16_b2_w16x64 | 93 | 0 | 12544 | 86.342 | 10.384 | 10.305–10.450 | 8.30× | 9.89e-06 | 3/3 |
| v5_64x128_k16_b2_w32x32 | 91 | 0 | 12544 | 87.554 | 9.190 | 9.044–9.571 | 9.53× | 9.84e-06 | 3/3 |
| v5_64x128_k8_b1_w16x64 | 81 | 0 | 6272 | 87.195 | 10.918 | 10.817–13.939 | 8.04× | 9.89e-06 | 3/3 |
| v5_64x128_k8_b1_w32x32 | 81 | 0 | 6272 | 87.007 | 10.331 | 9.660–10.400 | 8.61× | 9.84e-06 | 3/3 |
| v5_64x128_k8_b2_w16x64 | 82 | 0 | 6272 | 86.694 | 10.881 | 10.877–11.250 | 7.92× | 9.84e-06 | 3/3 |
| v5_64x128_k8_b2_w32x32 | 86 | 0 | 6272 | 87.590 | 9.762 | 9.607–10.027 | 9.12× | 9.89e-06 | 3/3 |

</details>

<details>
<summary>Confirmation and optional optimizations · 5 fresh runs each</summary>

| Configuration | Reg/thread | Spill stores (B) | Shared (B) | Naive (ms) | Time (ms) | Range (ms) | vs naive | Max rel. error | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| original_v1 | 119 | 0 | 8320 | 86.380 | 8.045 | 7.607–8.110 | 10.90× | 9.84e-06 | 5/5 |
| original_v5 | 126 | 0 | 16640 | 88.681 | 7.890 | 7.768–9.065 | 11.24× | 9.89e-06 | 5/5 |
| v1_128x128_k8_b1 | 121 | 0 | 8320 | 87.250 | 7.970 | 7.904–8.288 | 10.88× | 9.84e-06 | 5/5 |
| v5_128x128_k8_b1_w32x64 | 119 | 0 | 8320 | 86.472 | 7.950 | 7.939–7.972 | 10.89× | 9.84e-06 | 5/5 |
| v5_128x128_k8_b1_w32x64_both | 119 | 0 | 8320 | 86.468 | 7.902 | 7.823–7.954 | 11.03× | 9.67e-06 | 5/5 |
| v5_128x128_k8_b1_w32x64_exp | 119 | 0 | 8320 | 86.419 | 7.893 | 7.820–8.820 | 11.05× | 9.84e-06 | 5/5 |
| v5_128x128_k8_b1_w32x64_fuse | 119 | 0 | 8320 | 89.459 | 8.213 | 7.907–8.609 | 10.72× | 9.67e-06 | 5/5 |

</details>

<details>
<summary>Direct check using the original v5 loader · 5 fresh runs each</summary>

[Direct check log](logs/p4-direct-20261213-181820-471899.txt)

| Configuration | Reg/thread | Spill stores (B) | Shared (B) | Naive (ms) | Time (ms) | Range (ms) | vs naive | Max rel. error | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| direct_128x128_k16_b1_w32x64 | 128 | 0 | 16640 | 86.904 | 7.947 | 7.869–8.407 | 10.84× | 9.84e-06 | 5/5 |
| direct_128x128_k16_b1_w64x32 | 124 | 0 | 16640 | 89.280 | 8.385 | 7.883–9.648 | 10.71× | 9.89e-06 | 5/5 |
| direct_128x128_k16_b2_w64x32 | 124 | 0 | 16640 | 89.410 | 8.293 | 7.877–8.355 | 10.74× | 9.78e-06 | 5/5 |
| direct_128x128_k8_b1_w32x64 | 118 | 0 | 8320 | 89.315 | 7.966 | 7.937–8.382 | 11.25× | 9.89e-06 | 5/5 |
| direct_128x128_k8_b1_w64x32 | 118 | 0 | 8320 | 89.891 | 8.498 | 7.905–8.730 | 10.72× | 9.89e-06 | 5/5 |
| direct_128x128_k8_b2_w32x64 | 118 | 0 | 8320 | 89.291 | 8.017 | 7.936–8.435 | 10.79× | 9.84e-06 | 5/5 |
| direct_128x128_k8_b2_w64x32 | 118 | 0 | 8320 | 87.067 | 7.952 | 7.908–8.288 | 10.92× | 9.89e-06 | 5/5 |
| original_v1 | 119 | 0 | 8320 | 87.430 | 7.997 | 7.919–8.575 | 10.87× | 9.89e-06 | 5/5 |
| original_v5 | 126 | 0 | 16640 | 87.461 | 7.919 | 7.711–9.361 | 11.18× | 9.89e-06 | 5/5 |

</details>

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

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
| v2 | `versions/v2_bk16.cu` | So Deung Yon | | | | | | BK = 16 | |
| v3 | `versions/v3_warptile.cu` | Haikal | | | | | | warp tiling (Kernel 10) | |
| v4 | `versions/v4_doublebuf.cu` | Aino | | | | | | double buffering | |
| v5 | `versions/v5_combined.cu` | Wam | | | | | | v2 + v3 + v4 combined | |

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

## Tuning sweep (P4)

| Tile (BM×BN) | BK | Threads | launch_bounds | Registers | Time (ms) | Speedup | Notes |
|---|---|---|---|---|---|---|---|
| 128×128 | 8 | 256 | (256,2) | 126 | 8.342 | 9.04x | v1 |

## Phase 1 (archive, Colab T4 side-by-side on Dec 8)

| Member | Time (ms) | Speedup | Notes |
|---|---|---|---|
| wamos | 8.908 | 8.35x | became v1 |
| haikal | 13.709 | 5.32x | 64×64, 4×4/thread, 2 kernels |
| dy_seo | 17.185 | 4.31x | 64×64, 4×4/thread, scalar loads |
| ziyun | — | — | notes: 11.499 ms for a 128×128 version not on the branch |
| zhaoanni | 43.896 (own run) | 1.49x | 16×16 tiling, stages 2–4 naive |

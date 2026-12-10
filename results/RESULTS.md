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
| v1 | `versions/v1_base.cu` | Haikal | Colab T4, Dec 10 | 68.843 | 8.379 | 8.22x | 5/5 | same session as v3 below, for a fair comparison (runs 8.318 to 8.446 ms). Re-run right after: median 8.656 ms, 8.20x (runs 6.46 outlier, then 8.558 to 8.751): run-to-run noise on Colab is ~0.3 ms | Colab output |
| v3 | `versions/v3_warptile.cu` | Haikal | Colab T4, Dec 10 | 68.910 | 8.411 | 8.19x | 5/5 | warp tiling (Kernel 10): 8 warps as 4×2, each owns a 32×64 sub-tile, threads 4×8 inside it with 2×2 pieces of 4×4. Same 8×8 outputs/thread, loads and gate as v1; a warp reads 384 B of shared memory per k instead of 576 B. **Same time as v1 within noise** (runs 8.207 to 8.432 ms). Re-run right after v1's re-run: median 8.683 ms, 8.24x (v1: 8.656 ms, 8.20x; runs 6.775 outlier, others 8.662 to 8.9). In both sessions v3 − v1 ≈ +0.03 ms, well under the ~0.3 ms noise: shared-memory reads were not the bottleneck in v1 | Colab output |
| v4 | `versions/v4_doublebuf.cu` | Aino | | | | | | double buffering | |
| v5 | `versions/v5_combined.cu` | Wam | | | | | | v2 + v3 + v4 combined | |

## Time per kernel (P5, from nsys)

| Version | GPU | matmul_gate_kernel | rownorm_partial_kernel | finish_columns_kernel | Total |
|---|---|---|---|---|---|
| v1 | RTX 3050 Laptop | | | | 8.342 ms |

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

# versions/

One file per attempt, never overwritten. Each must build, PASS and be timed (`scripts\run.bat versions\<file>.cu`), with a row in `results/RESULTS.md`.

| File | Who | What |
|---|---|---|
| `v1_base.cu` | wamos | Phase 1 base (8.342 ms, 9.04x on RTX 3050 Laptop) |
| `v2_bk16.cu` | So Deung Yon (P4) | BK = 16 |
| `v3_warptile.cu` | Haikal (P2) | warp tiling (Kernel 10) |
| `v4_doublebuf.cu` | Aino (P3) | double buffering |
| `v5_combined.cu` | Wam (P1) | best of v2–v4 combined |

Extra attempts: add a letter, e.g. `v3b_warptile_32x32.cu`, `v4b_cpasync.cu`. Start every new file by copying the version you build on.

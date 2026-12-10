# CompArch_GPU: GPU Kernel Optimization (26-2 Computer Architecture)

> **AI assistants: read [`AGENTS.md`](AGENTS.md) first.**

Make the course's 4-stage CUDA pipeline as fast as possible on our GPU.
Official course repo: https://github.com/hyuaisl/carch2026f · **Presentation: Thursday, Dec 17** (3 min talk + 2 min Q&A)

## Where we are: Phase 2

| | Time | Speedup | GPU |
|---|---|---|---|
| Naive course code | 75.4 ms | 1.00x | RTX 3050 Laptop |
| **Current best: `src/main.cu` (= v1_base)** | **8.342 ms** | **9.04x** | RTX 3050 Laptop |
| Same code on Colab T4 | 8.831 ms | 8.38x | Tesla T4 |
| **Phase 2 target** | **~6.5–7 ms** | **~11x** | RTX 3050 Laptop |

- **Phase 1 (done):** everyone wrote their own full version. The fastest (wamos) became the base. Everyone's Phase 1 work is kept in [`archive/phase1/`](archive/phase1/).
- **Phase 2 (now):** each member improves one part of the same code. Stage 1 (matrix multiply) is still ~90% of the time, so most work is there.

## Roles (details, links and due dates: [`docs/ROLES.md`](docs/ROLES.md))

| Role | Who | Task | Delivers | Due |
|---|---|---|---|---|
| P1 Lead + integration | **Wam** | Phase 2 setup, merge v2–v4 into v5, official timing, slides | v5 | Dec 13 (v5), Dec 15 (final) |
| P2 Warp tiling (Kernel 10) | **Haikal** | Each warp computes its own sub-tile | `versions/v3_warptile.cu` | Dec 12 |
| P3 Double buffering | **Aino** | Load the next tile while computing the current one | `versions/v4_doublebuf.cu` | Dec 12 |
| P4 Tuning | **So Deung Yon** | BK 16, tile sizes, launch bounds | `versions/v2_bk16.cu` + sweep table | Dec 11, Dec 14 |
| P5 Measurement + evidence | **Luna** | Time per kernel (nsys/ncu), correctness checks, charts | breakdown + charts | Dec 11, Dec 15 |

**Who starts when:** P2, P3, P4 and P5 start **now** in parallel from v1 → Dec 13 P1 merges v5 → Dec 14 P4 tunes v5 → Dec 15 code freeze → Dec 16 rehearsal → Dec 17 presentation.

## How to work (everyone)

**Step-by-step guide with all git commands, PR title and description: [`docs/HOW_TO_START.md`](docs/HOW_TO_START.md).** Short version:

1. Get the latest code and make your branch:
   ```bash
   git checkout main && git pull
   git checkout -b p2/warptile        # p2/..., p3/..., p4/..., p5/...
   ```
2. Copy the current code to your version file and edit **only that file**:
   ```bash
   cp versions/v1_base.cu versions/v3_warptile.cu      # Windows: copy versions\v1_base.cu versions\v3_warptile.cu
   ```
3. Build, check PASS and time it (the full output is saved to `results/logs/`):

   | Windows (any terminal) | Linux / WSL / Colab |
   |---|---|
   | `scripts\run.bat versions\v3_warptile.cu` | `./scripts/run.sh versions/v3_warptile.cu` |

   No GPU? Use Colab: [`colab/COLAB_GUIDE.md`](colab/COLAB_GUIDE.md).
4. Add a row to [`results/RESULTS.md`](results/RESULTS.md) (slower or failed attempts too: the course asks for "failed attempts and why").
5. Add any source or AI tool you used to [`docs/REFERENCES.md`](docs/REFERENCES.md).
6. Commit your version file + log + results row, push your branch, open a pull request. **Never push to `main`.**
7. Only P1 copies the best combined version into `src/main.cu`.

## Rules (from the course)

- Edit only our own `.cu` files. **Never edit `course/judge.cuh`.**
- Hand-written CUDA kernels only. **No libraries** (cuBLAS, CUTLASS, cuDNN, Thrust, CUB). Don't call `naive_*` or `baseline_run()`.
- **FP32 only**: no tensor cores, no FP16, no TF32.
- `out` and `ws` start as garbage every call; no `cudaMalloc` inside `run()` (it's timed).
- Correct = `max|out − ref| / max|ref| ≤ 1e-3` → the program prints **PASS**.
- Cite every source and AI tool. Be able to explain your own part in the Q&A.

## The problem

N = 16384, D = 1024, FP32. Only the final `out` (1024 numbers) is checked. Time is end-to-end (from calling `run()` until the GPU is done).

| Stage | Operation | Kind |
|---|---|---|
| 1 | `Y = X · W` (16384×1024 · 1024×1024) | compute-bound, ~90% of our time |
| 2 | `Z = Y * sigmoid(Y + b)` | memory-bound (fused into stage 1 in our code) |
| 3 | `R[i][j] = Z[i][j] / max_k |Z[i][k]|` | row reduction |
| 4 | `out[j] = Σ_i R[i][j]` | column reduction |

How our code works and why it is fast: [`docs/meeting-guide.md`](docs/meeting-guide.md) (English · 한국어 · 中文).

## Repository layout

```
src/main.cu          THE team code (current best that PASSes). Only P1 updates it.
versions/            one file per attempt: v1_base, v2_bk16, v3_warptile, v4_doublebuf, v5_combined, ...
results/RESULTS.md   one table with every measurement; raw outputs in results/logs/
docs/                HOW_TO_START.md (step by step), ROLES.md (roles, links, due dates), REFERENCES.md, meeting-guide.md
scripts/             run.bat / run.sh (time one file), compare.bat / compare.sh (time all versions)
colab/               Colab notebook + guide (for members without an NVIDIA GPU)
environments/        specs of each machine we measure on
course/              official judge.cuh + naive main.cu (never edit)
archive/phase1/      everyone's Phase 1 code, notes and old scripts
.github/             pull request template (fills in the PR description)
```

## Setting up your own GPU

Not needed if you use Colab. NVIDIA GPU (GTX 10 series or newer), NVIDIA driver, CUDA Toolkit (11.6+; GTX 10 series: 12.x), compiler (Windows: Visual Studio Build Tools with "Desktop development with C++"; Linux: gcc). Check with `nvidia-smi` and `nvcc --version`, then `scripts\run.bat src\main.cu`. The Windows script finds the Visual Studio compiler by itself.

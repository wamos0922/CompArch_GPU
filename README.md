# CompArch_GPU: GPU Kernel Optimization (26-2 Computer Architecture Final Project)

> **AI assistants: read [`AGENTS.md`](AGENTS.md) first.**

Make the course's naive 4-stage CUDA pipeline as fast as possible on our GPU.
Official course repo: https://github.com/hyuaisl/carch2026f · Presentation: **Thursday, Dec 17** (3 min talk + 2 min Q&A)

---

## The project in two phases

### 🔵 Phase 1 (now, until Dec 5): everyone writes their own full version

Each member optimizes **the whole pipeline (all 4 stages) on their own**, in their own folder.

Why:
- Everyone understands the full problem (useful for the personal report and the Q&A).
- We get 5 different ideas and can see which works best.
- We test the code on different GPUs. The grade is based on **speedup over the baseline on our own GPU**, and the professor said a lower-end GPU can actually give a bigger speedup. So we want to find **the best combination of code and hardware**.

What everyone does:
1. Create your folder (see "Getting started").
2. Optimize your `submissions/<your-name>/main.cu`.
3. Describe every GPU/machine you ran on in `environments/` (one file per machine).
4. Measure on the **common environment (Colab T4)** and on **your own GPU** if you have a GTX 10-series or newer.
5. Write what you did and your times in `submissions/<your-name>/NOTES.md`.
6. Commit and push to **your own branch** (`phase1/<your-name>`), then open a **pull request**. **Never commit or push directly to `main`.**

### ⚪ Comparison meeting (end of Phase 1)

Using the Colab notebook's comparison (same GPU for everyone) plus the results on each member's own GPU, we decide:

1. **Base code**: the fastest full version that PASSes.
2. **Best part of each stage**: whose matmul, gate, row normalize and column sum is fastest. We'll merge those in.
3. **Final GPU**: the one that gives the biggest speedup over the baseline (and that the course accepts: ask the TA about Colab).
4. **Roles for Phase 2.**

### 🟢 Phase 2 (after the meeting, until Dec 15): roles divided, improve the best code together

The best code becomes the team's single `main.cu`, and each member owns one part:

| Role | Owns |
|---|---|
| P1: Lead, integration and measurement | repo, official timings on the chosen GPU, profiling, merging, slides |
| P2: Matmul core | shared-memory tiling, register blocking |
| P3: Matmul advanced | `float4`, bank conflicts, double buffering, tile-size tuning on the final GPU |
| P4: Gate + Kernel 1 fusion | gate fused into the matmul |
| P5: Row normalize + column sum (Kernel 2) | warp-per-row max, per-block column sums, fused Kernel 2 |

The repo will be restructured for Phase 2 (role guides, shared `main.cu`, automatic logging) after the meeting.

### Timeline

| Date | What |
|---|---|
| Dec 4–5 | **Phase 1**: everyone writes and measures their own full version |
| Dec 5–6 | Comparison meeting: pick base code, best stages, final GPU, roles |
| Dec 6–13 | **Phase 2**: improve the best code by role, fuse into 2 kernels |
| Dec 14–15 | Code freeze, final measurements, profiler evidence, slides |
| Dec 16 | Rehearsal, personal reports, submission |
| Dec 17 | Presentation |

---

## The problem

N = 16384, D = 1024, all FP32. Only the final `out` (1024 floats) is checked: `max|yours − ref| / max|ref| ≤ 1e-3`.
How the judge (`course/judge.cuh`) times and checks your code:
- **Time** = from calling `run()` until the GPU is done (2 warm-ups, then median of 10). Includes launch overhead and gaps between kernels, so fewer kernels helps.
- **Speedup** = baseline time / your time, both measured in the same run on the same GPU.
- **Check**: `out` and `ws` are filled with NaN, `run()` is called once more, and that result must be within the tolerance above.

| Stage | Operation | Kind | Hint |
|---|---|---|---|
| 1 | `Y = X · W` (16384×1024 · 1024×1024) | compute-bound, **~95% of the baseline time** | shared-memory tiling, register blocking, `float4` |
| 2 | `Z = Y * sigmoid(Y + b)` | memory-bound | `float4`, several elements per thread, or fuse into the matmul |
| 3 | `R[i][j] = Z[i][j] / max_k |Z[i][k]|` | row-wise reduction | one warp/block per row, warp shuffles |
| 4 | `out[j] = Σ_i R[i][j]` | column-wise reduction | per-block partial sums, 1 `atomicAdd` per column per block |

Big idea: fuse everything into **2 kernels**. Kernel 1 = matmul + gate. Kernel 2 = row max + normalize + column sum, using `out[j] = Σ_i Z[i][j] · (1 / max_i)` so R is never stored.

## Rules (from the course)

- Only `main.cu` is edited. **Never edit `judge.cuh`.**
- Only CUDA kernels we write ourselves. **No libraries** (cuBLAS, CUTLASS, cuDNN, Thrust, CUB, …). Don't call `naive_*` or `baseline_run()`.
- **FP32 only**: no TF32, FP16 or tensor cores.
- `out` and `ws` start as garbage (NaN) every call: write everything inside `run()`. Don't `cudaMalloc` inside `run()` (it's timed): use `ws`.
- **Cite everything you use, including AI tools** (in your `NOTES.md`).

---

## Getting started

### 1. Get the repo and create your folder

```bash
git clone https://github.com/wamos0922/CompArch_GPU.git
cd CompArch_GPU
git checkout -b phase1/<your-name>
```

Copy the template folder and rename it to your name (lowercase, no spaces, e.g. `haikal`):

| Linux / WSL / Git Bash / macOS | Windows (cmd) |
|---|---|
| `cp -r submissions/_template submissions/<your-name>` | `xcopy /E /I submissions\_template submissions\<your-name>` |

Your folder now has:
- `main.cu`: the naive code. **This is the file you optimize.**
- `NOTES.md`: fill it in as you go (what you tried, results, sources).

### 2. Describe your environment(s)

For every machine you run on, copy [`environments/_template.md`](environments/_template.md) to `environments/<your-name>-<machine>.md` (e.g. `haikal-nitro-v.md`) and fill it in.
The Colab T4 is already described in [`environments/colab-t4.md`](environments/colab-t4.md): just add your measured baseline to its table.

### 3. Build and run

**Option A: Google Colab (common environment, no GPU needed).** Follow the step-by-step guide **[`colab/COLAB_GUIDE.md`](colab/COLAB_GUIDE.md)**. It uses the notebook [`colab/GPU_kernel_test.ipynb`](colab/GPU_kernel_test.ipynb) on a free T4 GPU.

**Option B: your own NVIDIA GPU** (GTX 10-series or newer; see "Setting up your own GPU" below):

| Linux / WSL | Windows ("x64 Native Tools Command Prompt for VS") |
|---|---|
| `./scripts/run.sh <your-name> 3` | `scripts\run.bat <your-name> 3` |

This builds `submissions/<your-name>/main.cu` with the course's command and runs it 3 times (Linux also prints the median).
Each run prints the GPU, the baseline time, your time, the speedup and **PASS/FAIL**.

### 4. Record and share

- Add every measurement to the results table in your `NOTES.md` (which environment, baseline, your time, speedup, PASS).
- **Never commit or push directly to `main`.** Always work on your branch `phase1/<your-name>` and open a pull request; the repo owner reviews and merges.
- Commit and push **only your own folders** (`submissions/<your-name>/`, `environments/<your-name>-*.md`):

```bash
git add submissions/<your-name> environments/<your-name>-*.md
git commit -m "[phase1] <your-name>: smem tiling for matmul (T4: 120 -> 30 ms)"
git push -u origin phase1/<your-name>
```

Then on GitHub: **Compare & pull request** → base `main` ← `phase1/<your-name>` → Create pull request.
Before pushing, check `git branch --show-current` shows your branch, not `main`.

---

## Repository layout

```
course/                 the official course files: judge.cuh + the naive main.cu (reference, never edit)
submissions/
  _template/            copy this to start: main.cu (naive) + NOTES.md
  demo/                 example of a filled-in NOTES.md (made-up numbers)
  <your-name>/          your Phase 1 code and notes
environments/           one file per machine we ran on (GPU specs, driver, CUDA, settings)
  _template.md          copy this for each of your machines
  colab-t4.md           the common Colab environment
  demo-nitro-v.md       example of a filled-in environment file (made-up numbers)
colab/                  COLAB_GUIDE.md (how to run without a GPU) + GPU_kernel_test.ipynb (same notebook for everyone, also compares all submissions)
scripts/                run.sh / run.bat: build + run one submission on your own GPU
AGENTS.md               instructions for AI assistants
```

## Setting up your own GPU

Not needed if you only use Colab (Macs can't do this: no NVIDIA GPU).

| Item | Details |
|---|---|
| GPU | NVIDIA, **GTX 10 series or newer**, at least 300 MB free memory |
| CUDA Toolkit | 11.6 or newer. **GTX 10 series: use CUDA 12.x** (CUDA 13 drops it) |
| Compiler | Linux: gcc · Windows: **Visual Studio Build Tools** ("Desktop development with C++"), installed **before** the CUDA Toolkit |
| Check | `nvidia-smi` shows your GPU, `nvcc --version` shows the CUDA version |

- **Linux / WSL2:** install the driver (WSL2: on Windows only) and the CUDA Toolkit, then `./scripts/run.sh <your-name>`.
- **Windows:** open **"x64 Native Tools Command Prompt for VS"** from the Start menu, `cd` to the repo, then `scripts\run.bat <your-name>`.
- Manual build: `nvcc -O3 -arch=native -lineinfo -I course -o submissions/<name>/main submissions/<name>/main.cu` (Windows: add `-Xcompiler /wd4819`, output `main.exe`).

## Examples

- [`submissions/demo/NOTES.md`](submissions/demo/NOTES.md): what a filled-in NOTES.md looks like
- [`environments/demo-nitro-v.md`](environments/demo-nitro-v.md): what a filled-in environment file looks like

(The numbers in the examples are made up.)

## Useful references (cite what you use)

- Simon Boehm, "How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance: a Worklog" (matmul)
- Mark Harris, "Optimizing Parallel Reduction in CUDA" (row max, column sum)
- NVIDIA CUDA C++ Programming Guide: shared memory, warp shuffle functions, atomic functions

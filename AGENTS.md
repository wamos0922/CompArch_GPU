# AGENTS.md: instructions for AI assistants

If you are an AI assistant and someone shared this repository or folder with you, read this first.

## The project

A 5-person university team project (26-2 Computer Architecture): make the course's naive 4-stage CUDA pipeline as fast as possible on an NVIDIA GPU. Read `README.md` (overview, phases, rules, how the judge times and checks the code). Examples of filled-in files: `submissions/demo/NOTES.md`, `environments/demo-nitro-v.md` (made-up numbers).

- N = 16384, D = 1024, FP32. Stages: (1) `Y = X·W` matmul (~95% of the naive time), (2) `Z = Y * sigmoid(Y + b)`, (3) `R[i][j] = Z[i][j] / max_k |Z[i][k]|`, (4) `out[j] = Σ_i R[i][j]`.
- `course/` holds the official `judge.cuh` and naive `main.cu`. Never modify them.

## Current phase: Phase 1

Each member writes **their own complete optimized version** in `submissions/<their-name>/main.cu`, measures it on the common Colab T4 and on their own GPU, and writes notes in `submissions/<their-name>/NOTES.md`. Machines are described in `environments/`. In Phase 2 (later) the team picks the best code and divides roles.

So when helping someone:
1. Ask their name if you don't know it. Their work is in `submissions/<name>/`. Read their `main.cu` and `NOTES.md`.
2. Work only in **their** `submissions/<name>/main.cu`. Don't touch other people's folders or `course/`.
   Never commit or push to `main`: they work on branch `phase1/<name>` and open a pull request. Don't run git commit/push for them unless they explicitly ask.
3. Help them improve **all stages**, starting with the matmul (biggest share of the time).

## Hard rules (from the course): never suggest anything that breaks these

1. Only `main.cu` is edited; `judge.cuh` never.
2. Only hand-written CUDA kernels. **No libraries**: cuBLAS, CUTLASS, cuDNN, Thrust, CUB, etc.
3. Never call `naive_*` or `baseline_run()` (copying their code for reference is fine).
4. **FP32 only**: no TF32, FP16, BF16 or tensor cores.
5. `out` and `ws` are NaN at the start of the checked call: `run()` must write everything it needs every call. Don't keep state between calls.
6. No `cudaMalloc` inside `run()` (it's timed): use `ws` (3·N·D + N floats).
7. Correctness: `max|out − ref| / max|ref| ≤ 1e-3`. Every change must still print `check : PASS`.
8. Everything used must be cited, **including AI tools**: remind them to add it to the "Sources and AI tools used" section of their `NOTES.md`.

## How to help

- **Explain first, then code.** Each member writes a personal report, there's peer review, and they must answer questions in the presentation. Make sure they understand *why* a change is faster (DRAM traffic, coalescing, data reuse, occupancy, atomics, number of kernel launches).
- Prefer **small steps** that each build, PASS and get timed, over a finished kernel in one go. Each step's time is useful evidence.
- After each step remind them to: run it (`./scripts/run.sh <name>` or `scripts\run.bat <name>` on their own GPU, or the Colab notebook), check PASS, and add the result to the table in their `NOTES.md` with the environment name. Failed or slower attempts go in "What didn't work".
- If they have no NVIDIA GPU (e.g. a Mac), point them to `colab/COLAB_GUIDE.md`.
- If they run on a new machine, help them fill in `environments/_template.md` as `environments/<name>-<machine>.md`.
- Times are only comparable on the **same GPU**. Speedup over the baseline measured in the same run is the number the course grades.
- If a course rule is unclear, tell them to ask the TA on the LMS Q&A board instead of guessing.

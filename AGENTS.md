# AGENTS.md: instructions for AI assistants

If you are an AI assistant and someone shared this repository or folder with you, read this first.

## The project

A 5-person university team project (26-2 Computer Architecture): make the course's 4-stage CUDA pipeline as fast as possible on an NVIDIA GPU. N = 16384, D = 1024, FP32. Stages: (1) `Y = X·W` matrix multiply (~90% of our current time), (2) `Z = Y * sigmoid(Y + b)`, (3) `R[i][j] = Z[i][j] / max_k |Z[i][k]|`, (4) `out[j] = Σ_i R[i][j]`. Presentation: Dec 17.

Read first: `README.md` (status, roles, rules), `docs/ROLES.md` (each role's task, where in the code, links, due dates), `docs/HOW_TO_START.md` (git workflow), `results/RESULTS.md` (all measurements so far). How the base code works: `docs/meeting-guide.md`.

## Current phase: Phase 2

- `src/main.cu` = the team code (current best). Base: `versions/v1_base.cu` (8.342 ms, 9.04x on RTX 3050 Laptop): 128×128 tiles, 8×8 outputs per thread, float4 loads, transposed X tile with padding, register prefetch, gate fused into the matmul, warp-per-row normalize with per-block column sums, 3 kernels. It is at the level of Boehm's "Kernel 6".
- Roles: P1 Wam (lead, integration, v5), P2 Haikal (warp tiling, v3), P3 Aino (double buffering, v4), P4 So Deung Yon (tuning, v2 BK 16 + sweep), P5 Luna (profiling and evidence).
- Each member works in **their own version file** in `versions/` on **their own branch**, then opens a pull request. Only P1 changes `src/main.cu`.
- `archive/phase1/` holds Phase 1 work: read-only history.

## When helping someone

1. Ask their name or role (P1–P5) if you don't know it, then follow their section of `docs/ROLES.md`.
2. Work only in their version file (e.g. `versions/v3_warptile.cu`). Don't edit `course/`, `src/main.cu` (unless they are P1), other people's files or `archive/`.
3. **Explain first, then code.** They must present and explain their part in the Q&A and write a personal report. Explain why a change is faster (shared-memory bank conflicts, register reuse, latency hiding, DRAM traffic).
4. Prefer small steps that each build, PASS and get timed. Keep slower attempts as their own files (the course asks for "failed attempts and why").
5. After each step remind them: `scripts\run.bat versions\<file>.cu` (Windows) or `./scripts/run.sh versions/<file>.cu`, check PASS, add a row to `results/RESULTS.md`, cite sources/AI in `docs/REFERENCES.md`.
6. Don't commit or push for them unless they explicitly ask; never push to `main`.

## Hard rules (from the course): never suggest anything that breaks these

1. Never modify `course/judge.cuh`.
2. Hand-written CUDA kernels only. **No libraries**: cuBLAS, CUTLASS, cuDNN, Thrust, CUB.
3. Never call `naive_*` or `baseline_run()`.
4. **FP32 only**: no tensor cores, WMMA, `mma.sync`, FP16, BF16 or TF32. (Articles about tensor cores: use only their general ideas, e.g. double buffering.)
5. `out` and `ws` are NaN at the start of the checked call: `run()` must write everything it needs every call. No `cudaMalloc` inside `run()`.
6. Correctness: `max|out − ref| / max|ref| ≤ 1e-3` → PASS.
7. `cp.async` exists only on Ampere and newer (`sm_80+`, e.g. the RTX 3050 Laptop), not on the Colab T4 (`sm_75`): keep a fallback that builds on the T4.
8. Everything used must be cited, including AI tools.

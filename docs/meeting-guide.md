# Phase 1 Results Explained: Meeting Guide

Dec 10, 2026 · wamos

**Languages:** [English](#english) · [한국어](#한국어) · [中文](#中文)

---

<a id="english"></a>

# English

## The task (from the course PDF)

We are given a slow but correct CUDA program and must make `run()` in `main.cu` as fast as possible on our own GPU. Our team's best Phase 1 code (wamos) is **9.04x faster** on the RTX 3050 Laptop and **8.38x** on Colab T4.

The program does 4 steps on big matrices: N = 16384 rows, D = 1024 columns, all FP32.

| Stage | What it does | Simple picture | Kind (PDF) | PDF hint |
| --- | --- | --- | --- | --- |
| 1. Matrix multiply | `Y = X · W` | Each output = 1024 multiply-adds. About 34 billion operations in total | compute-bound, **about 95% of the naive time** | Load tiles of X and W into **shared memory** and reuse them; let each thread compute **several outputs in registers** |
| 2. Gate | `Z = Y × sigmoid(Y + b)` | Shrinks each value by a factor between 0 and 1 | memory-bound | Almost no math: use `float4` (16 bytes at a time), several elements per thread |
| 3. Row normalize | `R = Z / max of each row` | Divide each row by its biggest absolute value | row-wise reduction | Give each row to a **block or warp**, combine with **warp shuffles**, divide while the row is still on-chip |
| 4. Column sum | `out[j] = sum of column j` | 16384 × 1024 numbers become 1024 numbers | column-wise reduction | Sum many rows per column in registers, then **one `atomicAdd` per column per block** instead of 16.7 million |

**How we are judged** (PDF pages 11, 12 and 20):

- Only `out` (1024 numbers) is checked: PASS if the error is at most 1e-3.
- Time is **end-to-end**: from calling `run()` until the GPU is done, gaps between kernels included. Fewer kernels = less waiting.
- Speedup = naive time / our time, both measured on the same GPU in the same run.
- Number of kernels and data layout are our choice. Rules: no libraries (cuBLAS, CUB, …), do not call `naive_*` / `baseline_run`, FP32 only.
- Deliverables: team presentation (changes, measurements, profiler evidence, failed attempts and why), a personal report per member, the team's `main.cu`. Cite everything, including AI tools.

**The one idea behind all hints** (PDF page 5): DRAM is the slowest memory. A fast kernel reads each value from DRAM as few times as possible (reuse), reads neighbouring addresses together (coalescing), and never writes in-between results to DRAM unless needed.

## Phase 1 results

On the same Colab T4, wamos runs in **8.9 ms (8.35x)**, about 1.5x faster than haikal and 1.9x faster than dy_seo. Every version PASSes the correctness check.

| Member | Kernels in `run()` | Colab T4 time | T4 speedup | Own GPU | In `main`? |
| --- | --- | --- | --- | --- | --- |
| **wamos** | 3 | **8.908 ms** (own run 8.831) | **8.35x** | RTX 3050 Laptop: 8.342 ms, **9.04x** | no, branch `phase1/wamos` |
| haikal | 2 + memset | 13.709 ms (own run 12.51) | 5.32x | — | yes (PR #3) |
| dy_seo | 3 | 17.185 ms (own run 16.968) | 4.31x | GTX 1660 Super: 16.553 ms, 5.10x | yes (PR #2) |
| ziyun | 4 + memset | not in the side-by-side run | — | notes: 11.499 ms (5.71x) for a 128×128 version that is not on the branch | no, branch `phase1/ziyun` |
| zhaoanni | 5 + memset | 43.896 ms (own run) | 1.49x | — | no, branch `phase1/zhaoanni` |
| naive (course code) | 5 + memset | about 73–75 ms | 1.00x | RTX 3050 Laptop: 75.4 ms | — |

The T4 times of wamos, haikal and dy_seo come from one side-by-side Colab run on Dec 8 (median of 5 runs each), so they are directly comparable. zhaoanni's and ziyun's numbers come from their own notes and separate sessions.

## Each member's code in plain words

All five versions PASS. They differ mostly in Stage 1 (matrix multiply), because that is about 95% of the time.

### wamos: 3 kernels, 128×128 tiles

- **Stage 1+2 (one kernel):** a block of 256 threads computes a 128×128 piece of Y. Each thread computes **64 outputs** (8×8) kept in registers. Tiles are loaded with `float4`, and the next tile is loaded **while** the current one is being multiplied (prefetch). The gate is applied in registers before saving, so Y never goes to DRAM.
- **Stage 3+4:** one warp per row finds the max with warp shuffles, scales the row, and adds it into per-column sums. A last small kernel adds the block sums and writes `out` directly: no memset, no atomics.
- **Good:** follows every PDF hint, biggest reuse of loaded data, results identical every run.
- **Weak spot:** not yet tuned further (no warp tiling, no double buffering), and written with Claude, so the owner must be able to explain it.

### haikal: 2 kernels, 64×64 tiles

- **Stage 1+2:** 64×64 piece per block, **16 outputs** per thread (4×4), `float4` loads, X tile stored sideways (transposed) with padding. Gate applied before saving.
- **Stage 3+4:** one warp per row with `float4`, column sums in registers, then **one `atomicAdd` per column per block**, exactly as the PDF hint says. Needs a memset of `out` first.
- **Good:** only 2 kernels, clean and close to the PDF hints.
- **Weak spot:** half the work per thread of wamos, so it re-reads shared memory twice as often; no prefetch. First draft written with Claude.

### dy_seo: 3 kernels, 64×64 tiles

- **Stage 1+2:** 64×64 piece per block, 4×4 outputs per thread, but loads **one float at a time** (no `float4`). Gate applied before saving.
- **Stage 3+4:** 16 rows per block, 256 threads per row, partial column sums written out, then a last kernel adds them and writes `out` (no atomics, no memset). wamos reuses this idea.
- **Good:** the most careful evidence (logs, edge-case test), results identical every run.
- **Weak spot:** scalar loads and small tiles make the matrix multiply slowest of the three fused versions; memory check not finished. Written with OpenAI Codex.

### ziyun: 4 kernels + memset, 64×64 tiles

- **Stage 1:** 64×64 piece per block, 4×4 outputs per thread, BK = 16, scalar loads.
- **Stage 2:** separate `float4` gate kernel (follows the PDF hint, but Y goes to DRAM and back).
- **Stage 3:** one **block** per row with a shared-memory tree reduction; writes R to DRAM.
- **Stage 4:** each thread sums 32 rows, then one `atomicAdd`; needs a memset.
- **Good:** tried every stage separately and logged each step (S1A to S1E, S2, S3, S4): good material for the "what we tried" slide.
- **Weak spot:** no fusion, so Y, Z and R all go through DRAM (about 6 trips over 64 MB). Their notes report 11.5 ms for a 128×128 version, but the code on the branch is the 64×64 version; that 11.5 ms is not yet reproduced.

### zhaoanni: 5 kernels + memset, 16×16 tiles

- **Stage 1:** classic 16×16 shared-memory tiling, **1 output** per thread.
- **Stages 2–4:** still the naive code.
- **Good:** the textbook first step of the PDF hint for Stage 1; easy to explain.
- **Weak spot:** small tiles and one output per thread give only about 1.5x; their notes describe a column-sum reduction that is not in the pushed code.

## Why one version is faster than another

The ranking is decided by how much each thread reuses what it loads in Stage 1. Stages 2–4 matter less once they are fused, because they then cost only two trips over one 64 MB matrix.

|  | wamos | haikal | dy_seo | ziyun | zhaoanni | naive |
| --- | --- | --- | --- | --- | --- | --- |
| Tile per block | **128×128** | 64×64 | 64×64 | 64×64 | 16×16 | none |
| Outputs per thread | **64** | 16 | 16 | 16 | 1 | 1 |
| Shared-memory reads per multiply-add | **0.25** | 0.5 | 0.5 | 0.5 | 2 | (reads DRAM) |
| Data loaded into tiles (X + W) | **≈1.1 GB** | ≈2.1 GB | ≈2.1 GB | ≈2.1 GB | ≈8.6 GB | ≈137 GB (mostly from cache) |
| Loads 16 bytes at a time (`float4`) | yes | yes | no | no | no | no |
| Loads next tile while computing | **yes** | no | no | no | no | no |
| Gate fused into the multiply | yes | yes | yes | no | no | no |
| Row max: who handles a row | 1 warp | 1 warp | 1 block | 1 block | 1 thread | 1 thread |
| Column sum | block sums + final kernel | 1 atomic per column per block | block sums + final kernel | 1 atomic per 32 rows | 16.7 M atomics | 16.7 M atomics |
| Kernels per `run()` | 3 | 2 + memset | 3 | 4 + memset | 5 + memset | 5 + memset |
| Trips over a 64 MB matrix | **2** | 2 | 2 | about 6 | about 7 | about 7 |

### The same idea in everyday words

Think of the matrix multiply as cooks making dishes from ingredients kept in a far-away store (DRAM).

- **naive:** each cook walks to the store for every single ingredient, every time.
- **zhaoanni (16×16 tiles):** a small group brings a small basket to a shared table (shared memory) and uses it together. Fewer trips, but the basket is small.
- **dy_seo, haikal, ziyun (64×64, 4×4):** a bigger basket, and each cook makes 16 dishes at once from what they pick up. haikal also carries 4 items per hand (`float4`).
- **wamos (128×128, 8×8):** the biggest basket that still fits, each cook makes 64 dishes at once, and while cooking, someone already fetches the next basket (prefetch).

Each trip and each pickup costs time. wamos makes the fewest of both, so it finishes first.

### Why bigger is not always better

- Each thread can hold at most 255 numbers in registers. 8×8 outputs already use 126 registers per thread; 16×16 would overflow into slow memory.
- Bigger tiles mean fewer blocks. Here 128×128 still gives 1024 blocks, enough for the 16 SMs of the laptop or the 40 SMs of the T4.
- So 128×128 is the sweet spot for this problem; 256×256 would be slower or would not launch at all.

### Code or GPU?

- Same GPU (Colab T4), different code: wamos 8.9 ms, haikal 13.7 ms, dy_seo 17.2 ms. **Most of the difference is the code.**
- Same code (wamos), different GPU: 9.04x on the RTX 3050 Laptop vs 8.38x on the T4. **The laptop adds a little.**

## Where the time goes

In wamos's code, Stage 1 is still about 90% of the 8.3 ms; Stages 2–4 together cost only about 0.7 ms. These are estimates until P5 measures each kernel with `nsys`.

| Part | What it costs | Estimate on the laptop |
| --- | --- | --- |
| Stage 1 (matrix multiply) | 34 billion multiply-adds | about 7.5 ms (about 90%) |
| Stage 2 (gate) | Done in registers inside the multiply, almost free | included above |
| Stages 2–4 memory traffic | Z written once and read once: 2 × 64 MB at about 192 GB/s | about 0.7 ms (about 8%) |
| Launches and the last small kernel | 3 kernel launches, 1 MB of partial sums | well under 0.1 ms |

- **Stages 2–4 are already fast** in wamos, haikal and dy_seo: fused, one read of Z, few or no atomics. In ziyun's and zhaoanni's code they are not, because Y, Z and R go through DRAM several times and many atomics collide.
- **Z cannot be skipped completely:** a row's maximum is only known after the whole row is computed, so Z must be stored once and read back once.
- **So Phase 2 gains will mostly come from Stage 1** (warp tiling, double buffering, tile tuning). Work on kernels 2 and 3 can save a little; P5's measurement decides how much.

## How wamos's code works (short tour)

`run()` launches three kernels, one after another:

```cuda
matmul_gate_kernel<<<dim3(8, 128), 256>>>(X, W, b, Z);     // Stages 1 + 2
rownorm_partial_kernel<<<256, 256>>>(Z, partial);          // Stage 3 + half of Stage 4
finish_columns_kernel<<<32, dim3(32, 8)>>>(partial, out);  // rest of Stage 4
```

### Kernel 1: matrix multiply + gate

The 16384 × 1024 result is cut into 128 × 128 squares; each block of 256 threads makes one square (8 × 128 = 1024 blocks). Each thread makes 8 × 8 = 64 results.

1. **Load a tile.** The block copies a 128 × 8 slice of X and an 8 × 128 slice of W into shared memory. Each thread copies one `float4` of each.
2. **Multiply from shared memory.** For each of the 8 k-steps, a thread reads 8 X values and 8 W values and does 8 × 8 = 64 multiply-adds into its registers:

```cuda
for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
        acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);   // 64 results stay in registers
```

3. **Prefetch.** Before multiplying, the thread already starts loading the *next* tile into registers, so the wait for DRAM overlaps the math.
4. **Repeat** 128 times (1024 / 8) until every result is complete.
5. **Gate, then save.** Each of the 64 results gets the gate in registers, and only Z is written:

```cuda
z = y / (1.0f + expf(-(y + bias)));   // = y * sigmoid(y + b)
```

Small tricks: the X tile is stored sideways (transposed) with 4 extra columns of padding, and each thread's 8 rows are two groups of 4 that are 64 apart. Both make sure threads do not wait on each other when reading shared memory.

### Kernel 2: row max, normalize, block column sums

Each block takes 64 rows; each of its 8 warps takes one row at a time.

1. The 32 threads of a warp read the 1024 values of the row together (8 `float4` each, neighbouring addresses).
2. They find the row's largest absolute value with 5 warp-shuffle steps:

```cuda
for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
```

3. Each value is multiplied by `1 / max` and added to the thread's own column sums (R is never stored).
4. At the end, the 8 warps combine their sums in shared memory, and the block writes 1024 partial sums.

### Kernel 3: final column sums

There are 256 blocks of partial sums. This kernel adds the 256 numbers for each column and writes `out[col]` once. Because every `out` value is written (not added to), no memset is needed and no atomics are used, so the result is the same on every run.

## Words you will hear in the meeting

| Word | Plain meaning | Where it shows up |
| --- | --- | --- |
| Thread / warp / block | One worker / a team of 32 workers that move together / a group of warps that share a table (shared memory) | PDF pages 3–4 |
| SM | One "factory floor" of the GPU that runs blocks. Laptop RTX 3050: 16, T4: 40 | first line of the program output |
| DRAM vs shared memory vs registers | Far store (big, slow) / shared table of a block (small, fast) / each worker's own hands (tiny, fastest) | PDF page 5 |
| Tiling | Bring a piece (tile) of X and W to the shared table once, and let the whole block reuse it | Stage 1 hint |
| Register blocking | Each thread computes several outputs at once (4×4 or 8×8), so every value it picks up is used several times | Stage 1 hint |
| `float4` | Read or write 4 numbers (16 bytes) in one go instead of 1 | Stage 2 hint |
| Coalescing | The 32 threads of a warp read neighbouring addresses, so the GPU fetches them together | PDF page 5, Stage 3 hint |
| Prefetch / double buffering | Start fetching the next tile while still working on the current one, so no one waits | wamos (prefetch); Phase 2 (double buffering) |
| Warp tiling | Each warp (32 threads) owns its own compact sub-tile inside the block tile, so its shared-memory reads stay local | Phase 2 (Boehm's "Kernel 10") |
| Fusion | Do two stages in one kernel, so the in-between matrix never goes to DRAM | Gate inside the multiply (wamos, haikal, dy_seo) |
| Warp shuffle | Threads of one warp pass values to each other directly, no memory needed; used to find a row's max in 5 steps | Stage 3 hint |
| `atomicAdd` | Safe "add to this address" when many threads add to the same place; slow when millions collide | Stage 4 hint |
| Partial sums | Each block adds up its own rows first, then the few block results are added | Stage 4 (wamos, dy_seo) |
| Memory-bound / compute-bound | Time set by moving data / time set by doing math | Stage table, PDF page 14 |

## What to propose in the meeting

**Proposal: use wamos's code as the Phase 2 base, and give each member one part to improve.** It is the fastest on the same GPU, already follows all four PDF hints, and already fuses the stages (3 kernels). It is at the level of "Kernel 6" in Boehm's article.

The improvement story for the slides is already there, measured on the T4: naive 1x → zhaoanni 1.5x → dy_seo 4.3x → haikal 5.3x → wamos 8.4x → Phase 2.

**Phase 2 focus:** warp tiling ("Kernel 10"), double buffering, and tuning (BK = 16, tile sizes). Target: about 6.5–7 ms (about 11x) on the laptop and about 7 ms (about 10x) on the T4. Beyond that the matrix multiply is close to the GPU's limit, which is itself a good point to present.

### Phase 2 roles and due dates

Roles chosen by the team on Dec 10.

| Role | Who | Task | Delivers | Due |
| --- | --- | --- | --- | --- |
| P1 Lead and integration | **Wam** | Explain the base code, merge v3 + v4 into v5, official timing on the laptop, results table, slides | v5 | v5 merged Dec 13, final timing Dec 15 |
| P2 Warp tiling (Kernel 10) | **Haikal** | Rewrite the compute loop of kernel 1 so each warp owns a sub-tile (e.g. 32×64 per warp) | v3 = v1 + warp tiling | Dec 12 |
| P3 Double buffering | **Aino** | Rewrite the loading part: 2 shared-memory tiles, 1 `__syncthreads()` per step. Version A with registers (T4 + laptop); version B with `cp.async` (laptop only, optional) | v4 = v1 + double buffering | Dec 12 |
| P4 Tuning | **So Deung Yon** | v2 = BK 16 (quick test), then sweep tile sizes (128×128 / 128×64 / 64×128), BK 8/16, launch bounds, warp tile sizes on v5. Extra: `__expf`, merge kernel 3 into kernel 2 | v2 + sweep table | v2 Dec 11, final sweep Dec 14 |
| P5 Measurement and evidence | **Luna** | `nsys` time per kernel for every version, `ncu` (throughput, occupancy, bank conflicts), `compute-sanitizer`, Colab T4 runs, charts | breakdown + charts | v1 breakdown Dec 11, all + charts Dec 15 |

**Reference links**

- Warp tiling (P2):
  - Boehm, Kernel 10: https://siboehm.com/articles/22/CUDA-MMM
  - Fabianek, kernel 6 (FP32 warptiling only): https://github.com/philipfabianek/cuda-gemm-from-scratch
  - salykova, warp tiling section: https://salykova.github.io/sgemm-gpu
- Double buffering (P3):
  - salykova, shared memory double buffering: https://salykova.github.io/sgemm-gpu
  - alexarmbr, double buffering step only (skip the tensor core / FP16 parts): https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html
  - Note: in salykova's tests, adding `cp.async` alone to a 128×128 tile made it slower.
- Tuning (P4): Boehm, Kernel 9 (autotuning): https://siboehm.com/articles/22/CUDA-MMM

### Rules to agree on

1. One file per version (`v2_bk16.cu`, `v3_warptile.cu`, …); keep slower ones too (the PDF asks for failed attempts and why).
2. FP32 only, no libraries (no cuBLAS/CUTLASS), no tensor cores / FP16 / TF32.
3. Every version must print PASS and be timed on the same GPU. Correctness and relative speed on Colab T4; official numbers from the RTX 3050 laptop.
4. Work on your own branch + pull request; never push to `main`.
5. Everyone cites sources and AI use and can explain their own change in the Q&A.

### Schedule

1. Dec 11: P5 per-kernel breakdown of v1; P4 delivers v2 (BK 16).
2. Dec 12: P2 delivers v3 (warp tiling), P3 delivers v4 (double buffering).
3. Dec 13: P1 merges v5; P4 starts the final sweep.
4. Dec 14: P4 final sweep done.
5. Dec 15: code freeze, final timing, charts, one slide per person.
6. Dec 16: rehearsal (3 minutes) and personal reports.
7. Dec 17: presentation.

### Open questions for the team

- Does the course accept our own laptop GPU for the final number, or only Colab? (ask the TA)
- ziyun: can you push the 128×128 version behind the 11.5 ms result?
- zhaoanni: can you push the column-sum version from your notes?

---

<a id="한국어"></a>

# 한국어

## 과제 내용 (강의 PDF 기준)

느리지만 정답을 내는 CUDA 프로그램이 주어지고, 우리 GPU에서 `main.cu`의 `run()`을 최대한 빠르게 만드는 것이 과제입니다. 우리 팀의 1단계 최고 코드(wamos)는 RTX 3050 노트북에서 **9.04배**, Colab T4에서 **8.38배** 빠릅니다.

프로그램은 큰 행렬에 대해 4단계를 수행합니다: N = 16384행, D = 1024열, 모두 FP32.

| 단계 | 하는 일 | 쉽게 말하면 | 종류 (PDF) | PDF 힌트 |
| --- | --- | --- | --- | --- |
| 1. 행렬곱 | `Y = X · W` | 출력 하나 = 곱셈-덧셈 1024번. 전체 약 340억 번 연산 | compute-bound, **naive 시간의 약 95%** | X와 W의 타일을 **shared memory**에 올려 재사용하고, 각 스레드가 **레지스터에서 여러 출력**을 계산 |
| 2. Gate | `Z = Y × sigmoid(Y + b)` | 각 값을 0~1 사이 비율로 줄임 | memory-bound | 계산이 거의 없음: `float4`(한 번에 16바이트) 사용, 스레드당 여러 원소 처리 |
| 3. 행 정규화 | `R = Z / 각 행의 최댓값` | 각 행을 그 행의 절댓값 최댓값으로 나눔 | 행 단위 reduction | 각 행을 **block 또는 warp**에 맡기고, **warp shuffle**로 합치고, 행이 칩 안에 있을 때 나누기 |
| 4. 열 합 | `out[j] = j열의 합` | 16384 × 1024개 숫자가 1024개로 | 열 단위 reduction | 레지스터에서 열마다 여러 행을 먼저 더하고, 1,670만 번 대신 **block당 열마다 `atomicAdd` 한 번** |

**평가 방식** (PDF 11, 12, 20쪽):

- `out`(숫자 1024개)만 검사합니다: 오차가 1e-3 이하이면 PASS.
- 시간은 **end-to-end**: `run()` 호출부터 GPU 작업이 끝날 때까지, 커널 사이의 빈 시간도 포함. 커널이 적을수록 기다림이 적습니다.
- 속도 향상(speedup) = naive 시간 / 우리 시간, 같은 실행에서 같은 GPU로 측정.
- 커널 개수와 데이터 배치는 자유. 규칙: 라이브러리 금지(cuBLAS, CUB 등), `naive_*` / `baseline_run` 호출 금지, FP32만 사용.
- 제출물: 팀 발표(변경 내용, 측정 결과, 프로파일러 근거, 실패한 시도와 이유), 각자 개인 보고서, 팀의 `main.cu`. AI 도구를 포함해 모든 출처 표기.

**모든 힌트의 핵심 아이디어** (PDF 5쪽): DRAM이 가장 느린 메모리입니다. 빠른 커널은 각 값을 DRAM에서 최대한 적게 읽고(재사용), 이웃한 주소를 함께 읽고(coalescing), 꼭 필요하지 않으면 중간 결과를 DRAM에 쓰지 않습니다.

## 1단계 결과

같은 Colab T4에서 wamos는 **8.9 ms (8.35배)**로, haikal보다 약 1.5배, dy_seo보다 약 1.9배 빠릅니다. 모든 버전이 정답 검사를 PASS합니다.

| 멤버 | `run()`의 커널 수 | Colab T4 시간 | T4 속도 향상 | 각자 GPU | `main`에 있음? |
| --- | --- | --- | --- | --- | --- |
| **wamos** | 3 | **8.908 ms** (본인 측정 8.831) | **8.35배** | RTX 3050 노트북: 8.342 ms, **9.04배** | 아니오, branch `phase1/wamos` |
| haikal | 2 + memset | 13.709 ms (본인 측정 12.51) | 5.32배 | — | 예 (PR #3) |
| dy_seo | 3 | 17.185 ms (본인 측정 16.968) | 4.31배 | GTX 1660 Super: 16.553 ms, 5.10배 | 예 (PR #2) |
| ziyun | 4 + memset | 나란히 측정에 포함 안 됨 | — | NOTES: branch에 없는 128×128 버전으로 11.499 ms (5.71배) | 아니오, branch `phase1/ziyun` |
| zhaoanni | 5 + memset | 43.896 ms (본인 측정) | 1.49배 | — | 아니오, branch `phase1/zhaoanni` |
| naive (강의 코드) | 5 + memset | 약 73~75 ms | 1.00배 | RTX 3050 노트북: 75.4 ms | — |

wamos, haikal, dy_seo의 T4 시간은 12월 8일 한 번의 Colab 실행에서 나란히 측정한 값(각 5회의 중앙값)이라 직접 비교할 수 있습니다. zhaoanni와 ziyun의 숫자는 각자의 NOTES와 별도 세션에서 나온 값입니다.

## 멤버별 코드 쉽게 설명

다섯 버전 모두 PASS입니다. 시간의 약 95%를 차지하는 1단계(행렬곱)에서 가장 크게 차이 납니다.

### wamos: 커널 3개, 128×128 타일

- **1+2단계 (커널 하나):** 256 스레드 block이 Y의 128×128 조각을 계산합니다. 각 스레드는 **출력 64개**(8×8)를 레지스터에 보관합니다. 타일은 `float4`로 불러오고, 현재 타일을 곱하는 **동안** 다음 타일을 미리 불러옵니다(prefetch). gate는 저장 전에 레지스터에서 적용하므로 Y는 DRAM에 가지 않습니다.
- **3+4단계:** 행마다 warp 하나가 warp shuffle로 최댓값을 찾고, 행을 나누고, 열별 합에 더합니다. 마지막 작은 커널이 block 합들을 더해 `out`에 직접 씁니다: memset 없음, atomic 없음.
- **장점:** PDF 힌트를 모두 따름, 불러온 데이터 재사용이 가장 큼, 매번 결과가 똑같음.
- **약점:** 아직 추가 튜닝 안 됨(warp tiling, double buffering 없음), Claude로 작성했으므로 담당자가 설명할 수 있어야 함.

### haikal: 커널 2개, 64×64 타일

- **1+2단계:** block당 64×64 조각, 스레드당 **출력 16개**(4×4), `float4` 로드, X 타일을 옆으로(전치) 저장하고 padding 추가. 저장 전에 gate 적용.
- **3+4단계:** 행마다 warp 하나 + `float4`, 열 합은 레지스터에서, 그 다음 PDF 힌트대로 **block당 열마다 `atomicAdd` 한 번**. 먼저 `out`을 memset 해야 함.
- **장점:** 커널 2개뿐, 깔끔하고 PDF 힌트에 가까움.
- **약점:** 스레드당 일이 wamos의 절반이라 shared memory를 두 배 자주 읽음; prefetch 없음. 첫 초안은 Claude로 작성.

### dy_seo: 커널 3개, 64×64 타일

- **1+2단계:** block당 64×64 조각, 스레드당 4×4 출력, 하지만 **한 번에 float 하나씩** 로드(`float4` 없음). 저장 전에 gate 적용.
- **3+4단계:** block당 16행, 행마다 256 스레드, 부분 열 합을 저장한 뒤 마지막 커널이 더해서 `out`에 씀(atomic 없음, memset 없음). wamos가 이 아이디어를 사용함.
- **장점:** 가장 꼼꼼한 근거 자료(로그, edge-case 테스트), 매번 결과가 똑같음.
- **약점:** 스칼라 로드와 작은 타일 때문에 fusion된 세 버전 중 행렬곱이 가장 느림; 메모리 검사 미완료. OpenAI Codex로 작성.

### ziyun: 커널 4개 + memset, 64×64 타일

- **1단계:** block당 64×64 조각, 스레드당 4×4 출력, BK = 16, 스칼라 로드.
- **2단계:** 별도의 `float4` gate 커널 (PDF 힌트대로지만 Y가 DRAM을 왕복함).
- **3단계:** 행마다 **block** 하나, shared memory tree reduction; R을 DRAM에 씀.
- **4단계:** 각 스레드가 32행을 더한 뒤 `atomicAdd` 한 번; memset 필요.
- **장점:** 모든 단계를 따로 시도하고 기록함(S1A~S1E, S2, S3, S4): "시도한 것" 슬라이드에 좋은 자료.
- **약점:** fusion이 없어서 Y, Z, R이 모두 DRAM을 거침(64 MB를 약 6번 왕복). NOTES에는 128×128 버전으로 11.5 ms라고 되어 있지만 branch의 코드는 64×64 버전이라 그 11.5 ms는 아직 재현되지 않음.

### zhaoanni: 커널 5개 + memset, 16×16 타일

- **1단계:** 전형적인 16×16 shared memory 타일링, 스레드당 **출력 1개**.
- **2~4단계:** 아직 naive 코드.
- **장점:** 1단계 PDF 힌트의 교과서적인 첫 단계; 설명하기 쉬움.
- **약점:** 작은 타일과 스레드당 출력 1개로 약 1.5배에 그침; NOTES에 적힌 열 합 reduction이 push된 코드에는 없음.

## 왜 어떤 버전이 더 빠른가

순위는 1단계에서 각 스레드가 불러온 데이터를 얼마나 재사용하느냐로 결정됩니다. 2~4단계는 fusion만 되면 64 MB 행렬을 두 번 오가는 비용뿐이라 영향이 작습니다.

|  | wamos | haikal | dy_seo | ziyun | zhaoanni | naive |
| --- | --- | --- | --- | --- | --- | --- |
| block당 타일 | **128×128** | 64×64 | 64×64 | 64×64 | 16×16 | 없음 |
| 스레드당 출력 수 | **64** | 16 | 16 | 16 | 1 | 1 |
| 곱셈-덧셈당 shared memory 읽기 | **0.25** | 0.5 | 0.5 | 0.5 | 2 | (DRAM 읽기) |
| 타일로 불러오는 데이터 (X + W) | **약 1.1 GB** | 약 2.1 GB | 약 2.1 GB | 약 2.1 GB | 약 8.6 GB | 약 137 GB (대부분 캐시에서) |
| 한 번에 16바이트 로드 (`float4`) | 예 | 예 | 아니오 | 아니오 | 아니오 | 아니오 |
| 계산 중에 다음 타일 로드 | **예** | 아니오 | 아니오 | 아니오 | 아니오 | 아니오 |
| gate를 행렬곱에 합침 | 예 | 예 | 예 | 아니오 | 아니오 | 아니오 |
| 행 최댓값: 행 담당 | warp 1개 | warp 1개 | block 1개 | block 1개 | 스레드 1개 | 스레드 1개 |
| 열 합 | block 합 + 마지막 커널 | block당 열마다 atomic 1번 | block 합 + 마지막 커널 | 32행마다 atomic 1번 | atomic 1,670만 번 | atomic 1,670만 번 |
| `run()`당 커널 수 | 3 | 2 + memset | 3 | 4 + memset | 5 + memset | 5 + memset |
| 64 MB 행렬 왕복 횟수 | **2** | 2 | 2 | 약 6 | 약 7 | 약 7 |

### 일상적인 비유로

행렬곱을 먼 창고(DRAM)에 있는 재료로 요리하는 요리사들이라고 생각해 봅시다.

- **naive:** 요리사가 재료 하나가 필요할 때마다 매번 창고까지 걸어감.
- **zhaoanni (16×16 타일):** 작은 그룹이 작은 바구니를 공용 테이블(shared memory)에 가져와 함께 사용. 왕복은 줄지만 바구니가 작음.
- **dy_seo, haikal, ziyun (64×64, 4×4):** 더 큰 바구니, 각 요리사가 집어 든 재료로 요리 16개를 동시에 만듦. haikal은 한 손에 4개씩 듦(`float4`).
- **wamos (128×128, 8×8):** 들어갈 수 있는 가장 큰 바구니, 각 요리사가 요리 64개를 동시에 만들고, 요리하는 동안 누군가 이미 다음 바구니를 가져옴(prefetch).

왕복과 재료 집기마다 시간이 듭니다. wamos가 둘 다 가장 적게 하므로 가장 먼저 끝납니다.

### 무조건 크다고 좋은 것은 아닌 이유

- 스레드 하나는 레지스터에 숫자를 최대 255개까지만 담을 수 있습니다. 8×8 출력이 이미 스레드당 레지스터 126개를 쓰므로 16×16은 느린 메모리로 넘칩니다.
- 타일이 클수록 block 수가 줄어듭니다. 128×128이면 여전히 block 1024개라 노트북의 SM 16개나 T4의 SM 40개에 충분합니다.
- 그래서 이 문제에서는 128×128이 최적점이고, 256×256은 더 느리거나 아예 실행되지 않습니다.

### 코드 때문인가, GPU 때문인가?

- 같은 GPU(Colab T4), 다른 코드: wamos 8.9 ms, haikal 13.7 ms, dy_seo 17.2 ms. **차이의 대부분은 코드입니다.**
- 같은 코드(wamos), 다른 GPU: RTX 3050 노트북 9.04배 vs T4 8.38배. **노트북이 조금 더 유리합니다.**

## 시간이 어디에 쓰이는가

wamos 코드에서 1단계는 여전히 8.3 ms 중 약 90%이고, 2~4단계를 합쳐도 약 0.7 ms뿐입니다. P5가 `nsys`로 커널별 시간을 측정하기 전까지는 추정치입니다.

| 부분 | 비용 | 노트북 추정 |
| --- | --- | --- |
| 1단계 (행렬곱) | 곱셈-덧셈 340억 번 | 약 7.5 ms (약 90%) |
| 2단계 (gate) | 행렬곱 안에서 레지스터로 처리, 거의 공짜 | 위에 포함 |
| 2~4단계 메모리 트래픽 | Z를 한 번 쓰고 한 번 읽음: 2 × 64 MB, 약 192 GB/s | 약 0.7 ms (약 8%) |
| 커널 실행과 마지막 작은 커널 | 커널 3번 실행, 부분 합 1 MB | 0.1 ms 훨씬 미만 |

- **2~4단계는 wamos, haikal, dy_seo에서 이미 빠름:** fusion, Z를 한 번 읽음, atomic이 적거나 없음. ziyun과 zhaoanni 코드에서는 Y, Z, R이 DRAM을 여러 번 거치고 atomic이 많이 충돌해서 느림.
- **Z를 완전히 없앨 수는 없음:** 행의 최댓값은 행 전체를 계산한 뒤에야 알 수 있으므로, Z는 한 번 저장하고 한 번 읽어야 함.
- **그래서 2단계의 개선은 대부분 1단계에서 나옴** (warp tiling, double buffering, 타일 튜닝). 커널 2, 3 작업은 조금 줄일 수 있고, 얼마나 줄일지는 P5의 측정으로 결정.

## wamos 코드 동작 방식 (짧은 설명)

`run()`은 커널 3개를 차례로 실행합니다:

```cuda
matmul_gate_kernel<<<dim3(8, 128), 256>>>(X, W, b, Z);     // 1 + 2단계
rownorm_partial_kernel<<<256, 256>>>(Z, partial);          // 3단계 + 4단계 절반
finish_columns_kernel<<<32, dim3(32, 8)>>>(partial, out);  // 4단계 나머지
```

### 커널 1: 행렬곱 + gate

16384 × 1024 결과를 128 × 128 정사각형으로 나누고, 256 스레드 block 하나가 정사각형 하나를 만듭니다(8 × 128 = block 1024개). 각 스레드는 8 × 8 = 64개 결과를 만듭니다.

1. **타일 로드.** block이 X의 128 × 8 조각과 W의 8 × 128 조각을 shared memory로 복사합니다. 각 스레드가 각각 `float4` 하나씩 복사합니다.
2. **shared memory에서 곱하기.** 8번의 k-단계마다 스레드가 X 값 8개와 W 값 8개를 읽고 레지스터에 곱셈-덧셈 8 × 8 = 64번을 합니다:

```cuda
for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
        acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);   // 결과 64개는 레지스터에 유지
```

3. **Prefetch.** 곱하기 전에 스레드가 이미 *다음* 타일을 레지스터로 불러오기 시작해서, DRAM 대기 시간이 계산과 겹칩니다.
4. 모든 결과가 완성될 때까지 128번(1024 / 8) **반복**.
5. **Gate 후 저장.** 결과 64개 각각에 레지스터에서 gate를 적용하고 Z만 씁니다:

```cuda
z = y / (1.0f + expf(-(y + bias)));   // = y * sigmoid(y + b)
```

작은 기법: X 타일을 옆으로(전치) 저장하고 열 4개를 padding으로 추가하며, 각 스레드의 8개 행은 64 떨어진 4개씩 두 그룹입니다. 둘 다 shared memory를 읽을 때 스레드끼리 기다리지 않게 해 줍니다.

### 커널 2: 행 최댓값, 정규화, block별 열 합

각 block이 64행을 맡고, block의 warp 8개가 한 번에 한 행씩 처리합니다.

1. warp의 32 스레드가 행의 1024개 값을 함께 읽습니다(각자 `float4` 8개, 이웃한 주소).
2. warp shuffle 5단계로 행의 절댓값 최댓값을 찾습니다:

```cuda
for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
```

3. 각 값에 `1 / max`를 곱해서 스레드 자신의 열 합에 더합니다(R은 저장하지 않음).
4. 마지막에 warp 8개가 shared memory에서 합을 모으고, block이 부분 합 1024개를 씁니다.

### 커널 3: 최종 열 합

부분 합이 block 256개 있습니다. 이 커널이 열마다 256개 숫자를 더해서 `out[col]`에 한 번 씁니다. 모든 `out` 값을 더하는 게 아니라 쓰기 때문에 memset이 필요 없고 atomic도 쓰지 않아, 매번 결과가 똑같습니다.

## 회의에서 들을 용어

| 용어 | 쉬운 뜻 | 나오는 곳 |
| --- | --- | --- |
| Thread / warp / block | 일꾼 한 명 / 함께 움직이는 일꾼 32명 팀 / 테이블(shared memory)을 공유하는 warp 묶음 | PDF 3~4쪽 |
| SM | block을 실행하는 GPU의 "작업장" 하나. 노트북 RTX 3050: 16개, T4: 40개 | 프로그램 출력 첫 줄 |
| DRAM vs shared memory vs 레지스터 | 먼 창고(크고 느림) / block의 공용 테이블(작고 빠름) / 일꾼 각자의 손(아주 작고 가장 빠름) | PDF 5쪽 |
| 타일링(Tiling) | X와 W의 조각(타일)을 공용 테이블에 한 번 가져와서 block 전체가 재사용 | 1단계 힌트 |
| 레지스터 블로킹 | 각 스레드가 출력 여러 개(4×4 또는 8×8)를 동시에 계산해서, 집은 값을 여러 번 사용 | 1단계 힌트 |
| `float4` | 숫자 1개 대신 4개(16바이트)를 한 번에 읽거나 씀 | 2단계 힌트 |
| Coalescing | warp의 32 스레드가 이웃한 주소를 읽어서 GPU가 한꺼번에 가져옴 | PDF 5쪽, 3단계 힌트 |
| Prefetch / double buffering | 현재 타일을 처리하는 동안 다음 타일을 미리 가져와서 아무도 기다리지 않게 함 | wamos(prefetch); 2단계(double buffering) |
| Warp tiling | 각 warp(32 스레드)가 block 타일 안에서 자기만의 작은 부분 타일을 맡아 shared memory 읽기가 가까운 곳에 머무름 | 2단계 (Boehm의 "Kernel 10") |
| Fusion | 두 단계를 커널 하나에서 처리해서 중간 행렬이 DRAM에 가지 않게 함 | 행렬곱 안의 gate (wamos, haikal, dy_seo) |
| Warp shuffle | 한 warp의 스레드들이 메모리 없이 직접 값을 주고받음; 행 최댓값을 5단계로 찾는 데 사용 | 3단계 힌트 |
| `atomicAdd` | 여러 스레드가 같은 곳에 더할 때 안전한 "이 주소에 더하기"; 수백만 번 충돌하면 느림 | 4단계 힌트 |
| 부분 합(Partial sums) | 각 block이 자기 행들을 먼저 더하고, 적은 수의 block 결과를 나중에 더함 | 4단계 (wamos, dy_seo) |
| Memory-bound / compute-bound | 데이터 이동이 시간을 결정 / 계산이 시간을 결정 | 단계 표, PDF 14쪽 |

## 회의에서 제안할 내용

**제안: wamos 코드를 2단계의 기본 코드로 쓰고, 각 멤버가 한 부분씩 개선합니다.** 같은 GPU에서 가장 빠르고, PDF 힌트 네 가지를 모두 따르며, 이미 단계들을 합쳤습니다(커널 3개). Boehm 글의 "Kernel 6" 수준입니다.

발표 슬라이드용 개선 스토리도 이미 있습니다(T4 기준): naive 1배 → zhaoanni 1.5배 → dy_seo 4.3배 → haikal 5.3배 → wamos 8.4배 → 2단계.

**2단계 집중 사항:** warp tiling("Kernel 10"), double buffering, 튜닝(BK = 16, 타일 크기). 목표: 노트북에서 약 6.5~7 ms(약 11배), T4에서 약 7 ms(약 10배). 그 이상은 행렬곱이 GPU 한계에 가까워지며, 그 자체가 발표하기 좋은 포인트입니다.

### 2단계 역할과 마감일

12월 10일 팀에서 역할을 정했습니다.

| 역할 | 담당자 | 할 일 | 결과물 | 마감 |
| --- | --- | --- | --- | --- |
| P1 리드 및 통합 | **Wam** | 기본 코드 설명, v3 + v4를 v5로 합치기, 노트북에서 공식 시간 측정, 결과표, 슬라이드 | v5 | v5 통합 12월 13일, 최종 측정 12월 15일 |
| P2 Warp tiling (Kernel 10) | **Haikal** | 커널 1의 계산 루프를 다시 작성해서 각 warp가 부분 타일을 맡게 함 (예: warp당 32×64) | v3 = v1 + warp tiling | 12월 12일 |
| P3 Double buffering | **Aino** | 로딩 부분 다시 작성: shared memory 타일 2개, 단계당 `__syncthreads()` 1번. 버전 A는 레지스터 방식(T4 + 노트북), 버전 B는 `cp.async`(노트북만, 선택) | v4 = v1 + double buffering | 12월 12일 |
| P4 튜닝 | **So Deung Yon** | v2 = BK 16(빠른 테스트), 그 다음 타일 크기(128×128 / 128×64 / 64×128), BK 8/16, launch bounds, v5에서 warp 타일 크기 비교. 추가: `__expf`, 커널 3을 커널 2에 합치기 | v2 + 비교표 | v2 12월 11일, 최종 튜닝 12월 14일 |
| P5 측정 및 근거 자료 | **Luna** | 모든 버전의 커널별 시간(`nsys`), `ncu`(처리량, occupancy, bank conflict), `compute-sanitizer`, Colab T4 실행, 차트 | 분석 + 차트 | v1 분석 12월 11일, 전체 + 차트 12월 15일 |

**참고 링크**

- Warp tiling (P2):
  - Boehm, Kernel 10: https://siboehm.com/articles/22/CUDA-MMM
  - Fabianek, kernel 6 (FP32 warptiling만): https://github.com/philipfabianek/cuda-gemm-from-scratch
  - salykova, warp tiling 부분: https://salykova.github.io/sgemm-gpu
- Double buffering (P3):
  - salykova, shared memory double buffering: https://salykova.github.io/sgemm-gpu
  - alexarmbr, double buffering 단계만 (tensor core / FP16 부분은 건너뛰기): https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html
  - 주의: salykova 실험에서 128×128 타일에 `cp.async`만 추가하면 오히려 느려졌음.
- 튜닝 (P4): Boehm, Kernel 9 (autotuning): https://siboehm.com/articles/22/CUDA-MMM

### 합의할 규칙

1. 버전마다 파일 하나(`v2_bk16.cu`, `v3_warptile.cu`, …); 느려진 버전도 남기기 (PDF가 실패한 시도와 이유를 요구함).
2. FP32만 사용, 라이브러리 금지(cuBLAS/CUTLASS 금지), tensor core / FP16 / TF32 금지.
3. 모든 버전은 PASS가 나와야 하고 같은 GPU에서 시간 측정. 정답 확인과 상대 속도는 Colab T4, 공식 숫자는 RTX 3050 노트북.
4. 각자 branch + pull request로 작업; `main`에 직접 push 금지.
5. 모두 자료와 AI 사용 출처를 표기하고, 발표 Q&A에서 자기 변경 사항을 설명할 수 있어야 함.

### 일정

1. 12월 11일: P5 v1 커널별 분석; P4 v2(BK 16) 제출.
2. 12월 12일: P2 v3(warp tiling), P3 v4(double buffering) 제출.
3. 12월 13일: P1 v5 통합; P4 최종 튜닝 시작.
4. 12월 14일: P4 최종 튜닝 완료.
5. 12월 15일: 코드 동결, 최종 측정, 차트, 각자 슬라이드 1장.
6. 12월 16일: 리허설(3분)과 개인 보고서.
7. 12월 17일: 발표.

### 팀에게 물어볼 것

- 최종 숫자로 우리 노트북 GPU를 인정하는지, 아니면 Colab만 되는지? (TA에게 질문)
- ziyun: 11.5 ms 결과의 128×128 버전을 push해 줄 수 있나요?
- zhaoanni: NOTES에 있는 열 합 버전을 push해 줄 수 있나요?

---

<a id="中文"></a>

# 中文

## 任务内容（根据课程 PDF）

我们拿到一个很慢但结果正确的 CUDA 程序，任务是让 `main.cu` 中的 `run()` 在我们自己的 GPU 上尽可能快。我们团队第一阶段最好的代码（wamos）在 RTX 3050 笔记本上快 **9.04 倍**，在 Colab T4 上快 **8.38 倍**。

程序对大矩阵执行 4 个步骤：N = 16384 行，D = 1024 列，全部为 FP32。

| 阶段 | 做什么 | 简单理解 | 类型（PDF） | PDF 提示 |
| --- | --- | --- | --- | --- |
| 1. 矩阵乘法 | `Y = X · W` | 每个输出 = 1024 次乘加，总共约 340 亿次运算 | compute-bound，**约占 naive 时间的 95%** | 把 X 和 W 的 tile 放进 **shared memory** 重复使用；让每个线程在 **寄存器中计算多个输出** |
| 2. Gate | `Z = Y × sigmoid(Y + b)` | 把每个值按 0 到 1 之间的比例缩小 | memory-bound | 几乎没有计算：使用 `float4`（一次 16 字节），每个线程处理多个元素 |
| 3. 行归一化 | `R = Z / 每行的最大值` | 每行除以该行绝对值的最大值 | 按行 reduction | 把每行交给 **一个 block 或 warp**，用 **warp shuffle** 合并，在数据还在芯片上时完成除法 |
| 4. 列求和 | `out[j] = 第 j 列之和` | 16384 × 1024 个数变成 1024 个数 | 按列 reduction | 先在寄存器中对每列累加多行，然后 **每个 block 每列只做一次 `atomicAdd`**，而不是 1670 万次 |

**评分方式**（PDF 第 11、12、20 页）：

- 只检查 `out`（1024 个数）：误差不超过 1e-3 即为 PASS。
- 时间是 **端到端（end-to-end）**：从调用 `run()` 到 GPU 完成，包括 kernel 之间的空隙。kernel 越少，等待越少。
- 加速比（speedup）= naive 时间 / 我们的时间，在同一次运行、同一块 GPU 上测量。
- kernel 数量和数据布局可以自由选择。规则：禁止使用库（cuBLAS、CUB 等），不能调用 `naive_*` / `baseline_run`，只能使用 FP32。
- 提交内容：团队展示（改动、测量结果、profiler 证据、失败的尝试及原因），每人一份个人报告，团队的 `main.cu`。所有来源都要注明，包括 AI 工具。

**所有提示背后的核心思想**（PDF 第 5 页）：DRAM 是最慢的内存。快的 kernel 会尽量少地从 DRAM 读取每个值（重用），一起读取相邻的地址（coalescing），并且除非必要，不把中间结果写回 DRAM。

## 第一阶段结果

在同一块 Colab T4 上，wamos 用时 **8.9 ms（8.35 倍）**，比 haikal 快约 1.5 倍，比 dy_seo 快约 1.9 倍。所有版本都通过了正确性检查（PASS）。

| 成员 | `run()` 中的 kernel 数 | Colab T4 时间 | T4 加速比 | 自己的 GPU | 是否已在 `main` 中？ |
| --- | --- | --- | --- | --- | --- |
| **wamos** | 3 | **8.908 ms**（自测 8.831） | **8.35 倍** | RTX 3050 笔记本：8.342 ms，**9.04 倍** | 否，分支 `phase1/wamos` |
| haikal | 2 + memset | 13.709 ms（自测 12.51） | 5.32 倍 | — | 是（PR #3） |
| dy_seo | 3 | 17.185 ms（自测 16.968） | 4.31 倍 | GTX 1660 Super：16.553 ms，5.10 倍 | 是（PR #2） |
| ziyun | 4 + memset | 未参加并排测量 | — | NOTES：一个不在分支上的 128×128 版本为 11.499 ms（5.71 倍） | 否，分支 `phase1/ziyun` |
| zhaoanni | 5 + memset | 43.896 ms（自测） | 1.49 倍 | — | 否，分支 `phase1/zhaoanni` |
| naive（课程代码） | 5 + memset | 约 73–75 ms | 1.00 倍 | RTX 3050 笔记本：75.4 ms | — |

wamos、haikal 和 dy_seo 的 T4 时间来自 12 月 8 日同一次 Colab 并排测量（各 5 次的中位数），因此可以直接比较。zhaoanni 和 ziyun 的数字来自他们各自的 NOTES 和不同的会话。

## 用简单的话解释每位成员的代码

五个版本都 PASS。差别主要在第 1 阶段（矩阵乘法），因为它约占 95% 的时间。

### wamos：3 个 kernel，128×128 tile

- **第 1+2 阶段（一个 kernel）：** 一个 256 线程的 block 计算 Y 的一个 128×128 块。每个线程计算 **64 个输出**（8×8），保存在寄存器中。tile 用 `float4` 加载，并且在计算当前 tile **的同时** 预先加载下一个 tile（prefetch）。gate 在保存前于寄存器中完成，所以 Y 不会写入 DRAM。
- **第 3+4 阶段：** 每行由一个 warp 处理，用 warp shuffle 找最大值、缩放该行，并累加到各列的和中。最后一个小 kernel 把各 block 的和相加并直接写入 `out`：不需要 memset，也不用 atomic。
- **优点：** 遵循所有 PDF 提示，对加载数据的重用最多，每次运行结果完全相同。
- **不足：** 还没有进一步优化（没有 warp tiling、没有 double buffering），并且是借助 Claude 编写的，所以负责人必须能够讲清楚。

### haikal：2 个 kernel，64×64 tile

- **第 1+2 阶段：** 每个 block 一个 64×64 块，每个线程 **16 个输出**（4×4），`float4` 加载，X tile 横向（转置）存储并加 padding。保存前执行 gate。
- **第 3+4 阶段：** 每行一个 warp 并使用 `float4`，列和保存在寄存器中，然后按照 PDF 提示 **每个 block 每列做一次 `atomicAdd`**。需要先对 `out` 做 memset。
- **优点：** 只有 2 个 kernel，代码清晰，贴近 PDF 提示。
- **不足：** 每个线程的工作量是 wamos 的一半，所以读取 shared memory 的次数是两倍；没有 prefetch。初稿借助 Claude 编写。

### dy_seo：3 个 kernel，64×64 tile

- **第 1+2 阶段：** 每个 block 一个 64×64 块，每个线程 4×4 个输出，但 **一次只加载一个 float**（没有 `float4`）。保存前执行 gate。
- **第 3+4 阶段：** 每个 block 16 行，每行 256 个线程，把部分列和写出，最后一个 kernel 将它们相加并写入 `out`（没有 atomic，没有 memset）。wamos 使用了这个思路。
- **优点：** 证据最完整（日志、边界情况测试），每次运行结果完全相同。
- **不足：** 标量加载和小 tile 使它成为三个融合版本中矩阵乘法最慢的；内存检查没有完成。借助 OpenAI Codex 编写。

### ziyun：4 个 kernel + memset，64×64 tile

- **第 1 阶段：** 每个 block 一个 64×64 块，每个线程 4×4 个输出，BK = 16，标量加载。
- **第 2 阶段：** 独立的 `float4` gate kernel（符合 PDF 提示，但 Y 要往返 DRAM）。
- **第 3 阶段：** 每行一个 **block**，使用 shared memory 树形 reduction；把 R 写入 DRAM。
- **第 4 阶段：** 每个线程累加 32 行，然后做一次 `atomicAdd`；需要 memset。
- **优点：** 每个阶段都单独尝试并记录（S1A 到 S1E、S2、S3、S4）：是"我们尝试了什么"这一页幻灯片的好素材。
- **不足：** 没有融合，所以 Y、Z、R 都要经过 DRAM（约 6 次往返 64 MB）。NOTES 中写的 11.5 ms 是 128×128 版本，但分支上的代码是 64×64 版本，那个 11.5 ms 还没有复现。

### zhaoanni：5 个 kernel + memset，16×16 tile

- **第 1 阶段：** 经典的 16×16 shared memory tiling，每个线程 **1 个输出**。
- **第 2–4 阶段：** 仍然是 naive 代码。
- **优点：** 第 1 阶段 PDF 提示的教科书式第一步；容易讲解。
- **不足：** 小 tile 加每个线程 1 个输出，只有约 1.5 倍；NOTES 中描述的列求和 reduction 不在已推送的代码里。

## 为什么某个版本比另一个快

排名取决于第 1 阶段中每个线程对加载数据的重用程度。第 2–4 阶段一旦融合，就只需要在一个 64 MB 矩阵上往返两次，所以影响较小。

|  | wamos | haikal | dy_seo | ziyun | zhaoanni | naive |
| --- | --- | --- | --- | --- | --- | --- |
| 每个 block 的 tile | **128×128** | 64×64 | 64×64 | 64×64 | 16×16 | 无 |
| 每个线程的输出数 | **64** | 16 | 16 | 16 | 1 | 1 |
| 每次乘加的 shared memory 读取 | **0.25** | 0.5 | 0.5 | 0.5 | 2 | （读 DRAM） |
| 加载到 tile 的数据（X + W） | **约 1.1 GB** | 约 2.1 GB | 约 2.1 GB | 约 2.1 GB | 约 8.6 GB | 约 137 GB（大多来自缓存） |
| 一次加载 16 字节（`float4`） | 是 | 是 | 否 | 否 | 否 | 否 |
| 计算时加载下一个 tile | **是** | 否 | 否 | 否 | 否 | 否 |
| gate 融合进矩阵乘法 | 是 | 是 | 是 | 否 | 否 | 否 |
| 行最大值：谁处理一行 | 1 个 warp | 1 个 warp | 1 个 block | 1 个 block | 1 个线程 | 1 个线程 |
| 列求和 | block 和 + 最后 kernel | 每 block 每列 1 次 atomic | block 和 + 最后 kernel | 每 32 行 1 次 atomic | 1670 万次 atomic | 1670 万次 atomic |
| 每次 `run()` 的 kernel 数 | 3 | 2 + memset | 3 | 4 + memset | 5 + memset | 5 + memset |
| 64 MB 矩阵往返次数 | **2** | 2 | 2 | 约 6 | 约 7 | 约 7 |

### 用日常生活来比喻

把矩阵乘法想象成厨师用放在远处仓库（DRAM）的食材做菜。

- **naive：** 每个厨师每需要一样食材，就走一趟仓库。
- **zhaoanni（16×16 tile）：** 一个小组把一小篮食材拿到公共桌（shared memory）上一起用。往返减少了，但篮子很小。
- **dy_seo、haikal、ziyun（64×64，4×4）：** 篮子更大，每个厨师用拿起的食材同时做 16 道菜。haikal 还一次一只手拿 4 样（`float4`）。
- **wamos（128×128，8×8）：** 能放下的最大篮子，每个厨师同时做 64 道菜，而且做菜的同时已经有人去拿下一篮（prefetch）。

每次往返和每次拿取都要花时间。wamos 两者都最少，所以最先完成。

### 为什么不是越大越好

- 每个线程的寄存器最多只能放 255 个数。8×8 输出已经用了每线程 126 个寄存器；16×16 会溢出到慢速内存。
- tile 越大，block 越少。128×128 仍有 1024 个 block，足够笔记本的 16 个 SM 或 T4 的 40 个 SM 使用。
- 所以对这个问题来说 128×128 是最佳点；256×256 会更慢，甚至根本无法启动。

### 是代码的原因还是 GPU 的原因？

- 同一块 GPU（Colab T4），不同代码：wamos 8.9 ms，haikal 13.7 ms，dy_seo 17.2 ms。**差别主要来自代码。**
- 同一份代码（wamos），不同 GPU：RTX 3050 笔记本 9.04 倍 vs T4 8.38 倍。**笔记本稍有优势。**

## 时间花在哪里

在 wamos 的代码中，第 1 阶段仍占 8.3 ms 的约 90%；第 2–4 阶段加起来只有约 0.7 ms。在 P5 用 `nsys` 测量每个 kernel 之前，这些都是估算值。

| 部分 | 成本 | 笔记本上的估算 |
| --- | --- | --- |
| 第 1 阶段（矩阵乘法） | 340 亿次乘加 | 约 7.5 ms（约 90%） |
| 第 2 阶段（gate） | 在矩阵乘法内部用寄存器完成，几乎免费 | 已包含在上面 |
| 第 2–4 阶段的内存流量 | Z 写一次、读一次：2 × 64 MB，约 192 GB/s | 约 0.7 ms（约 8%） |
| kernel 启动和最后的小 kernel | 3 次 kernel 启动，1 MB 部分和 | 远低于 0.1 ms |

- **在 wamos、haikal、dy_seo 中第 2–4 阶段已经很快：** 已融合，Z 只读一次，atomic 很少或没有。ziyun 和 zhaoanni 的代码中则不然，因为 Y、Z、R 多次经过 DRAM，并且大量 atomic 冲突。
- **Z 不能完全省掉：** 一行的最大值只有在整行算完后才知道，所以 Z 必须存一次、读回一次。
- **所以第二阶段的提升主要来自第 1 阶段**（warp tiling、double buffering、tile 调优）。kernel 2 和 3 的工作能省一点；省多少由 P5 的测量决定。

## wamos 代码的工作方式（简短介绍）

`run()` 依次启动三个 kernel：

```cuda
matmul_gate_kernel<<<dim3(8, 128), 256>>>(X, W, b, Z);     // 第 1 + 2 阶段
rownorm_partial_kernel<<<256, 256>>>(Z, partial);          // 第 3 阶段 + 第 4 阶段的一半
finish_columns_kernel<<<32, dim3(32, 8)>>>(partial, out);  // 第 4 阶段的其余部分
```

### Kernel 1：矩阵乘法 + gate

16384 × 1024 的结果被切成 128 × 128 的方块；每个 256 线程的 block 负责一个方块（8 × 128 = 1024 个 block）。每个线程计算 8 × 8 = 64 个结果。

1. **加载 tile。** block 把 X 的 128 × 8 切片和 W 的 8 × 128 切片复制到 shared memory。每个线程各复制一个 `float4`。
2. **从 shared memory 做乘法。** 在 8 个 k 步中的每一步，线程读取 8 个 X 值和 8 个 W 值，在寄存器中做 8 × 8 = 64 次乘加：

```cuda
for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
        acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);   // 64 个结果保留在寄存器中
```

3. **预取（Prefetch）。** 在做乘法之前，线程已经开始把 *下一个* tile 加载到寄存器，这样等待 DRAM 的时间与计算重叠。
4. **重复** 128 次（1024 / 8），直到所有结果完成。
5. **执行 gate，然后保存。** 64 个结果各自在寄存器中执行 gate，只写出 Z：

```cuda
z = y / (1.0f + expf(-(y + bias)));   // = y * sigmoid(y + b)
```

小技巧：X tile 横向（转置）存储，并多加 4 列 padding；每个线程的 8 行分成相距 64 的两组、每组 4 行。两者都能确保线程在读取 shared memory 时不互相等待。

### Kernel 2：行最大值、归一化、block 列和

每个 block 负责 64 行；它的 8 个 warp 每次各处理一行。

1. 一个 warp 的 32 个线程一起读取该行的 1024 个值（每个线程 8 个 `float4`，相邻地址）。
2. 用 5 步 warp shuffle 找到该行绝对值的最大值：

```cuda
for (int off = 16; off > 0; off >>= 1)
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
```

3. 每个值乘以 `1 / max`，累加到线程自己的列和中（R 不会被存储）。
4. 最后，8 个 warp 在 shared memory 中合并它们的和，block 写出 1024 个部分和。

### Kernel 3：最终列和

一共有 256 个 block 的部分和。这个 kernel 把每列的 256 个数相加，并把 `out[col]` 写一次。因为每个 `out` 值是写入（而不是累加），所以不需要 memset，也不使用 atomic，每次运行结果都相同。

## 会议中会听到的术语

| 术语 | 通俗含义 | 出现的地方 |
| --- | --- | --- |
| Thread / warp / block | 一个工人 / 一起行动的 32 人小组 / 共享一张桌子（shared memory）的一组 warp | PDF 第 3–4 页 |
| SM | GPU 中运行 block 的一个"车间"。笔记本 RTX 3050：16 个，T4：40 个 | 程序输出的第一行 |
| DRAM vs shared memory vs 寄存器 | 远处的仓库（大、慢）/ block 的公共桌（小、快）/ 每个工人自己的手（极小、最快） | PDF 第 5 页 |
| Tiling（分块） | 把 X 和 W 的一块（tile）一次拿到公共桌上，让整个 block 重复使用 | 第 1 阶段提示 |
| 寄存器分块（Register blocking） | 每个线程同时计算多个输出（4×4 或 8×8），拿起的每个值都被用多次 | 第 1 阶段提示 |
| `float4` | 一次读写 4 个数（16 字节），而不是 1 个 | 第 2 阶段提示 |
| Coalescing（合并访问） | 一个 warp 的 32 个线程读取相邻地址，GPU 可以一起取回 | PDF 第 5 页，第 3 阶段提示 |
| Prefetch / double buffering | 在处理当前 tile 时就开始取下一个 tile，没有人需要等待 | wamos（prefetch）；第二阶段（double buffering） |
| Warp tiling | 每个 warp（32 个线程）在 block tile 内负责自己的一块小区域，使 shared memory 读取保持局部 | 第二阶段（Boehm 的 "Kernel 10"） |
| Fusion（融合） | 在一个 kernel 中完成两个阶段，中间矩阵不写入 DRAM | 矩阵乘法中的 gate（wamos、haikal、dy_seo） |
| Warp shuffle | 同一个 warp 的线程直接互相传值，不需要内存；用 5 步找出一行的最大值 | 第 3 阶段提示 |
| `atomicAdd` | 许多线程向同一位置相加时安全的"加到这个地址"；数百万次冲突时很慢 | 第 4 阶段提示 |
| 部分和（Partial sums） | 每个 block 先把自己的行相加，然后再把少量 block 结果相加 | 第 4 阶段（wamos、dy_seo） |
| Memory-bound / compute-bound | 时间由数据移动决定 / 时间由计算决定 | 阶段表，PDF 第 14 页 |

## 会议中的提议

**提议：以 wamos 的代码作为第二阶段的基础代码，每位成员负责改进一个部分。** 它在同一块 GPU 上最快，已经遵循 PDF 的全部四个提示，并且已经融合了各阶段（3 个 kernel）。它处于 Boehm 文章中 "Kernel 6" 的水平。

幻灯片中的改进故事已经有了（T4 测量）：naive 1 倍 → zhaoanni 1.5 倍 → dy_seo 4.3 倍 → haikal 5.3 倍 → wamos 8.4 倍 → 第二阶段。

**第二阶段重点：** warp tiling（"Kernel 10"）、double buffering，以及调优（BK = 16、tile 大小）。目标：笔记本上约 6.5–7 ms（约 11 倍），T4 上约 7 ms（约 10 倍）。再往上，矩阵乘法就接近 GPU 的极限，这本身也是展示时的好论点。

### 第二阶段分工与截止日期

团队已于 12 月 10 日确定分工。

| 角色 | 负责人 | 任务 | 交付物 | 截止 |
| --- | --- | --- | --- | --- |
| P1 负责人与整合 | **Wam** | 讲解基础代码，把 v3 + v4 合并成 v5，在笔记本上做正式计时，结果表，幻灯片 | v5 | v5 合并 12 月 13 日，最终计时 12 月 15 日 |
| P2 Warp tiling（Kernel 10） | **Haikal** | 重写 kernel 1 的计算循环，让每个 warp 负责一块子 tile（例如每个 warp 32×64） | v3 = v1 + warp tiling | 12 月 12 日 |
| P3 Double buffering | **Aino** | 重写加载部分：2 个 shared memory tile，每步只需 1 次 `__syncthreads()`。版本 A 用寄存器（T4 + 笔记本），版本 B 用 `cp.async`（仅笔记本，可选） | v4 = v1 + double buffering | 12 月 12 日 |
| P4 调优 | **So Deung Yon** | v2 = BK 16（快速测试），然后比较 tile 大小（128×128 / 128×64 / 64×128）、BK 8/16、launch bounds，在 v5 上比较 warp tile 大小。额外：`__expf`，把 kernel 3 合并进 kernel 2 | v2 + 对比表 | v2 12 月 11 日，最终调优 12 月 14 日 |
| P5 测量与证据 | **Luna** | 每个版本的各 kernel 时间（`nsys`）、`ncu`（吞吐量、occupancy、bank conflict）、`compute-sanitizer`、Colab T4 运行、图表 | 分析 + 图表 | v1 分析 12 月 11 日，全部 + 图表 12 月 15 日 |

**参考链接**

- Warp tiling（P2）：
  - Boehm，Kernel 10：https://siboehm.com/articles/22/CUDA-MMM
  - Fabianek，kernel 6（仅 FP32 warptiling）：https://github.com/philipfabianek/cuda-gemm-from-scratch
  - salykova，warp tiling 部分：https://salykova.github.io/sgemm-gpu
- Double buffering（P3）：
  - salykova，shared memory double buffering：https://salykova.github.io/sgemm-gpu
  - alexarmbr，仅 double buffering 步骤（跳过 tensor core / FP16 部分）：https://alexarmbr.github.io/2024/08/10/How-To-Write-A-Fast-Matrix-Multiplication-From-Scratch-With-Tensor-Cores.html
  - 注意：在 salykova 的测试中，只给 128×128 tile 加 `cp.async` 反而变慢了。
- 调优（P4）：Boehm，Kernel 9（autotuning）：https://siboehm.com/articles/22/CUDA-MMM

### 需要约定的规则

1. 每个版本一个文件（`v2_bk16.cu`、`v3_warptile.cu` 等）；变慢的版本也要保留（PDF 要求说明失败的尝试及原因）。
2. 只用 FP32，禁止使用库（不能用 cuBLAS/CUTLASS），不能用 tensor core / FP16 / TF32。
3. 每个版本都必须输出 PASS，并在同一块 GPU 上计时。正确性和相对速度在 Colab T4 上检查；正式数字来自 RTX 3050 笔记本。
4. 在自己的分支上工作并提交 pull request；不要直接 push 到 `main`。
5. 每个人都要注明资料和 AI 的使用，并能在问答环节讲解自己的改动。

### 时间表

1. 12 月 11 日：P5 完成 v1 的各 kernel 分析；P4 提交 v2（BK 16）。
2. 12 月 12 日：P2 提交 v3（warp tiling），P3 提交 v4（double buffering）。
3. 12 月 13 日：P1 合并出 v5；P4 开始最终调优。
4. 12 月 14 日：P4 完成最终调优。
5. 12 月 15 日：代码冻结，最终计时，图表，每人一页幻灯片。
6. 12 月 16 日：彩排（3 分钟）和个人报告。
7. 12 月 17 日：正式展示。

### 需要团队确认的问题

- 课程是否接受用我们自己的笔记本 GPU 作为最终成绩，还是只接受 Colab？（询问助教）
- ziyun：可以把 11.5 ms 结果对应的 128×128 版本 push 上来吗？
- zhaoanni：可以把 NOTES 中提到的列求和版本 push 上来吗？

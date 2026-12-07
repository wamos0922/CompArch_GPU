# Environment: dy_seo-desktop

Checked on 2026-12-04. This is the local CUDA measurement environment, separate from Colab T4.

## Machine

| Item | Value |
|---|---|
| Owner | dy_seo |
| Machine type | Windows desktop |
| Machine model | System Product Name (manufacturer model not identified) |
| OS | Microsoft Windows 11 Pro, 10.0.26200 |
| CPU | Intel Core i7-8700K @ 3.70GHz |
| RAM | 15.94 GiB reported by the OS |

## GPU and compiler

| Item | Value |
|---|---|
| GPU line printed by program | NVIDIA GeForce GTX 1660 SUPER (sm_75, 22 SMs, 6.0 GB) |
| CUDA line printed by program | driver 13.5, runtime 12.9 |
| GPU architecture | Turing / sm_75 |
| NVIDIA driver version | 621.47 |
| CUDA Toolkit (nvcc) | 12.9, V12.9.86 |
| Host compiler | Visual Studio Community 2022 17.14.45, MSVC toolset 14.44.35207, x64 |
| Compute Sanitizer | 2025.2.1.0 |
| Build flags | -O3 -arch=native -lineinfo -Xcompiler /wd4819 -I course |
| Memory bandwidth / FP32 peak | Not verified against a specification source; no estimate entered |
| Laptop TGP / battery | Not applicable |

## Settings while measuring

| Item | Value |
|---|---|
| Windows power plan | High performance (8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c) |
| GPU clocks / power limit | Not fixed |
| Other applications | User applications remained open; absence of other GPU workloads was not guaranteed |
| Measurement method | Official harness: two warm-ups, median of 10 measurements; program executed three times |
| Temperature / fan settings | Not measured or changed |

## Baseline on this machine

The personal main.cu was verified to match the unchanged template before these measurements.

| Date | Baseline run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Median (ms) |
|---|---|---|---|---|
| 2026-12-04 | 143.318 | 144.964 | 142.880 | 143.318 |

This table records the initial baseline. Each optimized version's speedup uses the baseline measured again within the same execution.
Detailed results and logs: [dy_seo notes](../submissions/dy_seo/NOTES.md).

## Latest user-run measurement session

On 2026-12-04, dy_seo ran `scripts\run.bat dy_seo 3` directly. The terminal output reports the same GPU and CUDA versions. Additional clock, power, and background-load conditions were not reported.

| Run | Baseline (ms) | Submission (ms) | Reported speedup | Check |
|---|---|---|---|---|
| 1 | 83.741 | 16.447 | 5.09x | PASS |
| 2 | 84.535 | 16.565 | 5.10x | PASS |
| 3 | 84.805 | 16.553 | 5.12x | PASS |
| Median | 84.535 | 16.553 | 5.10x | 3/3 PASS |

The speedup median uses the three per-execution ratios printed by the harness. This session replaces the earlier final-implementation session in the handoff summary; historical measurements are preserved.
Evidence: [user output transcription](../submissions/dy_seo/logs/08-local-user-rerun.txt).

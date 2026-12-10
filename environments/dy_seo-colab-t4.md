# Environment: dy_seo-colab-t4

## Latest session, reported 2026-12-10

Source: terminal output supplied by dy_seo in chat after running the updated main.cu in the existing Colab notebook.

| Item | Recorded value |
|---|---|
| Owner / operator | dy_seo |
| Platform / GPU | Google Colab / Tesla T4 |
| Build flags | nvcc -O3 -arch=native -lineinfo -I /content/carch2026f |
| Source / executable | /content/work/main.cu / /content/work/bin_dy_seo |
| Repetitions | 5 executions, all PASS |
| Submission times (ms) | 9.884, 9.911, 9.896, 10.090, 10.094 |
| Baseline times (ms) | 67.700, 67.773, 68.112, 68.094, 68.315 |
| Median result | 9.911 ms; baseline 68.094 ms; 6.87x (ratio of medians) |
| Compiler / driver version | Not included in this session's supplied output |
| Source/harness hashes / exact errors | Not included in the supplied output |
| Clocks / temperature / concurrent load | Not recorded |
| Memory checking / profiling | No results supplied for this revision |

Evidence: [user output transcription](../submissions/dy_seo/logs/09-colab-t4-20261210.txt). The older environment details below are historical and are not assumed to apply to this session.

## Historical session, 2026-12-04

Source: user-provided GPU_kernel_test.ipynb (final named run), received on 2026-12-04. Details below are taken from saved notebook output.

| Item | Recorded value |
|---|---|
| Owner / operator | dy_seo |
| Platform | Google Colab |
| GPU | Tesla T4 |
| GPU memory | 15360 MiB reported by nvidia-smi |
| NVIDIA driver | 580.82.07 |
| Maximum SM clock | 1590 MHz reported by nvidia-smi; not a measured clock during execution |
| CUDA compiler | Release 13.0, V13.0.88 |
| Build flags | nvcc -O3 -arch=native -lineinfo -I /content/carch2026f |
| Code input | main.cu uploaded to /content/work/main.cu |
| Source hash | Not recorded; optional provenance information, not a submission requirement |
| Course harness | Downloaded from the official course repository; commit and hash not recorded |
| Notebook repetitions | 5 program executions |
| Result | 5/5 PASS; median submission 16.968 ms, median baseline 73.597 ms, reported speedup 4.34x |
| Baseline times | 73.090, 73.579, 73.597, 74.280, 74.305 ms |
| CPU / host RAM / OS release | Not recorded |
| Concurrent load / actual clocks / temperature | Not recorded |
| Memory checking / profiling | No executed output in the provided notebook |

The notebook reports the ratio of the two medians. The final result label is dy_seo.

See [personal notes](../submissions/dy_seo/NOTES.md) and [extracted stdout](../submissions/dy_seo/logs/07-colab-t4-final.txt).

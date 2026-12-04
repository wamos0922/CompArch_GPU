# Environment: dy_seo-colab-t4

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

# Environment: demo-nitro-v

> **EXAMPLE ONLY.** This shows what a filled-in environment file looks like. The values are illustrative, not real measurements. Make your own copy of [`_template.md`](_template.md) as `environments/<your-name>-<machine>.md`.

## Machine

| Item | Value |
|---|---|
| Owner | demo |
| Machine type | laptop |
| Machine model | Acer Nitro V 15 |
| OS | Windows 11 Home 23H2 |
| CPU | Intel Core i5-13420H |
| RAM | 16 GB |

## GPU

| Item | Value |
|---|---|
| GPU line printed by the program | `NVIDIA GeForce RTX 3050 6GB Laptop GPU (sm_86, 16 SMs, 6.0 GB)` |
| CUDA line printed by the program | `driver 12.6, runtime 12.6` |
| GPU architecture | Ampere (`sm_86`) |
| Memory bandwidth (spec) | 192 GB/s |
| FP32 peak (spec) | about 6 TFLOPS (depends on the laptop's power limit) |
| Laptop GPU power limit (TGP) | 75 W |
| NVIDIA driver version | 560.94 |
| CUDA Toolkit (nvcc) version | 12.6 |

## Settings while measuring

| Item | Value |
|---|---|
| Plugged in? (laptops) | yes |
| Power mode | NitroSense "Performance", Windows "Best performance" |
| Other apps running | closed everything except the terminal |
| Notes | fans on max, room temperature normal |

## Baseline on this machine

| Date | Baseline run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Median (ms) |
|---|---|---|---|---|
| 12-04 | 152.3 | 149.8 | 150.6 | 150.6 |

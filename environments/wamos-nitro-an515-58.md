# Environment: wamos-nitro-an515-58

## Machine

| Item | Value | How to find it |
|---|---|---|
| Owner | wamos | |
| Machine type | laptop | |
| Machine model | Acer Nitro 5 AN515-58 | |
| OS | Windows 11 Home Single Language (10.0.22621) | |
| CPU | 12th Gen Intel Core i5-12450H | |
| RAM | 15.7 GB | |

## GPU

| Item | Value | How to find it |
|---|---|---|
| GPU line printed by the program | `NVIDIA GeForce RTX 3050 Laptop GPU (sm_86, 16 SMs, 4.0 GB)` | first line of the program output |
| CUDA line printed by the program | `driver 13.5, runtime 13.5` | second line of the program output |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB | `nvidia-smi` |
| GPU architecture | Ampere (`sm_86`, compute capability 8.6) | |
| Max clocks | SM 2100 MHz, memory 6001 MHz | `nvidia-smi --query-gpu=clocks.max.sm,clocks.max.mem` |
| Memory bandwidth (spec) | about 192 GB/s (128-bit GDDR6) | spec sheet |
| Laptop GPU power limit (TGP) | 75 W max (`nvidia-smi` showed 60-75 W depending on the power mode) | |
| NVIDIA driver version | 621.47 (updated from 565.90 on 12-08) | `nvidia-smi` |
| CUDA Toolkit (nvcc) version | 13.5 (V13.5.79) | `nvcc --version` |
| C++ compiler | Visual Studio Build Tools 2026 | |

## Settings while measuring

| Item | Value |
|---|---|
| Plugged in? (laptops) | yes |
| Power mode | Acer power plan; _set NitroSense to Performance_ |
| Other apps running | 12-08 run: unknown (GPU was at 42% load just before the run). Close games/launchers before measuring |
| Notes | |

## Baseline on this machine

| Date | Baseline run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Median (ms) |
|---|---|---|---|---|
| 12-08 | 74.828 | 75.352 | 75.447 | 75.447 (5 runs: 74.83 to 75.69) |

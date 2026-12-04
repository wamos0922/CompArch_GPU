# Environment: <owner>-<machine>

Copy this file to `environments/<your-name>-<machine>.md` (e.g. `haikal-nitro-v.md`) for **each** machine you run on.

## Machine

| Item | Value | How to find it |
|---|---|---|
| Owner | | |
| Machine type | desktop / laptop / Colab | |
| Machine model | e.g. Acer Nitro V 15 | |
| OS | e.g. Windows 11, Ubuntu 22.04, WSL2 | |
| CPU | | Task Manager → Performance, or `lscpu` |
| RAM | | |

## GPU

| Item | Value | How to find it |
|---|---|---|
| GPU line printed by the program | e.g. `NVIDIA GeForce RTX 3050 Laptop GPU (sm_86, 16 SMs, 4.0 GB)` | first line of the program output: copy it exactly |
| CUDA line printed by the program | e.g. `driver 12.4, runtime 12.4` | second line of the program output |
| GPU architecture | e.g. Ampere / Turing / Pascal | from `sm_XX`: 6x Pascal, 75 Turing, 8x Ampere, 89 Ada, 120 Blackwell |
| Memory bandwidth (spec) | e.g. 192 GB/s | search "<GPU name> specs" (TechPowerUp GPU database) |
| FP32 peak (spec) | e.g. 7.0 TFLOPS | same page |
| Laptop GPU power limit (TGP) | e.g. 80 W (laptops only) | laptop spec sheet / NVIDIA Control Panel → System Information |
| NVIDIA driver version | | `nvidia-smi` (top line) |
| CUDA Toolkit (nvcc) version | | `nvcc --version` (last lines) |

## Settings while measuring

Timings change a lot with these, so write them down and keep them the same.

| Item | Value |
|---|---|
| Plugged in? (laptops) | yes / no |
| Power mode | e.g. NitroSense "Performance", Windows "Best performance" |
| Other apps running | e.g. closed everything except the terminal |
| Notes | e.g. fans on max, room was hot |

## Baseline on this machine

Run the **unchanged** naive code (`submissions/_template/main.cu` or `course/main.cu`) 3 times and record the `baseline` line.

| Date | Baseline run 1 (ms) | Run 2 (ms) | Run 3 (ms) | Median (ms) |
|---|---|---|---|---|
| | | | | |

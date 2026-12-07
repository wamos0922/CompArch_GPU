# Environment: colab-t4 (common environment for everyone)

Google Colab, free tier, **Runtime → Change runtime type → T4 GPU**. Everyone uses the same notebook: [`colab/GPU_kernel_test.ipynb`](../colab/GPU_kernel_test.ipynb).

## Machine

| Item | Value |
|---|---|
| Machine type | Colab (cloud VM, shared) |
| OS | Ubuntu (Colab image) |
| GPU | NVIDIA Tesla T4 |
| GPU architecture | Turing (`sm_75`) |

Fill in the exact lines the first time you run it (they can change when Colab updates its image):

| Item | Value |
|---|---|
| GPU line printed by the program | |
| CUDA line printed by the program | |
| `nvcc --version` | Cuda compilation tools, release 13.0, V13.0.88 |
| nvidia-smi (name, memory, driver, max SM clock) | Tesla T4, 15360 MiB, 580.82.07, 1590 MHz |
| Date checked | 2026-12-06 |

## Things to know

- Free Colab **usually** gives a T4, but not always. **Only compare times measured on the same GPU type.** The notebook warns you if it isn't a T4.
- Shared cloud machine: times vary a bit between sessions. Use the median of several runs. The speedup (vs the baseline measured in the same run) is more stable than the raw time.
- Nsight Compute (`ncu`) usually doesn't work on Colab. Use your own GPU for detailed profiling.
- Files are deleted when the session ends. Keep your code in the repo.
- Ask the TA whether a Colab GPU is acceptable for the **final** numbers.

## Baseline measurements on Colab T4

Everyone: add a row when you run the unchanged naive code (or copy the `baseline` value from any run).

| Date | Who | Baseline (ms) | Notes |
|---|---|---|---|
| 2026.12.4 | YANG ZIYUN | 67.056 | |
| 12-06 | haikal | 67.797 | median of 5 runs, Tesla T4 (individual runs 67.432 to 68.417) |
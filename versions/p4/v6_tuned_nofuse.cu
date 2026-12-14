// v6_tuned_nofuse.cu -- P4's v6_tuned.cu with kernel fusion turned OFF (P4_FUSE = 0):
// kernels 2 and 3 stay separate, no atomics, deterministic result (same as v1..v6).
// Settings otherwise identical: 128x128, BK8, warp 32x64, __launch_bounds__(256,1).
// Needed because scripts/run.bat cannot pass -D flags. (Wam, P1)
#define P4_FUSE 0
#include "v6_tuned.cu"

// ===========================================================================
// v1_base.cu -- Phase 1 version (wamos), the starting point of Phase 2.
// Measured: RTX 3050 Laptop 8.342 ms (9.04x), Colab T4 8.831 ms (8.38x).
// Tuned for: NVIDIA GeForce RTX 3050 Laptop GPU (Ampere, sm_86, 4 GB, 75 W).
//
// Pipeline (N = 16384, D = 1024, FP32):
//   1. Y = X * W            2. Z = Y * sigmoid(Y + b)
//   3. R = Z / max|row Z|   4. out[j] = sum_i R[i][j]
//
// 3 kernels, no memset, no atomics (5 kernels + memset in the naive code):
//   K1 matmul_gate_kernel : stages 1+2. 128x128 output tile per block,
//        8x8 outputs per thread in registers, shared-memory tiles (BK = 8),
//        float4 loads, DOUBLE BUFFER prefetch: compute one buffer while loading next.
//        Gate applied before storing, so Y never hits DRAM.
//   K2 rownorm_partial_kernel : stages 3+4 (part 1). One warp per row:
//        row max with warp shuffles, then Z * (1/max) added into per-column
//        partial sums kept in registers. R is never stored.
//   K3 finish_columns_kernel  : stages 4 (part 2). Adds the per-block
//        partial sums and OVERWRITES out, so out needs no memset and the
//        result is the same on every run (no atomics).
//
// Rules kept: only this file edited, no libraries, FP32 only, no cudaMalloc
// in run(), everything written inside run() every call, naive_* /
// baseline_run() not called. Sources and AI tools: see NOTES.md.
//
// Build & run: scripts\run.bat versions\v1_base.cu   (Linux/WSL/Colab: ./scripts/run.sh versions/v1_base.cu)
// ===========================================================================
#include "judge.cuh"

// ---- Kernel 1: matmul + gate, DOUBLE BUFFER shared memory ------------------
constexpr int BM = 128;              // output rows per block
constexpr int BN = 128;              // output cols per block
constexpr int BK = 8;                // k-step per shared-memory tile
constexpr int TM = 8;                // outputs per thread (rows)  = 2 groups of 4
constexpr int TN = 8;                // outputs per thread (cols)  = 2 groups of 4
constexpr int K1_THREADS = (BM / TM) * (BN / TN);   // 16 x 16 = 256
constexpr int AS_LD = BM + 4;        // padded row length of the transposed X tile

static_assert(N % BM == 0 && D % BN == 0 && D % BK == 0, "tile sizes must divide the problem");
static_assert(BM * BK == 4 * K1_THREADS && BK * BN == 4 * K1_THREADS, "one float4 per thread per tile");

__global__ void __launch_bounds__(K1_THREADS)
matmul_gate_kernel(const float* __restrict__ X, const float* __restrict__ W,
                   const float* __restrict__ b, float* __restrict__ Z) {
    // Double buffer
    __shared__ __align__(16) float As0[BK][AS_LD];
    __shared__ __align__(16) float Bs0[BK][BN];
    __shared__ __align__(16) float As1[BK][AS_LD];
    __shared__ __align__(16) float Bs1[BK][BN];

    const int tid  = threadIdx.x;
    const int tx   = tid % 16;
    const int ty   = tid / 16;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    const int a_row = tid / 2;
    const int a_k4  = (tid % 2) * 4;
    const int b_k   = tid / 32;
    const int b_c4  = (tid % 32) * 4;

    const float* Xp = X + (size_t)(row0 + a_row) * D + a_k4;
    const float* Wp = W + (size_t)b_k * D + col0 + b_c4;

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
    #pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    // ---- double buffering ------------------------------------------------
    // Buffer parity: even k-tiles live in buffer 0, odd k-tiles in buffer 1.
    // Loop body: prefetch tile k0+BK into the INACTIVE buffer, then compute
    // on the ACTIVE buffer (already filled and synced), then one __syncthreads
    // so the prefetch writes become visible for the next iteration.
    float4 a_next = reinterpret_cast<const float4*>(Xp)[0];       // preload k=0
    float4 b_next = reinterpret_cast<const float4*>(Wp)[0];
    As0[a_k4 + 0][a_row] = a_next.x;
    As0[a_k4 + 1][a_row] = a_next.y;
    As0[a_k4 + 2][a_row] = a_next.z;
    As0[a_k4 + 3][a_row] = a_next.w;
    reinterpret_cast<float4*>(&Bs0[b_k][b_c4])[0] = b_next;
    __syncthreads();

    for (int k0 = 0; k0 < D; k0 += BK) {
        // active buffer holds tile k0 and is fully populated
        float (*As)[AS_LD] = (k0 & BK) ? As1 : As0;
        float (*Bs)[BN]    = (k0 & BK) ? Bs1 : Bs0;
        // inactive buffer receives tile k0+BK
        float (*Asn)[AS_LD] = (k0 & BK) ? As0 : As1;
        float (*Bsn)[BN]    = (k0 & BK) ? Bs0 : Bs1;

        if (k0 + BK < D) {                                        // prefetch next tile
            float4 a_pref = reinterpret_cast<const float4*>(Xp + k0 + BK)[0];
            float4 b_pref = reinterpret_cast<const float4*>(Wp + (size_t)(k0 + BK) * D)[0];
            Asn[a_k4 + 0][a_row] = a_pref.x;
            Asn[a_k4 + 1][a_row] = a_pref.y;
            Asn[a_k4 + 2][a_row] = a_pref.z;
            Asn[a_k4 + 3][a_row] = a_pref.w;
            reinterpret_cast<float4*>(&Bsn[b_k][b_c4])[0] = b_pref;
        }

        // compute tile k0 from the active buffer (same math as v1_base)
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 a0 = reinterpret_cast<const float4*>(&As[k][ty * 4])[0];
            const float4 a1 = reinterpret_cast<const float4*>(&As[k][64 + ty * 4])[0];
            const float4 b0 = reinterpret_cast<const float4*>(&Bs[k][tx * 4])[0];
            const float4 b1 = reinterpret_cast<const float4*>(&Bs[k][64 + tx * 4])[0];

            const float ar[TM] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float br[TN] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < TM; ++i)
            #pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();   // prefetch stores done -> other buffer is ready
    }

    // Epilogue: gate z = y * sigmoid(y + b)
    float bias[TN];
    #pragma unroll
    for (int g = 0; g < 2; ++g)
    #pragma unroll
    for (int j = 0; j < 4; ++j) bias[g * 4 + j] = b[col0 + g * 64 + tx * 4 + j];

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = row0 + (i / 4) * 64 + ty * 4 + (i % 4);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            float z[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y = acc[i][g * 4 + j];
                z[j] = y / (1.0f + expf(-(y + bias[g * 4 + j])));
            }
            reinterpret_cast<float4*>(&Z[(size_t)row * D + col0 + g * 64 + tx * 4])[0] =
                make_float4(z[0], z[1], z[2], z[3]);
        }
    }
}

// ---- Kernel 2: row max + normalize + per-block column partial sums --------
constexpr int K2_WARPS    = 8;
constexpr int K2_THREADS  = K2_WARPS * 32;      // 256
constexpr int K2_ROWS     = 64;                 // rows per block -> N/64 = 256 blocks
constexpr int K2_BLOCKS   = N / K2_ROWS;
constexpr int V4_PER_LANE = D / 4 / 32;         // 8 float4 = 32 columns per lane

static_assert(N % K2_ROWS == 0 && D % 128 == 0, "kernel 2 assumes the fixed course shape");
static_assert((size_t)ND + (size_t)K2_BLOCKS * D <= WS_ELEMS, "workspace too small");

__global__ void __launch_bounds__(K2_THREADS)
rownorm_partial_kernel(const float* __restrict__ Z, float* __restrict__ partial) {
    __shared__ __align__(16) float part[K2_WARPS][D];   // 32 KB

    const int lane = threadIdx.x & 31;
    const int w    = threadIdx.x >> 5;
    const int rowStart = blockIdx.x * K2_ROWS;

    float4 acc[V4_PER_LANE];
    #pragma unroll
    for (int q = 0; q < V4_PER_LANE; ++q) acc[q] = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int r = w; r < K2_ROWS; r += K2_WARPS) {
        const float4* zr = reinterpret_cast<const float4*>(Z + (size_t)(rowStart + r) * D);
        float4 v[V4_PER_LANE];
        float mx = 0.0f;
        #pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {          // coalesced: lane, lane+32, ...
            v[q] = zr[lane + 32 * q];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[q].x), fabsf(v[q].y)),
            fmaxf(fabsf(v[q].z), fabsf(v[q].w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)            // warp max, all lanes get it
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        const float inv = 1.0f / fmaxf(mx, 1e-12f);       // same 1e-12 floor as the naive code
        #pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            acc[q].x = fmaf(v[q].x, inv, acc[q].x);
            acc[q].y = fmaf(v[q].y, inv, acc[q].y);
            acc[q].z = fmaf(v[q].z, inv, acc[q].z);
            acc[q].w = fmaf(v[q].w, inv, acc[q].w);
        }
    }

    #pragma unroll
    for (int q = 0; q < V4_PER_LANE; ++q)
        reinterpret_cast<float4*>(&part[w][(lane + 32 * q) * 4])[0] = acc[q];
    __syncthreads();

    // Combine the 8 warps and write this block's 1024 partial sums.
    for (int c = threadIdx.x; c < D; c += K2_THREADS) {
        float s = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < K2_WARPS; ++ww) s += part[ww][c];
        partial[(size_t)blockIdx.x * D + c] = s;
    }
}

// ---- Kernel 3: add the partial sums, overwrite out -------------------------
__global__ void finish_columns_kernel(const float* __restrict__ partial, float* __restrict__ out) {
    __shared__ float sums[8][32];
    const int lane = threadIdx.x;      // 0..31 -> column inside the group
    const int w    = threadIdx.y;      // 0..7
    const int col  = blockIdx.x * 32 + lane;
    float s = 0.0f;
    for (int p = w; p < K2_BLOCKS; p += 8) s += partial[(size_t)p * D + col];
    sums[w][lane] = s;
    __syncthreads();
    if (w == 0) {
        float t = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) t += sums[i][lane];
        out[col] = t;                  // every out element written exactly once
    }
}

// ---------------------------------------------------------------------------
// run(): called by the harness. Writes everything it needs every call.
// ---------------------------------------------------------------------------
void run(const Inputs& in, float* out, float* ws) {
    float* Z       = ws;           // N x D, fully overwritten by kernel 1
    float* partial = ws + ND;      // K2_BLOCKS x D, fully overwritten by kernel 2

    matmul_gate_kernel<<<dim3(D / BN, N / BM), K1_THREADS>>>(in.X, in.W, in.b, Z);
    rownorm_partial_kernel<<<K2_BLOCKS, K2_THREADS>>>(Z, partial);
    finish_columns_kernel<<<D / 32, dim3(32, 8)>>>(partial, out);
}

int main() { return harness_main(run); }

// ===========================================================================
// main.cu -- Phase 1 version (haikal). Edited from the course's naive main.cu.
//
// Pipeline (N = 16384, D = 1024, FP32):
//   1. Y = X * W            2. Z = Y * sigmoid(Y + b)
//   3. R = Z / max|row Z|   4. out[j] = sum_i R[i][j]
//
// This version uses 2 kernels (+1 memset) instead of 5 kernels (+1 memset):
//   Kernel 1  matmul_gate_kernel      : stages 1+2. Shared-memory tiling +
//                                       4x4 register blocking; the gate is
//                                       applied in the epilogue, so Y is never
//                                       written to or read from DRAM.
//   Kernel 2  rownorm_colsum_kernel   : stages 3+4. One warp per row: read the
//                                       row once, row max by warp shuffle,
//                                       keep per-column partial sums in
//                                       registers, one atomicAdd per column
//                                       per block. R is never stored.
//
// Rules kept: only this file edited, no libraries, FP32 only, no cudaMalloc
// in run(), out is zeroed inside run(), naive_*/baseline_run() not called.
// Sources and AI tools: see NOTES.md.
//
// Build & run:  nvcc -O3 -arch=native -lineinfo -I ../../course -o main main.cu && ./main
// ===========================================================================
#include "judge.cuh"

// ---- Kernel 1 tile sizes -------------------------------------------------
constexpr int BM = 64;   // output rows per block
constexpr int BN = 64;   // output cols per block
constexpr int BK = 8;    // K step per shared-memory tile
constexpr int TM = 4;    // outputs per thread (rows)
constexpr int TN = 4;    // outputs per thread (cols)
constexpr int K1_THREADS = (BM / TM) * (BN / TN);   // 256

// Stage 1 + 2: Z = gate(X * W).  Grid: (D/BN, N/BM), 256 threads per block.
// N, D are multiples of 64 and D is a multiple of BK, so there are no edge cases.
__global__ void __launch_bounds__(K1_THREADS)
matmul_gate_kernel(const float* __restrict__ X, const float* __restrict__ W,
                   const float* __restrict__ b, float* __restrict__ Z) {
    // As is stored transposed (k-major) so a thread can read its 4 rows of the
    // tile as one float4. +4 padding avoids shared-memory bank conflicts on the
    // transposed store; 68 floats = 272 bytes keeps float4 reads 16-byte aligned.
    __shared__ __align__(16) float As[BK][BM + 4];
    __shared__ __align__(16) float Bs[BK][BN];

    const int tid  = threadIdx.x;
    const int tx   = tid % (BN / TN);     // 0..15 -> which 4 columns
    const int ty   = tid / (BN / TN);     // 0..15 -> which 4 rows
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < D; k0 += BK) {
        // A tile: BM x BK = 512 floats, 2 per thread (consecutive threads read
        // consecutive k, stored transposed into As[k][row]).
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            int idx = tid + e * K1_THREADS;
            int r = idx / BK, c = idx % BK;
            As[c][r] = X[(size_t)(row0 + r) * D + k0 + c];
        }
        // B tile: BK x BN = 512 floats = 128 float4, loaded by the first 128 threads (coalesced).
        if (tid < (BK * BN) / 4) {
            int r = tid / (BN / 4), c4 = tid % (BN / 4);
            float4 v = *reinterpret_cast<const float4*>(&W[(size_t)(k0 + r) * D + col0 + c4 * 4]);
            *reinterpret_cast<float4*>(&Bs[r][c4 * 4]) = v;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float4 a  = *reinterpret_cast<const float4*>(&As[k][ty * TM]);
            float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tx * TN]);
            float ar[TM] = {a.x, a.y, a.z, a.w};
            float br[TN] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += ar[i] * br[j];   // 16 FMAs per 8 smem loads
        }
        __syncthreads();
    }

    // Epilogue: gate  z = y * sigmoid(y + b) = y / (1 + exp(-(y + b)))  -> store as float4.
    const int col = col0 + tx * TN;
    float bj[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) bj[j] = b[col + j];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        float z[TN];
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            float y = acc[i][j];
            z[j] = y / (1.0f + expf(-(y + bj[j])));
        }
        *reinterpret_cast<float4*>(&Z[(size_t)(row0 + ty * TM + i) * D + col]) =
            make_float4(z[0], z[1], z[2], z[3]);
    }
}

// ---- Kernel 2 ------------------------------------------------------------
constexpr int K2_WARPS   = 8;                  // warps per block
constexpr int K2_THREADS = K2_WARPS * 32;      // 256
constexpr int K2_ROWS    = 64;                 // rows handled by one block (N / 64 = 256 blocks)
constexpr int V4_PER_LANE = D / 4 / 32;        // 8 float4 per lane per row

// Stage 3 + 4: out[j] += sum over this block's rows of Z[i][j] / max_k |Z[i][k]|.
__global__ void __launch_bounds__(K2_THREADS)
rownorm_colsum_kernel(const float* __restrict__ Z, float* __restrict__ out) {
    __shared__ __align__(16) float part[K2_WARPS][D];   // 32 KB: per-warp column partial sums

    const int lane = threadIdx.x & 31;
    const int w    = threadIdx.x >> 5;
    const int rowStart = blockIdx.x * K2_ROWS;

    float4 acc[V4_PER_LANE];                           // this lane's 32 column sums (registers)
#pragma unroll
    for (int q = 0; q < V4_PER_LANE; ++q) acc[q] = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int r = w; r < K2_ROWS; r += K2_WARPS) {
        const float4* zr = reinterpret_cast<const float4*>(Z + (size_t)(rowStart + r) * D);
        float4 v[V4_PER_LANE];
        float mx = 0.0f;
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {        // coalesced: lane, lane+32, ... float4 slots
            v[q] = zr[lane + 32 * q];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[q].x), fabsf(v[q].y)),
                                 fmaxf(fabsf(v[q].z), fabsf(v[q].w))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)          // warp max, no shared memory
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        const float inv = 1.0f / fmaxf(mx, 1e-12f);     // same 1e-12 floor as the naive code
#pragma unroll
        for (int q = 0; q < V4_PER_LANE; ++q) {
            acc[q].x += v[q].x * inv;
            acc[q].y += v[q].y * inv;
            acc[q].z += v[q].z * inv;
            acc[q].w += v[q].w * inv;
        }
    }

#pragma unroll
    for (int q = 0; q < V4_PER_LANE; ++q)
        *reinterpret_cast<float4*>(&part[w][(lane + 32 * q) * 4]) = acc[q];
    __syncthreads();

    // Combine the 8 warps, then ONE atomicAdd per column per block.
    for (int c = threadIdx.x; c < D; c += K2_THREADS) {
        float s = 0.0f;
#pragma unroll
        for (int ww = 0; ww < K2_WARPS; ++ww) s += part[ww][c];
        atomicAdd(&out[c], s);
    }
}

// ---------------------------------------------------------------------------
// run(): called by the harness. Writes everything it needs every call.
// ---------------------------------------------------------------------------
void run(const Inputs& in, float* out, float* ws) {
    float* Z = ws;                                        // N x D (fully overwritten by kernel 1)

    cudaMemsetAsync(out, 0, D * sizeof(float));           // out starts as garbage
    matmul_gate_kernel<<<dim3(D / BN, N / BM), K1_THREADS>>>(in.X, in.W, in.b, Z);
    rownorm_colsum_kernel<<<N / K2_ROWS, K2_THREADS>>>(Z, out);
}

int main() { return harness_main(run); }

// ===========================================================================
// v4_doublebuf.cu -- P3 double buffering (Version A, register-based)
// Based on v1_base.cu, double-buffered shared memory tile pipeline
// Works on T4 (no cp.async; cp.async is Ampere-only optional version B)
// Deliver: v1 + double buffering, PASS + timed
// ===========================================================================
#include "judge.cuh"

// ---- Kernel 1: matmul + gate, DOUBLE BUFFERED shared memory ---------------
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int K1_THREADS = (BM / TM) * (BN / TN);
constexpr int AS_LD = BM + 4;

static_assert(N % BM == 0 && D % BN == 0 && D % BK == 0, "tile sizes must divide the problem");
static_assert(BM * BK == 4 * K1_THREADS && BK * BN == 4 * K1_THREADS, "one float4 per thread per tile");

__global__ void __launch_bounds__(K1_THREADS, 2)
matmul_gate_kernel(const float* __restrict X, const float* __restrict W,
                   const float* __restrict b, float* __restrict Z) {
    // two shared buffers for double buffering: buf 0 and buf 1
    __shared__ __align__(16) float As[2][BK][AS_LD];
    __shared__ __align__(16) float Bs[2][BK][BN];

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

    // load the very first tile into buffer 0
    float4 a_next = *(reinterpret_cast<const float4*>(Xp));
    float4 b_next = *(reinterpret_cast<const float4*>(Wp));

    int buf = 0;
    // write first tile to buffer[0]
    As[buf][a_k4 + 0][a_row] = a_next.x;
    As[buf][a_k4 + 1][a_row] = a_next.y;
    As[buf][a_k4 + 2][a_row] = a_next.z;
    As[buf][a_k4 + 3][a_row] = a_next.w;
    *(reinterpret_cast<float4*>(&Bs[buf][b_k][b_c4])) = b_next;
    __syncthreads();

    for (int k0 = 0; k0 < D; k0 += BK) {
        int compute_buf = buf;
        int prefetch_buf = buf ^ 1; // flip buffer

        // prefetch the next tile into prefetch_buf if not at end
        if (k0 + BK < D) {
            a_next = *(reinterpret_cast<const float4*>(Xp + k0 + BK));
            b_next = *(reinterpret_cast<const float4*>(Wp + (size_t)(k0 + BK) * D));

            As[prefetch_buf][a_k4 + 0][a_row] = a_next.x;
            As[prefetch_buf][a_k4 + 1][a_row] = a_next.y;
            As[prefetch_buf][a_k4 + 2][a_row] = a_next.z;
            As[prefetch_buf][a_k4 + 3][a_row] = a_next.w;
            *(reinterpret_cast<float4*>(&Bs[prefetch_buf][b_k][b_c4])) = b_next;
        }
        __syncthreads(); // prefetch buffer ready before compute uses it

        // compute on compute_buf
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 a0 = *(reinterpret_cast<const float4*>(&As[compute_buf][k][ty * 4]));
            const float4 a1 = *(reinterpret_cast<const float4*>(&As[compute_buf][k][64 + ty * 4]));
            const float4 b0 = *(reinterpret_cast<const float4*>(&Bs[compute_buf][k][tx * 4]));
            const float4 b1 = *(reinterpret_cast<const float4*>(&Bs[compute_buf][k][64 + tx * 4]));
            const float ar[TM] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float br[TN] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(ar[i], br[j], acc[i][j]);
        }
        __syncthreads();

        buf = prefetch_buf;
    }

    // Epilogue gate, unchanged from v1
    float bias[TN];
    #pragma unroll
    for (int g = 0; g < 2; ++g)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            bias[g * 4 + j] = b[col0 + g * 64 + tx * 4 + j];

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
            *(reinterpret_cast<float4*>(&Z[(size_t)row * D + col0 + g * 64 + tx * 4])) =
                make_float4(z[0], z[1], z[2], z[3]);
        }
    }
}

// ---- Kernel 2: unchanged -----------------------------------------------
constexpr int K2_WARPS    = 8;
constexpr int K2_THREADS  = K2_WARPS * 32;
constexpr int K2_ROWS     = 64;
constexpr int K2_BLOCKS   = N / K2_ROWS;
constexpr int V4_PER_LANE = D / 4 / 32;

static_assert(N % K2_ROWS == 0 && D % 128 == 0, "kernel 2 assumes fixed shape");
static_assert((size_t)ND + (size_t)K2_BLOCKS * D <= WS_ELEMS, "workspace too small");

__global__ void __launch_bounds__(K2_THREADS)
rownorm_partial_kernel(const float* __restrict Z, float* __restrict partial) {
    __shared__ __align__(16) float part[K2_WARPS][D];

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
        for (int q = 0; q < V4_PER_LANE; ++q) {
            v[q] = zr[lane + 32 * q];
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[q].x), fabsf(v[q].y)),
                                 fmaxf(fabsf(v[q].z), fabsf(v[q].w))));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        const float inv = 1.0f / fmaxf(mx, 1e-12f);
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
        *(reinterpret_cast<float4*>(&part[w][(lane + 32 * q) * 4])) = acc[q];
    __syncthreads();

    for (int c = threadIdx.x; c < D; c += K2_THREADS) {
        float s = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < K2_WARPS; ++ww) s += part[ww][c];
        partial[(size_t)blockIdx.x * D + c] = s;
    }
}

// ---- Kernel 3: unchanged -----------------------------------------------
__global__ void finish_columns_kernel(const float* __restrict partial, float* __restrict out) {
    __shared__ float sums[8][32];
    const int lane = threadIdx.x;
    const int w    = threadIdx.y;
    const int col  = blockIdx.x * 32 + lane;
    float s = 0.0f;
    for (int p = w; p < K2_BLOCKS; p += 8) s += partial[(size_t)p * D + col];
    sums[w][lane] = s;
    __syncthreads();
    if (w == 0) {
        float t = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) t += sums[i][lane];
        out[col] = t;
    }
}

// run(): unchanged
void run(const Inputs& in, float* out, float* ws) {
    float* Z       = ws;
    float* partial = ws + ND;

    matmul_gate_kernel<<<dim3(D / BN, N / BM), K1_THREADS>>>(in.X, in.W, in.b, Z);
    rownorm_partial_kernel<<<K2_BLOCKS, K2_THREADS>>>(Z, partial);
    finish_columns_kernel<<<D / 32, dim3(32, 8)>>>(partial, out);
}

// No int main() here! harness_main provides main

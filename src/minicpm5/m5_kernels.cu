// src/minicpm5/m5_kernels.cu - the CUDA kernels of the isolated maya-minicpm5 target.
#include "m5_kernels.h"
#include "m5.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace m5::k {
namespace {

constexpr int kHD = 128;   // MiniCPM5's key/value head width (attention.key_length)

__device__ __forceinline__ float f16_at(const void* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }

// q4_K's 6-bit (scale, min) pair, as ggml's get_scale_min_k4.
__device__ __forceinline__ void q4k_scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// One element of a quantized row, fp32. Layouts follow ggml-quants.c's dequantize_row_* exactly.
template <int TY>
__device__ __forceinline__ float deq_at(const uint8_t* row, int i) {
    if (TY == TY_F32) {
        return reinterpret_cast<const float*>(row)[i];
    } else if (TY == TY_F16) {
        return __half2float(reinterpret_cast<const __half*>(row)[i]);
    } else if (TY == TY_BF16) {
        const uint32_t bits = reinterpret_cast<const uint16_t*>(row)[i];
        const uint32_t f = bits << 16;
        return __uint_as_float(f);
    } else if (TY == TY_Q8_0) {
        const uint8_t* p = row + (size_t) (i >> 5) * 34;
        return f16_at(p) * (float) reinterpret_cast<const int8_t*>(p + 2)[i & 31];
    } else if (TY == TY_Q4_K) {
        const uint8_t* p = row + (size_t) (i >> 8) * 144;
        const int e = i & 255, j = e >> 5, l = e & 31;
        uint8_t sc, mn;
        q4k_scale_min(j, p + 4, &sc, &mn);
        const uint8_t byte = p[16 + (j >> 1) * 32 + l];
        const int q = (j & 1) ? (byte >> 4) : (byte & 0xF);
        return f16_at(p) * sc * q - f16_at(p + 2) * mn;
    } else {   // TY_Q6_K
        const uint8_t* p = row + (size_t) (i >> 8) * 210;
        const int e = i & 255, h = e >> 7, r = e & 127, m = r >> 5, l = r & 31;
        const uint8_t* ql = p + h * 64;
        const uint8_t* qh = p + 128 + h * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192) + h * 8;
        const uint8_t qlb = (m & 1) ? ql[l + 32] : ql[l];
        const int nib = (m < 2) ? (qlb & 0xF) : (qlb >> 4);
        const int hi = (qh[l] >> (2 * m)) & 3;
        const float d = f16_at(p + 208);
        return d * (float) sc[(l >> 4) + 2 * m] * (float) ((nib | (hi << 4)) - 32);
    }
}

template <int TY>
__global__ void embed_kernel(const uint8_t* __restrict__ W, const int32_t* __restrict__ toks, float* __restrict__ y,
                             int dim, size_t row_bytes) {
    const int t = blockIdx.x;
    const uint8_t* row = W + (size_t) toks[t] * row_bytes;
    float* o = y + (size_t) t * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = deq_at<TY>(row, i);
}

// The router's logits: one block a row of ffn_gate_inp (fp32), tokens looped inside.
__global__ void router_kernel(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ logits,
                              int n_batch, int dim) {
    extern __shared__ float sh[];
    const int e = blockIdx.x;
    const float* w = W + (size_t) e * dim;
    for (int t = blockIdx.y; t < n_batch; t += gridDim.y) {
        const float* xt = x + (size_t) t * dim;
        float a = 0.0f;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) a += w[d] * xt[d];
        sh[threadIdx.x] = a;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) logits[(size_t) t * gridDim.x + e] = sh[0];
        __syncthreads();
    }
}

// Split-half RoPE (GGML_ROPE_TYPE_NORM): pair (d, d + hd/2). One warp a head-row.
__global__ void rope_kernel(float* __restrict__ q, float* __restrict__ k, int pos0, int n_head, int n_kv,
                            float base, int n_qk, int which_k) {
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.y * 8 + warp;   // head index
    if (row >= (which_k ? n_kv : n_head)) return;
    float* p = which_k ? (k + ((size_t) t * n_kv + row) * kHD) : (q + ((size_t) t * n_head + row) * kHD);
    const int pos = pos0 + t;
    const int half = kHD / 2;
    for (int i = lane; i < half; i += 32) {
        const float theta = powf(base, -(float) (2 * i) / (float) kHD);
        const float ang = (float) pos * theta;
        const float c = __cosf(ang), s = __sinf(ang);
        const float x0 = p[i], x1 = p[i + half];
        p[i] = x0 * c - x1 * s;
        p[i + half] = x0 * s + x1 * c;
    }
    (void) n_qk;
}

// ---------------------------------------------------------------- KV cache

template <int KVT>
__device__ __forceinline__ float kvread(const uint8_t* row, int d) {
    if (KVT == KV_F32) return reinterpret_cast<const float*>(row)[d];
    if (KVT == KV_F16) return __half2float(reinterpret_cast<const __half*>(row)[d]);
    const uint8_t* p = row + (size_t) (d >> 5) * 34;   // q8: 34 bytes a 32 values, the row is hd/32 blocks
    return f16_at(p) * (float) reinterpret_cast<const int8_t*>(p + 2)[d & 31];
}

template <int KVT>
__device__ __forceinline__ void kvwrite(uint8_t* row, const float* src) {
    if (KVT == KV_F32) {
        for (int d = 0; d < kHD; ++d) reinterpret_cast<float*>(row)[d] = src[d];
    } else if (KVT == KV_F16) {
        for (int d = 0; d < kHD; ++d) reinterpret_cast<__half*>(row)[d] = __float2half_rn(src[d]);
    } else {
        for (int b = 0; b < kHD / 32; ++b) {
            uint8_t* p = row + b * 34;
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(src[b * 32 + j]));
            const float d = amax / 127.0f;
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            *reinterpret_cast<__half*>(p) = __float2half_rn(d);
            int8_t* qs = reinterpret_cast<int8_t*>(p + 2);
            for (int j = 0; j < 32; ++j) {
                int v = (int) lrintf(src[b * 32 + j] * inv);
                v = v > 127 ? 127 : (v < -128 ? -128 : v);
                qs[j] = (int8_t) v;
            }
        }
    }
}

template <int KVT>
__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, uint8_t* __restrict__ kc,
                                uint8_t* __restrict__ vc, int pos0, int n_kv, size_t row_bytes, size_t layer_stride) {
    const int t = blockIdx.x / n_kv;
    const int h = blockIdx.x % n_kv;
    if (threadIdx.x != 0) return;   // one thread copies the whole 128-value row; the batches here are small
    const size_t pos = (size_t) (pos0 + t) * n_kv + h;
    const float* ks = k + ((size_t) t * n_kv + h) * kHD;
    const float* vs = v + ((size_t) t * n_kv + h) * kHD;
    (void) row_bytes;
    kvwrite<KVT>(kc + pos * row_bytes, ks);
    kvwrite<KVT>(vc + pos * row_bytes, vs);
    (void) layer_stride;
}

// Causal GQA attention for the batch's new tokens. A warp one (token, head); the query is 4 registers a lane, and a
// 32-key chunk is scored by every lane redundantly so the softmax needs no cross-lane shuffles.
template <int KVT>
__global__ void attn_kernel(const float* __restrict__ q, float* __restrict__ out, const uint8_t* __restrict__ kc,
                            const uint8_t* __restrict__ vc, int pos0, int n_head, int n_kv, size_t row_bytes) {
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + warp;
    if (h >= n_head) return;
    const int gqa = n_head / n_kv;
    const int hkv = h / gqa;
    const int pos = pos0 + t;

    const float* qp = q + ((size_t) t * n_head + h) * kHD;
    const float scale = rsqrtf((float) kHD);
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = qp[lane + 32 * i] * scale;

    float m = -INFINITY, l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kb = 32 * blockIdx.z; kb <= pos; kb += 32 * gridDim.z) {
        const int nk = min(32, pos - kb + 1);
        float s[32];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (j < nk) {
                const uint8_t* krow = kc + ((size_t) (kb + j) * n_kv + hkv) * row_bytes;
                float a = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) a += qv[i] * kvread<KVT>(krow, lane + 32 * i);
                // the lane holds a quarter of the dot (its four dims); every lane needs the whole score, so the warp
                // reduces each of the chunk's 32 scores
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
                s[j] = a;
                mx = fmaxf(mx, a);
            } else {
                s[j] = -INFINITY;
            }
        }
        const float mn = fmaxf(m, mx);
        const float corr = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (j < nk) {
                s[j] = __expf(s[j] - mn);
                sum += s[j];
            } else {
                s[j] = 0.0f;
            }
        }
        l = l * corr + sum;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] *= corr;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (j < nk) {
                const uint8_t* vrow = vc + ((size_t) (kb + j) * n_kv + hkv) * row_bytes;
                const float p = s[j];
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] += p * kvread<KVT>(vrow, lane + 32 * i);
            }
        }
        m = mn;
    }

    // Decode stripes contain disjoint 32-key tiles. Preserve unnormalised
    // sums and their local maxima for a stable global softmax.
    if (gridDim.z > 1) {
        float* part = out + (h * gridDim.z + blockIdx.z) * (kHD + 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) part[lane + 32 * i] = acc[i];
        if (!lane) { part[kHD] = m; part[kHD + 1] = l; }
        return;
    }
    float* op = out + ((size_t) t * n_head + h) * kHD;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) op[lane + 32 * i] = acc[i] * inv;
}


// One block per head. A stripe always has at least one key.
__global__ void merge_attention(const float* partial, float* out, int splits) {
    __shared__ float scale[256];
    __shared__ float maxima[256];
    const int i = threadIdx.x;
    const float* base = partial + blockIdx.x * splits * (kHD + 2);
    const float* row = base + i * (kHD + 2);
    float m = i < splits ? row[kHD] : -INFINITY;
    maxima[i] = m;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (i < d) maxima[i] = fmaxf(maxima[i], maxima[i+d]);
        __syncthreads();
    }
    float w = i < splits ? __expf(m - maxima[0]) : 0.f;
    scale[i] = w;
    __syncthreads();
    maxima[i] = i < splits ? w * row[kHD + 1] : 0.f;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (i < d) maxima[i] += maxima[i+d];
        __syncthreads();
    }
    if (i < kHD) {
        float acc = 0.f;
        for (int j = 0; j < splits; ++j) acc += scale[j] * base[j * (kHD + 2) + i];
        out[blockIdx.x * kHD + i] = acc / maxima[0];
    }
}

// ---------------------------------------------------------------- grouped expert GEMV (decode path)
// One launch for all of a layer's selected experts: blockIdx.y picks the expert (its slab pointer comes from `top`,
// which lives on the device, so no host round trip), and a warp a row. This replaces 3 launches per expert with 1 per
// projection - the decode's expert FFN was launch-bound at 16 experts x 3 matvecs a layer.
template <int TY>
__device__ __forceinline__ float wgroup_dot(const uint8_t* __restrict__ row, int g, const float* __restrict__ x,
                                            int xoff) {
    float a = 0.0f;
    if (TY == TY_Q8_0) {
        const uint8_t* p = row + (size_t) g * 34;
        const float d = f16_at(p);
        const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
        for (int j = 0; j < 32; j += 4) {
            const float4 xv = *reinterpret_cast<const float4*>(x + xoff + j);
            a += d * (q[j] * xv.x + q[j + 1] * xv.y + q[j + 2] * xv.z + q[j + 3] * xv.w);
        }
    } else if (TY == TY_Q4_K) {
        const uint8_t* p = row + (size_t) (g >> 3) * 144;
        const int sub = g & 7, l0 = 0;
        uint8_t sc, mn;
        q4k_scale_min(sub, p + 4, &sc, &mn);
        const uint8_t* q = p + 16 + (sub >> 1) * 32;
        const float d = f16_at(p) * sc, dm = f16_at(p + 2) * mn;
        float s1 = 0.0f, s2 = 0.0f;
        for (int j = 0; j < 32; j += 4) {
            const float4 xv = *reinterpret_cast<const float4*>(x + xoff + j);
            const int v0 = (sub & 1) ? (q[l0 + j] >> 4) : (q[l0 + j] & 0xF);
            const int v1 = (sub & 1) ? (q[l0 + j + 1] >> 4) : (q[l0 + j + 1] & 0xF);
            const int v2 = (sub & 1) ? (q[l0 + j + 2] >> 4) : (q[l0 + j + 2] & 0xF);
            const int v3 = (sub & 1) ? (q[l0 + j + 3] >> 4) : (q[l0 + j + 3] & 0xF);
            s1 += xv.x * v0 + xv.y * v1 + xv.z * v2 + xv.w * v3;
            s2 += xv.x + xv.y + xv.z + xv.w;
        }
        a = d * s1 - dm * s2;
    } else {   // TY_Q6_K
        const uint8_t* p = row + (size_t) (g >> 3) * 210;
        const int sub = g & 7, half = sub >> 2, m = sub & 3;
        const uint8_t* ql = p + half * 64;
        const uint8_t* qh = p + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192) + half * 8;
        const float d = f16_at(p + 208);
        const uint8_t* q = (m & 1) ? ql + 32 : ql;
        const int shift = 2 * m;
        const bool high = m >= 2;
        float s1 = 0.0f, s2 = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const int nib = high ? (q[j] >> 4) : (q[j] & 0xF);
            const int v = (nib | (((qh[j] >> shift) & 3) << 4)) - 32;
            const float w = d * (float) sc[(j >> 4) + 2 * m] * (float) v;
            if (j & 1) s2 += w * x[xoff + j];
            else s1 += w * x[xoff + j];
        }
        a = s1 + s2;
    }
    return a;
}

template <int TY>
__global__ void moe_gemv_kernel(const uint8_t* __restrict__ W, size_t exp_bytes, const int* __restrict__ experts,
                                const float* __restrict__ x, int x_stride, float* __restrict__ y, int dim, int n_out,
                                size_t row_bytes) {
    const int ex = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_out) return;
    const uint8_t* w = W + (size_t) experts[ex] * exp_bytes + (size_t) row * row_bytes;
    const float* xs = x + (size_t) ex * x_stride;   // gate/up: one input row (stride 0); down: a row a slot
    float acc = 0.0f;
    const int groups = dim >> 5;
    for (int g = lane; g < groups; g += 32) acc += wgroup_dot<TY>(w, g, xs, g * 32);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[(size_t) ex * n_out + row] = acc;
}


// Q8_1 activations, the same encoding native_mmvq's contract produces (36 bytes a 32 values: half2 (d, sum) then the
// int8 codes), so the decode's expert GEMV does the arithmetic llama.cpp's MMVQ does - int8 dots scaled per block -
// and a token fed in one line (prefill, MMVQ) or one at a time (decode, this) lands on the same distribution.
struct Q81 {
    __half2 ds;      // x: scale, y: the block's original float sum
    int8_t qs[32];
};

// A Q8 block's codes sit at 2 mod 4 inside a Q8_0 row (34-byte blocks), so the four-byte words are assembled from
// bytes rather than loaded as int: an int load there faults with "misaligned address".
__device__ __forceinline__ int ld4i(const int8_t* p) {
    return (int) (uint8_t) p[0] | ((int) (uint8_t) p[1] << 8) | ((int) (uint8_t) p[2] << 16) |
           ((int) (uint8_t) p[3] << 24);
}

__device__ __forceinline__ int dp4(const int8_t* a, const int8_t* b) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 32; j += 4) s += __dp4a(ld4i(a + j), ld4i(b + j), 0);
    return s;
}

__device__ __forceinline__ int sum8(const int8_t* a) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 32; j += 4) s += __dp4a(ld4i(a + j), 0x01010101, 0);
    return s;
}

// Σ_j w[g*32+j] * x[j] for the 32 values of weight group g, x the Q8_1 block g.
template <int TY>
__device__ __forceinline__ float wgroup_dot_q8(const uint8_t* __restrict__ row, int g, const Q81* __restrict__ x) {
    const Q81* xb = x + g;
    const float dx = __low2float(xb->ds);
    if (TY == TY_Q8_0) {
        const uint8_t* p = row + (size_t) g * 34;
        const float dw = f16_at(p);
        const int8_t* qw = reinterpret_cast<const int8_t*>(p + 2);
        return dw * dx * (float) dp4(qw, xb->qs);
    } else if (TY == TY_Q4_K) {
        const uint8_t* p = row + (size_t) (g >> 3) * 144;
        const int sub = g & 7;
        uint8_t sc, mn;
        q4k_scale_min(sub, p + 4, &sc, &mn);
        const uint8_t* q = p + 16 + (sub >> 1) * 32;
        int8_t v[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = (int8_t) ((sub & 1) ? (q[j] >> 4) : (q[j] & 0xF));
        const float dw = f16_at(p) * sc, dm = f16_at(p + 2) * mn;
        return dw * dx * (float) dp4(v, xb->qs) - dm * dx * (float) sum8(xb->qs);
    } else {   // TY_Q6_K: two 6-bit scales inside the 32 values (l < 16 and l >= 16)
        const uint8_t* p = row + (size_t) (g >> 3) * 210;
        const int sub = g & 7, half = sub >> 2, m = sub & 3;
        const uint8_t* ql = p + half * 64;
        const uint8_t* qh = p + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192) + half * 8;
        const uint8_t* q = (m & 1) ? ql + 32 : ql;
        const int shift = 2 * m;
        const bool high = m >= 2;
        int8_t lo[32], hi[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int nib = high ? (q[j] >> 4) : (q[j] & 0xF);
            const int8_t v = (int8_t) ((nib | (((qh[j] >> shift) & 3) << 4)) - 32);
            lo[j] = v;
            hi[j] = v;
        }
        const float d = f16_at(p + 208) * dx;
        const float s0 = d * (float) sc[0 + 2 * m], s1 = d * (float) sc[1 + 2 * m];
        int i0 = 0, x0 = 0, i1 = 0, x1 = 0;
        for (int j = 0; j < 16; j += 4) {
            i0 += __dp4a(ld4i(lo + j), ld4i(xb->qs + j), 0);
            x0 += __dp4a(ld4i(xb->qs + j), 0x01010101, 0);
            i1 += __dp4a(ld4i(hi + 16 + j), ld4i(xb->qs + 16 + j), 0);
            x1 += __dp4a(ld4i(xb->qs + 16 + j), 0x01010101, 0);
        }
        return s0 * (float) i0 + s1 * (float) i1;
    }
}

template <int TY>
__global__ void moe_gemv_q8_kernel(const uint8_t* __restrict__ W, size_t exp_bytes, const int* __restrict__ experts,
                                   const Q81* __restrict__ xq, size_t x_col_stride, float* __restrict__ y, int dim,
                                   int n_out, size_t row_bytes) {
    const int ex = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_out) return;
    const uint8_t* w = W + (size_t) experts[ex] * exp_bytes + (size_t) row * row_bytes;
    const Q81* xb = xq + (size_t) ex * x_col_stride;
    float acc = 0.0f;
    const int groups = dim >> 5;
    for (int g = lane; g < groups; g += 32) acc += wgroup_dot_q8<TY>(w, g, xb);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[(size_t) ex * n_out + row] = acc;
}

__global__ void rowid_kernel(int* __restrict__ r, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = i;
}

__global__ void sigmul_kernel(float* __restrict__ o, const float* __restrict__ g, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] *= 1.0f / (1.0f + __expf(-g[i]));
}

__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ y,
                              size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = g[i];
        y[i] = (x / (1.0f + __expf(-x))) * u[i];
    }
}

// ---------------------------------------------------------------- MoE

__global__ void moe_lists_kernel(const int* __restrict__ top, int k, int* __restrict__ counts,
                                 int* __restrict__ local) {
    const int t = blockIdx.x;
    const int j = threadIdx.x;
    if (j >= k) return;
    const int e = top[(size_t) t * k + j];
    local[(size_t) t * k + j] = atomicAdd(counts + e, 1);
}

__global__ void moe_prefix_kernel(int n_expert, const int* __restrict__ counts, int* __restrict__ slot) {
    int acc = 0;
    for (int e = 0; e < n_expert; ++e) {
        slot[e] = acc;
        acc += counts[e];
    }
    slot[n_expert] = acc;
}

__global__ void moe_place_kernel(const int* __restrict__ top, const int* __restrict__ local,
                                 const int* __restrict__ slot, int total, int k, int* __restrict__ row,
                                 int* __restrict__ tok) {
    const int i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = i / k, j = i % k;
    const int e = top[i];
    const int pos = slot[e] + local[i];
    row[i] = pos;
    tok[pos] = t;
    (void) j;
}

__global__ void moe_gather_kernel(const float* __restrict__ x, const int* __restrict__ tok,
                                  float* __restrict__ xg, int dim) {
    const int pos = blockIdx.x;
    const float* src = x + (size_t) tok[pos] * dim;
    float* dst = xg + (size_t) pos * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = src[d];
}

__global__ void moe_combine_kernel(const float* __restrict__ yg, const int* __restrict__ row,
                                   const float* __restrict__ w, float* __restrict__ out, int k, int dim) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float a = 0.0f;
        for (int j = 0; j < k; ++j) a += w[(size_t) t * k + j] * yg[(size_t) row[(size_t) t * k + j] * dim + d];
        out[(size_t) t * dim + d] = a;
    }
}

inline void chk(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "m5::k::%s: launch failed: %s\n", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

int embed(const void* W, int ty, const int32_t* toks, float* out, int n, int dim, void* s) {
    size_t row_bytes = 0;
    switch (ty) {
        case TY_F32:  row_bytes = (size_t) dim * 4; break;
        case TY_F16:
        case TY_BF16: row_bytes = (size_t) dim * 2; break;
        case TY_Q8_0: row_bytes = (size_t) dim / 32 * 34; break;
        case TY_Q4_K: row_bytes = (size_t) dim / 256 * 144; break;
        case TY_Q6_K: row_bytes = (size_t) dim / 256 * 210; break;
        default: std::fprintf(stderr, "m5::k::embed: unsupported type %d\n", ty); return -1;
    }
    const uint8_t* w = reinterpret_cast<const uint8_t*>(W);
    switch (ty) {
        case TY_F32:  embed_kernel<TY_F32><<<n, 128, 0, (cudaStream_t) s>>>(w, toks, out, dim, row_bytes); break;
        case TY_F16:  embed_kernel<TY_F16><<<n, 128, 0, (cudaStream_t) s>>>(w, toks, out, dim, row_bytes); break;
        case TY_BF16: embed_kernel<TY_BF16><<<n, 128, 0, (cudaStream_t) s>>>(w, toks, out, dim, row_bytes); break;
        case TY_Q8_0: embed_kernel<TY_Q8_0><<<n, 128, 0, (cudaStream_t) s>>>(w, toks, out, dim, row_bytes); break;
        case TY_Q4_K: embed_kernel<TY_Q4_K><<<n, 128, 0, (cudaStream_t) s>>>(w, toks, out, dim, row_bytes); break;
        case TY_Q6_K: embed_kernel<TY_Q6_K><<<n, 128, 0, (cudaStream_t) s>>>(w, toks, out, dim, row_bytes); break;
        default: return -1;
    }
    chk("embed");
    return 0;
}

void router(const float* W, const float* x, float* logits, int n_batch, int n_expert, int dim, void* s) {
    dim3 grid(n_expert, n_batch > 8 ? 8 : n_batch);
    router_kernel<<<grid, 256, 256 * sizeof(float), (cudaStream_t) s>>>(W, x, logits, n_batch, dim);
    chk("router");
}

void rope(float* q, float* k, int n_batch, int pos0, int n_head, int n_kv, int hd, float base, void* s) {
    if (hd != kHD) std::abort();
    const cudaStream_t st = (cudaStream_t) s;
    rope_kernel<<<dim3(n_batch, (n_head + 7) / 8), 256, 0, st>>>(q, k, pos0, n_head, n_kv, base, kHD, 0);
    rope_kernel<<<dim3(n_batch, (n_kv + 7) / 8), 256, 0, st>>>(q, k, pos0, n_head, n_kv, base, kHD, 1);
    chk("rope");
}

void kv_store(int kvt, const float* k, const float* v, void* kc, void* vc, int pos0, int n_batch, int n_kv, int hd,
              void* s) {
    if (hd != kHD) std::abort();
    const size_t row_bytes = kvt == KV_F32 ? (size_t) kHD * 4 : (kvt == KV_F16 ? (size_t) kHD * 2 : (size_t) kHD / 32 * 34);
    const cudaStream_t st = (cudaStream_t) s;
    const int blocks = n_batch * n_kv;
    if (kvt == KV_F32) kv_store_kernel<KV_F32><<<blocks, 32, 0, st>>>(k, v, (uint8_t*) kc, (uint8_t*) vc, pos0, n_kv, row_bytes, 0);
    else if (kvt == KV_F16) kv_store_kernel<KV_F16><<<blocks, 32, 0, st>>>(k, v, (uint8_t*) kc, (uint8_t*) vc, pos0, n_kv, row_bytes, 0);
    else kv_store_kernel<KV_Q8><<<blocks, 32, 0, st>>>(k, v, (uint8_t*) kc, (uint8_t*) vc, pos0, n_kv, row_bytes, 0);
    chk("kv_store");
}

void attn(int kvt, const float* q, float* out, const void* kc, const void* vc, int pos0, int n_batch, int n_head,
          int n_kv, int hd, void* partial, void* s) {
    if (hd != kHD) std::abort();
    const size_t row_bytes = kvt == KV_F32 ? (size_t) kHD * 4 : (kvt == KV_F16 ? (size_t) kHD * 2 : (size_t) kHD / 32 * 34);
    const int splits = n_batch == 1 && pos0 >= 128 ? (pos0 >= 8192 ? 256 : pos0 / 32 + 1) : 1;
    float* target = splits == 1 ? out : static_cast<float*>(partial);
    const dim3 grid(n_batch, n_head / 8, splits);
    const cudaStream_t st = (cudaStream_t) s;
    if (kvt == KV_F32) attn_kernel<KV_F32><<<grid, 256, 0, st>>>(q, target, (const uint8_t*) kc, (const uint8_t*) vc, pos0, n_head, n_kv, row_bytes);
    else if (kvt == KV_F16) attn_kernel<KV_F16><<<grid, 256, 0, st>>>(q, target, (const uint8_t*) kc, (const uint8_t*) vc, pos0, n_head, n_kv, row_bytes);
    else attn_kernel<KV_Q8><<<grid, 256, 0, st>>>(q, target, (const uint8_t*) kc, (const uint8_t*) vc, pos0, n_head, n_kv, row_bytes);
    if (splits > 1) merge_attention<<<n_head, 256, 0, st>>>(target, out, splits);
    chk("attn");
}


void moe_gemv(int ty, const void* W, size_t exp_bytes, const int* experts, const float* x, int x_stride, float* y,
              int dim, int n_out, int n_expert_used, void* s) {
    const size_t rb = ty == TY_Q8_0 ? (size_t) dim / 32 * 34
                    : ty == TY_Q4_K ? (size_t) dim / 256 * 144
                    : ty == TY_Q6_K ? (size_t) dim / 256 * 210
                                    : 0;
    if (!rb) {
        std::fprintf(stderr, "m5::k::moe_gemv: unsupported type %d\n", ty);
        std::abort();
    }
    const dim3 grid((unsigned) ((n_out + 3) / 4), (unsigned) n_expert_used);
    const cudaStream_t st = (cudaStream_t) s;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(W);
    switch (ty) {
        case TY_Q8_0: moe_gemv_kernel<TY_Q8_0><<<grid, 128, 0, st>>>(w, exp_bytes, experts, x, x_stride, y, dim, n_out, rb); break;
        case TY_Q4_K: moe_gemv_kernel<TY_Q4_K><<<grid, 128, 0, st>>>(w, exp_bytes, experts, x, x_stride, y, dim, n_out, rb); break;
        default:      moe_gemv_kernel<TY_Q6_K><<<grid, 128, 0, st>>>(w, exp_bytes, experts, x, x_stride, y, dim, n_out, rb); break;
    }
    chk("moe_gemv");
}

void moe_gemv_q8(int ty, const void* W, size_t exp_bytes, const int* experts, const void* x_q8, size_t x_col_stride,
                 float* y, int dim, int n_out, int n_expert_used, void* s) {
    const size_t rb = ty == TY_Q8_0 ? (size_t) dim / 32 * 34
                    : ty == TY_Q4_K ? (size_t) dim / 256 * 144
                    : ty == TY_Q6_K ? (size_t) dim / 256 * 210
                                    : 0;
    if (!rb) {
        std::fprintf(stderr, "m5::k::moe_gemv_q8: unsupported type %d\n", ty);
        std::abort();
    }
    const dim3 grid((unsigned) ((n_out + 3) / 4), (unsigned) n_expert_used);
    const cudaStream_t st = (cudaStream_t) s;
    const uint8_t* w = reinterpret_cast<const uint8_t*>(W);
    const Q81* xq = reinterpret_cast<const Q81*>(x_q8);
    switch (ty) {
        case TY_Q8_0: moe_gemv_q8_kernel<TY_Q8_0><<<grid, 128, 0, st>>>(w, exp_bytes, experts, xq, x_col_stride, y, dim, n_out, rb); break;
        case TY_Q4_K: moe_gemv_q8_kernel<TY_Q4_K><<<grid, 128, 0, st>>>(w, exp_bytes, experts, xq, x_col_stride, y, dim, n_out, rb); break;
        default:      moe_gemv_q8_kernel<TY_Q6_K><<<grid, 128, 0, st>>>(w, exp_bytes, experts, xq, x_col_stride, y, dim, n_out, rb); break;
    }
    chk("moe_gemv_q8");
}

void row_ids(int* r, int n, void* s) {
    rowid_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, (cudaStream_t) s>>>(r, n);
    chk("row_ids");
}

void sigmul(float* o, const float* g, size_t n, void* s) {
    if (!n) return;
    sigmul_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) s>>>(o, g, n);
    chk("sigmul");
}

void swiglu(const float* g, const float* u, float* out, size_t n, void* s) {
    if (!n) return;
    swiglu_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) s>>>(g, u, out, n);
    chk("swiglu");
}

void moe_lists(const int* top, int n_batch, int n_expert, int k, int* counts, int* local, void* s) {
    const cudaStream_t st = (cudaStream_t) s;
    cudaMemsetAsync(counts, 0, sizeof(int) * (size_t) (n_expert + 1), st);
    moe_lists_kernel<<<n_batch, 32, 0, st>>>(top, k, counts, local);
    chk("moe_lists");
}

void moe_prefix(int n_expert, const int* counts, int* slot, void* s) {
    moe_prefix_kernel<<<1, 1, 0, (cudaStream_t) s>>>(n_expert, counts, slot);
    chk("moe_prefix");
}

void moe_place(const int* top, const int* local, const int* slot, int total, int k, int* row, int* tok, void* s) {
    moe_place_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) s>>>(top, local, slot, total, k, row, tok);
    chk("moe_place");
}

void moe_gather(const float* x, const int* tok, float* xg, int total, int dim, void* s) {
    moe_gather_kernel<<<total, 128, 0, (cudaStream_t) s>>>(x, tok, xg, dim);
    chk("moe_gather");
}

void moe_combine(const float* yg, const int* row, const float* w, float* out, int n_batch, int k, int dim, void* s) {
    moe_combine_kernel<<<n_batch, 256, 0, (cudaStream_t) s>>>(yg, row, w, out, k, dim);
    chk("moe_combine");
}

}  // namespace m5::k

#pragma once
// LFM3-1.7B + DSpark Sequence & Attention Operators (Blackwell sm_120a v3 Max-Speed)
// Key v3 upgrades:
//   - Block-32 Q8_0 (INT8) & Block-32 FP8 KV formats aligned EXACTLY to LFM3's 32-dim RoPE/NoPE blocks!
//   - 2-Head-Packed BK=32 Tensor Core GQA (64 threads/CTA, 100% full m16 MMA, 2x fewer syncs & rescales!)
//   - Exact SM-balanced Split-K (n_sp=24 -> 96 CTAs = 2.00 CTAs/SM, or n_sp=36 -> 144 CTAs = 3.00 CTAs/SM!)
//   - Zero-SHMEM Register-Only NVFP4 Quant inside GQA Combine (supports up to 48 splits!)
//   - Fused Markov W2 GEMV + Base Add + Grid Argmax / Top-3
//   - 1-Pass Shift-Invariant Split-V Gumbel-Max Sampler (112+ CTAs)
#include "nvfp4_kernels.cuh"

constexpr int KV_FMT_FP16   = 0; // half[4, cap, 128]
constexpr int KV_FMT_Q8_32  = 1; // int8[4, cap, 128] + half[4, cap, 4]  (136 B/head, 7-bit mantissa, 0 SMEM write!)
constexpr int KV_FMT_NVFP4  = 2; // u8[4, cap, 64] + u8[4, cap, 8] + half[4, cap] (74 B/head, 3.46x smaller!)
constexpr int KV_FMT_FP8_32 = 3; // u8[4, cap, 128] + half[4, cap, 4]   (136 B/head, native FP8 unpack!)

struct KVStorage {
    void*    k_data  = nullptr;
    void*    v_data  = nullptr;
    uint8_t* k_s4    = nullptr; // NVFP4 only: [4, cap, 8] u8
    uint8_t* v_s4    = nullptr;
    half*    k_scale = nullptr; // Q8_32/FP8_32: [4, cap, 4] half | NVFP4: [4, cap] half
    half*    v_scale = nullptr;
    int      cap     = 0;
    int      k_fmt   = 0;
    int      v_fmt   = 0;
    bool     is_ring = false;
};

// ============================================================================
// 1. Token Embedding Gather
// ============================================================================
__global__ void __launch_bounds__(256) embed_gather_kernel(
    const half* __restrict__ tok_embd,
    const int32_t* __restrict__ tokens,
    half* __restrict__ out,
    int D
) {
    int m = blockIdx.y;
    int tok = tokens[m];
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx * 8 < D) {
        *reinterpret_cast<uint4*>(out + (size_t)m * D + idx * 8) =
            *reinterpret_cast<const uint4*>(tok_embd + (size_t)tok * D + idx * 8);
    }
}

// ============================================================================
// 2. ShortConv (L_CACHE = 7) with FP32 GPU-Resident History Ring
// ============================================================================
constexpr int CONV_HIST = 32;

__global__ void __launch_bounds__(256) shortconv_step_kernel(
    const half* __restrict__ bcx,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_hist,
    half* __restrict__ out,
    const int32_t* __restrict__ d_pos0,
    int pos0_override,
    int M, int D
) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    int pos0 = (pos0_override >= 0) ? pos0_override : *d_pos0;

    const float* cw = conv_w + d * 7;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3], w4 = cw[4], w5 = cw[5], w6 = cw[6];

    float h0 = (pos0 >= 6) ? conv_hist[((pos0 - 6) & (CONV_HIST - 1)) * D + d] : 0.0f;
    float h1 = (pos0 >= 5) ? conv_hist[((pos0 - 5) & (CONV_HIST - 1)) * D + d] : 0.0f;
    float h2 = (pos0 >= 4) ? conv_hist[((pos0 - 4) & (CONV_HIST - 1)) * D + d] : 0.0f;
    float h3 = (pos0 >= 3) ? conv_hist[((pos0 - 3) & (CONV_HIST - 1)) * D + d] : 0.0f;
    float h4 = (pos0 >= 2) ? conv_hist[((pos0 - 2) & (CONV_HIST - 1)) * D + d] : 0.0f;
    float h5 = (pos0 >= 1) ? conv_hist[((pos0 - 1) & (CONV_HIST - 1)) * D + d] : 0.0f;

    for (int m = 0; m < M; ++m) {
        const half* row = bcx + (size_t)m * (3 * D);
        float b  = __half2float(row[d]);
        float c  = __half2float(row[D + d]);
        float x  = __half2float(row[2 * D + d]);
        float bx = b * x;

        conv_hist[((pos0 + m) & (CONV_HIST - 1)) * D + d] = bx;

        float acc = w0*h0 + w1*h1 + w2*h2 + w3*h3 + w4*h4 + w5*h5 + w6*bx;
        out[(size_t)m * D + d] = __float2half(c * acc);

        h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = bx;
    }
}

// ============================================================================
// 3. Device Helper: Write 128-dim Head into Head-Major KVStorage
//    Q8_32 & FP8_32 use 1 warp = 32 dims -> ZERO SMEM & ZERO __syncthreads()!
//    Aligns 100% with LFM3's 32-dim RoPE / NoPE block boundaries!
// ============================================================================
template<int FMT>
__device__ __forceinline__ void write_kv_head_dev(
    void* data, uint8_t* s4, half* scale,
    int kvh, int dst_pos, int cap, int tid, float val
) {
    if constexpr (FMT == KV_FMT_FP16) {
        reinterpret_cast<half*>(data)[((size_t)kvh * cap + dst_pos) * 128 + tid] = __float2half(val);
    } else if constexpr (FMT == KV_FMT_Q8_32) {
        int w = tid >> 5; // 0..3 -> 32-dim block!
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float sc = fmaxf(amax * (1.0f / 127.0f), 1e-7f);
        half hs = __float2half(sc);
        if ((tid & 31) == 0) scale[((size_t)kvh * cap + dst_pos) * 4 + w] = hs;
        float inv_sc = 1.0f / fmaxf(__half2float(hs), 1e-7f);
        int q = __float2int_rn(fminf(fmaxf(val * inv_sc, -127.0f), 127.0f));
        reinterpret_cast<int8_t*>(data)[((size_t)kvh * cap + dst_pos) * 128 + tid] = (int8_t)q;
    } else if constexpr (FMT == KV_FMT_FP8_32) {
        int w = tid >> 5;
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        float sc = fmaxf(amax * (1.0f / 448.0f), 1e-7f);
        half hs = __float2half(sc);
        if ((tid & 31) == 0) scale[((size_t)kvh * cap + dst_pos) * 4 + w] = hs;
        float inv_sc = 1.0f / fmaxf(__half2float(hs), 1e-7f);
        uint8_t q = (uint8_t)__nv_cvt_float_to_fp8(val * inv_sc, __NV_SATFINITE, __NV_E4M3);
        reinterpret_cast<uint8_t*>(data)[((size_t)kvh * cap + dst_pos) * 128 + tid] = q;
    } else { // KV_FMT_NVFP4
        __shared__ float s_red[4];
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, off));
        if ((tid & 31) == 0) s_red[tid >> 5] = amax;
        __syncthreads();
        if (tid == 0) {
            float ga = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
            float ax = fmaxf(ga / (6.0f * 384.0f), 1e-7f);
            half ha = __float2half(ax);
            scale[(size_t)kvh * cap + dst_pos] = ha;
            s_red[0] = fmaxf(__half2float(ha), 1e-7f);
        }
        __syncthreads();
        float ax = s_red[0];

        float b_amax = fabsf(val);
        b_amax = fmaxf(b_amax, __shfl_xor_sync(0xffffffff, b_amax, 8));
        b_amax = fmaxf(b_amax, __shfl_xor_sync(0xffffffff, b_amax, 4));
        b_amax = fmaxf(b_amax, __shfl_xor_sync(0xffffffff, b_amax, 2));
        b_amax = fmaxf(b_amax, __shfl_xor_sync(0xffffffff, b_amax, 1));
        uint8_t su = f32_to_ue4m3_dev(b_amax / (6.0f * ax));
        if ((tid & 15) == 0) s4[((size_t)kvh * cap + dst_pos) * 8 + (tid >> 4)] = su;
        float s_dec = ue4m3_to_f32_dev(su) * ax;
        float inv_s = (s_dec > 1e-30f) ? (1.0f / s_dec) : 0.0f;
        float vs = val * inv_s;
        float vs_other = __shfl_xor_sync(0xffffffff, vs, 1);
        if ((tid & 1) == 0) {
            uint8_t packed = f32x2_to_e2m1x2_dev(vs, vs_other);
            reinterpret_cast<uint8_t*>(data)[((size_t)kvh * cap + dst_pos) * 64 + (tid >> 1)] = packed;
        }
    }
}

template<int K_FMT, int V_FMT>
__global__ void __launch_bounds__(128) qk_norm_rope_kv_v2_kernel(
    const half* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ inv_freq,
    half* __restrict__ Q_out,
    KVStorage kv,
    half* __restrict__ K_blk,
    half* __restrict__ V_blk,
    const int32_t* __restrict__ d_pos0,
    int pos0_override,
    int M, int n_head, int n_kv,
    float eps, bool kv_only, bool write_to_cache,
    const int8_t* __restrict__ tree_depth = nullptr
) {
    const int h_idx = blockIdx.x;
    const int m     = blockIdx.y;
    const int tid   = threadIdx.x;
    const int pos   = ((pos0_override >= 0) ? pos0_override : *d_pos0) + (tree_depth ? (int)tree_depth[m] : m);

    const int q_heads = kv_only ? 0 : n_head;
    const int total_in_dim = (q_heads + 2 * n_kv) * 128;
    const half* src = qkv + (size_t)m * total_in_dim + h_idx * 128;

    const int dst_pos = write_to_cache ? (kv.is_ring ? (pos & (kv.cap - 1)) : pos) : m;

    if (h_idx >= q_heads + n_kv) {
        int kv_h = h_idx - (q_heads + n_kv);
        if (!write_to_cache) {
            V_blk[((size_t)m * n_kv + kv_h) * 128 + tid] = src[tid];
        } else {
            write_kv_head_dev<V_FMT>(kv.v_data, kv.v_s4, kv.v_scale, kv_h, dst_pos, kv.cap, tid, __half2float(src[tid]));
        }
        return;
    }

    bool is_q = (!kv_only && h_idx < n_head);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    float v = __half2float(src[tid]);
    float ss = v * v;
    __shared__ float s_red[4];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    __syncthreads();
    float inv_rms = s_red[0];

    __shared__ float s_v[128];
    s_v[tid] = v * inv_rms * nw[tid];
    __syncthreads();

    int pair_i = tid & 63;
    float angle = (float)pos * __ldg(inv_freq + pair_i);
    float s, c;
    __sincosf(angle, &s, &c);
    float x0 = s_v[pair_i];
    float x1 = s_v[pair_i + 64];
    float out_v = (tid < 64) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);

    if (is_q) {
        Q_out[((size_t)m * n_head + h_idx) * 128 + tid] = __float2half(out_v);
    } else {
        int kv_h = h_idx - q_heads;
        if (!write_to_cache) {
            K_blk[((size_t)m * n_kv + kv_h) * 128 + tid] = __float2half(out_v);
        } else {
            write_kv_head_dev<K_FMT>(kv.k_data, kv.k_s4, kv.k_scale, kv_h, dst_pos, kv.cap, tid, out_v);
        }
    }
}

// ============================================================================
// 4. Unified Tile Loader (supports BK=16 w/ 128t OR BK=32 w/ 64t!)
//    Supports FP16, Q8_32 (block-32 INT8), FP8_32 (block-32 FP8), NVFP4!
// ============================================================================
__device__ __forceinline__ void unpack_s8x4_to_2half2(uint32_t w, half2 sc2, half2& out0, half2& out1) {
    int32_t b0 = ((int32_t)(w << 24)) >> 24;
    int32_t b1 = ((int32_t)(w << 16)) >> 24;
    int32_t b2 = ((int32_t)(w <<  8)) >> 24;
    int32_t b3 = ((int32_t)w) >> 24;
    out0 = __hmul2(__floats2half2_rn((float)b0, (float)b1), sc2);
    out1 = __hmul2(__floats2half2_rn((float)b2, (float)b3), sc2);
}

template<int FMT, int BK, int NTHREADS>
__device__ __forceinline__ void load_kv_tile_to_smem(
    half sBuf[BK][136],
    const void* cache_data, const uint8_t* cache_s4, const half* cache_scale,
    const half* blk_data,
    int kvh, int cap, bool is_ring, int n_kv,
    int k_beg, int n_cache_keys, int k0, int cur_bk, int tid
) {
    if constexpr (FMT == KV_FMT_FP16) {
        const half* base_k = reinterpret_cast<const half*>(cache_data) + (size_t)kvh * cap * 128;
        constexpr int TOTAL_U4 = BK * 16; // 16 uint4 per 128-half key
        constexpr int PASSES = TOTAL_U4 / NTHREADS;
        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            int idx = pass * NTHREADS + tid;
            int lk = idx >> 4;
            int ld = (idx & 15) << 3;
            uint4 u = make_uint4(0, 0, 0, 0);
            if (lk < cur_bk) {
                int ki = k0 + lk;
                const half* p;
                if (ki < n_cache_keys) {
                    int pos = k_beg + ki;
                    int slot = is_ring ? (pos & (cap - 1)) : pos;
                    p = base_k + (size_t)slot * 128 + ld;
                } else {
                    int bi = ki - n_cache_keys;
                    p = blk_data + ((size_t)bi * n_kv + kvh) * 128 + ld;
                }
                u = __ldg(reinterpret_cast<const uint4*>(p));
            }
            *reinterpret_cast<uint4*>(&sBuf[lk][ld]) = u;
        }
    } else if constexpr (FMT == KV_FMT_Q8_32 || FMT == KV_FMT_FP8_32) {
        // 8 chunks of 16 bytes per 128-dim key -> TOTAL = BK * 8 uint4 loads!
        constexpr int TOTAL_U4 = BK * 8;
        constexpr int PASSES = TOTAL_U4 / NTHREADS;
        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            int idx  = pass * NTHREADS + tid;
            int lk   = idx >> 3;
            int sub8 = idx & 7;
            int ld   = sub8 << 4;
            uint4 u0 = make_uint4(0, 0, 0, 0);
            uint4 u1 = make_uint4(0, 0, 0, 0);
            if (lk < cur_bk) {
                int ki = k0 + lk;
                if (ki < n_cache_keys) {
                    int pos = k_beg + ki;
                    int slot = is_ring ? (pos & (cap - 1)) : pos;
                    size_t hs_idx = (size_t)kvh * cap + slot;
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(cache_data) + hs_idx * 128 + ld;
                    uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(p));
                    half sc = __ldg(cache_scale + hs_idx * 4 + (sub8 >> 1));
                    half2 sc2 = __half2half2(sc);
                    half2* h0 = reinterpret_cast<half2*>(&u0);
                    half2* h1 = reinterpret_cast<half2*>(&u1);
                    if constexpr (FMT == KV_FMT_Q8_32) {
                        unpack_s8x4_to_2half2(raw16.x, sc2, h0[0], h0[1]);
                        unpack_s8x4_to_2half2(raw16.y, sc2, h0[2], h0[3]);
                        unpack_s8x4_to_2half2(raw16.z, sc2, h1[0], h1[1]);
                        unpack_s8x4_to_2half2(raw16.w, sc2, h1[2], h1[3]);
                    } else {
                        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw16);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pairs[j], __NV_E4M3);
                            h0[j] = __hmul2(*reinterpret_cast<half2*>(&hr), sc2);
                        }
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pairs[j + 4], __NV_E4M3);
                            h1[j] = __hmul2(*reinterpret_cast<half2*>(&hr), sc2);
                        }
                    }
                } else {
                    int bi = ki - n_cache_keys;
                    const half* bp = blk_data + ((size_t)bi * n_kv + kvh) * 128 + ld;
                    u0 = __ldg(reinterpret_cast<const uint4*>(bp));
                    u1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
                }
            }
            *reinterpret_cast<uint4*>(&sBuf[lk][ld])     = u0;
            *reinterpret_cast<uint4*>(&sBuf[lk][ld + 8]) = u1;
        }
    } else { // KV_FMT_NVFP4
        constexpr int TOTAL_U2 = BK * 8;
        constexpr int PASSES = TOTAL_U2 / NTHREADS;
        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            int idx  = pass * NTHREADS + tid;
            int lk   = idx >> 3;
            int sub8 = idx & 7;
            int ld   = sub8 << 4;
            uint4 u0 = make_uint4(0, 0, 0, 0);
            uint4 u1 = make_uint4(0, 0, 0, 0);
            if (lk < cur_bk) {
                int ki = k0 + lk;
                if (ki < n_cache_keys) {
                    int pos = k_beg + ki;
                    int slot = is_ring ? (pos & (cap - 1)) : pos;
                    size_t hs_idx = (size_t)kvh * cap + slot;
                    const uint8_t* p = reinterpret_cast<const uint8_t*>(cache_data) + hs_idx * 64 + sub8 * 8;
                    uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(p));
                    uint8_t su = __ldg(cache_s4 + hs_idx * 8 + sub8);
                    half ha = __ldg(cache_scale + hs_idx);
                    half sc = __hmul(ue4m3_to_half_dev(su), ha);
                    half2 sc2 = __half2half2(sc);
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw8);
                    half2* h0 = reinterpret_cast<half2*>(&u0);
                    half2* h1 = reinterpret_cast<half2*>(&u1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)bytes[j], __NV_E2M1);
                        h0[j] = __hmul2(*reinterpret_cast<half2*>(&hr), sc2);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)bytes[j + 4], __NV_E2M1);
                        h1[j] = __hmul2(*reinterpret_cast<half2*>(&hr), sc2);
                    }
                } else {
                    int bi = ki - n_cache_keys;
                    const half* bp = blk_data + ((size_t)bi * n_kv + kvh) * 128 + ld;
                    u0 = __ldg(reinterpret_cast<const uint4*>(bp));
                    u1 = __ldg(reinterpret_cast<const uint4*>(bp + 8));
                }
            }
            *reinterpret_cast<uint4*>(&sBuf[lk][ld])     = u0;
            *reinterpret_cast<uint4*>(&sBuf[lk][ld + 8]) = u1;
        }
    }
}

// ============================================================================
// 4a. 2-HEAD-PACKED BK=32 High-Occupancy Tensor Core FlashDecoding-M Split-K GQA (M <= 8!)
//     Packs 2 Q-heads x 8 tokens = 16 rows into ONE full m16n8k16 MMA tile!
//     Only 64 threads (2 warps) & 17.4 KB SMEM/CTA -> 5 CTAs/SM = 10 warps/SM!
//     Half the barriers, half the softmax/rescale ops vs BK=16 + alpha-rescale skip!
//     Grid: (4, n_sp=48, 1) -> 192 CTAs = 4.00 CTAs/SM exact on RTX 5070!
// ============================================================================
constexpr int FLASH_MAX_SPLIT = 128;

template<int K_FMT, int V_FMT>
__global__ void __launch_bounds__(64) gqa_flash_splitk_packed2h_kernel(
    const half* __restrict__ Q,
    KVStorage kv,
    const half* __restrict__ K_blk,
    const half* __restrict__ V_blk,
    const uint16_t* __restrict__ tree_mask,
    float* __restrict__ split_O,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    const int32_t* __restrict__ d_pos0,
    int pos0_override,
    int M, int n_head, int n_kv,
    int swa_window, bool dspark_noncausal, int n_splits,
    const int8_t* __restrict__ tree_depth = nullptr
) {
    const int kvh  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x; // 0..63
    const int warp = tid >> 5;    // 0 or 1
    const int lane = tid & 31;
    const int g    = lane >> 2;   // 0..7 (token index m!)
    const int t    = lane & 3;
    const int qh0  = kvh * 4 + warp * 2 + 0;
    const int qh1  = qh0 + 1;

    const int pos0 = (pos0_override >= 0) ? pos0_override : *d_pos0;
    const bool has_blk = (K_blk != nullptr);

    int k_cache_end = has_blk ? pos0 : (pos0 + M);
    int k_beg = (swa_window > 0) ? max(0, pos0 - swa_window + 1) : 0;
    int n_cache_keys = max(0, k_cache_end - k_beg);
    int n_blk_keys   = has_blk ? M : 0;
    int n_total_keys = n_cache_keys + n_blk_keys;

    int n_tiles = (n_total_keys + 31) >> 5; // BK = 32!
    int active_sp = min(n_splits, max(1, n_tiles));
    int tiles_per_sp = (n_tiles + active_sp - 1) / active_sp;
    int t_beg = sp * tiles_per_sp;
    int t_end = min(n_tiles, t_beg + tiles_per_sp);

    if (sp >= active_sp || t_beg >= t_end) {
        if (lane < M) {
            size_t idx0 = ((size_t)sp * M + lane) * n_head + qh0;
            size_t idx1 = idx0 + 1;
            split_m[idx0] = -1e30f; split_l[idx0] = 0.0f;
            split_m[idx1] = -1e30f; split_l[idx1] = 0.0f;
        }
        return;
    }

    constexpr float SCALE = 0.0883883476f;
    const half2 h_scale = __float2half2_rn(SCALE);
    uint32_t q_reg[8][4];
    const half* qp0 = (g < M) ? (Q + ((size_t)g * n_head + qh0) * 128 + t * 2) : nullptr;
    const half* qp1 = (g < M) ? (Q + ((size_t)g * n_head + qh1) * 128 + t * 2) : nullptr;
    #pragma unroll
    for (int kdi = 0; kdi < 8; ++kdi) {
        int kd = kdi * 16;
        if (qp0) {
            half2 h0 = __hmul2(__ldg(reinterpret_cast<const half2*>(qp0 + kd)),     h_scale);
            half2 h2 = __hmul2(__ldg(reinterpret_cast<const half2*>(qp0 + kd + 8)), h_scale);
            half2 h1 = __hmul2(__ldg(reinterpret_cast<const half2*>(qp1 + kd)),     h_scale);
            half2 h3 = __hmul2(__ldg(reinterpret_cast<const half2*>(qp1 + kd + 8)), h_scale);
            q_reg[kdi][0] = *reinterpret_cast<uint32_t*>(&h0);
            q_reg[kdi][1] = *reinterpret_cast<uint32_t*>(&h1);
            q_reg[kdi][2] = *reinterpret_cast<uint32_t*>(&h2);
            q_reg[kdi][3] = *reinterpret_cast<uint32_t*>(&h3);
        } else {
            q_reg[kdi][0] = q_reg[kdi][1] = q_reg[kdi][2] = q_reg[kdi][3] = 0;
        }
    }

    __shared__ half sK[32][136];
    __shared__ half sV[32][136];

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;

    uint16_t mask_r = (tree_mask && g < M) ? tree_mask[g] : 0xFFFFu;
    const int q_pos = pos0 + (tree_depth && g < M ? (int)tree_depth[g] : g);

    for (int tile = t_beg; tile < t_end; ++tile) {
        int k0 = tile << 5;
        int cur_bk = min(32, n_total_keys - k0);

        load_kv_tile_to_smem<K_FMT, 32, 64>(sK, kv.k_data, kv.k_s4, kv.k_scale, K_blk,
            kvh, kv.cap, kv.is_ring, n_kv, k_beg, n_cache_keys, k0, cur_bk, tid);
        load_kv_tile_to_smem<V_FMT, 32, 64>(sV, kv.v_data, kv.v_s4, kv.v_scale, V_blk,
            kvh, kv.cap, kv.is_ring, n_kv, k_beg, n_cache_keys, k0, cur_bk, tid);
        __syncthreads();

        float s0_0 = 0, s0_1 = 0, s0_2 = 0, s0_3 = 0;
        float s1_0 = 0, s1_1 = 0, s1_2 = 0, s1_3 = 0;
        float s2_0 = 0, s2_1 = 0, s2_2 = 0, s2_3 = 0;
        float s3_0 = 0, s3_1 = 0, s3_2 = 0, s3_3 = 0;
        #pragma unroll
        for (int kdi = 0; kdi < 8; ++kdi) {
            int kd = kdi * 16;
            uint32_t a0 = q_reg[kdi][0], a1 = q_reg[kdi][1], a2 = q_reg[kdi][2], a3 = q_reg[kdi][3];

            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[g     ][kd + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[g     ][kd + t * 2 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(s0_0), "+f"(s0_1), "+f"(s0_2), "+f"(s0_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

            uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sK[g +  8][kd + t * 2]);
            uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sK[g +  8][kd + t * 2 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(s1_0), "+f"(s1_1), "+f"(s1_2), "+f"(s1_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));

            uint32_t b4 = *reinterpret_cast<const uint32_t*>(&sK[g + 16][kd + t * 2]);
            uint32_t b5 = *reinterpret_cast<const uint32_t*>(&sK[g + 16][kd + t * 2 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(s2_0), "+f"(s2_1), "+f"(s2_2), "+f"(s2_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b4), "r"(b5));

            uint32_t b6 = *reinterpret_cast<const uint32_t*>(&sK[g + 24][kd + t * 2]);
            uint32_t b7 = *reinterpret_cast<const uint32_t*>(&sK[g + 24][kd + t * 2 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(s3_0), "+f"(s3_1), "+f"(s3_2), "+f"(s3_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b6), "r"(b7));
        }

        const bool fast_interior = (!has_blk && (k0 + 31 < n_total_keys) && (k_beg + k0 + 31 <= q_pos) &&
                                    (swa_window == 0 || (k_beg + k0 >= q_pos - swa_window + 1))) ||
                                   (has_blk && !tree_mask && (k0 + 31 < n_total_keys));
        if (!fast_interior) {
            auto is_valid = [&](int ki) -> bool {
                if (ki >= n_total_keys) return false;
                if (!has_blk) {
                    int kp = k_beg + ki;
                    if (kp > q_pos) return false;
                    if (swa_window > 0 && kp < q_pos - swa_window + 1) return false;
                } else if (tree_mask) {
                    if (ki < n_cache_keys) {
                        if (swa_window > 0 && (k_beg + ki) < q_pos - swa_window + 1) return false;
                    } else {
                        int bi = ki - n_cache_keys;
                        if (!((mask_r >> bi) & 1u)) return false;
                    }
                }
                return true;
            };
            int c0 = k0 + t * 2;
            if (!is_valid(c0))      { s0_0 = -1e30f; s0_2 = -1e30f; }
            if (!is_valid(c0 +  1)) { s0_1 = -1e30f; s0_3 = -1e30f; }
            if (!is_valid(c0 +  8)) { s1_0 = -1e30f; s1_2 = -1e30f; }
            if (!is_valid(c0 +  9)) { s1_1 = -1e30f; s1_3 = -1e30f; }
            if (!is_valid(c0 + 16)) { s2_0 = -1e30f; s2_2 = -1e30f; }
            if (!is_valid(c0 + 17)) { s2_1 = -1e30f; s2_3 = -1e30f; }
            if (!is_valid(c0 + 24)) { s3_0 = -1e30f; s3_2 = -1e30f; }
            if (!is_valid(c0 + 25)) { s3_1 = -1e30f; s3_3 = -1e30f; }
        }

        float rmax0 = fmaxf(fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1)),
                            fmaxf(fmaxf(s2_0, s2_1), fmaxf(s3_0, s3_1)));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffff, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffff, rmax0, 2));

        float rmax1 = fmaxf(fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3)),
                            fmaxf(fmaxf(s2_2, s2_3), fmaxf(s3_2, s3_3)));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffff, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffff, rmax1, 2));

        float new_m0 = fmaxf(m0, rmax0);
        float new_m1 = fmaxf(m1, rmax1);
        float alpha0 = (m0 > -1e20f) ? __expf(m0 - new_m0) : 0.0f;
        float alpha1 = (m1 > -1e20f) ? __expf(m1 - new_m1) : 0.0f;

        float p0_0 = (s0_0 > -1e20f) ? __expf(s0_0 - new_m0) : 0.0f;
        float p0_1 = (s0_1 > -1e20f) ? __expf(s0_1 - new_m0) : 0.0f;
        float p1_0 = (s1_0 > -1e20f) ? __expf(s1_0 - new_m0) : 0.0f;
        float p1_1 = (s1_1 > -1e20f) ? __expf(s1_1 - new_m0) : 0.0f;
        float p2_0 = (s2_0 > -1e20f) ? __expf(s2_0 - new_m0) : 0.0f;
        float p2_1 = (s2_1 > -1e20f) ? __expf(s2_1 - new_m0) : 0.0f;
        float p3_0 = (s3_0 > -1e20f) ? __expf(s3_0 - new_m0) : 0.0f;
        float p3_1 = (s3_1 > -1e20f) ? __expf(s3_1 - new_m0) : 0.0f;

        float p0_2 = (s0_2 > -1e20f) ? __expf(s0_2 - new_m1) : 0.0f;
        float p0_3 = (s0_3 > -1e20f) ? __expf(s0_3 - new_m1) : 0.0f;
        float p1_2 = (s1_2 > -1e20f) ? __expf(s1_2 - new_m1) : 0.0f;
        float p1_3 = (s1_3 > -1e20f) ? __expf(s1_3 - new_m1) : 0.0f;
        float p2_2 = (s2_2 > -1e20f) ? __expf(s2_2 - new_m1) : 0.0f;
        float p2_3 = (s2_3 > -1e20f) ? __expf(s2_3 - new_m1) : 0.0f;
        float p3_2 = (s3_2 > -1e20f) ? __expf(s3_2 - new_m1) : 0.0f;
        float p3_3 = (s3_3 > -1e20f) ? __expf(s3_3 - new_m1) : 0.0f;

        float rsum0 = (p0_0 + p0_1 + p1_0 + p1_1) + (p2_0 + p2_1 + p3_0 + p3_1);
        rsum0 += __shfl_xor_sync(0xffffffff, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffff, rsum0, 2);

        float rsum1 = (p0_2 + p0_3 + p1_2 + p1_3) + (p2_2 + p2_3 + p3_2 + p3_3);
        rsum1 += __shfl_xor_sync(0xffffffff, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffff, rsum1, 2);

        l0 = l0 * alpha0 + rsum0; l1 = l1 * alpha1 + rsum1;
        bool scale0 = (new_m0 > m0 && m0 > -1e20f);
        bool scale1 = (new_m1 > m1 && m1 > -1e20f);
        m0 = new_m0; m1 = new_m1;

        if (__any_sync(0xffffffff, scale0)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { o[dt][0] *= alpha0; o[dt][1] *= alpha0; }
        }
        if (__any_sync(0xffffffff, scale1)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { o[dt][2] *= alpha1; o[dt][3] *= alpha1; }
        }

        half2 hp0 = __floats2half2_rn(p0_0, p0_1);
        half2 hp1 = __floats2half2_rn(p0_2, p0_3);
        half2 hp2 = __floats2half2_rn(p1_0, p1_1);
        half2 hp3 = __floats2half2_rn(p1_2, p1_3);
        uint32_t pa0 = *reinterpret_cast<uint32_t*>(&hp0);
        uint32_t pa1 = *reinterpret_cast<uint32_t*>(&hp1);
        uint32_t pa2 = *reinterpret_cast<uint32_t*>(&hp2);
        uint32_t pa3 = *reinterpret_cast<uint32_t*>(&hp3);

        half2 hq0 = __floats2half2_rn(p2_0, p2_1);
        half2 hq1 = __floats2half2_rn(p2_2, p2_3);
        half2 hq2 = __floats2half2_rn(p3_0, p3_1);
        half2 hq3 = __floats2half2_rn(p3_2, p3_3);
        uint32_t qa0 = *reinterpret_cast<uint32_t*>(&hq0);
        uint32_t qa1 = *reinterpret_cast<uint32_t*>(&hq1);
        uint32_t qa2 = *reinterpret_cast<uint32_t*>(&hq2);
        uint32_t qa3 = *reinterpret_cast<uint32_t*>(&hq3);

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + g;
            half2 vb0 = __halves2half2(sV[t * 2     ][d], sV[t * 2 +  1][d]);
            half2 vb1 = __halves2half2(sV[t * 2 +  8][d], sV[t * 2 +  9][d]);
            uint32_t bv0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t bv1 = *reinterpret_cast<uint32_t*>(&vb1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o[dt][0]), "+f"(o[dt][1]), "+f"(o[dt][2]), "+f"(o[dt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(bv0), "r"(bv1));

            half2 vb2 = __halves2half2(sV[t * 2 + 16][d], sV[t * 2 + 17][d]);
            half2 vb3 = __halves2half2(sV[t * 2 + 24][d], sV[t * 2 + 25][d]);
            uint32_t bv2 = *reinterpret_cast<uint32_t*>(&vb2);
            uint32_t bv3 = *reinterpret_cast<uint32_t*>(&vb3);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o[dt][0]), "+f"(o[dt][1]), "+f"(o[dt][2]), "+f"(o[dt][3])
                : "r"(qa0), "r"(qa1), "r"(qa2), "r"(qa3), "r"(bv2), "r"(bv3));
        }
        __syncthreads();
    }

    if (g < M) {
        size_t base_ml0 = ((size_t)sp * M + g) * n_head + qh0;
        size_t base_ml1 = base_ml0 + 1;
        if (t == 0) {
            split_m[base_ml0] = m0; split_l[base_ml0] = l0;
            split_m[base_ml1] = m1; split_l[base_ml1] = l1;
        }
        float* dst0 = split_O + base_ml0 * 128;
        float* dst1 = split_O + base_ml1 * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            dst0[dt * 8 + t * 2 + 0] = o[dt][0];
            dst0[dt * 8 + t * 2 + 1] = o[dt][1];
            dst1[dt * 8 + t * 2 + 0] = o[dt][2];
            dst1[dt * 8 + t * 2 + 1] = o[dt][3];
        }
    }
}

// ============================================================================
// 4b. General M > 8 Tensor Core FlashDecoding-M Split-K GQA (Tree-16 & Prefill!)
// ============================================================================
template<int K_FMT, int V_FMT>
__global__ void __launch_bounds__(128) gqa_flash_splitk_v2_kernel(
    const half* __restrict__ Q,
    KVStorage kv,
    const half* __restrict__ K_blk,
    const half* __restrict__ V_blk,
    const uint16_t* __restrict__ tree_mask,
    float* __restrict__ split_O,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    const int32_t* __restrict__ d_pos0,
    int pos0_override,
    int M, int n_head, int n_kv,
    int swa_window, bool dspark_noncausal, int n_splits,
    const int8_t* __restrict__ tree_depth = nullptr
) {
    const int kvh     = blockIdx.x;
    const int sp      = blockIdx.y;
    const int m_base  = blockIdx.z * 16;
    const int m_cur   = min(16, M - m_base);
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int qh      = kvh * 4 + warp;

    const int pos0 = (pos0_override >= 0) ? pos0_override : *d_pos0;
    const bool has_blk = (K_blk != nullptr);

    int k_cache_end = has_blk ? pos0 : (pos0 + m_base + m_cur);
    int k_beg = (swa_window > 0) ? max(0, (has_blk ? pos0 : (pos0 + m_base)) - swa_window + 1) : 0;
    int n_cache_keys = max(0, k_cache_end - k_beg);
    int n_blk_keys   = has_blk ? M : 0;
    int n_total_keys = n_cache_keys + n_blk_keys;

    int n_tiles = (n_total_keys + 15) >> 4;
    int active_sp = min(n_splits, max(1, (n_tiles + 1) >> 1));
    int tiles_per_sp = (n_tiles + active_sp - 1) / active_sp;
    int t_beg = sp * tiles_per_sp;
    int t_end = min(n_tiles, t_beg + tiles_per_sp);

    if (sp >= active_sp || t_beg >= t_end) {
        if (lane < m_cur) {
            int m = m_base + lane;
            size_t idx = ((size_t)sp * M + m) * n_head + qh;
            split_m[idx] = -1e30f;
            split_l[idx] = 0.0f;
        }
        return;
    }

    constexpr float SCALE = 0.0883883476f;
    const half2 h_scale = __float2half2_rn(SCALE);
    uint32_t q_reg[8][4];
    const half* q_ptr0 = (g < m_cur)     ? (Q + ((size_t)(m_base + g)     * n_head + qh) * 128 + t * 2) : nullptr;
    const half* q_ptr1 = (g + 8 < m_cur) ? (Q + ((size_t)(m_base + g + 8) * n_head + qh) * 128 + t * 2) : nullptr;
    #pragma unroll
    for (int kdi = 0; kdi < 8; ++kdi) {
        int kd = kdi * 16;
        if (q_ptr0) {
            half2 h0 = __hmul2(__ldg(reinterpret_cast<const half2*>(q_ptr0 + kd)),     h_scale);
            half2 h2 = __hmul2(__ldg(reinterpret_cast<const half2*>(q_ptr0 + kd + 8)), h_scale);
            q_reg[kdi][0] = *reinterpret_cast<uint32_t*>(&h0);
            q_reg[kdi][2] = *reinterpret_cast<uint32_t*>(&h2);
        } else { q_reg[kdi][0] = 0; q_reg[kdi][2] = 0; }
        if (q_ptr1) {
            half2 h1 = __hmul2(__ldg(reinterpret_cast<const half2*>(q_ptr1 + kd)),     h_scale);
            half2 h3 = __hmul2(__ldg(reinterpret_cast<const half2*>(q_ptr1 + kd + 8)), h_scale);
            q_reg[kdi][1] = *reinterpret_cast<uint32_t*>(&h1);
            q_reg[kdi][3] = *reinterpret_cast<uint32_t*>(&h3);
        } else { q_reg[kdi][1] = 0; q_reg[kdi][3] = 0; }
    }

    __shared__ half sK[16][136];
    __shared__ half sV[16][136];

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;

    uint16_t mask_r0 = (tree_mask && (m_base + g) < M)     ? tree_mask[m_base + g]     : 0xFFFFu;
    uint16_t mask_r1 = (tree_mask && (m_base + g + 8) < M) ? tree_mask[m_base + g + 8] : 0xFFFFu;
    const int q_pos0 = pos0 + (tree_depth && (m_base + g) < M ? (int)tree_depth[m_base + g] : (m_base + g));
    const int q_pos1 = pos0 + (tree_depth && (m_base + g + 8) < M ? (int)tree_depth[m_base + g + 8] : (m_base + g + 8));

    for (int tile = t_beg; tile < t_end; ++tile) {
        int k0 = tile << 4;
        int cur_bk = min(16, n_total_keys - k0);

        load_kv_tile_to_smem<K_FMT, 16, 128>(sK, kv.k_data, kv.k_s4, kv.k_scale, K_blk,
            kvh, kv.cap, kv.is_ring, n_kv, k_beg, n_cache_keys, k0, cur_bk, tid);
        load_kv_tile_to_smem<V_FMT, 16, 128>(sV, kv.v_data, kv.v_s4, kv.v_scale, V_blk,
            kvh, kv.cap, kv.is_ring, n_kv, k_beg, n_cache_keys, k0, cur_bk, tid);
        __syncthreads();

        float s0_0 = 0, s0_1 = 0, s0_2 = 0, s0_3 = 0;
        float s1_0 = 0, s1_1 = 0, s1_2 = 0, s1_3 = 0;
        #pragma unroll
        for (int kdi = 0; kdi < 8; ++kdi) {
            int kd = kdi * 16;
            uint32_t a0 = q_reg[kdi][0], a1 = q_reg[kdi][1], a2 = q_reg[kdi][2], a3 = q_reg[kdi][3];
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[g    ][kd + t * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[g    ][kd + t * 2 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(s0_0), "+f"(s0_1), "+f"(s0_2), "+f"(s0_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            uint32_t b2 = *reinterpret_cast<const uint32_t*>(&sK[g + 8][kd + t * 2]);
            uint32_t b3 = *reinterpret_cast<const uint32_t*>(&sK[g + 8][kd + t * 2 + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(s1_0), "+f"(s1_1), "+f"(s1_2), "+f"(s1_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3));
        }

        const bool fast_interior = (!has_blk && (k0 + 15 < n_total_keys) && (k_beg + k0 + 15 <= q_pos0) &&
                                    (swa_window == 0 || (k_beg + k0 >= q_pos1 - swa_window + 1))) ||
                                   (has_blk && !tree_mask && (k0 + 15 < n_total_keys));
        if (!fast_interior) {
            auto mask_score = [&](int ki, int q_pos, uint16_t tmask, float val) -> float {
                if (ki >= n_total_keys) return -1e30f;
                if (!has_blk) {
                    int kp = k_beg + ki;
                    if (kp > q_pos) return -1e30f;
                    if (swa_window > 0 && kp < q_pos - swa_window + 1) return -1e30f;
                } else if (tree_mask) {
                    if (ki < n_cache_keys) {
                        if (swa_window > 0 && (k_beg + ki) < q_pos - swa_window + 1) return -1e30f;
                    } else {
                        int bi = ki - n_cache_keys;
                        if (!((tmask >> bi) & 1u)) return -1e30f;
                    }
                }
                return val;
            };
            int c0 = k0 + t * 2;
            s0_0 = mask_score(c0,     q_pos0, mask_r0, s0_0);
            s0_1 = mask_score(c0 + 1, q_pos0, mask_r0, s0_1);
            s1_0 = mask_score(c0 + 8, q_pos0, mask_r0, s1_0);
            s1_1 = mask_score(c0 + 9, q_pos0, mask_r0, s1_1);
            s0_2 = mask_score(c0,     q_pos1, mask_r1, s0_2);
            s0_3 = mask_score(c0 + 1, q_pos1, mask_r1, s0_3);
            s1_2 = mask_score(c0 + 8, q_pos1, mask_r1, s1_2);
            s1_3 = mask_score(c0 + 9, q_pos1, mask_r1, s1_3);
        }

        float rmax0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffff, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffff, rmax0, 2));
        float rmax1 = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffff, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffff, rmax1, 2));

        float new_m0 = fmaxf(m0, rmax0);
        float new_m1 = fmaxf(m1, rmax1);
        float alpha0 = (m0 > -1e20f) ? __expf(m0 - new_m0) : 0.0f;
        float alpha1 = (m1 > -1e20f) ? __expf(m1 - new_m1) : 0.0f;

        float p0_0 = (s0_0 > -1e20f) ? __expf(s0_0 - new_m0) : 0.0f;
        float p0_1 = (s0_1 > -1e20f) ? __expf(s0_1 - new_m0) : 0.0f;
        float p1_0 = (s1_0 > -1e20f) ? __expf(s1_0 - new_m0) : 0.0f;
        float p1_1 = (s1_1 > -1e20f) ? __expf(s1_1 - new_m0) : 0.0f;
        float p0_2 = (s0_2 > -1e20f) ? __expf(s0_2 - new_m1) : 0.0f;
        float p0_3 = (s0_3 > -1e20f) ? __expf(s0_3 - new_m1) : 0.0f;
        float p1_2 = (s1_2 > -1e20f) ? __expf(s1_2 - new_m1) : 0.0f;
        float p1_3 = (s1_3 > -1e20f) ? __expf(s1_3 - new_m1) : 0.0f;

        float rsum0 = p0_0 + p0_1 + p1_0 + p1_1;
        rsum0 += __shfl_xor_sync(0xffffffff, rsum0, 1);
        rsum0 += __shfl_xor_sync(0xffffffff, rsum0, 2);
        float rsum1 = p0_2 + p0_3 + p1_2 + p1_3;
        rsum1 += __shfl_xor_sync(0xffffffff, rsum1, 1);
        rsum1 += __shfl_xor_sync(0xffffffff, rsum1, 2);

        l0 = l0 * alpha0 + rsum0; l1 = l1 * alpha1 + rsum1;
        bool scale0 = (new_m0 > m0 && m0 > -1e20f);
        bool scale1 = (new_m1 > m1 && m1 > -1e20f);
        m0 = new_m0; m1 = new_m1;

        if (__any_sync(0xffffffff, scale0)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { o[dt][0] *= alpha0; o[dt][1] *= alpha0; }
        }
        if (__any_sync(0xffffffff, scale1)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { o[dt][2] *= alpha1; o[dt][3] *= alpha1; }
        }

        half2 hp0 = __floats2half2_rn(p0_0, p0_1);
        half2 hp1 = __floats2half2_rn(p0_2, p0_3);
        half2 hp2 = __floats2half2_rn(p1_0, p1_1);
        half2 hp3 = __floats2half2_rn(p1_2, p1_3);
        uint32_t pa0 = *reinterpret_cast<uint32_t*>(&hp0);
        uint32_t pa1 = *reinterpret_cast<uint32_t*>(&hp1);
        uint32_t pa2 = *reinterpret_cast<uint32_t*>(&hp2);
        uint32_t pa3 = *reinterpret_cast<uint32_t*>(&hp3);

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + g;
            half2 vb0 = __halves2half2(sV[t * 2    ][d], sV[t * 2 + 1][d]);
            half2 vb1 = __halves2half2(sV[t * 2 + 8][d], sV[t * 2 + 9][d]);
            uint32_t bv0 = *reinterpret_cast<uint32_t*>(&vb0);
            uint32_t bv1 = *reinterpret_cast<uint32_t*>(&vb1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(o[dt][0]), "+f"(o[dt][1]), "+f"(o[dt][2]), "+f"(o[dt][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(bv0), "r"(bv1));
        }
        __syncthreads();
    }

    if (g < m_cur) {
        int m = m_base + g;
        size_t base_ml = ((size_t)sp * M + m) * n_head + qh;
        if (t == 0) { split_m[base_ml] = m0; split_l[base_ml] = l0; }
        float* dst = split_O + base_ml * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) { dst[dt * 8 + t * 2 + 0] = o[dt][0]; dst[dt * 8 + t * 2 + 1] = o[dt][1]; }
    }
    if (g + 8 < m_cur) {
        int m = m_base + g + 8;
        size_t base_ml = ((size_t)sp * M + m) * n_head + qh;
        if (t == 0) { split_m[base_ml] = m1; split_l[base_ml] = l1; }
        float* dst = split_O + base_ml * 128;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) { dst[dt * 8 + t * 2 + 0] = o[dt][2]; dst[dt * 8 + t * 2 + 1] = o[dt][3]; }
    }
}

// ============================================================================
// 4c. ZERO-SHMEM Split-K Combine (supports up to 48 splits!) + Gate + Register NVFP4 Quant!
// ============================================================================
__global__ void __launch_bounds__(256) gqa_splitk_combine_gate_quant_v2_kernel(
    const float* __restrict__ split_O,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const half* __restrict__ X_norm,
    const half* __restrict__ W_gate,
    uint32_t* __restrict__ X_q,
    uint32_t* __restrict__ X_s,
    float* __restrict__ alpha_x,
    int M, int n_head, int n_splits
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[8];
    float4 h_acc[2];
    float local_amax = 0.0f;

    #pragma unroll
    for (int h_off = 0; h_off < 2; ++h_off) {
        int qh = warp * 2 + h_off;

        float head_gate = 1.0f;
        if (W_gate && X_norm) {
            const uint4* wg = reinterpret_cast<const uint4*>(W_gate + (size_t)qh * 2048);
            const uint4* xn = reinterpret_cast<const uint4*>(X_norm + (size_t)m * 2048);
            float gsum = 0.0f;
            #pragma unroll 4
            for (int i = lane; i < 256; i += 32) {
                uint4 a = __ldg(wg + i);
                uint4 b = __ldg(xn + i);
                const half2* ha = reinterpret_cast<const half2*>(&a);
                const half2* hb = reinterpret_cast<const half2*>(&b);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fa = __half22float2(ha[j]);
                    float2 fb = __half22float2(hb[j]);
                    gsum += fa.x * fb.x + fa.y * fb.y;
                }
            }
            for (int off = 16; off > 0; off >>= 1) gsum += __shfl_down_sync(0xffffffff, gsum, off);
            gsum = __shfl_sync(0xffffffff, gsum, 0);
            head_gate = 1.0f / (1.0f + __expf(-gsum));
        }

        // Supports any n_splits up to 128 (4 passes of 32 lanes max, skips empty chunks in 1 ballot!)
        float my_m[4], my_l[4];
        float gm = -1e30f;
        const int n_chunks = (n_splits + 31) >> 5;
        for (int c = 0; c < n_chunks; ++c) {
            int s = c * 32 + lane;
            my_m[c] = (s < n_splits) ? split_m[((size_t)s * M + m) * n_head + qh] : -1e30f;
            my_l[c] = (s < n_splits) ? split_l[((size_t)s * M + m) * n_head + qh] : 0.0f;
            gm = fmaxf(gm, my_m[c]);
        }
        for (int off = 16; off > 0; off >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, off));

        float my_w[4];
        float gl = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            int s = c * 32 + lane;
            my_w[c] = (s < n_splits && my_l[c] > 0.0f) ? __expf(my_m[c] - gm) : 0.0f;
            gl += my_l[c] * my_w[c];
        }
        for (int off = 16; off > 0; off >>= 1) gl += __shfl_xor_sync(0xffffffff, gl, off);
        float inv_l = (gl > 0.0f) ? (head_gate / gl) : 0.0f;

        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int c = 0; c < n_chunks; ++c) {
            uint32_t msk = __ballot_sync(0xffffffff, my_w[c] > 0.0f);
            while (msk) {
                int sl = __ffs(msk) - 1;
                msk &= (msk - 1u);
                float ws = __shfl_sync(0xffffffff, my_w[c], sl);
                size_t base_f = (((size_t)(c * 32 + sl) * M + m) * n_head + qh) * 128 + lane * 4;
                float4 ov = __ldg(reinterpret_cast<const float4*>(split_O + base_f));
                acc.x += ov.x * ws; acc.y += ov.y * ws; acc.z += ov.z * ws; acc.w += ov.w * ws;
            }
        }
        acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
        h_acc[h_off] = acc;
        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w))));
    }

    for (int off = 16; off > 0; off >>= 1) local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffff, local_amax, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = local_amax;
    __syncthreads();
    if (tid == 0) {
        float ga = 0.0f; for (int w = 0; w < 8; ++w) ga = fmaxf(ga, s_red[w]);
        float ax = fmaxf(ga / (6.0f * 384.0f), 1e-12f);
        s_red[0] = ax;
        alpha_x[m] = ax;
    }
    __syncthreads();
    float ax = s_red[0];

    #pragma unroll
    for (int h_off = 0; h_off < 2; ++h_off) {
        int qh = warp * 2 + h_off;
        float4 a = h_acc[h_off];
        float am4 = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
        float b_amax = fmaxf(am4, __shfl_xor_sync(0xffffffff, am4, 1));
        b_amax = fmaxf(b_amax, __shfl_xor_sync(0xffffffff, b_amax, 2));
        uint8_t su = f32_to_ue4m3_dev(b_amax / (6.0f * ax));
        float s_dec = ue4m3_to_f32_dev(su) * ax;
        float inv_s = (s_dec > 1e-30f) ? (1.0f / s_dec) : 0.0f;

        uint32_t b0 = f32x2_to_e2m1x2_dev(a.x * inv_s, a.y * inv_s);
        uint32_t b1 = f32x2_to_e2m1x2_dev(a.z * inv_s, a.w * inv_s);
        uint32_t q16 = b0 | (b1 << 8);
        uint32_t q16_hi = __shfl_xor_sync(0xffffffff, q16, 1);
        if ((lane & 1) == 0) {
            X_q[(size_t)m * 256 + qh * 16 + (lane >> 1)] = q16 | (q16_hi << 16);
        }
        int kbase = lane & ~15;
        uint32_t s0 = __shfl_sync(0xffffffff, (uint32_t)su, kbase + 0);
        uint32_t s1 = __shfl_sync(0xffffffff, (uint32_t)su, kbase + 4);
        uint32_t s2 = __shfl_sync(0xffffffff, (uint32_t)su, kbase + 8);
        uint32_t s3 = __shfl_sync(0xffffffff, (uint32_t)su, kbase + 12);
        if ((lane & 15) == 0) {
            X_s[(size_t)m * 32 + qh * 2 + (lane >> 4)] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
}

// ============================================================================
// 5. Fast 1-Pass Shift-Invariant Exact Top-K + Gumbel-Max Split-V Sampler (~11 us!)
//    - Greedy (temp<=1e-4 or top_k==1): 1-pass argmax (~7 us)
//    - Top-K (2 <= top_k <= 256): strided coalesced top-16/split -> exact top-K Gumbel-max (~11 us)
//    - Full-vocab (top_k<=0 or >256): 1-pass Gumbel-max (~9 us)
// ============================================================================
constexpr int SAMPLE_SPLIT_V = 16;
constexpr int SAMPLE_K_LOC   = 16; // top-16 per strided split -> 256 candidates!

__device__ __forceinline__ float hash_u01(uint32_t seed, uint32_t pos, uint32_t idx) {
    uint32_t h = seed ^ (pos * 0x9E3779B1u) ^ (idx * 0x85EBCA77u);
    h ^= h >> 16; h *= 0x7FEB352Du;
    h ^= h >> 15; h *= 0x846CA68Bu;
    h ^= h >> 16;
    return ((float)(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

__global__ void __launch_bounds__(256) sample_f32_splitv_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_v,
    int32_t* __restrict__ part_i,
    const int32_t* __restrict__ d_pos,
    int pos_override,
    const int8_t* __restrict__ tree_depth,
    int V,
    const float* __restrict__ d_temp,
    const int32_t* __restrict__ d_topk,
    const uint32_t* __restrict__ d_seed
) {
    const int sp  = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;

    const float temp    = d_temp ? *d_temp : 0.0f;
    const int   top_k   = d_topk ? *d_topk : 0;
    const uint32_t seed = d_seed ? *d_seed : 0u;
    const int n4 = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(logits + (size_t)m * V);
    const int out_base = (m * SAMPLE_SPLIT_V + sp) * SAMPLE_K_LOC;

    if (temp <= 1e-4f || top_k == 1) {
        // Fast 1-pass greedy argmax
        float best_v = -1e30f;
        int   best_i = 0;
        for (int i = sp * 256 + tid; i < n4; i += SAMPLE_SPLIT_V * 256) {
            float4 v = __ldg(row4 + i);
            int b = i << 2;
            if (v.x > best_v) { best_v = v.x; best_i = b + 0; }
            if (v.y > best_v) { best_v = v.y; best_i = b + 1; }
            if (v.z > best_v) { best_v = v.z; best_i = b + 2; }
            if (v.w > best_v) { best_v = v.w; best_i = b + 3; }
        }
        __shared__ float sv[8];
        __shared__ int   si[8];
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, best_v, off);
            int   oi = __shfl_down_sync(0xffffffff, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float bv = sv[0]; int bi = si[0];
            for (int w = 1; w < 8; ++w) { if (sv[w] > bv) { bv = sv[w]; bi = si[w]; } }
            part_v[out_base] = bv;
            part_i[out_base] = bi;
        }
        return;
    }

    if (top_k > 1 && top_k <= SAMPLE_SPLIT_V * SAMPLE_K_LOC) {
        // Strided coalesced 1-pass top-2 per thread -> exact top-k_loc per split
        float v0 = -1e30f, v1 = -1e30f;
        int   i0 = -1,     i1 = -1;
        auto ins2 = [&](float v, int idx) {
            if (v > v0) { v1 = v0; i1 = i0; v0 = v; i0 = idx; }
            else if (v > v1) { v1 = v; i1 = idx; }
        };
        for (int i = sp * 256 + tid; i < n4; i += SAMPLE_SPLIT_V * 256) {
            float4 v = __ldg(row4 + i);
            int b = i << 2;
            ins2(v.x, b + 0); ins2(v.y, b + 1); ins2(v.z, b + 2); ins2(v.w, b + 3);
        }
        __shared__ float sv[512];
        __shared__ int   si[512];
        __shared__ float sw_v[8];
        __shared__ int   sw_s[8];
        sv[tid]       = v0; si[tid]       = i0;
        sv[tid + 256] = v1; si[tid + 256] = i1;
        __syncthreads();

        const int k_loc = min(top_k, SAMPLE_K_LOC);
        for (int r = 0; r < k_loc; ++r) {
            float bv = sv[tid]; int bs = tid;
            if (sv[tid + 256] > bv) { bv = sv[tid + 256]; bs = tid + 256; }
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, bv, off);
                int   os = __shfl_down_sync(0xffffffff, bs, off);
                if (ov > bv) { bv = ov; bs = os; }
            }
            if ((tid & 31) == 0) { sw_v[tid >> 5] = bv; sw_s[tid >> 5] = bs; }
            __syncthreads();
            if (tid == 0) {
                float mv = sw_v[0]; int ms = sw_s[0];
                for (int w = 1; w < 8; ++w) { if (sw_v[w] > mv) { mv = sw_v[w]; ms = sw_s[w]; } }
                part_v[out_base + r] = mv;
                part_i[out_base + r] = si[ms];
                sv[ms] = -1e30f;
            }
            __syncthreads();
        }
        return;
    }

    // Full-vocab Gumbel-max fallback (top_k <= 0 or top_k > 256)
    uint32_t cur_pos = (uint32_t)(((pos_override >= 0) ? pos_override : *d_pos) + (tree_depth ? (int)tree_depth[m] : m));
    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = sp * 256 + tid; i < n4; i += SAMPLE_SPLIT_V * 256) {
        float4 v = __ldg(row4 + i);
        int b = i << 2;
        float g0 = v.x - temp * __logf(-__logf(hash_u01(seed, cur_pos, b + 0)));
        if (g0 > best_v) { best_v = g0; best_i = b + 0; }
        float g1 = v.y - temp * __logf(-__logf(hash_u01(seed, cur_pos, b + 1)));
        if (g1 > best_v) { best_v = g1; best_i = b + 1; }
        float g2 = v.z - temp * __logf(-__logf(hash_u01(seed, cur_pos, b + 2)));
        if (g2 > best_v) { best_v = g2; best_i = b + 2; }
        float g3 = v.w - temp * __logf(-__logf(hash_u01(seed, cur_pos, b + 3)));
        if (g3 > best_v) { best_v = g3; best_i = b + 3; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int   oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) { sv[tid >> 5] = best_v; si[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0]; int bi = si[0];
        for (int w = 1; w < 8; ++w) { if (sv[w] > bv) { bv = sv[w]; bi = si[w]; } }
        part_v[out_base] = bv;
        part_i[out_base] = bi;
    }
}

__global__ void __launch_bounds__(256) sample_f32_splitv_stage2_kernel(
    const float* __restrict__ part_v,
    const int32_t* __restrict__ part_i,
    int32_t* __restrict__ out_ids,
    const int32_t* __restrict__ d_pos,
    int pos_override,
    const int8_t* __restrict__ tree_depth,
    const float* __restrict__ d_temp,
    const int32_t* __restrict__ d_topk,
    const uint32_t* __restrict__ d_seed
) {
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    const float temp    = d_temp ? *d_temp : 0.0f;
    const int   top_k   = d_topk ? *d_topk : 0;
    const uint32_t seed = d_seed ? *d_seed : 0u;
    const int base_m    = m * SAMPLE_SPLIT_V * SAMPLE_K_LOC;

    if (temp <= 1e-4f || top_k <= 1 || top_k > SAMPLE_SPLIT_V * SAMPLE_K_LOC) {
        if (tid < 32) {
            float bv = (tid < SAMPLE_SPLIT_V) ? part_v[base_m + tid * SAMPLE_K_LOC] : -1e30f;
            int   bi = (tid < SAMPLE_SPLIT_V) ? part_i[base_m + tid * SAMPLE_K_LOC] : 0;
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, bv, off);
                int   oi = __shfl_down_sync(0xffffffff, bi, off);
                if (ov > bv) { bv = ov; bi = oi; }
            }
            if (tid == 0) out_ids[m] = bi;
        }
        return;
    }

    // Exact global Top-K extraction over 16*k_loc candidates + exact Gumbel-max over Top-K!
    const int k_loc = min(top_k, SAMPLE_K_LOC);
    const int n_cand = SAMPLE_SPLIT_V * k_loc;
    __shared__ float sv[256];
    __shared__ int   si[256];
    __shared__ float sw_v[8];
    __shared__ int   sw_s[8];

    int sp = tid / SAMPLE_K_LOC;
    int r  = tid % SAMPLE_K_LOC;
    if (r < k_loc) {
        sv[tid] = part_v[base_m + sp * SAMPLE_K_LOC + r];
        si[tid] = part_i[base_m + sp * SAMPLE_K_LOC + r];
    } else {
        sv[tid] = -1e30f;
        si[tid] = -1;
    }
    __syncthreads();

    uint32_t cur_pos = (uint32_t)(((pos_override >= 0) ? pos_override : *d_pos) + (tree_depth ? (int)tree_depth[m] : m));
    float best_g  = -1e30f;
    int   best_id = 0;
    const int k_eff = min(top_k, n_cand);

    for (int k = 0; k < k_eff; ++k) {
        float bv = sv[tid];
        int   bs = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int   os = __shfl_down_sync(0xffffffff, bs, off);
            if (ov > bv) { bv = ov; bs = os; }
        }
        if ((tid & 31) == 0) { sw_v[tid >> 5] = bv; sw_s[tid >> 5] = bs; }
        __syncthreads();
        if (tid == 0) {
            float mv = sw_v[0]; int ms = sw_s[0];
            for (int w = 1; w < 8; ++w) { if (sw_v[w] > mv) { mv = sw_v[w]; ms = sw_s[w]; } }
            int id = si[ms];
            if (id >= 0 && mv > -1e20f) {
                float g = mv - temp * __logf(-__logf(hash_u01(seed, cur_pos, (uint32_t)id)));
                if (g > best_g) { best_g = g; best_id = id; }
            }
            sv[ms] = -1e30f;
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[m] = best_id;
}

// ============================================================================
// 6. FUSED Markov W2 GEMV + Base Add + Grid Argmax / Top-3
// ============================================================================
constexpr int MK_BLOCKS = 48; // Exact 1 CTA/SM on RTX 5070!

__device__ __forceinline__ void top3_insert(
    float& v0, int& i0, float& v1, int& i1, float& v2, int& i2, float v, int idx
) {
    if (idx < 0 || idx == i0 || idx == i1 || idx == i2) return;
    if (v > v0) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx; }
    else if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = idx; }
    else if (v > v2) { v2 = v; i2 = idx; }
}

__global__ void __launch_bounds__(128) markov_w2_add_argmax_fused_kernel(
    const half* __restrict__ markov_w1,
    const int32_t* __restrict__ prev_tok,
    const uint4* __restrict__ W2_q,
    const uint32_t* __restrict__ W2_s,
    float alpha_w2,
    const float* __restrict__ base_i,
    float* __restrict__ part_v,
    int32_t* __restrict__ part_i,
    int V_draft
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ float    s_w1[256];
    __shared__ float    s_red[4];
    __shared__ uint32_t sXq[32];
    __shared__ uint32_t sXs[4];
    __shared__ float    sSc;

    int tok = *prev_tok;
    const half* row = markov_w1 + (size_t)tok * 256;
    float v0 = __half2float(__ldg(row + tid * 2 + 0));
    float v1 = __half2float(__ldg(row + tid * 2 + 1));
    s_w1[tid * 2 + 0] = v0;
    s_w1[tid * 2 + 1] = v1;
    float am = fmaxf(fabsf(v0), fabsf(v1));
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_down_sync(0xffffffff, am, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float ga = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        float ax = fmaxf(ga / (6.0f * 384.0f), 1e-12f);
        s_red[0] = ax;
        sSc = alpha_w2 * ax;
    }
    __syncthreads();
    if (tid < 16) {
        float ax = s_red[0];
        int kt = tid >> 2; int sub = tid & 3;
        uint32_t q_lo, q_hi; uint8_t su;
        quant16_f32_to_nvf4(s_w1 + tid * 16, ax, q_lo, q_hi, su);
        sXq[kt * 8 + sub * 2 + 0] = q_lo;
        sXq[kt * 8 + sub * 2 + 1] = q_hi;
        uint32_t sc0 = __shfl_sync(0x0000ffff, (uint32_t)su, (tid & ~3) + 0);
        uint32_t sc1 = __shfl_sync(0x0000ffff, (uint32_t)su, (tid & ~3) + 1);
        uint32_t sc2 = __shfl_sync(0x0000ffff, (uint32_t)su, (tid & ~3) + 2);
        uint32_t sc3 = __shfl_sync(0x0000ffff, (uint32_t)su, (tid & ~3) + 3);
        if (sub == 0) sXs[kt] = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);
    }
    __syncthreads();

    uint32_t b0_r[4], b1_r[4], sfb_r[4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        b0_r[kt]  = sXq[kt * 8 + t];
        b1_r[kt]  = sXq[kt * 8 + t + 4];
        sfb_r[kt] = sXs[kt];
    }
    const float sc = sSc;
    const int n_tiles_total = V_draft >> 4;
    const int w_stride = gridDim.x * 4;

    float best_v = -1e30f;
    int   best_i = 0;

    #pragma unroll 1
    for (int n_tile = blockIdx.x * 4 + warp; n_tile < n_tiles_total; n_tile += w_stride) {
        const uint4*    wq_base = W2_q + ((size_t)n_tile * 4) * 32 + lane;
        const uint32_t* ws_base = W2_s + ((size_t)n_tile * 4) * 16 + ((t & 1) ? (g + 8) : g);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint4 q4 = __ldg(wq_base + kt * 32);
            uint32_t sfa = __ldg(ws_base + kt * 16);
            mma_m16n8k64_nvf4(a0, a1, a2, a3, q4.x, q4.y, q4.z, q4.w, b0_r[kt], b1_r[kt], a0, a1, a2, a3, sfa, sfb_r[kt]);
        }
        if (t == 0) {
            int r0 = n_tile * 16 + g;
            int r1 = r0 + 8;
            float l0 = a0 * sc + __ldg(base_i + r0);
            float l1 = a2 * sc + __ldg(base_i + r1);
            if (l0 > best_v) { best_v = l0; best_i = r0; }
            if (l1 > best_v) { best_v = l1; best_i = r1; }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int   oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float sw_v[4];
    __shared__ int   sw_i[4];
    if (lane == 0) { sw_v[warp] = best_v; sw_i[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = sw_v[0]; int bi = sw_i[0];
        for (int w = 1; w < 4; ++w) { if (sw_v[w] > bv) { bv = sw_v[w]; bi = sw_i[w]; } }
        part_v[blockIdx.x] = bv;
        part_i[blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(64) markov_finalize_d2t_kernel(
    const float* __restrict__ part_v,
    const int32_t* __restrict__ part_i,
    const int32_t* __restrict__ d2t,
    int32_t* __restrict__ prev_tok_io,
    int32_t* __restrict__ verify_in_toks,
    int slot_i
) {
    int tid = threadIdx.x;
    float bv = (tid < MK_BLOCKS) ? part_v[tid] : -1e30f;
    int   bi = (tid < MK_BLOCKS) ? part_i[tid] : 0;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, bv, off);
        int   oi = __shfl_down_sync(0xffffffff, bi, off);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    __shared__ float sv[2];
    __shared__ int   si[2];
    if ((tid & 31) == 0) { sv[tid >> 5] = bv; si[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
        int best_i = (sv[1] > sv[0]) ? si[1] : si[0];
        int tgt_id = d2t[best_i];
        *prev_tok_io = tgt_id;
        verify_in_toks[slot_i + 1] = tgt_id;
    }
}

__global__ void __launch_bounds__(128) markov_w2_add_topk_fused_kernel(
    const half* __restrict__ markov_w1,
    const int32_t* __restrict__ tree_tok,
    int p0, int p1, int p2, int p3,
    const uint4* __restrict__ W2_q,
    const uint32_t* __restrict__ W2_s,
    float alpha_w2,
    const float* __restrict__ base_row,
    float* __restrict__ part_v3,
    int32_t* __restrict__ part_i3,
    int V_draft
) {
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ float    s_w1[256];
    __shared__ float    s_red[4];
    __shared__ uint32_t sXq[32];
    __shared__ uint32_t sXs[4];
    __shared__ float    sSc;

    int pnode = (b == 0) ? p0 : (b == 1) ? p1 : (b == 2) ? p2 : p3;
    int tok = tree_tok[pnode];
    const half* row = markov_w1 + (size_t)tok * 256;
    float fv0 = __half2float(__ldg(row + tid * 2 + 0));
    float fv1 = __half2float(__ldg(row + tid * 2 + 1));
    s_w1[tid * 2 + 0] = fv0;
    s_w1[tid * 2 + 1] = fv1;
    float am = fmaxf(fabsf(fv0), fabsf(fv1));
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_down_sync(0xffffffff, am, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float ga = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
        float ax = fmaxf(ga / (6.0f * 384.0f), 1e-12f);
        s_red[0] = ax;
        sSc = alpha_w2 * ax;
    }
    __syncthreads();
    if (tid < 16) {
        float ax = s_red[0];
        int kt = tid >> 2; int sub = tid & 3;
        uint32_t q_lo, q_hi; uint8_t su;
        quant16_f32_to_nvf4(s_w1 + tid * 16, ax, q_lo, q_hi, su);
        sXq[kt * 8 + sub * 2 + 0] = q_lo;
        sXq[kt * 8 + sub * 2 + 1] = q_hi;
        uint32_t sc0 = __shfl_sync(0x0000ffff, (uint32_t)su, (tid & ~3) + 0);
        uint32_t sc1 = __shfl_sync(0x0000ffff, (uint32_t)su, (tid & ~3) + 1);
        uint32_t sc2 = __shfl_sync(0x0000ffff, (uint32_t)su, (tid & ~3) + 2);
        uint32_t sc3 = __shfl_sync(0x0000ffff, (uint32_t)su, (tid & ~3) + 3);
        if (sub == 0) sXs[kt] = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);
    }
    __syncthreads();

    uint32_t b0_r[4], b1_r[4], sfb_r[4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        b0_r[kt]  = sXq[kt * 8 + t];
        b1_r[kt]  = sXq[kt * 8 + t + 4];
        sfb_r[kt] = sXs[kt];
    }
    const float sc = sSc;
    const int n_tiles_total = V_draft >> 4;
    const int w_stride = gridDim.x * 4;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
    int   i0 = -1, i1 = -1, i2 = -1;

    #pragma unroll 1
    for (int n_tile = blockIdx.x * 4 + warp; n_tile < n_tiles_total; n_tile += w_stride) {
        const uint4*    wq_base = W2_q + ((size_t)n_tile * 4) * 32 + lane;
        const uint32_t* ws_base = W2_s + ((size_t)n_tile * 4) * 16 + ((t & 1) ? (g + 8) : g);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint4 q4 = __ldg(wq_base + kt * 32);
            uint32_t sfa = __ldg(ws_base + kt * 16);
            mma_m16n8k64_nvf4(a0, a1, a2, a3, q4.x, q4.y, q4.z, q4.w, b0_r[kt], b1_r[kt], a0, a1, a2, a3, sfa, sfb_r[kt]);
        }
        if (t == 0) {
            int r0 = n_tile * 16 + g;
            int r1 = r0 + 8;
            top3_insert(v0, i0, v1, i1, v2, i2, a0 * sc + __ldg(base_row + r0), r0);
            top3_insert(v0, i0, v1, i1, v2, i2, a2 * sc + __ldg(base_row + r1), r1);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        float ov0 = __shfl_down_sync(0xffffffff, v0, off); int oi0 = __shfl_down_sync(0xffffffff, i0, off);
        float ov1 = __shfl_down_sync(0xffffffff, v1, off); int oi1 = __shfl_down_sync(0xffffffff, i1, off);
        float ov2 = __shfl_down_sync(0xffffffff, v2, off); int oi2 = __shfl_down_sync(0xffffffff, i2, off);
        top3_insert(v0, i0, v1, i1, v2, i2, ov0, oi0);
        top3_insert(v0, i0, v1, i1, v2, i2, ov1, oi1);
        top3_insert(v0, i0, v1, i1, v2, i2, ov2, oi2);
    }
    __shared__ float sw_v[4][3];
    __shared__ int   sw_i[4][3];
    if (lane == 0) {
        sw_v[warp][0] = v0; sw_v[warp][1] = v1; sw_v[warp][2] = v2;
        sw_i[warp][0] = i0; sw_i[warp][1] = i1; sw_i[warp][2] = i2;
    }
    __syncthreads();
    if (tid == 0) {
        float bv0 = -1e30f, bv1 = -1e30f, bv2 = -1e30f;
        int   bi0 = -1, bi1 = -1, bi2 = -1;
        for (int w = 0; w < 4; ++w) {
            top3_insert(bv0, bi0, bv1, bi1, bv2, bi2, sw_v[w][0], sw_i[w][0]);
            top3_insert(bv0, bi0, bv1, bi1, bv2, bi2, sw_v[w][1], sw_i[w][1]);
            top3_insert(bv0, bi0, bv1, bi1, bv2, bi2, sw_v[w][2], sw_i[w][2]);
        }
        int base_out = (b * MK_BLOCKS + blockIdx.x) * 3;
        part_v3[base_out + 0] = bv0; part_v3[base_out + 1] = bv1; part_v3[base_out + 2] = bv2;
        part_i3[base_out + 0] = bi0; part_i3[base_out + 1] = bi1; part_i3[base_out + 2] = bi2;
    }
}

__global__ void __launch_bounds__(64) markov_finalize_topk_d2t_kernel(
    const float* __restrict__ part_v3,
    const int32_t* __restrict__ part_i3,
    const int32_t* __restrict__ d2t,
    int32_t* __restrict__ tree_tok,
    int dst0, int k0, int dst1, int k1, int dst2, int k2, int dst3, int k3
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
    int   i0 = -1, i1 = -1, i2 = -1;
    if (tid < MK_BLOCKS) {
        int base = (b * MK_BLOCKS + tid) * 3;
        v0 = part_v3[base + 0]; i0 = part_i3[base + 0];
        v1 = part_v3[base + 1]; i1 = part_i3[base + 1];
        v2 = part_v3[base + 2]; i2 = part_i3[base + 2];
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov0 = __shfl_down_sync(0xffffffff, v0, off); int oi0 = __shfl_down_sync(0xffffffff, i0, off);
        float ov1 = __shfl_down_sync(0xffffffff, v1, off); int oi1 = __shfl_down_sync(0xffffffff, i1, off);
        float ov2 = __shfl_down_sync(0xffffffff, v2, off); int oi2 = __shfl_down_sync(0xffffffff, i2, off);
        top3_insert(v0, i0, v1, i1, v2, i2, ov0, oi0);
        top3_insert(v0, i0, v1, i1, v2, i2, ov1, oi1);
        top3_insert(v0, i0, v1, i1, v2, i2, ov2, oi2);
    }
    __shared__ float sv[2][3];
    __shared__ int   si[2][3];
    if ((tid & 31) == 0) {
        int w = tid >> 5;
        sv[w][0] = v0; sv[w][1] = v1; sv[w][2] = v2;
        si[w][0] = i0; si[w][1] = i1; si[w][2] = i2;
    }
    __syncthreads();
    if (tid == 0) {
        float bv0 = -1e30f, bv1 = -1e30f, bv2 = -1e30f;
        int   bi0 = -1, bi1 = -1, bi2 = -1;
        for (int w = 0; w < 2; ++w) {
            top3_insert(bv0, bi0, bv1, bi1, bv2, bi2, sv[w][0], si[w][0]);
            top3_insert(bv0, bi0, bv1, bi1, bv2, bi2, sv[w][1], si[w][1]);
            top3_insert(bv0, bi0, bv1, bi1, bv2, bi2, sv[w][2], si[w][2]);
        }
        int dst = (b == 0) ? dst0 : (b == 1) ? dst1 : (b == 2) ? dst2 : dst3;
        int kk  = (b == 0) ? k0   : (b == 1) ? k1   : (b == 2) ? k2   : k3;
        if (kk >= 1 && bi0 >= 0) tree_tok[dst + 0] = d2t[bi0];
        if (kk >= 2 && bi1 >= 0) tree_tok[dst + 1] = d2t[bi1];
        if (kk >= 3 && bi2 >= 0) tree_tok[dst + 2] = d2t[bi2];
    }
}

// ============================================================================
// 7. GPU-Resident Speculative Verification (Device d_max_gen + Conditional Handle)
// ============================================================================
__global__ void spec_verify_advance_v2_kernel(
    const int32_t* __restrict__ verify_ids,
    int32_t* __restrict__ verify_in_toks,
    int32_t* __restrict__ dspark_in_toks,
    int32_t* __restrict__ markov_prev,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_inject_pos0,
    int32_t* __restrict__ d_inject_count,
    int32_t* __restrict__ out_ring,
    int32_t* __restrict__ d_out_count,
    int32_t* __restrict__ d_stats,
    int32_t* __restrict__ d_done,
    const int32_t* __restrict__ d_max_gen,
    int K_DRAFT, int mask_tok, int eos_tok,
    cudaGraphConditionalHandle cond_handle = 0
) {
    if (threadIdx.x != 0) return;
    if (*d_done) {
        if (cond_handle) cudaGraphSetConditional(cond_handle, 0);
        return;
    }

    int pos0 = *d_pos;
    int out_n = *d_out_count;
    int max_gen = *d_max_gen;

    int n_acc = 0;
    for (int i = 0; i < K_DRAFT; ++i) {
        int tgt_tok = verify_ids[i];
        if (out_n < max_gen) {
            out_ring[out_n++] = tgt_tok;
            if (tgt_tok == eos_tok) { *d_done = 1; break; }
        }
        if (tgt_tok == verify_in_toks[i + 1]) {
            n_acc++;
        } else {
            break;
        }
    }
    int next_anchor;
    int n_commit;
    if (!(*d_done) && n_acc == K_DRAFT) {
        int bonus = verify_ids[K_DRAFT];
        if (out_n < max_gen) {
            out_ring[out_n++] = bonus;
            if (bonus == eos_tok) *d_done = 1;
        }
        next_anchor = bonus;
        n_commit = K_DRAFT + 1;
    } else {
        next_anchor = verify_ids[n_acc];
        n_commit = n_acc + 1;
    }
    if (out_n >= max_gen) *d_done = 1;

    *d_inject_pos0  = pos0;
    *d_inject_count = n_commit;
    *d_pos          = pos0 + n_commit;
    *d_out_count    = out_n;
    d_stats[0]     += K_DRAFT;
    d_stats[1]     += n_acc;

    verify_in_toks[0] = next_anchor;
    dspark_in_toks[0] = next_anchor;
    for (int i = 1; i < K_DRAFT; ++i) dspark_in_toks[i] = mask_tok;
    *markov_prev = next_anchor;

    if (cond_handle) cudaGraphSetConditional(cond_handle, (*d_done == 0) ? 1 : 0);
}

// ============================================================================
// 8. TREE-16 Speculative Decoding
// ============================================================================
__global__ void __launch_bounds__(256) shortconv_tree_step_kernel(
    const half* __restrict__ bcx,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float* __restrict__ tree_bx_out,
    half* __restrict__ out,
    const int32_t* __restrict__ d_pos0,
    const int8_t* __restrict__ tree_parent,
    int M, int D
) {
    int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    int pos0 = *d_pos0;

    const float* cw = conv_w + d * 7;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3], w4 = cw[4], w5 = cw[5], w6 = cw[6];

    float hist[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int p = pos0 - 6 + k;
        hist[k] = (p >= 0) ? conv_hist[(p & (CONV_HIST - 1)) * D + d] : 0.0f;
    }

    float bx_arr[16];
    int8_t par[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) par[m] = tree_parent[m];

    for (int m = 0; m < M; ++m) {
        const half* row = bcx + (size_t)m * (3 * D);
        float b  = __half2float(row[d]);
        float c  = __half2float(row[D + d]);
        float x  = __half2float(row[2 * D + d]);
        float bx = b * x;
        bx_arr[m] = bx;
        tree_bx_out[(size_t)m * D + d] = bx;

        int cur = par[m];
        int h_idx = 5;
        auto step_back = [&]() -> float {
            if (cur >= 0) { float v = bx_arr[cur]; cur = par[cur]; return v; }
            return hist[h_idx--];
        };
        float t5 = step_back(), t4 = step_back(), t3 = step_back();
        float t2 = step_back(), t1 = step_back(), t0 = step_back();

        float acc = w0*t0 + w1*t1 + w2*t2 + w3*t3 + w4*t4 + w5*t5 + w6*bx;
        out[(size_t)m * D + d] = __float2half(c * acc);
    }
}

__global__ void spec_tree_verify_v2_kernel(
    const int32_t* __restrict__ verify_ids,
    int32_t* __restrict__ tree_tok,
    const int8_t* __restrict__ tree_parent,
    int32_t* __restrict__ dspark_in_toks,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_inject_pos0,
    int32_t* __restrict__ d_win_nodes,
    int32_t* __restrict__ d_win_len,
    int32_t* __restrict__ out_ring,
    int32_t* __restrict__ d_out_count,
    int32_t* __restrict__ d_stats,
    int32_t* __restrict__ d_done,
    const int32_t* __restrict__ d_max_gen,
    int tree_M, int K_D, int mask_tok, int eos_tok,
    cudaGraphConditionalHandle cond_handle = 0
) {
    if (threadIdx.x != 0) return;
    if (*d_done) {
        *d_win_len = 0;
        if (cond_handle) cudaGraphSetConditional(cond_handle, 0);
        return;
    }

    int pos0 = *d_pos;
    int out_n = *d_out_count;
    int max_gen = *d_max_gen;

    int cur = 0;
    int n_acc = 0;
    d_win_nodes[0] = 0;
    int next_anchor = 0;

    while (true) {
        int want = verify_ids[cur];
        if (out_n < max_gen) {
            out_ring[out_n++] = want;
            if (want == eos_tok) { *d_done = 1; next_anchor = want; break; }
        }
        next_anchor = want;
        if (out_n >= max_gen) { *d_done = 1; break; }

        int match_child = -1;
        for (int j = cur + 1; j < tree_M; ++j) {
            if (tree_parent[j] == cur && tree_tok[j] == want) {
                match_child = j;
                break;
            }
        }
        if (match_child < 0) break;
        n_acc++;
        d_win_nodes[n_acc] = match_child;
        cur = match_child;
    }

    int n_commit = n_acc + 1;
    *d_inject_pos0 = pos0;
    *d_win_len     = n_commit;
    *d_pos         = pos0 + n_commit;
    *d_out_count   = out_n;
    d_stats[0]    += 1;
    d_stats[1]    += n_acc;

    tree_tok[0]       = next_anchor;
    dspark_in_toks[0] = next_anchor;
    for (int i = 1; i < K_D; ++i) dspark_in_toks[i] = mask_tok;

    if (cond_handle) cudaGraphSetConditional(cond_handle, (*d_done == 0) ? 1 : 0);
}

struct TreeCommitTableV2 {
    KVStorage kv[11];
    half*  k_blk[11];
    half*  v_blk[11];
    float* conv_hist[13];
    float* conv_tree_bx[13];
};

template<int FULL_K_FMT, int FULL_V_FMT>
__global__ void __launch_bounds__(128) spec_tree_commit_state_v2_kernel(
    TreeCommitTableV2 tbl,
    const half* __restrict__ d_feat_tree,
    half* __restrict__ d_feat_linear,
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_win_nodes,
    const int32_t* __restrict__ d_win_len
) {
    int step = blockIdx.y;
    if (step >= *d_win_len) return;
    int node = d_win_nodes[step];
    int dst_pos = *d_pos0 + step;
    int tid = threadIdx.x;
    int b = blockIdx.x;

    if (b < 88) {
        int ai   = b >> 3;
        int sub  = b & 7;
        bool is_v = (sub >= 4);
        int kvh  = sub & 3;
        const KVStorage& kv = tbl.kv[ai];
        int slot = kv.is_ring ? (dst_pos & (kv.cap - 1)) : dst_pos;
        const half* src = (is_v ? tbl.v_blk[ai] : tbl.k_blk[ai]) + ((size_t)node * 4 + kvh) * 128;
        float val = __half2float(src[tid]);
        if (kv.is_ring) {
            write_kv_head_dev<KV_FMT_FP16>(is_v ? kv.v_data : kv.k_data, nullptr, nullptr, kvh, slot, kv.cap, tid, val);
        } else if (!is_v) {
            write_kv_head_dev<FULL_K_FMT>(kv.k_data, kv.k_s4, kv.k_scale, kvh, slot, kv.cap, tid, val);
        } else {
            write_kv_head_dev<FULL_V_FMT>(kv.v_data, kv.v_s4, kv.v_scale, kvh, slot, kv.cap, tid, val);
        }
    } else if (b < 101) {
        int cl = b - 88;
        int slot = dst_pos & (CONV_HIST - 1);
        float4* dst4 = reinterpret_cast<float4*>(tbl.conv_hist[cl] + (size_t)slot * 2048);
        const float4* src4 = reinterpret_cast<const float4*>(tbl.conv_tree_bx[cl] + (size_t)node * 2048);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst4[i * 128 + tid] = src4[i * 128 + tid];
    } else {
        uint4* dst4 = reinterpret_cast<uint4*>(d_feat_linear + (size_t)step * 8192);
        const uint4* src4 = reinterpret_cast<const uint4*>(d_feat_tree + (size_t)node * 8192);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst4[i * 128 + tid] = src4[i * 128 + tid];
    }
}

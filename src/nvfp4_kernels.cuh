#pragma once
// Blackwell sm_120a Core Kernels for LFM3-1.7B + DSpark (v2 Max-Speed)
// Verified on RTX 5070: mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstdint>
#include <cmath>
#include <cstdio>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

// Blackwell sm_120a Hardware Programmatic Dependent Launch (PDL) intrinsics
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template<typename KernelT, typename... Args>
inline void launch_pdl(bool enable_pdl, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, KernelT kernel, Args... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = enable_pdl ? attr : nullptr;
    cfg.numAttrs = enable_pdl ? 1 : 0;
    CK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_dev(float v) {
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return (uint8_t)s & 0x7Fu;
}

__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t u) {
    __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(u & 0x7Fu), __NV_E4M3);
    return __half2float(*reinterpret_cast<half*>(&h));
}

__device__ __forceinline__ half ue4m3_to_half_dev(uint8_t u) {
    __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(u & 0x7Fu), __NV_E4M3);
    return *reinterpret_cast<half*>(&h);
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_dev(float a, float b) {
    float2 f = make_float2(a, b);
    return (uint8_t)__nv_cvt_float2_to_fp4x2(f, __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ void mma_m16n8k64_nvf4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb)
    );
}

// Quantize a single 16-element float group in registers
__device__ __forceinline__ void quant16_f32_to_nvf4(
    const float* __restrict__ v, float alpha_x,
    uint32_t& q_lo, uint32_t& q_hi, uint8_t& s_u8
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float s_raw = amax / (6.0f * alpha_x);
    s_u8 = f32_to_ue4m3_dev(s_raw);
    float s_dec = ue4m3_to_f32_dev(s_u8) * alpha_x;
    float inv_s = (s_dec > 1e-30f) ? (1.0f / s_dec) : 0.0f;

    uint32_t b0 = f32x2_to_e2m1x2_dev(v[0]*inv_s,  v[1]*inv_s);
    uint32_t b1 = f32x2_to_e2m1x2_dev(v[2]*inv_s,  v[3]*inv_s);
    uint32_t b2 = f32x2_to_e2m1x2_dev(v[4]*inv_s,  v[5]*inv_s);
    uint32_t b3 = f32x2_to_e2m1x2_dev(v[6]*inv_s,  v[7]*inv_s);
    q_lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

    uint32_t b4 = f32x2_to_e2m1x2_dev(v[8]*inv_s,  v[9]*inv_s);
    uint32_t b5 = f32x2_to_e2m1x2_dev(v[10]*inv_s, v[11]*inv_s);
    uint32_t b6 = f32x2_to_e2m1x2_dev(v[12]*inv_s, v[13]*inv_s);
    uint32_t b7 = f32x2_to_e2m1x2_dev(v[14]*inv_s, v[15]*inv_s);
    q_hi = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
}

// Zero-SHMEM Register-Only NVFP4 quantization for D=2048 (256 threads, 8 consecutive floats/thread!)
// Bit-for-bit identical to quant16_f32_to_nvf4, with ZERO shared memory & ZERO 16-way bank conflicts!
__device__ __forceinline__ void quant8_pair_reg_to_nvf4_d2048(
    const float v[8], float amax8, float ax,
    uint32_t* __restrict__ X_q_row, // [256] uint32
    uint32_t* __restrict__ X_s_row, // [32]  uint32
    int tid
) {
    // Pair adjacent threads (even = 2k, odd = 2k+1) -> exact 16-element block amax!
    float b_amax = fmaxf(amax8, __shfl_xor_sync(0xffffffff, amax8, 1));
    uint8_t su = f32_to_ue4m3_dev(b_amax / (6.0f * ax));
    float s_dec = ue4m3_to_f32_dev(su) * ax;
    float inv_s = (s_dec > 1e-30f) ? (1.0f / s_dec) : 0.0f;

    uint32_t b0 = f32x2_to_e2m1x2_dev(v[0]*inv_s, v[1]*inv_s);
    uint32_t b1 = f32x2_to_e2m1x2_dev(v[2]*inv_s, v[3]*inv_s);
    uint32_t b2 = f32x2_to_e2m1x2_dev(v[4]*inv_s, v[5]*inv_s);
    uint32_t b3 = f32x2_to_e2m1x2_dev(v[6]*inv_s, v[7]*inv_s);
    X_q_row[tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

    // Every 8 threads cover 4 x 16-element blocks (= 1 K=64 tile) -> gather scales from lanes +0,+2,+4,+6
    int base = tid & ~7;
    uint32_t s0 = __shfl_sync(0xffffffff, (uint32_t)su, base + 0);
    uint32_t s1 = __shfl_sync(0xffffffff, (uint32_t)su, base + 2);
    uint32_t s2 = __shfl_sync(0xffffffff, (uint32_t)su, base + 4);
    uint32_t s3 = __shfl_sync(0xffffffff, (uint32_t)su, base + 6);
    if ((tid & 7) == 0) {
        X_s_row[tid >> 3] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ============================================================================
// 1. Fused RMSNorm + Dynamic Block-16 NVFP4 Quantization (1 CTA per token!)
//    Fast zero-SHMEM register path for D == 2048!
// ============================================================================
__global__ void __launch_bounds__(256) rmsnorm_quant_nvf4_kernel(
    const half* __restrict__ X_in,
    const float* __restrict__ W_norm,
    uint32_t* __restrict__ X_q,
    uint32_t* __restrict__ X_s,
    float* __restrict__ alpha_x,
    half* __restrict__ X_norm_out,
    int D, float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const half* x = X_in + (size_t)m * D;
    __shared__ float s_red[8];

    if (D == 2048) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x) + tid);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        float vf[8];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xh[j]);
            vf[j * 2 + 0] = f.x;
            vf[j * 2 + 1] = f.y;
            ss += f.x * f.x + f.y * f.y;
        }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
        if ((tid & 31) == 0) s_red[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        float inv_rms = s_red[0];

        float4 wn0 = __ldg(reinterpret_cast<const float4*>(W_norm) + tid * 2 + 0);
        float4 wn1 = __ldg(reinterpret_cast<const float4*>(W_norm) + tid * 2 + 1);
        const float wn[8] = {wn0.x, wn0.y, wn0.z, wn0.w, wn1.x, wn1.y, wn1.z, wn1.w};

        uint4 xn_u4;
        half2* xnh = reinterpret_cast<half2*>(&xn_u4);
        float amax8 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = vf[j * 2 + 0] * inv_rms * wn[j * 2 + 0];
            float v1 = vf[j * 2 + 1] * inv_rms * wn[j * 2 + 1];
            vf[j * 2 + 0] = v0;
            vf[j * 2 + 1] = v1;
            if (X_norm_out) xnh[j] = __floats2half2_rn(v0, v1);
            amax8 = fmaxf(amax8, fmaxf(fabsf(v0), fabsf(v1)));
        }
        if (X_norm_out) reinterpret_cast<uint4*>(X_norm_out + (size_t)m * 2048)[tid] = xn_u4;

        float local_amax = amax8;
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
        quant8_pair_reg_to_nvf4_d2048(vf, amax8, s_red[0], X_q + (size_t)m * 256, X_s + (size_t)m * 32, tid);
        return;
    }

    // Generic fallback for D != 2048
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = __half2float(x[i]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_red[0];

    extern __shared__ float s_buf[];
    float local_amax = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float v = __half2float(x[i]) * inv_rms * W_norm[i];
        s_buf[(i >> 4) * 17 + (i & 15)] = v;
        if (X_norm_out) X_norm_out[(size_t)m * D + i] = __float2half(v);
        local_amax = fmaxf(local_amax, fabsf(v));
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

    const int n_k64 = D >> 6;
    for (int kt = tid >> 2; kt < n_k64; kt += 64) {
        int sub = tid & 3;
        uint32_t q_lo, q_hi; uint8_t su;
        quant16_f32_to_nvf4(s_buf + (kt * 4 + sub) * 17, ax, q_lo, q_hi, su);
        X_q[(size_t)m * (D >> 3) + kt * 8 + sub * 2 + 0] = q_lo;
        X_q[(size_t)m * (D >> 3) + kt * 8 + sub * 2 + 1] = q_hi;
        uint32_t s0 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 0);
        uint32_t s1 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 1);
        uint32_t s2 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 2);
        uint32_t s3 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 3);
        if (sub == 0) X_s[(size_t)m * n_k64 + kt] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ============================================================================
// 2. Standalone Dynamic Block-16 NVFP4 Quantizer (FP16 -> NVFP4)
//    Zero-SHMEM register path for D == 2048; stride-17 padded for D == 8192!
// ============================================================================
__global__ void __launch_bounds__(256) quant_f16_to_nvf4_kernel(
    const half* __restrict__ X_in,
    uint32_t* __restrict__ X_q,
    uint32_t* __restrict__ X_s,
    float* __restrict__ alpha_x,
    int D
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const half* x = X_in + (size_t)m * D;
    __shared__ float s_red[8];

    if (D == 2048) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x) + tid);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        float vf[8];
        float amax8 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xh[j]);
            vf[j * 2 + 0] = f.x;
            vf[j * 2 + 1] = f.y;
            amax8 = fmaxf(amax8, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        float local_amax = amax8;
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
        quant8_pair_reg_to_nvf4_d2048(vf, amax8, s_red[0], X_q + (size_t)m * 256, X_s + (size_t)m * 32, tid);
        return;
    }

    extern __shared__ float s_buf[]; // (D/16)*17 floats -> ZERO bank conflicts!
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const int n8 = D >> 3;
    float local_amax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        uint4 xv = __ldg(x4 + i);
        const half2* xh = reinterpret_cast<const half2*>(&xv);
        int blk = i >> 1;
        int half_off = (i & 1) << 3;
        float* dst = s_buf + blk * 17 + half_off;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(xh[j]);
            dst[j * 2 + 0] = f.x;
            dst[j * 2 + 1] = f.y;
            local_amax = fmaxf(local_amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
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

    const int n_k64 = D >> 6;
    for (int kt = tid >> 2; kt < n_k64; kt += 64) {
        int sub = tid & 3;
        uint32_t q_lo, q_hi; uint8_t su;
        quant16_f32_to_nvf4(s_buf + (kt * 4 + sub) * 17, ax, q_lo, q_hi, su);
        X_q[(size_t)m * (D >> 3) + kt * 8 + sub * 2 + 0] = q_lo;
        X_q[(size_t)m * (D >> 3) + kt * 8 + sub * 2 + 1] = q_hi;
        uint32_t s0 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 0);
        uint32_t s1 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 1);
        uint32_t s2 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 2);
        uint32_t s3 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 3);
        if (sub == 0) X_s[(size_t)m * n_k64 + kt] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ============================================================================
// 3. Fused SwiGLU + Bank-Conflict-Free Dynamic NVFP4 Quantization!
//    Uses stride-17 padded s_buf ((FF/16)*17 floats) -> ZERO 16-way bank conflicts!
// ============================================================================
__global__ void __launch_bounds__(256) swiglu_quant_nvf4_kernel(
    const half* __restrict__ GU, // [M, 2*FF] where [0..FF-1] is gate, [FF..2*FF-1] is up
    uint32_t* __restrict__ X_q,
    uint32_t* __restrict__ X_s,
    float* __restrict__ alpha_x,
    int FF
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const half* g_ptr = GU + (size_t)m * (2 * FF);
    const half* u_ptr = g_ptr + FF;
    extern __shared__ float s_buf[]; // [(FF/16) * 17] floats (32.6 KB for 7680, 26.1 KB for 6144)
    __shared__ float s_red[8];

    const uint4* g4 = reinterpret_cast<const uint4*>(g_ptr);
    const uint4* u4 = reinterpret_cast<const uint4*>(u_ptr);
    const int n8 = FF >> 3;
    pdl_wait();
    float local_amax = 0.0f;
    for (int i = tid; i < n8; i += 256) {
        uint4 gv = __ldg(g4 + i);
        uint4 uv = __ldg(u4 + i);
        const half2* gh = reinterpret_cast<const half2*>(&gv);
        const half2* uh = reinterpret_cast<const half2*>(&uv);
        int blk = i >> 1;
        int half_off = (i & 1) << 3;
        float* dst = s_buf + blk * 17 + half_off;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fg = __half22float2(gh[j]);
            float2 fu = __half22float2(uh[j]);
            float v0 = (fg.x / (1.0f + __expf(-fg.x))) * fu.x;
            float v1 = (fg.y / (1.0f + __expf(-fg.y))) * fu.y;
            dst[j * 2 + 0] = v0;
            dst[j * 2 + 1] = v1;
            local_amax = fmaxf(local_amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }
    for (int off = 16; off > 0; off >>= 1) local_amax = fmaxf(local_amax, __shfl_down_sync(0xffffffff, local_amax, off));
    if ((tid & 31) == 0) s_red[tid >> 5] = local_amax;
    __syncthreads();
    if (tid == 0) {
        float ga = 0.0f;
        for (int w = 0; w < 8; ++w) ga = fmaxf(ga, s_red[w]);
        float ax = fmaxf(ga / (6.0f * 384.0f), 1e-12f);
        s_red[0] = ax;
        alpha_x[m] = ax;
    }
    __syncthreads();
    float ax = s_red[0];
    pdl_launch_dependents();

    const int n_k64 = FF >> 6;
    for (int kt = tid >> 2; kt < n_k64; kt += 64) {
        int sub = tid & 3;
        uint32_t q_lo, q_hi; uint8_t su;
        quant16_f32_to_nvf4(s_buf + (kt * 4 + sub) * 17, ax, q_lo, q_hi, su);
        X_q[(size_t)m * (FF >> 3) + kt * 8 + sub * 2 + 0] = q_lo;
        X_q[(size_t)m * (FF >> 3) + kt * 8 + sub * 2 + 1] = q_hi;
        uint32_t s0 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 0);
        uint32_t s1 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 1);
        uint32_t s2 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 2);
        uint32_t s3 = __shfl_sync(0xffffffff, (uint32_t)su, (tid & ~3) + 3);
        if (sub == 0) X_s[(size_t)m * n_k64 + kt] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ============================================================================
// 4. Fused Post-RMSNorm + Residual Add (supports FP16 or FP32 Split-K delta!)
// ============================================================================
template<int SPLIT_K = 1>
__global__ void __launch_bounds__(256) post_norm_res_add_kernel(
    half* __restrict__ residual,
    const void* __restrict__ delta,   // half* if SPLIT_K==1, float* [SPLIT_K, M, D] if SPLIT_K>1
    const float* __restrict__ w_post, // nullable
    int M, int D, float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    half* res = residual + (size_t)m * D;
    __shared__ float s_red[8];

    if (D == 2048) {
        pdl_wait();
        float df[8];
        if constexpr (SPLIT_K == 1) {
            uint4 dv = __ldg(reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(delta) + (size_t)m * 2048) + tid);
            const half2* dh = reinterpret_cast<const half2*>(&dv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { float2 f = __half22float2(dh[j]); df[j*2] = f.x; df[j*2+1] = f.y; }
        } else {
            const float* fbase = reinterpret_cast<const float*>(delta);
            #pragma unroll
            for (int j = 0; j < 8; ++j) df[j] = 0.0f;
            #pragma unroll
            for (int sp = 0; sp < SPLIT_K; ++sp) {
                const float4* sp4 = reinterpret_cast<const float4*>(fbase + ((size_t)sp * M + m) * 2048);
                float4 a = __ldg(sp4 + tid * 2 + 0);
                float4 b = __ldg(sp4 + tid * 2 + 1);
                df[0] += a.x; df[1] += a.y; df[2] += a.z; df[3] += a.w;
                df[4] += b.x; df[5] += b.y; df[6] += b.z; df[7] += b.w;
            }
        }
        float inv_post = 1.0f;
        if (w_post) {
            float ss = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) ss += df[j] * df[j];
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
            if ((tid & 31) == 0) s_red[tid >> 5] = ss;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_red[w];
                s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            inv_post = s_red[0];
        }
        uint4* res4 = reinterpret_cast<uint4*>(res);
        uint4 rv = res4[tid];
        const half2* rh = reinterpret_cast<const half2*>(&rv);
        float4 wp0 = w_post ? __ldg(reinterpret_cast<const float4*>(w_post) + tid * 2 + 0) : make_float4(1,1,1,1);
        float4 wp1 = w_post ? __ldg(reinterpret_cast<const float4*>(w_post) + tid * 2 + 1) : make_float4(1,1,1,1);
        const float wp[8] = {wp0.x, wp0.y, wp0.z, wp0.w, wp1.x, wp1.y, wp1.z, wp1.w};
        uint4 out_u4; half2* oh = reinterpret_cast<half2*>(&out_u4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 r = __half22float2(rh[j]);
            float n0 = r.x + (w_post ? (df[j*2] * inv_post * wp[j*2]) : df[j*2]);
            float n1 = r.y + (w_post ? (df[j*2+1] * inv_post * wp[j*2+1]) : df[j*2+1]);
            oh[j] = __floats2half2_rn(n0, n1);
        }
        res4[tid] = out_u4;
        return;
    }

    const half* del = reinterpret_cast<const half*>(delta) + (size_t)m * D;
    if (!w_post) {
        for (int i = tid; i < D; i += 256) res[i] = __float2half(__half2float(res[i]) + __half2float(del[i]));
        return;
    }
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = __half2float(del[i]); ss += v * v; }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = s_red[0];
    for (int i = tid; i < D; i += 256) res[i] = __float2half(__half2float(res[i]) + __half2float(del[i]) * inv_rms * w_post[i]);
}

// ============================================================================
// 4b. MEGA-FUSED Zero-SHMEM Post-RMSNorm + Split-K Reduce + Residual Add +
//     Optional Feature Capture + Next Pre-RMSNorm + Register-Only NVFP4 Quant!
//     ZERO dynamic SMEM, ZERO 16-way bank conflicts, fuses Split-K=3 reduction!
// ============================================================================
template<int SPLIT_K = 1>
__global__ void __launch_bounds__(256) fused_post_res_next_norm_quant_kernel(
    half* __restrict__ residual,         // [M, D] in/out
    const void* __restrict__ delta,      // half* [M, D] if SPLIT_K==1, else float* [SPLIT_K, M, D]
    const float* __restrict__ w_post,    // [D] nullable
    const float* __restrict__ w_next,    // [D] next pre-norm weight
    uint32_t* __restrict__ X_q,          // [M, D/8]
    uint32_t* __restrict__ X_s,          // [M, D/64]
    float* __restrict__ alpha_x,         // [M]
    half* __restrict__ X_norm_out,       // [M, D] nullable
    half* __restrict__ feat_buf,         // [M, 8192] nullable
    int feat_slot,                       // 0..3 or -1
    int M, int D, float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    half* res = residual + (size_t)m * D;
    __shared__ float s_red[8];

    // Fast Zero-SHMEM path for D == 2048 (100% of Target & DSpark layers!)
    if (D == 2048) {
        pdl_wait();
        float df[8];
        float ss = 0.0f;
        if constexpr (SPLIT_K == 1) {
            const uint4* del4 = reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(delta) + (size_t)m * 2048);
            uint4 dv_u4 = __ldg(del4 + tid);
            const half2* dh = reinterpret_cast<const half2*>(&dv_u4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(dh[j]);
                df[j * 2 + 0] = f.x;
                df[j * 2 + 1] = f.y;
                ss += f.x * f.x + f.y * f.y;
            }
        } else {
            const float* fbase = reinterpret_cast<const float*>(delta);
            #pragma unroll
            for (int j = 0; j < 8; ++j) df[j] = 0.0f;
            #pragma unroll
            for (int sp = 0; sp < SPLIT_K; ++sp) {
                const float4* sp4 = reinterpret_cast<const float4*>(fbase + ((size_t)sp * M + m) * 2048);
                float4 a = __ldg(sp4 + tid * 2 + 0);
                float4 b = __ldg(sp4 + tid * 2 + 1);
                df[0] += a.x; df[1] += a.y; df[2] += a.z; df[3] += a.w;
                df[4] += b.x; df[5] += b.y; df[6] += b.z; df[7] += b.w;
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) ss += df[j] * df[j];
        }

        float inv_post = 1.0f;
        if (w_post) {
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
            if ((tid & 31) == 0) s_red[tid >> 5] = ss;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_red[w];
                s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
            }
            __syncthreads();
            inv_post = s_red[0];
        }

        uint4* res4 = reinterpret_cast<uint4*>(res);
        uint4 rv_u4 = res4[tid];
        const half2* rh = reinterpret_cast<const half2*>(&rv_u4);
        float4 wp0 = w_post ? __ldg(reinterpret_cast<const float4*>(w_post) + tid * 2 + 0) : make_float4(1,1,1,1);
        float4 wp1 = w_post ? __ldg(reinterpret_cast<const float4*>(w_post) + tid * 2 + 1) : make_float4(1,1,1,1);
        const float wp[8] = {wp0.x, wp0.y, wp0.z, wp0.w, wp1.x, wp1.y, wp1.z, wp1.w};

        uint4 new_u4;
        half2* nh = reinterpret_cast<half2*>(&new_u4);
        float rf[8];
        float ss_next = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 r = __half22float2(rh[j]);
            float n0 = r.x + (w_post ? (df[j * 2 + 0] * inv_post * wp[j * 2 + 0]) : df[j * 2 + 0]);
            float n1 = r.y + (w_post ? (df[j * 2 + 1] * inv_post * wp[j * 2 + 1]) : df[j * 2 + 1]);
            half2 h2 = __floats2half2_rn(n0, n1);
            nh[j] = h2;
            float2 fn = __half22float2(h2);
            rf[j * 2 + 0] = fn.x;
            rf[j * 2 + 1] = fn.y;
            ss_next += fn.x * fn.x + fn.y * fn.y;
        }
        res4[tid] = new_u4;
        if (feat_buf && feat_slot >= 0) {
            reinterpret_cast<uint4*>(feat_buf + (size_t)m * 8192 + feat_slot * 2048)[tid] = new_u4;
        }

        for (int off = 16; off > 0; off >>= 1) ss_next += __shfl_down_sync(0xffffffff, ss_next, off);
        if ((tid & 31) == 0) s_red[tid >> 5] = ss_next;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_red[w];
            s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        float inv_next = s_red[0];

        float4 wn0 = __ldg(reinterpret_cast<const float4*>(w_next) + tid * 2 + 0);
        float4 wn1 = __ldg(reinterpret_cast<const float4*>(w_next) + tid * 2 + 1);
        const float wn[8] = {wn0.x, wn0.y, wn0.z, wn0.w, wn1.x, wn1.y, wn1.z, wn1.w};

        uint4 xn_u4;
        half2* xnh = reinterpret_cast<half2*>(&xn_u4);
        float amax8 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v0 = rf[j * 2 + 0] * inv_next * wn[j * 2 + 0];
            float v1 = rf[j * 2 + 1] * inv_next * wn[j * 2 + 1];
            rf[j * 2 + 0] = v0;
            rf[j * 2 + 1] = v1;
            if (X_norm_out) xnh[j] = __floats2half2_rn(v0, v1);
            amax8 = fmaxf(amax8, fmaxf(fabsf(v0), fabsf(v1)));
        }
        if (X_norm_out) reinterpret_cast<uint4*>(X_norm_out + (size_t)m * 2048)[tid] = xn_u4;

        float local_amax = amax8;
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
        pdl_launch_dependents();

        // Register-only NVFP4 quantization: ZERO shared memory buffer, ZERO bank conflicts!
        quant8_pair_reg_to_nvf4_d2048(rf, amax8, s_red[0], X_q + (size_t)m * 256, X_s + (size_t)m * 32, tid);
        return;
    }
}

// ============================================================================
// 4c. Fused Split-K Reduce (float* [SPLIT_K, M, D]) + RMSNorm + NVFP4 Quant (for dsp_fc!)
// ============================================================================
template<int SPLIT_K>
__global__ void __launch_bounds__(256) splitk_reduce_rmsnorm_quant_d2048_kernel(
    const float* __restrict__ Y_split, // [SPLIT_K, M, 2048]
    const float* __restrict__ W_norm,  // [2048]
    uint32_t* __restrict__ X_q,        // [M, 256]
    uint32_t* __restrict__ X_s,        // [M, 32]
    float* __restrict__ alpha_x,       // [M]
    int M, float eps
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_red[8];

    float vf[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        const float4* sp4 = reinterpret_cast<const float4*>(Y_split + ((size_t)sp * M + m) * 2048);
        float4 a = __ldg(sp4 + tid * 2 + 0);
        float4 b = __ldg(sp4 + tid * 2 + 1);
        vf[0] += a.x; vf[1] += a.y; vf[2] += a.z; vf[3] += a.w;
        vf[4] += b.x; vf[5] += b.y; vf[6] += b.z; vf[7] += b.w;
    }
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss += vf[j] * vf[j];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_red[0];

    float4 wn0 = __ldg(reinterpret_cast<const float4*>(W_norm) + tid * 2 + 0);
    float4 wn1 = __ldg(reinterpret_cast<const float4*>(W_norm) + tid * 2 + 1);
    const float wn[8] = {wn0.x, wn0.y, wn0.z, wn0.w, wn1.x, wn1.y, wn1.z, wn1.w};
    float amax8 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        vf[j] = vf[j] * inv_rms * wn[j];
        amax8 = fmaxf(amax8, fabsf(vf[j]));
    }
    float local_amax = amax8;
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
    quant8_pair_reg_to_nvf4_d2048(vf, amax8, s_red[0], X_q + (size_t)m * 256, X_s + (size_t)m * 32, tid);
}

// ============================================================================
// 5a. 605 GB/s ZERO-SHMEM Blackwell sm_120a W4A4 NVFP4 Tensor Core GEMM!
// ============================================================================
template<int WARPS, int M_TILES, bool OUT_F32 = false>
__global__ void __launch_bounds__(WARPS * 32) nvf4_w4a4_gemm_ldg_kernel(
    const uint4* __restrict__ W_q,
    const uint32_t* __restrict__ W_s,
    float alpha_w,
    const uint32_t* __restrict__ X_q,
    const uint32_t* __restrict__ X_s,
    const float* __restrict__ alpha_x,
    void* __restrict__ Y_out,
    int N, int K, int M_actual
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tile = blockIdx.x * WARPS + warp;
    if (n_tile * 16 >= N) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_k64 = K >> 6;
    const int xq_stride = K >> 3;

    float acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    const uint4*    wq_base = W_q + ((size_t)n_tile * n_k64) * 32 + lane;
    const uint32_t* ws_base = W_s + ((size_t)n_tile * n_k64) * 16 + ((t & 1) ? (g + 8) : g);

    const uint32_t* xq_ptr[M_TILES];
    const uint32_t* xs_ptr[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m = mt * 8 + g;
        int mc = (m < M_actual) ? m : 0;
        xq_ptr[mt] = X_q + (size_t)mc * xq_stride + t;
        xs_ptr[mt] = X_s + (size_t)mc * n_k64;
    }

    // Overlap first weight prefetch with producer tail before waiting on X_q/X_s!
    uint4 q4_next = __ldg(wq_base);
    uint32_t sfa_next = __ldg(ws_base);
    pdl_wait();

    #pragma unroll 4
    for (int kt = 0; kt < n_k64; ++kt) {
        uint4 q4 = (kt == 0) ? q4_next : __ldg(wq_base + kt * 32);
        uint32_t sfa = (kt == 0) ? sfa_next : __ldg(ws_base + kt * 16);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t b0  = __ldg(xq_ptr[mt] + kt * 8);
            uint32_t b1  = __ldg(xq_ptr[mt] + kt * 8 + 4);
            uint32_t sfb = __ldg(xs_ptr[mt] + kt);
            mma_m16n8k64_nvf4(
                acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                q4.x, q4.y, q4.z, q4.w, b0, b1,
                acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                sfa, sfb);
        }
    }

    pdl_launch_dependents();
    const int r0 = n_tile * 16 + g;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int c0 = mt * 8 + t * 2;
        if (c0 < M_actual) {
            float sc0 = alpha_w * __ldg(alpha_x + c0);
            if constexpr (OUT_F32) {
                float* Yf = (float*)Y_out;
                Yf[(size_t)c0 * N + r0] = acc[mt][0] * sc0;
                Yf[(size_t)c0 * N + r1] = acc[mt][2] * sc0;
            } else {
                half* Yh = (half*)Y_out;
                Yh[(size_t)c0 * N + r0] = __float2half(acc[mt][0] * sc0);
                Yh[(size_t)c0 * N + r1] = __float2half(acc[mt][2] * sc0);
            }
        }
        if (c0 + 1 < M_actual) {
            float sc1 = alpha_w * __ldg(alpha_x + c0 + 1);
            if constexpr (OUT_F32) {
                float* Yf = (float*)Y_out;
                Yf[(size_t)(c0 + 1) * N + r0] = acc[mt][1] * sc1;
                Yf[(size_t)(c0 + 1) * N + r1] = acc[mt][3] * sc1;
            } else {
                half* Yh = (half*)Y_out;
                Yh[(size_t)(c0 + 1) * N + r0] = __float2half(acc[mt][1] * sc1);
                Yh[(size_t)(c0 + 1) * N + r1] = __float2half(acc[mt][3] * sc1);
            }
        }
    }
}

// ============================================================================
// 5b. Split-K=3 SM-Balanced W4A4 NVFP4 GEMM for N=2048 (384 CTAs = 8.00 waves on 48 SMs!)
//     Eliminates the 2.67-wave SM imbalance on ffn_dn, wo, conv_out, dsp_fc!
//     Outputs FP32 partials [SPLIT_K, M_actual, N] reduced for free inside fused_post_res_next_norm_quant!
// ============================================================================
template<int M_TILES, int SPLIT_K>
__global__ void __launch_bounds__(32) nvf4_w4a4_gemm_ldg_splitk_kernel(
    const uint4* __restrict__ W_q,
    const uint32_t* __restrict__ W_s,
    float alpha_w,
    const uint32_t* __restrict__ X_q,
    const uint32_t* __restrict__ X_s,
    const float* __restrict__ alpha_x,
    float* __restrict__ Y_split, // [SPLIT_K, M_actual, N]
    int N, int K, int M_actual
) {
    const int lane   = threadIdx.x;
    const int n_tile = blockIdx.x;
    const int sp     = blockIdx.y;
    if (n_tile * 16 >= N) return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_k64 = K >> 6;
    const int xq_stride = K >> 3;
    const int kt_beg = (sp * n_k64) / SPLIT_K;
    const int kt_end = ((sp + 1) * n_k64) / SPLIT_K;

    float acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    const uint4*    wq_base = W_q + ((size_t)n_tile * n_k64) * 32 + lane;
    const uint32_t* ws_base = W_s + ((size_t)n_tile * n_k64) * 16 + ((t & 1) ? (g + 8) : g);

    const uint32_t* xq_ptr[M_TILES];
    const uint32_t* xs_ptr[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m = mt * 8 + g;
        int mc = (m < M_actual) ? m : 0;
        xq_ptr[mt] = X_q + (size_t)mc * xq_stride + t;
        xs_ptr[mt] = X_s + (size_t)mc * n_k64;
    }

    uint4 q4_first = (kt_beg < kt_end) ? __ldg(wq_base + kt_beg * 32) : make_uint4(0,0,0,0);
    uint32_t sfa_first = (kt_beg < kt_end) ? __ldg(ws_base + kt_beg * 16) : 0u;
    pdl_wait();

    #pragma unroll 4
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        uint4 q4 = (kt == kt_beg) ? q4_first : __ldg(wq_base + kt * 32);
        uint32_t sfa = (kt == kt_beg) ? sfa_first : __ldg(ws_base + kt * 16);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            uint32_t b0  = __ldg(xq_ptr[mt] + kt * 8);
            uint32_t b1  = __ldg(xq_ptr[mt] + kt * 8 + 4);
            uint32_t sfb = __ldg(xs_ptr[mt] + kt);
            mma_m16n8k64_nvf4(
                acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                q4.x, q4.y, q4.z, q4.w, b0, b1,
                acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                sfa, sfb);
        }
    }

    pdl_launch_dependents();
    const int r0 = n_tile * 16 + g;
    const int r1 = r0 + 8;
    float* Yf = Y_split + (size_t)sp * M_actual * N;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int c0 = mt * 8 + t * 2;
        if (c0 < M_actual) {
            float sc0 = alpha_w * __ldg(alpha_x + c0);
            Yf[(size_t)c0 * N + r0] = acc[mt][0] * sc0;
            Yf[(size_t)c0 * N + r1] = acc[mt][2] * sc0;
        }
        if (c0 + 1 < M_actual) {
            float sc1 = alpha_w * __ldg(alpha_x + c0 + 1);
            Yf[(size_t)(c0 + 1) * N + r0] = acc[mt][1] * sc1;
            Yf[(size_t)(c0 + 1) * N + r1] = acc[mt][3] * sc1;
        }
    }
}

// ============================================================================
// 5c. Prefill GEMM launcher: tiles arbitrary M in chunks of 16 tokens along blockIdx.y!
// ============================================================================
template<int WARPS, bool OUT_F32 = false>
__global__ void __launch_bounds__(WARPS * 32) nvf4_w4a4_gemm_prefill_kernel(
    const uint4* __restrict__ W_q,
    const uint32_t* __restrict__ W_s,
    float alpha_w,
    const uint32_t* __restrict__ X_q,
    const uint32_t* __restrict__ X_s,
    const float* __restrict__ alpha_x,
    void* __restrict__ Y_out,
    int N, int K, int M_total
) {
    const int m_base = blockIdx.y * 16;
    const int m_actual = min(16, M_total - m_base);
    if (m_actual <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_tile = blockIdx.x * WARPS + warp;
    constexpr int K_CHUNK = 2048;
    constexpr int KT_CHUNK = K_CHUNK / 64;

    __shared__ uint32_t sXq[16][K_CHUNK / 8];
    __shared__ uint32_t sXs[16][KT_CHUNK];
    __shared__ float    sAx[16];

    if (threadIdx.x < 16) {
        sAx[threadIdx.x] = (threadIdx.x < m_actual) ? (alpha_w * alpha_x[m_base + threadIdx.x]) : 0.0f;
    }

    float acc[2][4] = {{0,0,0,0}, {0,0,0,0}};
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_k64 = K >> 6;
    const uint4*    wq_base = W_q + ((size_t)n_tile * n_k64) * 32;
    const uint32_t* ws_base = W_s + ((size_t)n_tile * n_k64) * 16;

    for (int k0 = 0; k0 < K; k0 += K_CHUNK) {
        const int cur_k = (k0 + K_CHUNK <= K) ? K_CHUNK : (K - k0);
        const int cur_kt = cur_k >> 6;
        const int u4_per_row = cur_k >> 5;
        const int total_u4 = m_actual * u4_per_row;
        for (int idx = threadIdx.x; idx < total_u4; idx += WARPS * 32) {
            int lm = idx / u4_per_row;
            int c4 = idx % u4_per_row;
            *reinterpret_cast<uint4*>(&sXq[lm][c4 * 4]) =
                *reinterpret_cast<const uint4*>(&X_q[(size_t)(m_base + lm) * (K >> 3) + (k0 >> 3) + c4 * 4]);
        }
        const int total_s = m_actual * cur_kt;
        for (int idx = threadIdx.x; idx < total_s; idx += WARPS * 32) {
            int lm = idx / cur_kt;
            int kt = idx % cur_kt;
            sXs[lm][kt] = X_s[(size_t)(m_base + lm) * n_k64 + (k0 >> 6) + kt];
        }
        __syncthreads();

        if (n_tile * 16 < N) {
            const int kt_base = k0 >> 6;
            #pragma unroll 4
            for (int lkt = 0; lkt < cur_kt; ++lkt) {
                int kt = kt_base + lkt;
                uint4 q4 = __ldg(wq_base + kt * 32 + lane);
                uint32_t sfa = __ldg(ws_base + kt * 16 + ((t & 1) ? (g + 8) : g));
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int lm = mt * 8 + g;
                    int lc = (lm < m_actual) ? lm : 0;
                    uint32_t b0 = sXq[lc][lkt * 8 + t];
                    uint32_t b1 = sXq[lc][lkt * 8 + t + 4];
                    uint32_t sfb = sXs[lc][lkt];
                    mma_m16n8k64_nvf4(
                        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        q4.x, q4.y, q4.z, q4.w, b0, b1,
                        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        sfa, sfb);
                }
            }
        }
        __syncthreads();
    }

    if (n_tile * 16 < N) {
        const int r0 = n_tile * 16 + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int c0 = mt * 8 + t * 2;
            if (c0 < m_actual) {
                float sc0 = sAx[c0];
                if constexpr (OUT_F32) {
                    ((float*)Y_out)[(size_t)(m_base + c0) * N + r0] = acc[mt][0] * sc0;
                    ((float*)Y_out)[(size_t)(m_base + c0) * N + r1] = acc[mt][2] * sc0;
                } else {
                    ((half*)Y_out)[(size_t)(m_base + c0) * N + r0] = __float2half(acc[mt][0] * sc0);
                    ((half*)Y_out)[(size_t)(m_base + c0) * N + r1] = __float2half(acc[mt][2] * sc0);
                }
            }
            if (c0 + 1 < m_actual) {
                float sc1 = sAx[c0 + 1];
                if constexpr (OUT_F32) {
                    ((float*)Y_out)[(size_t)(m_base + c0 + 1) * N + r0] = acc[mt][1] * sc1;
                    ((float*)Y_out)[(size_t)(m_base + c0 + 1) * N + r1] = acc[mt][3] * sc1;
                } else {
                    ((half*)Y_out)[(size_t)(m_base + c0 + 1) * N + r0] = __float2half(acc[mt][1] * sc1);
                    ((half*)Y_out)[(size_t)(m_base + c0 + 1) * N + r1] = __float2half(acc[mt][3] * sc1);
                }
            }
        }
    }
}

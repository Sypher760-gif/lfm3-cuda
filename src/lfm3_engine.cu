// LFM3-1.7B + DSpark Native Blackwell sm_120a CUDA Engine (v3 Max-Speed)
#include "lfm3_ops.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <chrono>

struct NVF4Mat {
    const uint4*    wq = nullptr;
    const uint32_t* ws = nullptr;
    float           alpha = 1.0f;
    int             N = 0, K = 0;
};

struct TargetLayer {
    bool is_attn = false;
    bool is_swa  = false;
    const float* attn_norm = nullptr;
    const float* attn_post_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* ffn_post_norm = nullptr;
    NVF4Mat qkv, wo;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const half*  attn_gate = nullptr;
    NVF4Mat conv_in, conv_out;
    const float* conv_w = nullptr;
    NVF4Mat ffn_gu, ffn_dn;
    KVStorage kv;
    float* conv_hist = nullptr;
};

struct DSparkLayer {
    bool is_swa = false;
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    NVF4Mat qkv, kv_proj, wo, ffn_gu, ffn_dn;
    KVStorage kv;
};

static void alloc_kv_storage(KVStorage& s, int cap, int k_fmt, int v_fmt, bool is_ring) {
    s.cap = cap; s.k_fmt = k_fmt; s.v_fmt = v_fmt; s.is_ring = is_ring;
    auto alloc_side = [&](int fmt, void*& data, uint8_t*& s4, half*& sc) {
        if (fmt == KV_FMT_FP16) {
            CK(cudaMalloc(&data, (size_t)4 * cap * 128 * sizeof(half)));
            CK(cudaMemset(data, 0, (size_t)4 * cap * 128 * sizeof(half)));
            s4 = nullptr; sc = nullptr;
        } else if (fmt == KV_FMT_Q8_32 || fmt == KV_FMT_FP8_32) {
            CK(cudaMalloc(&data, (size_t)4 * cap * 128));
            CK(cudaMemset(data, 0, (size_t)4 * cap * 128));
            CK(cudaMalloc(&sc, (size_t)4 * cap * 4 * sizeof(half)));
            CK(cudaMemset(sc, 0, (size_t)4 * cap * 4 * sizeof(half)));
            s4 = nullptr;
        } else { // KV_FMT_NVFP4
            CK(cudaMalloc(&data, (size_t)4 * cap * 64));
            CK(cudaMemset(data, 0, (size_t)4 * cap * 64));
            CK(cudaMalloc(&s4, (size_t)4 * cap * 8));
            CK(cudaMemset(s4, 0, (size_t)4 * cap * 8));
            CK(cudaMalloc(&sc, (size_t)4 * cap * sizeof(half)));
            CK(cudaMemset(sc, 0, (size_t)4 * cap * sizeof(half)));
        }
    };
    alloc_side(k_fmt, s.k_data, s.k_s4, s.k_scale);
    alloc_side(v_fmt, s.v_data, s.v_s4, s.v_scale);
}

static void free_kv_storage(KVStorage& s) {
    if (s.k_data)  cudaFree(s.k_data);
    if (s.v_data)  cudaFree(s.v_data);
    if (s.k_s4)    cudaFree(s.k_s4);
    if (s.v_s4)    cudaFree(s.v_s4);
    if (s.k_scale) cudaFree(s.k_scale);
    if (s.v_scale) cudaFree(s.v_scale);
    s = KVStorage{};
}

struct LFM3Engine {
    static constexpr int D = 2048;
    static constexpr int FF = 7680;
    static constexpr int DFF = 6144;
    static constexpr int VOCAB = 128000;
    static constexpr int DVOCAB = 32000;
    static constexpr int N_HEAD = 16;
    static constexpr int N_KV = 4;
    static constexpr int HD = 128;
    static constexpr float EPS = 1e-5f;
    static constexpr int MASK_TOK = 125033;
    static constexpr int EOS_TOK = 124900;
    static constexpr int MAX_GEN = 16384;
    static constexpr int MAX_BATCH = 256;

    // KV modes: 0=FP16, 1=Q8_32 (block-32 INT8), 2=NVFP4, 3=Q8_32K+NVFP4V, 4=FP8_32
    int max_ctx = 32768;
    int kv_type = 1;
    int full_k_fmt = KV_FMT_Q8_32;
    int full_v_fmt = KV_FMT_Q8_32;
    int full_n_sp_m8  = 48;      // 4 * 48 = 192 CTAs = 4.00 CTAs/SM exact!
    int full_n_sp_m16 = 48;      // 4 * 48 = 192 CTAs = 4.00 CTAs/SM exact!
    int swa_n_sp  = 8;           // SWA max 256 keys = 16 tiles of BK=16 -> 8 splits
    bool use_splitk_n2048 = true;// Split-K=3 on ALL N=2048 GEMMs (-92 us/round proven!)
    bool use_pdl = true;         // Blackwell sm_120a Hardware PDL (-25 us/round proven!)
    int k_draft = 6;

    uint8_t* d_weights = nullptr;
    size_t   weights_bytes = 0;

    const half*  tok_embd_f16 = nullptr;
    NVF4Mat      lm_head;
    const float* output_norm = nullptr;
    const float* rope_freqs = nullptr;
    float*       d_inv_freq_full = nullptr;
    float*       d_inv_freq_swa  = nullptr;
    TargetLayer  layers[24];

    NVF4Mat      dsp_fc, dsp_output, dsp_markov_w2;
    const float* dsp_enc_norm = nullptr;
    const float* dsp_output_norm = nullptr;
    const half*  dsp_markov_w1_f16 = nullptr;
    const int32_t* dsp_d2t = nullptr;
    DSparkLayer  dsp_layers[4];

    half*     d_x          = nullptr;
    half*     d_x_norm     = nullptr;
    half*     d_tmp        = nullptr;
    half*     d_tmp2       = nullptr;
    float*    d_tmp2_split = nullptr;
    half*     d_Q          = nullptr;
    half*     d_K_blk      = nullptr;
    half*     d_V_blk      = nullptr;
    uint32_t* d_xq         = nullptr;
    uint32_t* d_xs         = nullptr;
    float*    d_ax         = nullptr;
    half*     d_feat       = nullptr;
    half*     d_dsp_x      = nullptr;
    float*    d_logits     = nullptr;
    float*    d_dlogits    = nullptr;
    float*    d_mk_part_v  = nullptr;
    int32_t*  d_mk_part_i  = nullptr;
    float*    d_smp_part_v = nullptr;
    int32_t*  d_smp_part_i = nullptr;
    float*    d_split_O    = nullptr;
    float*    d_split_m    = nullptr;
    float*    d_split_l    = nullptr;

    half*     d_feat_tree    = nullptr;
    half*     d_K_blk_tgt    = nullptr;
    half*     d_V_blk_tgt    = nullptr;
    float*    d_conv_tree_bx = nullptr;
    int8_t*   d_tree_parent  = nullptr;
    int8_t*   d_tree_depth   = nullptr;
    uint16_t* d_tree_mask    = nullptr;
    int32_t*  d_win_nodes    = nullptr;
    int32_t*  d_win_len      = nullptr;
    TreeCommitTableV2 tree_tbl{};
    int active_tree_M = 16;

    int32_t*  d_verify_in    = nullptr;
    int32_t*  d_verify_ids   = nullptr;
    int32_t*  d_dsp_in       = nullptr;
    int32_t*  d_markov_prev  = nullptr;
    int32_t*  d_pos          = nullptr;
    int32_t*  d_inj_pos0     = nullptr;
    int32_t*  d_inj_count    = nullptr;
    int32_t*  d_out_ring     = nullptr;
    int32_t*  d_out_count    = nullptr;
    int32_t*  d_stats        = nullptr;
    int32_t*  d_done         = nullptr;
    int32_t*  d_max_gen      = nullptr;
    int32_t*  d_batch_rem    = nullptr;
    int32_t*  d_prefill_toks = nullptr;

    int32_t*  h_pinned_ctrl  = nullptr;
    int32_t*  h_pinned_out   = nullptr;

    cudaStream_t stream = nullptr;

    ~LFM3Engine() {
        for (int il = 0; il < 24; ++il) {
            if (layers[il].is_attn) free_kv_storage(layers[il].kv);
            if (layers[il].conv_hist) cudaFree(layers[il].conv_hist);
        }
        for (int il = 0; il < 4; ++il) free_kv_storage(dsp_layers[il].kv);
        if (d_weights)      cudaFree(d_weights);
        if (d_inv_freq_full)cudaFree(d_inv_freq_full);
        if (d_inv_freq_swa) cudaFree(d_inv_freq_swa);
        if (d_x)            cudaFree(d_x);
        if (d_x_norm)       cudaFree(d_x_norm);
        if (d_tmp)          cudaFree(d_tmp);
        if (d_tmp2)         cudaFree(d_tmp2);
        if (d_tmp2_split)   cudaFree(d_tmp2_split);
        if (d_Q)            cudaFree(d_Q);
        if (d_K_blk)        cudaFree(d_K_blk);
        if (d_V_blk)        cudaFree(d_V_blk);
        if (d_xq)           cudaFree(d_xq);
        if (d_xs)           cudaFree(d_xs);
        if (d_ax)           cudaFree(d_ax);
        if (d_feat)         cudaFree(d_feat);
        if (d_dsp_x)        cudaFree(d_dsp_x);
        if (d_logits)       cudaFree(d_logits);
        if (d_dlogits)      cudaFree(d_dlogits);
        if (d_mk_part_v)    cudaFree(d_mk_part_v);
        if (d_mk_part_i)    cudaFree(d_mk_part_i);
        if (d_smp_part_v)   cudaFree(d_smp_part_v);
        if (d_smp_part_i)   cudaFree(d_smp_part_i);
        if (d_split_O)      cudaFree(d_split_O);
        if (d_split_m)      cudaFree(d_split_m);
        if (d_split_l)      cudaFree(d_split_l);
        if (d_feat_tree)    cudaFree(d_feat_tree);
        if (d_K_blk_tgt)    cudaFree(d_K_blk_tgt);
        if (d_V_blk_tgt)    cudaFree(d_V_blk_tgt);
        if (d_conv_tree_bx) cudaFree(d_conv_tree_bx);
        if (d_tree_parent)  cudaFree(d_tree_parent);
        if (d_tree_depth)   cudaFree(d_tree_depth);
        if (d_tree_mask)    cudaFree(d_tree_mask);
        if (d_win_nodes)    cudaFree(d_win_nodes);
        if (d_win_len)      cudaFree(d_win_len);
        if (d_verify_in)    cudaFree(d_verify_in);
        if (d_verify_ids)   cudaFree(d_verify_ids);
        if (d_dsp_in)       cudaFree(d_dsp_in);
        if (d_markov_prev)  cudaFree(d_markov_prev);
        if (d_pos)          cudaFree(d_pos);
        if (d_inj_pos0)     cudaFree(d_inj_pos0);
        if (d_inj_count)    cudaFree(d_inj_count);
        if (d_out_ring)     cudaFree(d_out_ring);
        if (d_out_count)    cudaFree(d_out_count);
        if (d_stats)        cudaFree(d_stats);
        if (d_done)         cudaFree(d_done);
        if (d_max_gen)      cudaFree(d_max_gen);
        if (d_batch_rem)    cudaFree(d_batch_rem);
        if (d_prefill_toks) cudaFree(d_prefill_toks);
        if (h_pinned_ctrl)  cudaFreeHost(h_pinned_ctrl);
        if (h_pinned_out)   cudaFreeHost(h_pinned_out);
        if (stream)         cudaStreamDestroy(stream);
    }

    bool load(const char* pack_path, int ctx_len, int kv_mode = 1) {
        max_ctx = ctx_len;
        kv_type = kv_mode;
        if (kv_type == 0)      { full_k_fmt = KV_FMT_FP16;   full_v_fmt = KV_FMT_FP16; }
        else if (kv_type == 1) { full_k_fmt = KV_FMT_Q8_32;  full_v_fmt = KV_FMT_Q8_32; }
        else if (kv_type == 2) { full_k_fmt = KV_FMT_NVFP4;  full_v_fmt = KV_FMT_NVFP4; }
        else if (kv_type == 3) { full_k_fmt = KV_FMT_Q8_32;  full_v_fmt = KV_FMT_NVFP4; }
        else                   { full_k_fmt = KV_FMT_FP8_32; full_v_fmt = KV_FMT_FP8_32; }

        FILE* f = fopen(pack_path, "rb");
        if (!f) { fprintf(stderr, "Cannot open %s\n", pack_path); return false; }

        char magic[8];
        uint32_t ver = 0, n_entries = 0;
        fread(magic, 1, 8, f);
        fread(&ver, 4, 1, f);
        fread(&n_entries, 4, 1, f);
        if (memcmp(magic, "LFM3NVF4", 8) != 0 || ver != 1) {
            fprintf(stderr, "Invalid pack header\n"); fclose(f); return false;
        }

        struct Entry { std::string name; uint32_t code, ndim, dims[4]; float alpha; uint64_t off, nb; };
        std::vector<Entry> entries(n_entries);
        uint64_t min_off = ~0ULL, max_end = 0;
        for (uint32_t i = 0; i < n_entries; ++i) {
            uint16_t nlen = 0; fread(&nlen, 2, 1, f);
            entries[i].name.resize(nlen);
            fread(&entries[i].name[0], 1, nlen, f);
            fread(&entries[i].code, 4, 1, f);
            fread(&entries[i].ndim, 4, 1, f);
            fread(entries[i].dims, 4, 4, f);
            fread(&entries[i].alpha, 4, 1, f);
            fread(&entries[i].off, 8, 1, f);
            fread(&entries[i].nb, 8, 1, f);
            if (entries[i].off < min_off) min_off = entries[i].off;
            if (entries[i].off + entries[i].nb > max_end) max_end = entries[i].off + entries[i].nb;
        }

        weights_bytes = (size_t)(max_end - min_off);
        CK(cudaMalloc(&d_weights, weights_bytes));

        const size_t CHUNK = 32 * 1024 * 1024;
        void* h_stage = nullptr;
        CK(cudaMallocHost(&h_stage, CHUNK));
        _fseeki64(f, (int64_t)min_off, SEEK_SET);
        size_t rem = weights_bytes, pos = 0;
        while (rem > 0) {
            size_t cur = rem < CHUNK ? rem : CHUNK;
            size_t got = fread(h_stage, 1, cur, f);
            if (got != cur) { fprintf(stderr, "Short read!\n"); return false; }
            CK(cudaMemcpy(d_weights + pos, h_stage, cur, cudaMemcpyHostToDevice));
            pos += cur; rem -= cur;
        }
        CK(cudaFreeHost(h_stage));
        fclose(f);

        std::unordered_map<std::string, Entry> dir;
        for (auto& e : entries) dir[e.name] = e;

        auto ptr_of = [&](const std::string& k) -> const uint8_t* {
            auto it = dir.find(k);
            if (it == dir.end()) { fprintf(stderr, "Missing tensor: %s\n", k.c_str()); exit(1); }
            return d_weights + (it->second.off - min_off);
        };
        auto mat_of = [&](const std::string& k) -> NVF4Mat {
            auto it = dir.find(k);
            if (it == dir.end()) { fprintf(stderr, "Missing mat: %s\n", k.c_str()); exit(1); }
            NVF4Mat m;
            m.N = (int)it->second.dims[0];
            m.K = (int)it->second.dims[1];
            m.alpha = it->second.alpha;
            const uint8_t* base = d_weights + (it->second.off - min_off);
            size_t wq_bytes = (size_t)(m.N / 16) * (m.K / 64) * 32 * 16;
            m.wq = (const uint4*)base;
            m.ws = (const uint32_t*)(base + wq_bytes);
            return m;
        };

        tok_embd_f16 = (const half*)ptr_of("tgt.tok_embd_f16");
        lm_head      = mat_of("tgt.lm_head");
        output_norm  = (const float*)ptr_of("tgt.output_norm");
        rope_freqs   = (const float*)ptr_of("tgt.rope_freqs");

        {
            float h_rf[64], h_if_full[64], h_if_swa[64];
            CK(cudaMemcpy(h_rf, rope_freqs, 64 * sizeof(float), cudaMemcpyDeviceToHost));
            for (int i = 0; i < 64; ++i) {
                h_if_full[i] = (h_rf[i] > 1e10f) ? 0.0f : (float)(pow(1000000.0, -2.0 * (double)i / 128.0) / (double)h_rf[i]);
                h_if_swa[i]  = (float)pow(10000.0, -2.0 * (double)i / 128.0);
            }
            CK(cudaMalloc(&d_inv_freq_full, 64 * sizeof(float)));
            CK(cudaMalloc(&d_inv_freq_swa,  64 * sizeof(float)));
            CK(cudaMemcpy(d_inv_freq_full, h_if_full, 64 * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_inv_freq_swa,  h_if_swa,  64 * sizeof(float), cudaMemcpyHostToDevice));
        }

        const int attn_pat[24] = {0,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        const int swa_pat[24]  = {0,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0};
        for (int il = 0; il < 24; ++il) {
            auto& L = layers[il];
            L.is_attn = attn_pat[il] != 0;
            L.is_swa  = swa_pat[il] != 0;
            std::string p = "tgt.L" + std::to_string(il) + ".";
            L.attn_norm      = (const float*)ptr_of(p + "attn_norm");
            L.attn_post_norm = (const float*)ptr_of(p + "attn_post_norm");
            L.ffn_norm       = (const float*)ptr_of(p + "ffn_norm");
            L.ffn_post_norm  = (const float*)ptr_of(p + "ffn_post_norm");
            L.ffn_gu         = mat_of(p + "ffn_gu");
            L.ffn_dn         = mat_of(p + "ffn_dn");
            if (L.is_attn) {
                L.qkv       = mat_of(p + "qkv");
                L.wo        = mat_of(p + "wo");
                L.q_norm    = (const float*)ptr_of(p + "q_norm");
                L.k_norm    = (const float*)ptr_of(p + "k_norm");
                L.attn_gate = (const half*)ptr_of(p + "attn_gate");
                if (L.is_swa) alloc_kv_storage(L.kv, 512, KV_FMT_FP16, KV_FMT_FP16, true);
                else          alloc_kv_storage(L.kv, max_ctx, full_k_fmt, full_v_fmt, false);
            } else {
                L.conv_in  = mat_of(p + "conv_in");
                L.conv_out = mat_of(p + "conv_out");
                L.conv_w   = (const float*)ptr_of(p + "conv_w");
                CK(cudaMalloc(&L.conv_hist, (size_t)CONV_HIST * D * sizeof(float)));
                CK(cudaMemset(L.conv_hist, 0, (size_t)CONV_HIST * D * sizeof(float)));
            }
        }

        dsp_fc            = mat_of("dsp.fc");
        dsp_enc_norm      = (const float*)ptr_of("dsp.enc_norm");
        dsp_output_norm   = (const float*)ptr_of("dsp.output_norm");
        dsp_output        = mat_of("dsp.output");
        dsp_markov_w1_f16 = (const half*)ptr_of("dsp.markov_w1_f16");
        dsp_markov_w2     = mat_of("dsp.markov_w2");
        dsp_d2t           = (const int32_t*)ptr_of("dsp.d2t");
        for (int il = 0; il < 4; ++il) {
            auto& L = dsp_layers[il];
            L.is_swa = (il < 3);
            std::string p = "dsp.L" + std::to_string(il) + ".";
            L.attn_norm = (const float*)ptr_of(p + "attn_norm");
            L.ffn_norm  = (const float*)ptr_of(p + "ffn_norm");
            L.q_norm    = (const float*)ptr_of(p + "q_norm");
            L.k_norm    = (const float*)ptr_of(p + "k_norm");
            L.qkv       = mat_of(p + "qkv");
            L.kv_proj   = mat_of(p + "kv");
            L.wo        = mat_of(p + "wo");
            L.ffn_gu    = mat_of(p + "ffn_gu");
            L.ffn_dn    = mat_of(p + "ffn_dn");
            if (L.is_swa) alloc_kv_storage(L.kv, 512, KV_FMT_FP16, KV_FMT_FP16, true);
            else          alloc_kv_storage(L.kv, max_ctx, full_k_fmt, full_v_fmt, false);
        }

        CK(cudaMalloc(&d_x,          (size_t)MAX_BATCH * D * sizeof(half)));
        CK(cudaMalloc(&d_x_norm,     (size_t)MAX_BATCH * D * sizeof(half)));
        CK(cudaMalloc(&d_tmp,        (size_t)MAX_BATCH * (2 * FF) * sizeof(half)));
        CK(cudaMalloc(&d_tmp2,       (size_t)MAX_BATCH * D * sizeof(half)));
        CK(cudaMalloc(&d_tmp2_split, (size_t)3 * 16 * D * sizeof(float)));
        CK(cudaMalloc(&d_Q,          (size_t)MAX_BATCH * D * sizeof(half)));
        CK(cudaMalloc(&d_K_blk,      16 * N_KV * HD * sizeof(half)));
        CK(cudaMalloc(&d_V_blk,      16 * N_KV * HD * sizeof(half)));
        CK(cudaMalloc(&d_xq,         (size_t)MAX_BATCH * (8192 / 8) * sizeof(uint32_t)));
        CK(cudaMalloc(&d_xs,         (size_t)MAX_BATCH * (8192 / 64) * sizeof(uint32_t)));
        CK(cudaMalloc(&d_ax,         (size_t)MAX_BATCH * sizeof(float)));
        CK(cudaMalloc(&d_feat,       (size_t)MAX_BATCH * 8192 * sizeof(half)));
        CK(cudaMalloc(&d_dsp_x,      16 * D * sizeof(half)));
        CK(cudaMalloc(&d_logits,     16 * VOCAB * sizeof(float)));
        CK(cudaMalloc(&d_dlogits,    16 * DVOCAB * sizeof(float)));
        CK(cudaMalloc(&d_mk_part_v,  4 * MK_BLOCKS * 3 * sizeof(float)));
        CK(cudaMalloc(&d_mk_part_i,  4 * MK_BLOCKS * 3 * sizeof(int32_t)));
        CK(cudaMalloc(&d_smp_part_v, 16 * SAMPLE_SPLIT_V * SAMPLE_K_LOC * sizeof(float)));
        CK(cudaMalloc(&d_smp_part_i, 16 * SAMPLE_SPLIT_V * SAMPLE_K_LOC * sizeof(int32_t)));
        CK(cudaMalloc(&d_split_O,    (size_t)1024 * N_HEAD * HD * sizeof(float)));
        CK(cudaMalloc(&d_split_m,    (size_t)1024 * N_HEAD * sizeof(float)));
        CK(cudaMalloc(&d_split_l,    (size_t)1024 * N_HEAD * sizeof(float)));

        CK(cudaMalloc(&d_feat_tree,    16 * 8192 * sizeof(half)));
        CK(cudaMalloc(&d_K_blk_tgt,    11 * 16 * N_KV * HD * sizeof(half)));
        CK(cudaMalloc(&d_V_blk_tgt,    11 * 16 * N_KV * HD * sizeof(half)));
        CK(cudaMalloc(&d_conv_tree_bx, 13 * 16 * D * sizeof(float)));
        CK(cudaMalloc(&d_tree_parent,  16 * sizeof(int8_t)));
        CK(cudaMalloc(&d_tree_depth,   16 * sizeof(int8_t)));
        CK(cudaMalloc(&d_tree_mask,    16 * sizeof(uint16_t)));
        CK(cudaMalloc(&d_win_nodes,    8 * sizeof(int32_t)));
        CK(cudaMalloc(&d_win_len,      sizeof(int32_t)));
        {
            int ai = 0, ci = 0;
            for (int il = 0; il < 24; ++il) {
                if (layers[il].is_attn) {
                    tree_tbl.kv[ai]    = layers[il].kv;
                    tree_tbl.k_blk[ai] = d_K_blk_tgt + (size_t)ai * 16 * 512;
                    tree_tbl.v_blk[ai] = d_V_blk_tgt + (size_t)ai * 16 * 512;
                    ai++;
                } else {
                    tree_tbl.conv_hist[ci]    = layers[il].conv_hist;
                    tree_tbl.conv_tree_bx[ci] = d_conv_tree_bx + (size_t)ci * 16 * D;
                    ci++;
                }
            }
        }
        upload_tree_topology(16);

        CK(cudaMalloc(&d_verify_in,    16 * sizeof(int32_t)));
        CK(cudaMalloc(&d_verify_ids,   16 * sizeof(int32_t)));
        CK(cudaMalloc(&d_dsp_in,       16 * sizeof(int32_t)));
        CK(cudaMalloc(&d_markov_prev,  sizeof(int32_t)));
        CK(cudaMalloc(&d_pos,          sizeof(int32_t)));
        CK(cudaMalloc(&d_inj_pos0,     sizeof(int32_t)));
        CK(cudaMalloc(&d_inj_count,    sizeof(int32_t)));
        CK(cudaMalloc(&d_out_ring,     MAX_GEN * sizeof(int32_t)));
        CK(cudaMalloc(&d_out_count,    sizeof(int32_t)));
        CK(cudaMalloc(&d_stats,        2 * sizeof(int32_t)));
        CK(cudaMalloc(&d_done,         sizeof(int32_t)));
        CK(cudaMalloc(&d_max_gen,      sizeof(int32_t)));
        CK(cudaMalloc(&d_batch_rem,    sizeof(int32_t)));
        CK(cudaMalloc(&d_prefill_toks, MAX_BATCH * sizeof(int32_t)));

        CK(cudaMallocHost(&h_pinned_ctrl, 4 * sizeof(int32_t)));
        CK(cudaMallocHost(&h_pinned_out,  MAX_GEN * sizeof(int32_t)));
        CK(cudaStreamCreate(&stream));

        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.persistingL2CacheMaxSize >= 24 * 1024 * 1024) {
            size_t persist_sz = std::min((size_t)prop.persistingL2CacheMaxSize, (size_t)30 * 1024 * 1024);
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_sz);
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = (void*)dsp_output.wq;
            attr.accessPolicyWindow.num_bytes = persist_sz;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
            cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        return true;
    }

    void upload_tree_topology(int tree_M) {
        active_tree_M = tree_M;
        int8_t h_par[16], h_dep[16];
        if (tree_M == 8) {
            const int8_t p8[16] = {-1, 0,0, 1, 3, 4, 5, 6,  -2,-2,-2,-2,-2,-2,-2,-2};
            const int8_t d8[16] = { 0, 1,1, 2, 3, 4, 5, 6,   0, 0, 0, 0, 0, 0, 0, 0};
            memcpy(h_par, p8, 16); memcpy(h_dep, d8, 16);
        } else {
            const int8_t p16[16] = {-1, 0,0,0, 1,1,2,3, 4,4,5, 8,8, 11, 13, 14};
            const int8_t d16[16] = { 0, 1,1,1, 2,2,2,2, 3,3,3, 4,4,  5,  6,  7};
            memcpy(h_par, p16, 16); memcpy(h_dep, d16, 16);
        }
        uint16_t h_mask[16] = {0};
        for (int m = 0; m < tree_M; ++m) {
            uint16_t msk = 0; int c = m;
            while (c >= 0) { msk |= (uint16_t)(1u << c); c = h_par[c]; }
            h_mask[m] = msk;
        }
        CK(cudaMemcpy(d_tree_parent, h_par,  16 * sizeof(int8_t),   cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tree_depth,  h_dep,  16 * sizeof(int8_t),   cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tree_mask,   h_mask, 16 * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    template<bool OUT_F32 = false>
    void gemm(const NVF4Mat& W, void* Y, int M) {
        if (M <= 8) {
            launch_pdl(use_pdl, dim3((W.N + 15) / 16), dim3(32), 0, stream,
                nvf4_w4a4_gemm_ldg_kernel<1, 1, OUT_F32>,
                W.wq, W.ws, W.alpha, d_xq, d_xs, d_ax, Y, W.N, W.K, M);
        } else if (M <= 16) {
            launch_pdl(use_pdl, dim3((W.N + 15) / 16), dim3(32), 0, stream,
                nvf4_w4a4_gemm_ldg_kernel<1, 2, OUT_F32>,
                W.wq, W.ws, W.alpha, d_xq, d_xs, d_ax, Y, W.N, W.K, M);
        } else {
            dim3 grid((W.N + 63) / 64, (M + 15) / 16);
            nvf4_w4a4_gemm_prefill_kernel<4, OUT_F32><<<grid, 128, 0, stream>>>(
                W.wq, W.ws, W.alpha, d_xq, d_xs, d_ax, Y, W.N, W.K, M);
        }
    }

    void gemm_n2048_split3(const NVF4Mat& W, int M) {
        if (M <= 8) {
            launch_pdl(use_pdl, dim3(W.N / 16, 3), dim3(32), 0, stream,
                nvf4_w4a4_gemm_ldg_splitk_kernel<1, 3>,
                W.wq, W.ws, W.alpha, d_xq, d_xs, d_ax, d_tmp2_split, W.N, W.K, M);
        } else {
            launch_pdl(use_pdl, dim3(W.N / 16, 3), dim3(32), 0, stream,
                nvf4_w4a4_gemm_ldg_splitk_kernel<2, 3>,
                W.wq, W.ws, W.alpha, d_xq, d_xs, d_ax, d_tmp2_split, W.N, W.K, M);
        }
    }

    void launch_qk_rope_kv(
        const half* qkv, const float* q_nw, const float* k_nw, const float* inv_f,
        half* Q_out, const KVStorage& kv, half* K_blk, half* V_blk,
        const int32_t* d_pos_ptr, int pos0_override, int M, bool kv_only, bool write_to_cache,
        const int8_t* tree_dep = nullptr
    ) {
        dim3 grid((kv_only ? 0 : N_HEAD) + 2 * N_KV, M);
        int kf = write_to_cache ? kv.k_fmt : KV_FMT_FP16;
        int vf = write_to_cache ? kv.v_fmt : KV_FMT_FP16;
        #define DISPATCH_QK(KF, VF) qk_norm_rope_kv_v2_kernel<KF, VF><<<grid, 128, 0, stream>>>( \
            qkv, q_nw, k_nw, inv_f, Q_out, kv, K_blk, V_blk, d_pos_ptr, pos0_override, M, N_HEAD, N_KV, EPS, kv_only, write_to_cache, tree_dep)
        if      (kf == KV_FMT_FP16   && vf == KV_FMT_FP16)   DISPATCH_QK(0, 0);
        else if (kf == KV_FMT_Q8_32  && vf == KV_FMT_Q8_32)  DISPATCH_QK(1, 1);
        else if (kf == KV_FMT_NVFP4  && vf == KV_FMT_NVFP4)  DISPATCH_QK(2, 2);
        else if (kf == KV_FMT_Q8_32  && vf == KV_FMT_NVFP4)  DISPATCH_QK(1, 2);
        else                                                 DISPATCH_QK(3, 3);
        #undef DISPATCH_QK
    }

    void launch_gqa_splitk(
        const KVStorage& kv, const half* K_blk, const half* V_blk, const uint16_t* tree_mask,
        int pos0_override, int M, int swa_window, bool dspark_noncausal, int n_sp,
        const int8_t* tree_dep = nullptr
    ) {
        if (M <= 8) {
            // 2-Head-Packed BK=32 fast kernel (64 threads/CTA, 100% full m16 MMA!)
            dim3 grid(N_KV, n_sp, 1);
            #define DISPATCH_P2H(KF, VF) gqa_flash_splitk_packed2h_kernel<KF, VF><<<grid, 64, 0, stream>>>( \
                d_Q, kv, K_blk, V_blk, tree_mask, d_split_O, d_split_m, d_split_l, \
                d_pos, pos0_override, M, N_HEAD, N_KV, swa_window, dspark_noncausal, n_sp, tree_dep)
            if      (kv.k_fmt == KV_FMT_FP16   && kv.v_fmt == KV_FMT_FP16)   DISPATCH_P2H(0, 0);
            else if (kv.k_fmt == KV_FMT_Q8_32  && kv.v_fmt == KV_FMT_Q8_32)  DISPATCH_P2H(1, 1);
            else if (kv.k_fmt == KV_FMT_NVFP4  && kv.v_fmt == KV_FMT_NVFP4)  DISPATCH_P2H(2, 2);
            else if (kv.k_fmt == KV_FMT_Q8_32  && kv.v_fmt == KV_FMT_NVFP4)  DISPATCH_P2H(1, 2);
            else                                                             DISPATCH_P2H(3, 3);
            #undef DISPATCH_P2H
        } else {
            dim3 grid(N_KV, n_sp, (M + 15) / 16);
            #define DISPATCH_V2(KF, VF) gqa_flash_splitk_v2_kernel<KF, VF><<<grid, 128, 0, stream>>>( \
                d_Q, kv, K_blk, V_blk, tree_mask, d_split_O, d_split_m, d_split_l, \
                d_pos, pos0_override, M, N_HEAD, N_KV, swa_window, dspark_noncausal, n_sp, tree_dep)
            if      (kv.k_fmt == KV_FMT_FP16   && kv.v_fmt == KV_FMT_FP16)   DISPATCH_V2(0, 0);
            else if (kv.k_fmt == KV_FMT_Q8_32  && kv.v_fmt == KV_FMT_Q8_32)  DISPATCH_V2(1, 1);
            else if (kv.k_fmt == KV_FMT_NVFP4  && kv.v_fmt == KV_FMT_NVFP4)  DISPATCH_V2(2, 2);
            else if (kv.k_fmt == KV_FMT_Q8_32  && kv.v_fmt == KV_FMT_NVFP4)  DISPATCH_V2(1, 2);
            else                                                             DISPATCH_V2(3, 3);
            #undef DISPATCH_V2
        }
    }

    void launch_sample_splitv(
        int M, int pos_override, const int8_t* tree_dep,
        const float* d_temp, const uint32_t* d_seed, const int32_t* d_topk = nullptr
    ) {
        sample_f32_splitv_stage1_kernel<<<dim3(SAMPLE_SPLIT_V, M), 256, 0, stream>>>(
            d_logits, d_smp_part_v, d_smp_part_i, d_pos, pos_override, tree_dep, VOCAB, d_temp, d_topk, d_seed);
        sample_f32_splitv_stage2_kernel<<<M, 256, 0, stream>>>(
            d_smp_part_v, d_smp_part_i, d_verify_ids, d_pos, pos_override, tree_dep, d_temp, d_topk, d_seed);
    }

    void launch_tree_commit(int max_steps) {
        dim3 grid(102, max_steps);
        #define DISPATCH_TC(KF, VF) spec_tree_commit_state_v2_kernel<KF, VF><<<grid, 128, 0, stream>>>( \
            tree_tbl, d_feat_tree, d_feat, d_inj_pos0, d_win_nodes, d_win_len)
        if      (full_k_fmt == KV_FMT_FP16   && full_v_fmt == KV_FMT_FP16)   DISPATCH_TC(0, 0);
        else if (full_k_fmt == KV_FMT_Q8_32  && full_v_fmt == KV_FMT_Q8_32)  DISPATCH_TC(1, 1);
        else if (full_k_fmt == KV_FMT_NVFP4  && full_v_fmt == KV_FMT_NVFP4)  DISPATCH_TC(2, 2);
        else if (full_k_fmt == KV_FMT_Q8_32  && full_v_fmt == KV_FMT_NVFP4)  DISPATCH_TC(1, 2);
        else                                                                 DISPATCH_TC(3, 3);
        #undef DISPATCH_TC
    }

    // 24-layer LFM3 Target Forward Pass (Split-K=3 on ALL N=2048 GEMMs + optional PDL!)
    void forward_target(const int32_t* d_toks, int M, int pos0_override, bool compute_logits, bool last_only = false) {
        const bool sk3 = (use_splitk_n2048 && M <= 16);
        const size_t swiglu_smem = (size_t)(FF / 16) * 17 * sizeof(float);

        embed_gather_kernel<<<dim3(D / 8 / 256 + 1, M), 256, 0, stream>>>(tok_embd_f16, d_toks, d_x, D);
        rmsnorm_quant_nvf4_kernel<<<M, 256, 0, stream>>>(
            d_x, layers[0].attn_norm, d_xq, d_xs, d_ax, layers[0].is_attn ? d_x_norm : nullptr, D, EPS);

        for (int il = 0; il < 24; ++il) {
            auto& L = layers[il];

            if (L.is_attn) {
                gemm<false>(L.qkv, d_tmp, M);
                launch_qk_rope_kv(
                    d_tmp, L.q_norm, L.k_norm, L.is_swa ? d_inv_freq_swa : d_inv_freq_full,
                    d_Q, L.kv, nullptr, nullptr, d_pos, pos0_override, M, false, true);
                int n_sp = (M >= 64) ? (L.is_swa ? 1 : 3) : ((M > 16) ? (L.is_swa ? 4 : 12) : (L.is_swa ? swa_n_sp : ((M <= 8) ? full_n_sp_m8 : full_n_sp_m16)));
                launch_gqa_splitk(L.kv, nullptr, nullptr, nullptr, pos0_override, M, L.is_swa ? 256 : 0, false, n_sp);
                gqa_splitk_combine_gate_quant_v2_kernel<<<M, 256, 0, stream>>>(
                    d_split_O, d_split_m, d_split_l, d_x_norm, L.attn_gate, d_xq, d_xs, d_ax, M, N_HEAD, n_sp);
                if (sk3) gemm_n2048_split3(L.wo, M);
                else     gemm<false>(L.wo, d_tmp2, M);
            } else {
                gemm<false>(L.conv_in, d_tmp, M);
                shortconv_step_kernel<<<D / 256, 256, 0, stream>>>(
                    d_tmp, L.conv_w, L.conv_hist, d_tmp2, d_pos, pos0_override, M, D);
                quant_f16_to_nvf4_kernel<<<M, 256, 0, stream>>>(d_tmp2, d_xq, d_xs, d_ax, D);
                if (sk3) gemm_n2048_split3(L.conv_out, M);
                else     gemm<false>(L.conv_out, d_tmp2, M);
            }

            if (sk3) {
                launch_pdl(use_pdl, dim3(M), dim3(256), 0, stream,
                    fused_post_res_next_norm_quant_kernel<3>,
                    d_x, (const void*)d_tmp2_split, L.attn_post_norm, L.ffn_norm,
                    d_xq, d_xs, d_ax, (half*)nullptr, (half*)nullptr, -1, M, D, EPS);
            } else {
                fused_post_res_next_norm_quant_kernel<1><<<M, 256, 0, stream>>>(
                    d_x, d_tmp2, L.attn_post_norm, L.ffn_norm,
                    d_xq, d_xs, d_ax, nullptr, nullptr, -1, M, D, EPS);
            }

            gemm<false>(L.ffn_gu, d_tmp, M);
            launch_pdl(use_pdl && M <= 16, dim3(M), dim3(256), swiglu_smem, stream,
                swiglu_quant_nvf4_kernel, d_tmp, d_xq, d_xs, d_ax, FF);
            if (sk3) gemm_n2048_split3(L.ffn_dn, M);
            else     gemm<false>(L.ffn_dn, d_tmp2, M);

            if (il < 23) {
                int nxt = il + 1;
                int slot_k = (nxt == 3) ? 0 : (nxt == 11) ? 1 : (nxt == 19) ? 2 : (nxt == 23) ? 3 : -1;
                if (sk3) {
                    launch_pdl(use_pdl, dim3(M), dim3(256), 0, stream,
                        fused_post_res_next_norm_quant_kernel<3>,
                        d_x, (const void*)d_tmp2_split, L.ffn_post_norm, layers[nxt].attn_norm,
                        d_xq, d_xs, d_ax, layers[nxt].is_attn ? d_x_norm : (half*)nullptr,
                        slot_k >= 0 ? d_feat : (half*)nullptr, slot_k, M, D, EPS);
                } else {
                    fused_post_res_next_norm_quant_kernel<1><<<M, 256, 0, stream>>>(
                        d_x, d_tmp2, L.ffn_post_norm, layers[nxt].attn_norm,
                        d_xq, d_xs, d_ax, layers[nxt].is_attn ? d_x_norm : nullptr,
                        slot_k >= 0 ? d_feat : nullptr, slot_k, M, D, EPS);
                }
            } else {
                if (compute_logits && !last_only) {
                    if (sk3) {
                        launch_pdl(use_pdl, dim3(M), dim3(256), 0, stream,
                            fused_post_res_next_norm_quant_kernel<3>,
                            d_x, (const void*)d_tmp2_split, L.ffn_post_norm, output_norm,
                            d_xq, d_xs, d_ax, (half*)nullptr, (half*)nullptr, -1, M, D, EPS);
                    } else {
                        fused_post_res_next_norm_quant_kernel<1><<<M, 256, 0, stream>>>(
                            d_x, d_tmp2, L.ffn_post_norm, output_norm,
                            d_xq, d_xs, d_ax, nullptr, nullptr, -1, M, D, EPS);
                    }
                } else {
                    if (sk3) post_norm_res_add_kernel<3><<<M, 256, 0, stream>>>(d_x, d_tmp2_split, L.ffn_post_norm, M, D, EPS);
                    else     post_norm_res_add_kernel<1><<<M, 256, 0, stream>>>(d_x, d_tmp2, L.ffn_post_norm, M, D, EPS);
                }
            }
        }

        if (compute_logits) {
            if (last_only) {
                rmsnorm_quant_nvf4_kernel<<<1, 256, 0, stream>>>(
                    d_x + (size_t)(M - 1) * D, output_norm, d_xq, d_xs, d_ax, nullptr, D, EPS);
                gemm<true>(lm_head, d_logits, 1);
            } else {
                gemm<true>(lm_head, d_logits, M);
            }
        }
    }

    void forward_dspark_inject(int M, int pos0_override) {
        const size_t q8k_smem = (size_t)(8192 / 16) * 17 * sizeof(float);
        quant_f16_to_nvf4_kernel<<<M, 256, q8k_smem, stream>>>(d_feat, d_xq, d_xs, d_ax, 8192);
        if (use_splitk_n2048 && M <= 16) {
            gemm_n2048_split3(dsp_fc, M);
            splitk_reduce_rmsnorm_quant_d2048_kernel<3><<<M, 256, 0, stream>>>(
                d_tmp2_split, dsp_enc_norm, d_xq, d_xs, d_ax, M, EPS);
        } else {
            gemm<false>(dsp_fc, d_tmp2, M);
            rmsnorm_quant_nvf4_kernel<<<M, 256, 0, stream>>>(
                d_tmp2, dsp_enc_norm, d_xq, d_xs, d_ax, nullptr, D, EPS);
        }

        for (int il = 0; il < 4; ++il) {
            auto& L = dsp_layers[il];
            gemm<false>(L.kv_proj, d_tmp, M);
            launch_qk_rope_kv(
                d_tmp, nullptr, L.k_norm, d_inv_freq_swa,
                nullptr, L.kv, nullptr, nullptr, d_inj_pos0, pos0_override, M, true, true);
        }
    }

    void forward_dspark_body(int K_D) {
        const bool sk3 = use_splitk_n2048;
        const size_t swiglu_smem = (size_t)(DFF / 16) * 17 * sizeof(float);
        embed_gather_kernel<<<dim3(D / 8 / 256 + 1, K_D), 256, 0, stream>>>(tok_embd_f16, d_dsp_in, d_dsp_x, D);
        rmsnorm_quant_nvf4_kernel<<<K_D, 256, 0, stream>>>(
            d_dsp_x, dsp_layers[0].attn_norm, d_xq, d_xs, d_ax, nullptr, D, EPS);

        for (int il = 0; il < 4; ++il) {
            auto& L = dsp_layers[il];
            gemm<false>(L.qkv, d_tmp, K_D);
            launch_qk_rope_kv(
                d_tmp, L.q_norm, L.k_norm, d_inv_freq_swa,
                d_Q, L.kv, d_K_blk, d_V_blk, d_pos, -1, K_D, false, false);
            int n_sp = L.is_swa ? swa_n_sp : full_n_sp_m8;
            launch_gqa_splitk(L.kv, d_K_blk, d_V_blk, nullptr, -1, K_D, L.is_swa ? 256 : 0, true, n_sp);
            gqa_splitk_combine_gate_quant_v2_kernel<<<K_D, 256, 0, stream>>>(
                d_split_O, d_split_m, d_split_l, nullptr, nullptr, d_xq, d_xs, d_ax, K_D, N_HEAD, n_sp);

            if (sk3) {
                gemm_n2048_split3(L.wo, K_D);
                launch_pdl(use_pdl, dim3(K_D), dim3(256), 0, stream,
                    fused_post_res_next_norm_quant_kernel<3>,
                    d_dsp_x, (const void*)d_tmp2_split, (const float*)nullptr, L.ffn_norm,
                    d_xq, d_xs, d_ax, (half*)nullptr, (half*)nullptr, -1, K_D, D, EPS);
            } else {
                gemm<false>(L.wo, d_tmp2, K_D);
                fused_post_res_next_norm_quant_kernel<1><<<K_D, 256, 0, stream>>>(
                    d_dsp_x, d_tmp2, nullptr, L.ffn_norm, d_xq, d_xs, d_ax, nullptr, nullptr, -1, K_D, D, EPS);
            }

            gemm<false>(L.ffn_gu, d_tmp, K_D);
            launch_pdl(use_pdl, dim3(K_D), dim3(256), swiglu_smem, stream,
                swiglu_quant_nvf4_kernel, d_tmp, d_xq, d_xs, d_ax, DFF);
            const float* next_nw = (il < 3) ? dsp_layers[il + 1].attn_norm : dsp_output_norm;
            if (sk3) {
                gemm_n2048_split3(L.ffn_dn, K_D);
                launch_pdl(use_pdl, dim3(K_D), dim3(256), 0, stream,
                    fused_post_res_next_norm_quant_kernel<3>,
                    d_dsp_x, (const void*)d_tmp2_split, (const float*)nullptr, next_nw,
                    d_xq, d_xs, d_ax, (half*)nullptr, (half*)nullptr, -1, K_D, D, EPS);
            } else {
                gemm<false>(L.ffn_dn, d_tmp2, K_D);
                fused_post_res_next_norm_quant_kernel<1><<<K_D, 256, 0, stream>>>(
                    d_dsp_x, d_tmp2, nullptr, next_nw, d_xq, d_xs, d_ax, nullptr, nullptr, -1, K_D, D, EPS);
            }
        }
        gemm<true>(dsp_output, d_dlogits, K_D);
    }

    void forward_dspark_draft(int K_D) {
        forward_dspark_body(K_D);
        for (int i = 0; i < K_D; ++i) {
            markov_w2_add_argmax_fused_kernel<<<MK_BLOCKS, 128, 0, stream>>>(
                dsp_markov_w1_f16, d_markov_prev,
                dsp_markov_w2.wq, dsp_markov_w2.ws, dsp_markov_w2.alpha,
                d_dlogits + (size_t)i * DVOCAB, d_mk_part_v, d_mk_part_i, DVOCAB);
            markov_finalize_d2t_kernel<<<1, 64, 0, stream>>>(
                d_mk_part_v, d_mk_part_i, dsp_d2t, d_markov_prev, d_verify_in, i);
        }
    }

    void forward_dspark_tree() {
        const int K_D = (active_tree_M == 8) ? 6 : 7;
        forward_dspark_body(K_D);

        auto markov_step = [&](int depth_slot, int B, int p0, int p1, int p2, int p3,
                               int d0, int k0, int d1, int k1, int d2, int k2, int d3, int k3) {
            markov_w2_add_topk_fused_kernel<<<dim3(MK_BLOCKS, B), 128, 0, stream>>>(
                dsp_markov_w1_f16, d_verify_in, p0, p1, p2, p3,
                dsp_markov_w2.wq, dsp_markov_w2.ws, dsp_markov_w2.alpha,
                d_dlogits + (size_t)depth_slot * DVOCAB, d_mk_part_v, d_mk_part_i, DVOCAB);
            markov_finalize_topk_d2t_kernel<<<B, 64, 0, stream>>>(
                d_mk_part_v, d_mk_part_i, dsp_d2t, d_verify_in,
                d0, k0, d1, k1, d2, k2, d3, k3);
        };

        if (active_tree_M == 8) {
            markov_step(0, 1, 0, 0, 0, 0,  1, 2, 0, 0, 0, 0, 0, 0);
            markov_step(1, 1, 1, 0, 0, 0,  3, 1, 0, 0, 0, 0, 0, 0);
            markov_step(2, 1, 3, 0, 0, 0,  4, 1, 0, 0, 0, 0, 0, 0);
            markov_step(3, 1, 4, 0, 0, 0,  5, 1, 0, 0, 0, 0, 0, 0);
            markov_step(4, 1, 5, 0, 0, 0,  6, 1, 0, 0, 0, 0, 0, 0);
            markov_step(5, 1, 6, 0, 0, 0,  7, 1, 0, 0, 0, 0, 0, 0);
        } else {
            markov_step(0, 1,  0, 0, 0, 0,   1, 3, 0, 0, 0, 0, 0, 0);
            markov_step(1, 3,  1, 2, 3, 0,   4, 2, 6, 1, 7, 1, 0, 0);
            markov_step(2, 2,  4, 5, 0, 0,   8, 2, 10, 1, 0, 0, 0, 0);
            markov_step(3, 1,  8, 0, 0, 0,  11, 2, 0, 0, 0, 0, 0, 0);
            markov_step(4, 1, 11, 0, 0, 0,  13, 1, 0, 0, 0, 0, 0, 0);
            markov_step(5, 1, 13, 0, 0, 0,  14, 1, 0, 0, 0, 0, 0, 0);
            markov_step(6, 1, 14, 0, 0, 0,  15, 1, 0, 0, 0, 0, 0, 0);
        }
    }

    void forward_target_tree() {
        const int M = active_tree_M;
        const bool sk3 = use_splitk_n2048;
        const size_t swiglu_smem = (size_t)(FF / 16) * 17 * sizeof(float);

        embed_gather_kernel<<<dim3(D / 8 / 256 + 1, M), 256, 0, stream>>>(tok_embd_f16, d_verify_in, d_x, D);
        rmsnorm_quant_nvf4_kernel<<<M, 256, 0, stream>>>(
            d_x, layers[0].attn_norm, d_xq, d_xs, d_ax, layers[0].is_attn ? d_x_norm : nullptr, D, EPS);

        int ai = 0, ci = 0;
        for (int il = 0; il < 24; ++il) {
            auto& L = layers[il];
            if (L.is_attn) {
                half* kb = d_K_blk_tgt + (size_t)ai * 16 * 512;
                half* vb = d_V_blk_tgt + (size_t)ai * 16 * 512;
                gemm<false>(L.qkv, d_tmp, M);
                launch_qk_rope_kv(
                    d_tmp, L.q_norm, L.k_norm, L.is_swa ? d_inv_freq_swa : d_inv_freq_full,
                    d_Q, L.kv, kb, vb, d_pos, -1, M, false, false, d_tree_depth);
                int n_sp = L.is_swa ? swa_n_sp : ((M <= 8) ? full_n_sp_m8 : full_n_sp_m16);
                launch_gqa_splitk(L.kv, kb, vb, d_tree_mask, -1, M, L.is_swa ? 256 : 0, false, n_sp, d_tree_depth);
                gqa_splitk_combine_gate_quant_v2_kernel<<<M, 256, 0, stream>>>(
                    d_split_O, d_split_m, d_split_l, d_x_norm, L.attn_gate, d_xq, d_xs, d_ax, M, N_HEAD, n_sp);
                if (sk3) gemm_n2048_split3(L.wo, M);
                else     gemm<false>(L.wo, d_tmp2, M);
                ai++;
            } else {
                float* tbx = d_conv_tree_bx + (size_t)ci * 16 * D;
                gemm<false>(L.conv_in, d_tmp, M);
                shortconv_tree_step_kernel<<<D / 256, 256, 0, stream>>>(
                    d_tmp, L.conv_w, L.conv_hist, tbx, d_tmp2, d_pos, d_tree_parent, M, D);
                quant_f16_to_nvf4_kernel<<<M, 256, 0, stream>>>(d_tmp2, d_xq, d_xs, d_ax, D);
                if (sk3) gemm_n2048_split3(L.conv_out, M);
                else     gemm<false>(L.conv_out, d_tmp2, M);
                ci++;
            }

            if (sk3) {
                launch_pdl(use_pdl, dim3(M), dim3(256), 0, stream,
                    fused_post_res_next_norm_quant_kernel<3>,
                    d_x, (const void*)d_tmp2_split, L.attn_post_norm, L.ffn_norm,
                    d_xq, d_xs, d_ax, (half*)nullptr, (half*)nullptr, -1, M, D, EPS);
            } else {
                fused_post_res_next_norm_quant_kernel<1><<<M, 256, 0, stream>>>(
                    d_x, d_tmp2, L.attn_post_norm, L.ffn_norm,
                    d_xq, d_xs, d_ax, nullptr, nullptr, -1, M, D, EPS);
            }

            gemm<false>(L.ffn_gu, d_tmp, M);
            launch_pdl(use_pdl, dim3(M), dim3(256), swiglu_smem, stream,
                swiglu_quant_nvf4_kernel, d_tmp, d_xq, d_xs, d_ax, FF);
            if (sk3) gemm_n2048_split3(L.ffn_dn, M);
            else     gemm<false>(L.ffn_dn, d_tmp2, M);

            if (il < 23) {
                int nxt = il + 1;
                int slot_k = (nxt == 3) ? 0 : (nxt == 11) ? 1 : (nxt == 19) ? 2 : (nxt == 23) ? 3 : -1;
                if (sk3) {
                    launch_pdl(use_pdl, dim3(M), dim3(256), 0, stream,
                        fused_post_res_next_norm_quant_kernel<3>,
                        d_x, (const void*)d_tmp2_split, L.ffn_post_norm, layers[nxt].attn_norm,
                        d_xq, d_xs, d_ax, layers[nxt].is_attn ? d_x_norm : (half*)nullptr,
                        slot_k >= 0 ? d_feat_tree : (half*)nullptr, slot_k, M, D, EPS);
                } else {
                    fused_post_res_next_norm_quant_kernel<1><<<M, 256, 0, stream>>>(
                        d_x, d_tmp2, L.ffn_post_norm, layers[nxt].attn_norm,
                        d_xq, d_xs, d_ax, layers[nxt].is_attn ? d_x_norm : nullptr,
                        slot_k >= 0 ? d_feat_tree : nullptr, slot_k, M, D, EPS);
                }
            } else {
                if (sk3) {
                    launch_pdl(use_pdl, dim3(M), dim3(256), 0, stream,
                        fused_post_res_next_norm_quant_kernel<3>,
                        d_x, (const void*)d_tmp2_split, L.ffn_post_norm, output_norm,
                        d_xq, d_xs, d_ax, (half*)nullptr, (half*)nullptr, -1, M, D, EPS);
                } else {
                    fused_post_res_next_norm_quant_kernel<1><<<M, 256, 0, stream>>>(
                        d_x, d_tmp2, L.ffn_post_norm, output_norm,
                        d_xq, d_xs, d_ax, nullptr, nullptr, -1, M, D, EPS);
                }
            }
        }
        gemm<true>(lm_head, d_logits, M);
    }
};

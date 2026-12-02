// Production DLL wrapper for LFM3-1.7B + DSpark Blackwell sm_120a Engine (v2 Max-Speed)
// Features:
//   - 128K Head-Major KV cache (FP16 / FP8-E4M3 / NVFP4 / Hybrid FP8K+NVFP4V)
//   - CUDA 13.5 Device-Side Conditional WHILE Graph -> ZERO wasted GPU rounds after EOS!
//   - Device-pointer d_max_gen / d_temp / d_seed -> ZERO graph re-capture across requests!
//   - Single-sync overlapped GPU-launch + Python SSE streaming!
//   - Longest-common-prefix checkpoint cache + MAX_BATCH=256 fast prefill!
//
// Build: nvcc -std=c++17 -O3 --use_fast_math -gencode arch=compute_120a,code=sm_120a --shared -I. lfm3_api.cu -o lfm3_cuda.dll
#define LFM3_BUILD_DLL
#include "lfm3_engine.cu"
#include <algorithm>
#include <cstring>

// Tiny device kernels for CUDA 13.5 Conditional WHILE Graph (zero wasted rounds after EOS!)
__global__ void cond_init_kernel(
    const int32_t* __restrict__ d_done,
    const int32_t* __restrict__ d_batch_rem,
    cudaGraphConditionalHandle cond_handle
) {
    if (threadIdx.x != 0) return;
    unsigned int keep = (*d_done == 0 && *d_batch_rem > 0) ? 1u : 0u;
    cudaGraphSetConditional(cond_handle, keep);
}

__global__ void cond_batch_gate_kernel(
    const int32_t* __restrict__ d_done,
    int32_t* __restrict__ d_batch_rem,
    cudaGraphConditionalHandle cond_handle
) {
    if (threadIdx.x != 0) return;
    int rem = *d_batch_rem - 1;
    *d_batch_rem = rem;
    unsigned int keep = (*d_done == 0 && rem > 0) ? 1u : 0u;
    cudaGraphSetConditional(cond_handle, keep);
}

struct PrefixCheckpoint {
    int pos = 0;
    std::vector<int32_t> tokens;
    float* conv_snap = nullptr;  // [13, CONV_HIST, 2048] FP32
    half*  swa_k     = nullptr;  // [8, 4, 512, 128] FP16 (head-major)
    half*  swa_v     = nullptr;
};

struct CondGraph {
    cudaGraph_t                graph = nullptr;
    cudaGraphExec_t            exec  = nullptr;
    cudaGraphConditionalHandle cond  = 0;
    void destroy() {
        if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph);    graph = nullptr; }
        cond = 0;
    }
};

struct LFM3Handle {
    LFM3Engine eng;
    float*    d_temp = nullptr;
    int32_t*  d_topk = nullptr;
    uint32_t* d_seed = nullptr;

    CondGraph cg_lin5, cg_lin6, cg_lin7, cg_t8, cg_t16;

    std::vector<int32_t> cached_toks;
    static constexpr int MAX_CKPTS = 6;
    std::vector<PrefixCheckpoint> ckpts;
    int next_ckpt_slot = 0;

    bool init(const char* pack_path, int max_ctx, int kv_mode) {
        if (!eng.load(pack_path, max_ctx, kv_mode)) return false;
        CK(cudaMalloc(&d_temp, sizeof(float)));
        CK(cudaMalloc(&d_topk, sizeof(int32_t)));
        CK(cudaMalloc(&d_seed, sizeof(uint32_t)));
        ckpts.resize(MAX_CKPTS);
        for (auto& c : ckpts) {
            CK(cudaMalloc(&c.conv_snap, (size_t)13 * CONV_HIST * LFM3Engine::D * sizeof(float)));
            CK(cudaMalloc(&c.swa_k,     (size_t)8 * 512 * 512 * sizeof(half)));
            CK(cudaMalloc(&c.swa_v,     (size_t)8 * 512 * 512 * sizeof(half)));
        }
        return true;
    }

    ~LFM3Handle() {
        cg_lin5.destroy(); cg_lin6.destroy(); cg_lin7.destroy();
        cg_t8.destroy();   cg_t16.destroy();
        for (auto& c : ckpts) {
            if (c.conv_snap) cudaFree(c.conv_snap);
            if (c.swa_k)     cudaFree(c.swa_k);
            if (c.swa_v)     cudaFree(c.swa_v);
        }
        if (d_temp) cudaFree(d_temp);
        if (d_topk) cudaFree(d_topk);
        if (d_seed) cudaFree(d_seed);
    }

    void save_checkpoint(const std::vector<int32_t>& toks) {
        int pos = (int)toks.size();
        if (pos <= 0) return;
        int slot = -1;
        for (int i = 0; i < MAX_CKPTS; ++i) {
            if (ckpts[i].pos == pos && ckpts[i].tokens == toks) { slot = i; break; }
        }
        if (slot < 0) { slot = next_ckpt_slot; next_ckpt_slot = (next_ckpt_slot + 1) % MAX_CKPTS; }
        auto& c = ckpts[slot];
        c.pos = pos;
        c.tokens = toks;
        int ci = 0, si = 0;
        for (int il = 0; il < 24; ++il) {
            if (!eng.layers[il].is_attn) {
                CK(cudaMemcpyAsync(c.conv_snap + (size_t)ci * CONV_HIST * LFM3Engine::D,
                                   eng.layers[il].conv_hist,
                                   (size_t)CONV_HIST * LFM3Engine::D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, eng.stream));
                ci++;
            } else if (eng.layers[il].is_swa) {
                CK(cudaMemcpyAsync(c.swa_k + (size_t)si * 512 * 512, eng.layers[il].kv.k_data, 512 * 512 * sizeof(half), cudaMemcpyDeviceToDevice, eng.stream));
                CK(cudaMemcpyAsync(c.swa_v + (size_t)si * 512 * 512, eng.layers[il].kv.v_data, 512 * 512 * sizeof(half), cudaMemcpyDeviceToDevice, eng.stream));
                si++;
            }
        }
        for (int il = 0; il < 3; ++il) {
            CK(cudaMemcpyAsync(c.swa_k + (size_t)si * 512 * 512, eng.dsp_layers[il].kv.k_data, 512 * 512 * sizeof(half), cudaMemcpyDeviceToDevice, eng.stream));
            CK(cudaMemcpyAsync(c.swa_v + (size_t)si * 512 * 512, eng.dsp_layers[il].kv.v_data, 512 * 512 * sizeof(half), cudaMemcpyDeviceToDevice, eng.stream));
            si++;
        }
    }

    void restore_checkpoint(const PrefixCheckpoint& c) {
        int ci = 0, si = 0;
        for (int il = 0; il < 24; ++il) {
            if (!eng.layers[il].is_attn) {
                CK(cudaMemcpyAsync(eng.layers[il].conv_hist,
                                   c.conv_snap + (size_t)ci * CONV_HIST * LFM3Engine::D,
                                   (size_t)CONV_HIST * LFM3Engine::D * sizeof(float),
                                   cudaMemcpyDeviceToDevice, eng.stream));
                ci++;
            } else if (eng.layers[il].is_swa) {
                CK(cudaMemcpyAsync(eng.layers[il].kv.k_data, c.swa_k + (size_t)si * 512 * 512, 512 * 512 * sizeof(half), cudaMemcpyDeviceToDevice, eng.stream));
                CK(cudaMemcpyAsync(eng.layers[il].kv.v_data, c.swa_v + (size_t)si * 512 * 512, 512 * 512 * sizeof(half), cudaMemcpyDeviceToDevice, eng.stream));
                si++;
            }
        }
        for (int il = 0; il < 3; ++il) {
            CK(cudaMemcpyAsync(eng.dsp_layers[il].kv.k_data, c.swa_k + (size_t)si * 512 * 512, 512 * 512 * sizeof(half), cudaMemcpyDeviceToDevice, eng.stream));
            CK(cudaMemcpyAsync(eng.dsp_layers[il].kv.v_data, c.swa_v + (size_t)si * 512 * 512, 512 * 512 * sizeof(half), cudaMemcpyDeviceToDevice, eng.stream));
            si++;
        }
    }

    int32_t prefill_cached(const int32_t* tokens, int n_tokens, int& n_cached_out, double& pp_ms_out) {
        auto t0 = std::chrono::steady_clock::now();

        int lcp = 0;
        int lim = std::min((int)cached_toks.size(), n_tokens - 1);
        while (lcp < lim && cached_toks[lcp] == tokens[lcp]) lcp++;

        int best_ci = -1, best_pos = 0;
        for (int i = 0; i < MAX_CKPTS; ++i) {
            int cp = ckpts[i].pos;
            if (cp > best_pos && cp <= lcp) {
                bool ok = true;
                for (int j = 0; j < cp; ++j) {
                    if (ckpts[i].tokens[j] != tokens[j]) { ok = false; break; }
                }
                if (ok) { best_pos = cp; best_ci = i; }
            }
        }

        int pos = 0;
        if (best_ci >= 0) {
            restore_checkpoint(ckpts[best_ci]);
            pos = best_pos;
        } else {
            for (int il = 0; il < 24; ++il) {
                if (!eng.layers[il].is_attn) {
                    CK(cudaMemsetAsync(eng.layers[il].conv_hist, 0, (size_t)CONV_HIST * LFM3Engine::D * sizeof(float), eng.stream));
                }
            }
        }
        n_cached_out = pos;

        while (pos < n_tokens) {
            int chunk = std::min(LFM3Engine::MAX_BATCH, n_tokens - pos);
            bool is_last = (pos + chunk == n_tokens);
            CK(cudaMemcpyAsync(eng.d_prefill_toks, tokens + pos, chunk * sizeof(int32_t), cudaMemcpyHostToDevice, eng.stream));
            eng.forward_target(eng.d_prefill_toks, chunk, pos, is_last, true);
            eng.forward_dspark_inject(chunk, pos);
            pos += chunk;
        }

        eng.launch_sample_splitv(1, n_tokens - 1, nullptr, d_temp, d_seed, d_topk);
        int32_t first_tok = 0;
        CK(cudaMemcpyAsync(&first_tok, eng.d_verify_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, eng.stream));

        cached_toks.assign(tokens, tokens + n_tokens);
        save_checkpoint(cached_toks);

        CK(cudaStreamSynchronize(eng.stream));
        pp_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return first_tok;
    }

    // Build a CUDA 13.5 Device-Side Conditional WHILE Graph (captured ONCE, NEVER re-captured!)
    // Runs 1..(*d_batch_rem) speculative rounds per single cudaGraphLaunch and exits IMMEDIATELY on EOS!
    cudaGraphExec_t get_linear_graph(int K_D) {
        CondGraph& cg = (K_D == 5) ? cg_lin5 : (K_D == 6) ? cg_lin6 : cg_lin7;
        if (cg.exec) return cg.exec;

        CK(cudaGraphCreate(&cg.graph, 0));
        CK(cudaGraphConditionalHandleCreate(&cg.cond, cg.graph, 0, cudaGraphCondAssignDefault));

        // Node 0: check d_done & d_batch_rem before entering WHILE loop (0 wasted rounds even if Round 0 hit EOS!)
        cudaGraphNode_t init_node = nullptr;
        void* init_args[] = { (void*)&eng.d_done, (void*)&eng.d_batch_rem, (void*)&cg.cond };
        cudaKernelNodeParams kparams{};
        kparams.func = (void*)cond_init_kernel;
        kparams.gridDim = dim3(1, 1, 1);
        kparams.blockDim = dim3(1, 1, 1);
        kparams.kernelParams = init_args;
        CK(cudaGraphAddKernelNode(&init_node, cg.graph, nullptr, 0, &kparams));

        cudaGraphNodeParams cparams{};
        cparams.type = cudaGraphNodeTypeConditional;
        cparams.conditional.handle = cg.cond;
        cparams.conditional.type   = cudaGraphCondTypeWhile;
        cparams.conditional.size   = 1;
        cudaGraphNode_t while_node = nullptr;
        CK(cudaGraphAddNode(&while_node, cg.graph, &init_node, nullptr, 1, &cparams));
        cudaGraph_t body = cparams.conditional.phGraph_out[0];

        CK(cudaStreamBeginCaptureToGraph(eng.stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
        eng.forward_dspark_inject(K_D + 1, -1);
        eng.forward_dspark_draft(K_D);
        eng.forward_target(eng.d_verify_in, K_D + 1, -1, true, false);
        eng.launch_sample_splitv(K_D + 1, -1, nullptr, d_temp, d_seed, d_topk);
        spec_verify_advance_v2_kernel<<<1, 1, 0, eng.stream>>>(
            eng.d_verify_ids, eng.d_verify_in, eng.d_dsp_in, eng.d_markov_prev,
            eng.d_pos, eng.d_inj_pos0, eng.d_inj_count,
            eng.d_out_ring, eng.d_out_count, eng.d_stats, eng.d_done, eng.d_max_gen,
            K_D, LFM3Engine::MASK_TOK, LFM3Engine::EOS_TOK, 0);
        cond_batch_gate_kernel<<<1, 1, 0, eng.stream>>>(eng.d_done, eng.d_batch_rem, cg.cond);
        CK(cudaStreamEndCapture(eng.stream, &body));

        CK(cudaGraphInstantiate(&cg.exec, cg.graph, 0));
        return cg.exec;
    }

    cudaGraphExec_t get_tree_graph(int tree_M) {
        eng.upload_tree_topology(tree_M);
        CondGraph& cg = (tree_M == 8) ? cg_t8 : cg_t16;
        if (cg.exec) return cg.exec;

        const int K_D = (tree_M == 8) ? 6 : 7;
        const int max_commit = K_D + 1;

        CK(cudaGraphCreate(&cg.graph, 0));
        CK(cudaGraphConditionalHandleCreate(&cg.cond, cg.graph, 0, cudaGraphCondAssignDefault));

        cudaGraphNode_t init_node = nullptr;
        void* init_args[] = { (void*)&eng.d_done, (void*)&eng.d_batch_rem, (void*)&cg.cond };
        cudaKernelNodeParams kparams{};
        kparams.func = (void*)cond_init_kernel;
        kparams.gridDim = dim3(1, 1, 1);
        kparams.blockDim = dim3(1, 1, 1);
        kparams.kernelParams = init_args;
        CK(cudaGraphAddKernelNode(&init_node, cg.graph, nullptr, 0, &kparams));

        cudaGraphNodeParams cparams{};
        cparams.type = cudaGraphNodeTypeConditional;
        cparams.conditional.handle = cg.cond;
        cparams.conditional.type   = cudaGraphCondTypeWhile;
        cparams.conditional.size   = 1;
        cudaGraphNode_t while_node = nullptr;
        CK(cudaGraphAddNode(&while_node, cg.graph, &init_node, nullptr, 1, &cparams));
        cudaGraph_t body = cparams.conditional.phGraph_out[0];

        CK(cudaStreamBeginCaptureToGraph(eng.stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeGlobal));
        eng.forward_dspark_inject(max_commit, -1);
        eng.forward_dspark_tree();
        eng.forward_target_tree();
        eng.launch_sample_splitv(tree_M, -1, eng.d_tree_depth, d_temp, d_seed, d_topk);
        spec_tree_verify_v2_kernel<<<1, 1, 0, eng.stream>>>(
            eng.d_verify_ids, eng.d_verify_in, eng.d_tree_parent, eng.d_dsp_in,
            eng.d_pos, eng.d_inj_pos0, eng.d_win_nodes, eng.d_win_len,
            eng.d_out_ring, eng.d_out_count, eng.d_stats, eng.d_done, eng.d_max_gen,
            tree_M, K_D, LFM3Engine::MASK_TOK, LFM3Engine::EOS_TOK, 0);
        eng.launch_tree_commit(max_commit);
        cond_batch_gate_kernel<<<1, 1, 0, eng.stream>>>(eng.d_done, eng.d_batch_rem, cg.cond);
        CK(cudaStreamEndCapture(eng.stream, &body));

        CK(cudaGraphInstantiate(&cg.exec, cg.graph, 0));
        return cg.exec;
    }
};

extern "C" {

struct LFM3Stats {
    double prompt_ms;
    double decode_ms;
    int32_t prompt_n;
    int32_t prompt_cached_n;
    int32_t gen_n;
    int32_t draft_n;
    int32_t draft_acc;
};

typedef int (*LFM3TokenCallback)(const int32_t* new_tokens, int n_new, void* user_data);

__declspec(dllexport) void* lfm3_create_ex(const char* pack_path, int max_ctx, int kv_type) {
    auto* h = new LFM3Handle();
    if (!h->init(pack_path, max_ctx, kv_type)) { delete h; return nullptr; }
    return h;
}

__declspec(dllexport) void* lfm3_create(const char* pack_path, int max_ctx) {
    // Default to FP8 KV (mode 1) for 2x VRAM savings + 2x+ long-ctx speed with zero quality loss!
    return lfm3_create_ex(pack_path, max_ctx, 1);
}

__declspec(dllexport) void lfm3_destroy(void* handle) {
    delete static_cast<LFM3Handle*>(handle);
}

__declspec(dllexport) void lfm3_reset_cache(void* handle) {
    auto* h = static_cast<LFM3Handle*>(handle);
    if (!h) return;
    h->cached_toks.clear();
    for (auto& c : h->ckpts) { c.pos = 0; c.tokens.clear(); }
}

__declspec(dllexport) int lfm3_generate(
    void* handle,
    const int32_t* prompt_tokens, int n_prompt,
    int max_new_tokens,
    float temperature, int top_k, uint32_t seed,
    int spec_mode, // 0=nospec, 1=lin_k5, 2=lin_k6, 3=tree8_k6, 4=tree16_k7, 5=lin_k7
    int32_t* out_tokens,
    LFM3TokenCallback cb, void* user_data,
    LFM3Stats* stats_out
) {
    auto* h = static_cast<LFM3Handle*>(handle);
    if (!h || n_prompt <= 0 || max_new_tokens <= 0) return 0;
    auto& eng = h->eng;

    if (n_prompt >= eng.max_ctx - 8) return 0;
    int max_gen = std::min(max_new_tokens, std::min((int)LFM3Engine::MAX_GEN, eng.max_ctx - n_prompt - 8));
    if (max_gen <= 0) return 0;

    float eff_temp = (top_k == 1 || temperature <= 1e-4f) ? 0.0f : temperature;
    int32_t eff_topk = (eff_temp <= 1e-4f) ? 1 : top_k;
    CK(cudaMemcpyAsync(h->d_temp, &eff_temp, sizeof(float), cudaMemcpyHostToDevice, eng.stream));
    CK(cudaMemcpyAsync(h->d_topk, &eff_topk, sizeof(int32_t), cudaMemcpyHostToDevice, eng.stream));
    CK(cudaMemcpyAsync(h->d_seed, &seed, sizeof(uint32_t), cudaMemcpyHostToDevice, eng.stream));

    int n_cached = 0;
    double pp_ms = 0.0;
    int32_t first_tok = h->prefill_cached(prompt_tokens, n_prompt, n_cached, pp_ms);

    auto t0 = std::chrono::steady_clock::now();
    int total_out = 0;
    out_tokens[total_out++] = first_tok;
    bool stopped = (first_tok == LFM3Engine::EOS_TOK) || (max_gen <= 1);
    if (cb && cb(&first_tok, 1, user_data) != 0) stopped = true;

    int draft_n = 0, draft_acc = 0;
    int rem_gen = max_gen - 1;

    if (!stopped && spec_mode == 0) {
        int32_t tok = first_tok;
        int cur_pos = n_prompt;
        while (total_out < max_gen && !stopped) {
            CK(cudaMemcpyAsync(eng.d_prefill_toks, &tok, 4, cudaMemcpyHostToDevice, eng.stream));
            eng.forward_target(eng.d_prefill_toks, 1, cur_pos, true, true);
            eng.forward_dspark_inject(1, cur_pos);
            eng.launch_sample_splitv(1, cur_pos, nullptr, h->d_temp, h->d_seed, h->d_topk);
            CK(cudaMemcpyAsync(&tok, eng.d_verify_ids, 4, cudaMemcpyDeviceToHost, eng.stream));
            CK(cudaStreamSynchronize(eng.stream));
            out_tokens[total_out++] = tok;
            cur_pos++;
            if (tok == LFM3Engine::EOS_TOK) stopped = true;
            if (cb && cb(&tok, 1, user_data) != 0) stopped = true;
        }
    } else if (!stopped) {
        const bool is_tree = (spec_mode == 3 || spec_mode == 4);
        const int tree_M   = (spec_mode == 3) ? 8 : 16;
        const int K_D      = is_tree ? ((tree_M == 8) ? 6 : 7) : ((spec_mode == 1) ? 5 : (spec_mode == 2) ? 6 : 7);
        const int max_commit = K_D + 1;

        cudaGraphExec_t ge = is_tree ? h->get_tree_graph(tree_M) : h->get_linear_graph(K_D);

        int32_t init_dsp[8]; init_dsp[0] = first_tok;
        for (int i = 1; i < K_D; ++i) init_dsp[i] = LFM3Engine::MASK_TOK;
        int32_t zero = 0, zeros2[2] = {0, 0};
        CK(cudaMemcpyAsync(eng.d_verify_in,   &first_tok, 4, cudaMemcpyHostToDevice, eng.stream));
        CK(cudaMemcpyAsync(eng.d_dsp_in,      init_dsp,   K_D * 4, cudaMemcpyHostToDevice, eng.stream));
        CK(cudaMemcpyAsync(eng.d_markov_prev, &first_tok, 4, cudaMemcpyHostToDevice, eng.stream));
        CK(cudaMemcpyAsync(eng.d_pos,         &n_prompt,  4, cudaMemcpyHostToDevice, eng.stream));
        CK(cudaMemcpyAsync(eng.d_out_count,   &zero,      4, cudaMemcpyHostToDevice, eng.stream));
        CK(cudaMemcpyAsync(eng.d_stats,       zeros2,     8, cudaMemcpyHostToDevice, eng.stream));
        CK(cudaMemcpyAsync(eng.d_done,        &zero,      4, cudaMemcpyHostToDevice, eng.stream));
        CK(cudaMemcpyAsync(eng.d_max_gen,     &rem_gen,   4, cudaMemcpyHostToDevice, eng.stream));

        // Round 0 (prefill already injected 0..n_prompt-1 into DSpark!)
        if (is_tree) {
            eng.forward_dspark_tree();
            eng.forward_target_tree();
            eng.launch_sample_splitv(tree_M, -1, eng.d_tree_depth, h->d_temp, h->d_seed, h->d_topk);
            spec_tree_verify_v2_kernel<<<1, 1, 0, eng.stream>>>(
                eng.d_verify_ids, eng.d_verify_in, eng.d_tree_parent, eng.d_dsp_in,
                eng.d_pos, eng.d_inj_pos0, eng.d_win_nodes, eng.d_win_len,
                eng.d_out_ring, eng.d_out_count, eng.d_stats, eng.d_done, eng.d_max_gen,
                tree_M, K_D, LFM3Engine::MASK_TOK, LFM3Engine::EOS_TOK, 0);
            eng.launch_tree_commit(max_commit);
        } else {
            eng.forward_dspark_draft(K_D);
            eng.forward_target(eng.d_verify_in, K_D + 1, -1, true, false);
            eng.launch_sample_splitv(K_D + 1, -1, nullptr, h->d_temp, h->d_seed, h->d_topk);
            spec_verify_advance_v2_kernel<<<1, 1, 0, eng.stream>>>(
                eng.d_verify_ids, eng.d_verify_in, eng.d_dsp_in, eng.d_markov_prev,
                eng.d_pos, eng.d_inj_pos0, eng.d_inj_count,
                eng.d_out_ring, eng.d_out_count, eng.d_stats, eng.d_done, eng.d_max_gen,
                K_D, LFM3Engine::MASK_TOK, LFM3Engine::EOS_TOK, 0);
        }

        // Single-sync overlapped streaming loop using CUDA 13.5 Conditional WHILE Graph!
        // Window of up to 64 tokens copied in the SAME sync as d_out_count + d_done!
        int streamed = 0, iter = 0;
        // Enqueue first conditional WHILE batch immediately after Round 0 (if rem_gen > max_commit)
        auto enqueue_batch = [&](int br, int copy_from, int copy_max) {
            CK(cudaMemcpyAsync(eng.d_batch_rem, &br, 4, cudaMemcpyHostToDevice, eng.stream));
            CK(cudaGraphLaunch(ge, eng.stream));
            CK(cudaMemcpyAsync(&eng.h_pinned_ctrl[0], eng.d_out_count, 4, cudaMemcpyDeviceToHost, eng.stream));
            CK(cudaMemcpyAsync(&eng.h_pinned_ctrl[1], eng.d_done,      4, cudaMemcpyDeviceToHost, eng.stream));
            if (copy_max > 0) {
                CK(cudaMemcpyAsync(eng.h_pinned_out + copy_from, eng.d_out_ring + copy_from,
                                   copy_max * 4, cudaMemcpyDeviceToHost, eng.stream));
            }
        };

        // Check Round 0 first only if very small max_gen, else run initial batch of 3 rounds (stops early on EOS!)
        int32_t br0 = (rem_gen <= max_commit) ? 0 : 3;
        int win0 = std::min(rem_gen, 64);
        if (br0 > 0) {
            enqueue_batch(br0, 0, win0);
        } else {
            CK(cudaMemcpyAsync(&eng.h_pinned_ctrl[0], eng.d_out_count, 4, cudaMemcpyDeviceToHost, eng.stream));
            CK(cudaMemcpyAsync(&eng.h_pinned_ctrl[1], eng.d_done,      4, cudaMemcpyDeviceToHost, eng.stream));
            if (win0 > 0) CK(cudaMemcpyAsync(eng.h_pinned_out, eng.d_out_ring, win0 * 4, cudaMemcpyDeviceToHost, eng.stream));
        }

        while (!stopped) {
            CK(cudaStreamSynchronize(eng.stream));
            int cur_n = std::min(rem_gen, eng.h_pinned_ctrl[0]);
            bool is_done = (eng.h_pinned_ctrl[1] != 0) || (cur_n >= rem_gen);

            // If we got more tokens than fit in our pre-fetched window, fetch the tail
            int copied_end = std::min(rem_gen, streamed + 64);
            if (cur_n > copied_end) {
                CK(cudaMemcpyAsync(eng.h_pinned_out + copied_end, eng.d_out_ring + copied_end,
                                   (cur_n - copied_end) * 4, cudaMemcpyDeviceToHost, eng.stream));
                CK(cudaStreamSynchronize(eng.stream));
            }

            // Capture delta locally so GPU can IMMEDIATELY start the next WHILE batch while Python SSE runs!
            int delta = cur_n - streamed;
            int prev_streamed = streamed;
            if (delta > 0) {
                memcpy(out_tokens + total_out, eng.h_pinned_out + prev_streamed, delta * 4);
                total_out += delta;
                streamed = cur_n;
            }

            if (!is_done) {
                iter++;
                int br = (iter < 2) ? 4 : 8; // WHILE graph stops INSTANTLY on EOS so br=8 wastes ZERO rounds!
                int copy_max = std::min(rem_gen - streamed, 64);
                enqueue_batch(br, streamed, copy_max);
            }

            // Invoke Python SSE callback WHILE GPU is already executing the next batch!
            if (delta > 0 && cb) {
                if (cb(out_tokens + total_out - delta, delta, user_data) != 0) stopped = true;
            }
            if (is_done) break;
        }

        CK(cudaMemcpyAsync(&eng.h_pinned_ctrl[2], eng.d_stats, 8, cudaMemcpyDeviceToHost, eng.stream));
        eng.forward_dspark_inject(max_commit, -1);
        CK(cudaStreamSynchronize(eng.stream));
        draft_n   = eng.h_pinned_ctrl[2];
        draft_acc = eng.h_pinned_ctrl[3];
    }

    double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    if (total_out >= 2) {
        h->cached_toks.assign(prompt_tokens, prompt_tokens + n_prompt);
        h->cached_toks.insert(h->cached_toks.end(), out_tokens, out_tokens + (total_out - 1));
        h->save_checkpoint(h->cached_toks);
        CK(cudaStreamSynchronize(eng.stream));
    }

    if (stats_out) {
        stats_out->prompt_ms       = pp_ms;
        stats_out->decode_ms       = dec_ms;
        stats_out->prompt_n        = n_prompt;
        stats_out->prompt_cached_n = n_cached;
        stats_out->gen_n           = total_out;
        stats_out->draft_n         = draft_n;
        stats_out->draft_acc       = draft_acc;
    }
    return total_out;
}

} // extern "C"

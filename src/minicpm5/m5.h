// src/minicpm5/m5.h - MiniCPM5-15B-A2.5B (minicpm5_moe) on Maya's CUDA path.
//
// The engine is deliberately small and self-contained: a GGUF loader for this one architecture, the handful of
// kernels the graph needs that Maya does not already have (RoPE, paged-in-shape causal attention over an f16/f32/q8
// KV cache, the attention gate, SwiGLU, the MoE gather/scatter), and the quantized matmuls through Maya's pinned
// native_mmvq (src/kernels/cuda/native_mmvq.cu, llama.cpp's MMVQ) plus ik2's rms/add/route primitives.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace m5 {

// ggml_type ids (the subset MiniCPM5's GGUFs use, plus the plain float types for generality).
enum Ty : int {
    TY_F32  = 0,
    TY_F16  = 1,
    TY_Q8_0 = 8,
    TY_Q4_K = 12,
    TY_Q6_K = 14,
    TY_BF16 = 30,
    TY_NONE = -1,
};

struct Hparams {
    int n_layer        = 0;
    int n_embd         = 0;
    int n_ff           = 0;   // dense feed-forward width (block < n_dense_lead)
    int n_head         = 0;
    int n_head_kv      = 0;
    int n_head_dim     = 0;   // key/value head width (== rope dims here)
    int n_expert       = 0;
    int n_expert_used  = 0;
    int n_expert_shared = 0;
    int n_ff_exp       = 0;   // per-expert width
    int n_dense_lead   = 0;   // leading dense blocks
    int n_ctx_train    = 0;
    int n_vocab        = 0;
    float rope_base    = 10000.0f;
    float norm_eps     = 1e-5f;
    float expert_scale = 1.0f;
    bool  expert_norm  = true;
    int   gating       = 2;   // 1 = softmax, 2 = sigmoid (llama_expert_gating_func_type)
};

struct Tensor {
    void*    dev  = nullptr;
    int      type = TY_NONE;
    int64_t  n[3] = {1, 1, 1};   // GGUF order: n[0] is contiguous
    size_t   bytes = 0;
    const char* name = nullptr;

    int64_t ne(int i) const { return n[i]; }
    bool    ok() const { return dev != nullptr; }
};

struct Layer {
    Tensor attn_norm;    // [n_embd]           F32
    Tensor attn_q;       // [n_embd, n_head*n_head_dim]
    Tensor attn_k;       // [n_embd, n_head_kv*n_head_dim]
    Tensor attn_v;       // [n_embd, n_head_kv*n_head_dim]
    Tensor attn_gate;    // [n_embd, n_head*n_head_dim]
    Tensor attn_out;     // [n_head*n_head_dim, n_embd]
    Tensor ffn_norm;     // [n_embd]           F32

    Tensor ffn_gate;     // dense block: [n_embd, n_ff]
    Tensor ffn_up;       // dense block: [n_embd, n_ff]
    Tensor ffn_down;     // dense block: [n_ff, n_embd]

    Tensor gate_inp;     // [n_embd, n_expert] F32
    Tensor exp_b;        // [n_expert]         F32
    Tensor gate_exps;    // [n_embd, n_ff_exp, n_expert]
    Tensor up_exps;      // [n_embd, n_ff_exp, n_expert]
    Tensor down_exps;    // [n_ff_exp, n_embd, n_expert]
    Tensor gate_shexp;   // [n_embd, n_ff_exp*n_expert_shared]
    Tensor up_shexp;     // [n_embd, n_ff_exp*n_expert_shared]
    Tensor down_shexp;   // [n_ff_exp*n_expert_shared, n_embd]
};

struct Model {
    Hparams hp;
    Tensor  tok_embd;    // [n_embd, n_vocab]
    Tensor  out_norm;    // [n_embd]  F32
    Tensor  output;      // [n_embd, n_vocab]
    std::vector<Layer> layers;
    size_t  dev_bytes = 0;
};

// Loads and validates `path`, uploading every tensor to `dev` (0 unless CUDA_VISIBLE_DEVICES says otherwise).
// Returns false and fills `err` on any structural problem; progress goes to stderr.
bool load_model(const std::string& path, int dev, Model& m, std::string& err);
void free_model(Model& m);

// ---------------------------------------------------------------- engine
enum KvType : int { KV_F32 = 0, KV_F16 = 1, KV_Q8 = 2 };

struct Engine {
    const Model* m = nullptr;
    int  ctx       = 0;
    int  kv_type   = KV_F16;
    int  pos       = 0;          // tokens already in the KV cache
    int  dev       = 0;
    void* stream   = nullptr;

    // device scratch (owned)
    void* d_ids = nullptr;       // [batch]              token ids (the host's line, copied per batch)
    void* d_x = nullptr;         // [batch][n_embd]      residual stream
    void* d_xn = nullptr;        // [batch][n_embd]      normalised
    void* d_q = nullptr;         // [batch][n_head*hd]
    void* d_k = nullptr;         // [batch][n_head_kv*hd]
    void* d_v = nullptr;         // [batch][n_head_kv*hd]
    void* d_gate_a = nullptr;    // [batch][n_head*hd]
    void* d_attn = nullptr;      // [batch][n_head*hd]
    void* d_o = nullptr;         // [batch][n_embd]
    void* d_ffn_inp = nullptr;   // [batch][n_embd]
    void* d_h = nullptr;         // [batch][n_embd] (ffn normed input)
    void* d_gu = nullptr;        // [batch][max(n_ff, n_ff_exp)]
    void* d_gate = nullptr;      // [batch][max(n_ff, n_ff_exp)]
    void* d_ffn = nullptr;       // [batch][n_embd]  ffn output
    void* d_logits = nullptr;    // [n_expert] * batch
    void* d_top = nullptr;       // [batch][n_expert_used]
    void* d_w = nullptr;         // [batch][n_expert_used]
    void* d_counts = nullptr;    // [n_expert+1]
    void* d_inv = nullptr;       // [batch][n_expert_used] gathered row of each assignment
    void* d_tok = nullptr;       // [batch][n_expert_used] token index of each gathered row
    void* d_rowid = nullptr;     // [n_expert_used] 0..k-1: the decode path's gathered row is the slot itself
    void* d_slot = nullptr;      // [n_expert+1] prefix sums
    int*  h_counts = nullptr;    // host mirror, n_expert+1
    void* d_xg = nullptr;        // [n_expert_used*batch][n_embd]  gathered expert input
    void* d_ag = nullptr;        // [n_expert_used*batch][n_ff_exp] expert activation
    void* d_bg = nullptr;        // [n_expert_used*batch][n_ff_exp] expert up output
    void* d_dg = nullptr;        // [n_expert_used*batch][n_embd]  expert output
    void* d_partial = nullptr;   // split attention, reused across layers
    void* d_q8 = nullptr;        // native_mmvq Q8_1 scratch
    void* d_q8b = nullptr;       // Q8_1 of the decode's per-slot expert activations
    size_t q8_bytes = 0;
    int  batch_max = 0;

    void* d_kcache = nullptr;    // [n_layer][ctx][n_head_kv][hd]
    void* d_vcache = nullptr;
    size_t kv_row_bytes = 0;     // per position per kv head

    float* h_logits = nullptr;   // host staging, n_vocab
};

bool engine_init(const Model& m, int ctx, int kv_type, int batch_max, int dev, Engine& e, std::string& err);
void engine_free(Engine& e);
// Appends `n` tokens (prefill batching internally) and writes the n_vocab logits of the last appended position to
// e.h_logits. Returns false on a context overflow.
bool engine_append(Engine& e, const int32_t* tokens, int n);
void engine_reset(Engine& e);

}  // namespace m5

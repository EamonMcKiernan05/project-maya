// src/minicpm5/m5_kernels.h - the kernels MiniCPM5 needs that Maya's existing CUDA primitives do not cover.
#pragma once

#include <cstddef>
#include <cstdint>

namespace m5::k {

// out[i][d] = row `toks[i]` of the quantized embedding table W, dequantized to fp32.
int embed(const void* W, int ty, const int32_t* toks, float* out, int n, int dim, void* s);

// logits[t][e] = W[e] . x[t], W fp32 [n_expert][dim] (ffn_gate_inp), x fp32 [n_batch][dim].
void router(const float* W, const float* x, float* logits, int n_batch, int n_expert, int dim, void* s);

// In-place split-half RoPE (llama.cpp GGML_ROPE_TYPE_NORM) on q [n_batch][n_head*hd] and k [n_batch][n_kv*hd].
void rope(float* q, float* k, int n_batch, int pos0, int n_head, int n_kv, int hd, float base, void* s);

// Stores this batch's k/v into the cache rows pos0..pos0+n-1 (kv type: 0=f32, 1=f16, 2=q8).
void kv_store(int kvt, const float* k, const float* v, void* kc, void* vc, int pos0, int n_batch, int n_kv,
              int hd, void* s);

// Causal attention for the n_batch new tokens (positions pos0+i) over the whole cache, GQA (n_head / n_kv groups).
void attn(int kvt, const float* q, float* out, const void* kc, const void* vc, int pos0, int n_batch, int n_head,
          int n_kv, int hd, void* partial, void* s);

void sigmul(float* o, const float* g, size_t n, void* s);        // o *= sigmoid(g)
void swiglu(const float* g, const float* u, float* out, size_t n, void* s);   // out = silu(g) * u

// MoE bookkeeping for one layer and n_batch tokens: top[n_batch][k] and w[n_batch][k] come from ik2's route.
// moe_lists zeroes counts, then counts[e] = tokens routed to e and local[t*k+j] = the arrival ordinal inside e.
// moe_prefix turns counts into slot[e]: the gathered row where e's first token lands (slot[n_expert] = total).
// moe_place (after the prefix) writes row[t*k+j] = slot[e]+local (the gathered row of that assignment) and
// tok[row] = t. moe_gather copies x[tok[pos]] into xg[pos] for every assignment.
// Decode path: y[slot][n_out] = W[top[slot]] . x, one launch for all n_expert_used slots (blockIdx.y = slot, the
// expert id read on the device). The x rows are unquantized fp32 here - the MMVQ path's Q8_1 is for the batched call.
// x is the slot's input row at x + slot*x_stride (0 when every slot shares one input row, dim for a per-slot one)
void moe_gemv(int ty, const void* W, size_t exp_bytes, const int* experts, const float* x, int x_stride, float* y,
              int dim, int n_out, int n_expert_used, void* s);
// The same from Q8_1 activations (native_mmvq's encoding), x_col_stride Q8_1 blocks a column: slot s reads the column
// at s*x_col_stride (0: every slot shares one column). This is the decode's arithmetic, matching MMVQ block for block.
void moe_gemv_q8(int ty, const void* W, size_t exp_bytes, const int* experts, const void* x_q8, size_t x_col_stride,
                 float* y, int dim, int n_out, int n_expert_used, void* s);
void row_ids(int* r, int n, void* s);

void moe_lists(const int* top, int n_batch, int n_expert, int k, int* counts, int* local, void* s);
void moe_prefix(int n_expert, const int* counts, int* slot, void* s);
void moe_place(const int* top, const int* local, const int* slot, int total, int k, int* row, int* tok, void* s);
void moe_gather(const float* x, const int* tok, float* xg, int total, int dim, void* s);
// out[t] = sum_j w[t][j] * yg[row[t][j]]
void moe_combine(const float* yg, const int* row, const float* w, float* out, int n_batch, int k, int dim, void* s);

}  // namespace m5::k

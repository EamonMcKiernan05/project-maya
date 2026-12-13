// src/minicpm5/m5_forward.cu - the MiniCPM5 graph: embedding, 28 blocks, the head; prefill batches and cached decode.
//
// The quantized matmuls go through Maya's pinned native_mmvq (llama.cpp's MMVQ, Q8_1 activations, fp32 out, up to 8
// columns a call), the two norms and the residuals through ik2's rms/add, and the expert selection through ik2's
// route - the same sigmoid + per-expert bias ranking, normalise-then-scale weighting llama.cpp's build_moe_ffn does.
#include "m5.h"
#include "m5_kernels.h"

#include "ik2_kernels.cuh"
#include "maya/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace m5 {
namespace {

cudaStream_t S(const Engine& e) { return reinterpret_cast<cudaStream_t>(e.stream); }

size_t row_bytes(int ty, int64_t n) {
    switch (ty) {
        case TY_F32: return (size_t) n * 4;
        case TY_F16: case TY_BF16: return (size_t) n * 2;
        case TY_Q8_0: return (size_t) (n / 32) * 34;
        case TY_Q4_K: return (size_t) (n / 256) * 144;
        case TY_Q6_K: return (size_t) (n / 256) * 210;
        default: return 0;
    }
}

void alloc(void** p, size_t bytes, const char* what) {
    const cudaError_t e = cudaMalloc(p, bytes);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "m5: cudaMalloc %s (%zu bytes): %s\n", what, bytes, cudaGetErrorString(e));
        std::abort();
    }
}

// y[n_out][ncols] = W (GGUF blocks, row-major [n_out][n_in]) * x[n_in][ncols], columns in groups of 8.
void mm(const Tensor& W, const float* x, float* y, int n_in, int n_out, int ncols, Engine& e) {
    for (int c = 0; c < ncols; c += 8) {
        const int nc = std::min(8, ncols - c);
        maya::kernels::native_quantize_q8_1(x + (size_t) c * n_in, e.d_q8, n_in, nc, e.stream);
        maya::kernels::native_mmvq(W.type, W.dev, e.d_q8, y + (size_t) c * n_out, n_in, n_out, nc, e.stream);
    }
}

// The same, from a raw device pointer (one expert's slab of a stacked expert tensor).
void mm_raw(int ty, const void* W, const float* x, float* y, int n_in, int n_out, int ncols, Engine& e) {
    for (int c = 0; c < ncols; c += 8) {
        const int nc = std::min(8, ncols - c);
        maya::kernels::native_quantize_q8_1(x + (size_t) c * n_in, e.d_q8, n_in, nc, e.stream);
        maya::kernels::native_mmvq(ty, W, e.d_q8, y + (size_t) c * n_out, n_in, n_out, nc, e.stream);
    }
}


// ---------------------------------------------------------------- optional tensor dump (M5_DUMP=prefix)
// Development aid: writes fp32 [n][dim] tensors beside the reference's per-node dumps so a divergence can be
// localised to a layer and a node. Off unless M5_DUMP names a path prefix; nothing on the protocol's stdout.
static const char* dump_prefix() {
    static const char* p = getenv("M5_DUMP");
    static bool once = false;
    if (!once) {
        once = true;
        if (p) std::fprintf(stderr, "m5: dumping tensors to %s.*\n", p);
    }
    return p;
}

static void dump(const char* prefix, const char* what, int il, const void* dev, size_t floats, cudaStream_t s) {
    if (!prefix) return;
    std::vector<float> host(floats);
    cudaMemcpyAsync(host.data(), dev, floats * sizeof(float), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    char path[512];
    std::snprintf(path, sizeof(path), "%s.l%02d.%s.bin", prefix, il, what);
    if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(host.data(), sizeof(float), floats, f);
        std::fclose(f);
    }
}

bool run_batch(Engine& e, const int32_t* toks, int n) {
    const Model& m = *e.m;
    const Hparams& hp = m.hp;
    const int E = hp.n_embd, QD = hp.n_head * hp.n_head_dim, KD = hp.n_head_kv * hp.n_head_dim;
    const int k = hp.n_expert_used;
    const cudaStream_t s = S(e);
    const int pos0 = e.pos;

    float* x = (float*) e.d_x;
    float* xn = (float*) e.d_xn;
    float* q = (float*) e.d_q;
    float* kk = (float*) e.d_k;
    float* vv = (float*) e.d_v;
    float* ga = (float*) e.d_gate_a;
    float* ao = (float*) e.d_attn;
    float* o = (float*) e.d_o;
    float* ffn_inp = (float*) e.d_ffn_inp;
    float* h = (float*) e.d_h;
    float* gu = (float*) e.d_gu;
    float* gg = (float*) e.d_gate;
    float* ffn = (float*) e.d_ffn;
    int* top = (int*) e.d_top;
    float* wsel = (float*) e.d_w;
    int* counts = (int*) e.d_counts;
    int* row = (int*) e.d_inv;
    int* tok = (int*) e.d_tok;
    float* xg = (float*) e.d_xg;
    float* ag = (float*) e.d_ag;
    float* bg = (float*) e.d_bg;
    float* dg = (float*) e.d_dg;
    int* slot = (int*) e.d_slot;
    float* router_logits = (float*) e.d_logits;
    float* head_logits = router_logits + (size_t) e.batch_max * hp.n_expert;

    const char* dbg = dump_prefix();
    // (M5_DECODE_MMVQ=1 runs a one-token line through the same per-expert MMVQ call the prefill uses: bit-identical to
    // a prefilled position, 1.5x slower than the grouped GEMV below, which is the default)
    static const bool force_mmvq = getenv("M5_DECODE_MMVQ") != nullptr;
    cudaMemcpyAsync(e.d_ids, toks, sizeof(int32_t) * (size_t) n, cudaMemcpyHostToDevice, s);
    if (m5::k::embed(m.tok_embd.dev, m.tok_embd.type, (const int32_t*) e.d_ids, x, n, E, e.stream)) return false;

    int* h_slot = e.h_counts;   // [n_expert+1]

    for (int il = 0; il < hp.n_layer; ++il) {
        const Layer& ly = m.layers[il];
        ik2::k::rms(x, (const float*) ly.attn_norm.dev, n, E, hp.norm_eps, xn, s);
        dump(dbg, "attn_norm", il, xn, (size_t) n * E, s);

        mm(ly.attn_q, xn, q, E, QD, n, e);
        mm(ly.attn_k, xn, kk, E, KD, n, e);
        mm(ly.attn_v, xn, vv, E, KD, n, e);
        mm(ly.attn_gate, xn, ga, E, QD, n, e);

        m5::k::rope(q, kk, n, pos0, hp.n_head, hp.n_head_kv, hp.n_head_dim, hp.rope_base, e.stream);
        dump(dbg, "q_rope", il, q, (size_t) n * QD, s);
        dump(dbg, "k_rope", il, kk, (size_t) n * KD, s);
        dump(dbg, "gate_proj", il, ga, (size_t) n * QD, s);
        const size_t layer_kv = (size_t) e.ctx * hp.n_head_kv * e.kv_row_bytes;
        uint8_t* kc = (uint8_t*) e.d_kcache + (size_t) il * layer_kv;
        uint8_t* vc = (uint8_t*) e.d_vcache + (size_t) il * layer_kv;
        m5::k::kv_store(e.kv_type, kk, vv, kc, vc, pos0, n, hp.n_head_kv, hp.n_head_dim, e.stream);
        m5::k::attn(e.kv_type, q, ao, kc, vc, pos0, n, hp.n_head, hp.n_head_kv, hp.n_head_dim, e.d_partial, e.stream);
        dump(dbg, "attn_out", il, ao, (size_t) n * QD, s);
        m5::k::sigmul(ao, ga, (size_t) n * QD, e.stream);
        dump(dbg, "attn_gated", il, ao, (size_t) n * QD, s);
        mm(ly.attn_out, ao, o, QD, E, n, e);
        dump(dbg, "attn_o", il, o, (size_t) n * E, s);

        ik2::k::add(x, o, (size_t) n * E, ffn_inp, s);
        dump(dbg, "ffn_inp", il, ffn_inp, (size_t) n * E, s);
        ik2::k::rms(ffn_inp, (const float*) ly.ffn_norm.dev, n, E, hp.norm_eps, h, s);
        dump(dbg, "ffn_norm", il, h, (size_t) n * E, s);

        if (il < hp.n_dense_lead) {
            const int F = hp.n_ff;
            mm(ly.ffn_gate, h, gu, E, F, n, e);
            mm(ly.ffn_up, h, gg, E, F, n, e);
            m5::k::swiglu(gu, gg, gu, (size_t) n * F, e.stream);
            mm(ly.ffn_down, gu, ffn, F, E, n, e);
        } else {
            const int FE = hp.n_ff_exp;
            m5::k::router((const float*) ly.gate_inp.dev, h, router_logits, n, hp.n_expert, E, e.stream);
            ik2::k::route(router_logits, (const float*) ly.exp_b.dev, n, hp.n_expert, k,
                          hp.expert_scale, top, wsel, s);

            const size_t gb = (size_t) FE * row_bytes(ly.gate_exps.type, E);
            const size_t db = (size_t) E * row_bytes(ly.down_exps.type, FE);
            if (n == 1 && !force_mmvq) {
                // Decode: each of the k slots holds this one token, so the expert ids are read on the device and the
                // three projections are three launches, not 3k.
                maya::kernels::native_quantize_q8_1(h, e.d_q8b, E, 1, e.stream);
                m5::k::moe_gemv_q8(ly.gate_exps.type, ly.gate_exps.dev, gb, top, e.d_q8b, 0, ag, E, FE, k, e.stream);
                m5::k::moe_gemv_q8(ly.up_exps.type, ly.up_exps.dev, gb, top, e.d_q8b, 0, bg, E, FE, k, e.stream);
                m5::k::swiglu(ag, bg, ag, (size_t) k * FE, e.stream);
                for (int c = 0; c < k; c += 8) {   // native_mmvq's quantizer takes at most 8 columns a call
                    const int nc = std::min(8, k - c);
                    maya::kernels::native_quantize_q8_1(ag + (size_t) c * FE,
                                                        (char*) e.d_q8b + (size_t) c * (size_t) (FE / 32) * 36, FE,
                                                        nc, e.stream);
                }
                m5::k::moe_gemv_q8(ly.down_exps.type, ly.down_exps.dev, db, top, e.d_q8b, (size_t) FE / 32, dg, FE, E, k,
                                   e.stream);
            } else {
            const int total = n * k;
            m5::k::moe_lists(top, n, hp.n_expert, k, counts, row, e.stream);   // row: arrival ordinal for now
            m5::k::moe_prefix(hp.n_expert, counts, slot, e.stream);
            cudaMemcpyAsync(h_slot, slot, sizeof(int) * (size_t) (hp.n_expert + 1), cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            const int n_assign = h_slot[hp.n_expert];
            if (n_assign != total) {
                std::fprintf(stderr, "m5: routing assigned %d of %d slots\n", n_assign, total);
                return false;
            }
            m5::k::moe_place(top, row, slot, total, k, row, tok, e.stream);
            m5::k::moe_gather(h, tok, xg, total, E, e.stream);

            for (int ex = 0; ex < hp.n_expert; ++ex) {
                const int cnt = h_slot[ex + 1] - h_slot[ex];
                if (cnt <= 0) continue;
                const char* gw = (const char*) ly.gate_exps.dev + (size_t) ex * gb;
                const char* uw = (const char*) ly.up_exps.dev + (size_t) ex * gb;
                const char* dw = (const char*) ly.down_exps.dev + (size_t) ex * db;
                const int base = h_slot[ex];
                for (int r = 0; r < cnt; r += 8) {
                    const int nc = std::min(8, cnt - r);
                    const float* xr = xg + (size_t) (base + r) * E;
                    float* ar = ag + (size_t) (base + r) * FE;
                    float* br = bg + (size_t) (base + r) * FE;
                    mm_raw(ly.gate_exps.type, gw, xr, ar, E, FE, nc, e);
                    mm_raw(ly.up_exps.type, uw, xr, br, E, FE, nc, e);
                    m5::k::swiglu(ar, br, ar, (size_t) nc * FE, e.stream);
                    mm_raw(ly.down_exps.type, dw, ar, dg + (size_t) (base + r) * E, FE, E, nc, e);
                }
            }
            }
            m5::k::moe_combine(dg, n == 1 ? (const int*) e.d_rowid : row, wsel, ffn, n, k, E, e.stream);

            // shared expert, added on top of the routed sum
            mm(ly.gate_shexp, h, gu, E, FE, n, e);
            mm(ly.up_shexp, h, gg, E, FE, n, e);
            m5::k::swiglu(gu, gg, gu, (size_t) n * FE, e.stream);
            mm(ly.down_shexp, gu, o, FE, E, n, e);
            ik2::k::add(ffn, o, (size_t) n * E, ffn, s);
        }
        dump(dbg, "ffn_out", il, ffn, (size_t) n * E, s);
        ik2::k::add(ffn_inp, ffn, (size_t) n * E, x, s);
        dump(dbg, "x", il, x, (size_t) n * E, s);
    }

    // head, for the last position of the batch only
    const float* last = x + (size_t) (n - 1) * E;
    dump(dbg, "lout", hp.n_layer, x, (size_t) n * E, s);
    ik2::k::rms(last, (const float*) m.out_norm.dev, 1, E, hp.norm_eps, xn, s);
    dump(dbg, "result_norm", hp.n_layer, xn, (size_t) E, s);
    mm(m.output, xn, head_logits, E, hp.n_vocab, 1, e);
    cudaMemcpyAsync(e.h_logits, head_logits, sizeof(float) * (size_t) hp.n_vocab, cudaMemcpyDeviceToHost, s);
    const cudaError_t ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) {
        std::fprintf(stderr, "m5: forward failed: %s\n", cudaGetErrorString(ce));
        return false;
    }
    return true;
}

}  // namespace

bool engine_init(const Model& m, int ctx, int kv_type, int batch_max, int dev, Engine& e, std::string& err) {
    if (ctx <= 0) ctx = 8192;
    if (ctx > m.hp.n_ctx_train && m.hp.n_ctx_train > 0) {
        err = "context " + std::to_string(ctx) + " exceeds the model's trained context " +
              std::to_string(m.hp.n_ctx_train);
        return false;
    }
    if (batch_max < 8) batch_max = 8;
    if (batch_max > ctx) batch_max = ctx;
    cudaSetDevice(dev);
    cudaError_t ce = cudaStreamCreate(reinterpret_cast<cudaStream_t*>(&e.stream));
    if (ce != cudaSuccess) {
        err = std::string("cudaStreamCreate: ") + cudaGetErrorString(ce);
        return false;
    }
    e.m = &m;
    e.ctx = ctx;
    e.kv_type = kv_type;
    e.pos = 0;
    e.dev = dev;
    e.batch_max = batch_max;

    const Hparams& hp = m.hp;
    const int E = hp.n_embd;
    const int nq = std::max(hp.n_head * hp.n_head_dim, hp.n_head_kv * hp.n_head_dim);
    const int FMAX = std::max(hp.n_ff, hp.n_ff_exp);
    const int k = hp.n_expert_used;
    const size_t B = (size_t) batch_max;

    alloc(&e.d_ids, B * 4, "ids");
    alloc(&e.d_x, B * E * 4, "x");
    alloc(&e.d_xn, B * E * 4, "xn");
    alloc(&e.d_q, B * nq * 4, "q");
    alloc(&e.d_k, B * hp.n_head_kv * hp.n_head_dim * 4, "k");
    alloc(&e.d_v, B * hp.n_head_kv * hp.n_head_dim * 4, "v");
    alloc(&e.d_gate_a, B * nq * 4, "attn gate");
    alloc(&e.d_attn, B * nq * 4, "attn out");
    alloc(&e.d_o, B * E * 4, "o");
    alloc(&e.d_ffn_inp, B * E * 4, "ffn_inp");
    alloc(&e.d_h, B * E * 4, "h");
    alloc(&e.d_gu, B * FMAX * 4, "gu");
    alloc(&e.d_gate, B * FMAX * 4, "gate");
    alloc(&e.d_ffn, B * E * 4, "ffn");
    alloc(&e.d_logits, (size_t) B * hp.n_expert * 4 + (size_t) hp.n_vocab * 4, "logits");   // router + head
    alloc(&e.d_top, B * k * 4, "top");
    alloc(&e.d_w, B * k * 4, "w");
    alloc(&e.d_counts, (hp.n_expert + 1) * 4, "counts");
    alloc(&e.d_inv, B * k * 4, "row");
    alloc(&e.d_tok, B * k * 4, "tok");
    alloc(&e.d_rowid, (size_t) k * 4, "rowid");
    m5::k::row_ids((int*) e.d_rowid, k, e.stream);
    alloc(&e.d_slot, (size_t) (hp.n_expert + 1) * 4, "slot");
    alloc(&e.d_xg, B * k * E * 4, "xg");
    alloc(&e.d_ag, (size_t) B * k * hp.n_ff_exp * 4, "ag");
    alloc(&e.d_bg, (size_t) B * k * hp.n_ff_exp * 4, "bg");
    alloc(&e.d_dg, B * k * E * 4, "dg");

    e.q8_bytes = maya::kernels::native_q8_1_bytes(std::max(E, hp.n_ff), 8);
    alloc(&e.d_partial, size_t(256) * hp.n_head * (hp.n_head_dim + 2) * sizeof(float), "split KV");
    alloc(&e.d_q8, e.q8_bytes, "q8_1 scratch");
    // k columns of Q8_1 (the quantizer takes 8 at a time, so the size is spelled out rather than asked for)
    alloc(&e.d_q8b, (size_t) k * (size_t) (std::max(E, hp.n_ff_exp) / 32) * 36, "q8_1 decode");

    e.kv_row_bytes = kv_type == KV_F32 ? (size_t) hp.n_head_dim * 4
                    : kv_type == KV_F16 ? (size_t) hp.n_head_dim * 2
                                        : (size_t) hp.n_head_dim / 32 * 34;
    const size_t kv_layer = (size_t) ctx * hp.n_head_kv * e.kv_row_bytes;
    alloc(&e.d_kcache, kv_layer * (size_t) hp.n_layer, "kv K");
    alloc(&e.d_vcache, kv_layer * (size_t) hp.n_layer, "kv V");

    e.h_counts = (int*) malloc(sizeof(int) * (size_t) (hp.n_expert + 1));
    e.h_logits = (float*) malloc(sizeof(float) * (size_t) hp.n_vocab);
    if (!e.h_counts || !e.h_logits) {
        err = "host allocation failed";
        return false;
    }

#ifdef DEBUG_DUMP
    std::fprintf(stderr, "m5: engine ctx %d kv %d batch %d\n", ctx, kv_type, batch_max);
#endif
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::fprintf(stderr, "m5: engine ready, ctx %d kv %s, batch %d, VRAM %.2f GiB free of %.2f GiB\n", ctx,
                 kv_type == KV_F32 ? "f32" : kv_type == KV_F16 ? "f16" : "q8", batch_max,
                 (double) free_b / (1 << 30), (double) total_b / (1 << 30));
    return true;
}

void engine_free(Engine& e) {
    for (void** p : {&e.d_ids, &e.d_x, &e.d_xn, &e.d_q, &e.d_k, &e.d_v, &e.d_gate_a, &e.d_attn, &e.d_o, &e.d_ffn_inp,
                     &e.d_h, &e.d_gu, &e.d_gate, &e.d_ffn, &e.d_logits, &e.d_top, &e.d_w, &e.d_counts, &e.d_inv,
                     &e.d_tok, &e.d_rowid, &e.d_slot, &e.d_xg, &e.d_ag, &e.d_bg, &e.d_dg, &e.d_q8, &e.d_q8b, &e.d_partial, &e.d_kcache, &e.d_vcache}) {
        if (*p) {
            cudaFree(*p);
            *p = nullptr;
        }
    }
    free(e.h_counts);
    e.h_counts = nullptr;
    free(e.h_logits);
    e.h_logits = nullptr;
    if (e.stream) {
        cudaStreamDestroy(S(e));
        e.stream = nullptr;
    }
}

bool engine_append(Engine& e, const int32_t* tokens, int n) {
    for (int off = 0; off < n; off += e.batch_max) {
        const int nc = std::min(e.batch_max, n - off);
        if (e.pos + nc > e.ctx) {
            std::fprintf(stderr, "m5: context full (%d + %d > %d)\n", e.pos, nc, e.ctx);
            return false;
        }
        if (!run_batch(e, tokens + off, nc)) return false;
        e.pos += nc;
    }
    return true;
}

void engine_reset(Engine& e) { e.pos = 0; }

}  // namespace m5

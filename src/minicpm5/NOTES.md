# maya-minicpm5 — MiniCPM5-15B-A2.5B (architecture `minicpm5_moe`) on Maya's CUDA path

An isolated engine: OpenBMB's published GGUF, loaded and executed natively by this target, with no llama.cpp library
behind it and none of the architecture in Inkling's main loop. Everything here is `src/minicpm5/` plus the
`maya-minicpm5` block at the end of `CMakeLists.txt`.

```
cmake -S . -B build-minicpm5 -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build build-minicpm5 --target maya-minicpm5 -j
```

`MAYA_BUILD_MINICPM5=OFF` leaves the target out. The target is CUDA-only: it needs `ik2_kernels`, Maya's pinned
`native_mmvq` and `iq_kernels` (its i-quant neighbours are linked by the same translation unit), and the two V100s the
rest of the CUDA build is aimed at.

## The process

`maya-minicpm5 --model PATH --ctx-size N [--kv f16|q8|f32] [--batch N] [--device I]`

* stdout `READY\n` when the weights are resident and the KV cache exists; stderr everything else.
* stdin, one line at a time: space-separated decimal token ids. Each line appends to the KV cache and emits exactly
  `n_vocab` = 130560 little-endian float32 logits of the **last** appended position, flushed.
* `RESET` empties the cache silently (positions restart at 0); EOF exits. Blank lines are ignored.
* Sampling is the caller's: the engine emits logits, never tokens.
* A line longer than `--batch` is prefilled in chunks of `--batch` (default 256) inside one `engine_append` call, so a
  prompt of any length up to the context is one line.

## Loader (`m5_gguf.cpp`)

GGUF v3 header parse from an mmap of the whole file, then per-tensor validation before each upload: rank and shape
against the hyper-parameters, storage type against what the kernels read (`Q8_0`, `Q4_K`, `Q6_K`, `F32`, `F16`,
`BF16`), and `offset + bytes` against the file size — a truncated download fails at load with
`tensor data past the end of the file` instead of running on the tensors that made it. `general.architecture` must be
`minicpm5_moe`; the equal key/value head width, one shared expert and sigmoid gating this build implements are checked
rather than assumed. All 418 tensors go to the one GPU; 14.87 GiB for Q8_0 in ~4 s off a warm page cache.

## Graph (`m5_forward.cu`)

Per block, exactly the reference graph (`src/models/minicpm5-moe.cpp` at b12847):

```
x ─► RMSNorm(attn_norm) ─► q,k,v,g = W·xn
                          q,k ─► split-half RoPE, base 5e6, positions [pos0, pos0+n)
                          KV append, causal GQA (32 q heads / 2 kv heads, group 16)
                          a = softmax(q·kᵀ/√128)·v ;  a *= sigmoid(g)  ;  o = Wo·a
x = x + o
h = RMSNorm(ffn_norm)(x)
    block 0:   SwiGLU dense, width 8192
    blocks 1+: 16 of 160 experts (SwiGLU, width 512) + one shared expert, summed
x = x + ffn
logits = output · RMSNorm(output_norm)(x)      (last position only)
```

Expert selection is ik2's `route`: sigmoid of the router logits plus `exp_probs_b`, top-16 by that biased score, the
*unbiased* sigmoid values normalised over the sum (clamped as llama.cpp does) and scaled by 3.66. Steps 2 and 3 of the
path (the router input is the normed FFN input, the gate consumes the normed attention input) match the reference
line for line.

Matmuls are `native_mmvq` — llama.cpp's MMVQ arithmetic through a Q8_1 activation, fp32 out, up to 8 columns a call.
Norms and residual adds are `ik2::k::rms` / `ik2::k::add`, the router `ik2::k::route`. New in `m5_kernels.cu`: the
embedding row gather, the fp32 router matvec, RoPE, the KV store/attention for three cache types, the attention gate,
SwiGLU, and the MoE gather/scatter plus a grouped expert GEMV.

Two MoE paths:

* **prefill** (`n > 1`): ik2's route → per-expert CSR lists (device atomics + prefix sum, one host copy of the 161
  counts) → gather → one MMVQ call per expert per 8-token chunk → scatter-add with the routing weights. The weights
  are read once per expert per chunk.
* **decode** (`n == 1`): the expert ids stay on the device. `moe_gemv_q8` reads `top[slot]`, picks the expert's slab
  and does the same int8 Q8_1 dots MMVQ does (blockIdx.y = slot), so 3 launches a layer instead of 3·16. Its gate
  projection is bit-identical to the prefill's MMVQ call (measured: max |Δ| = 0.0 at layer 1 for both quants);
  `M5_DECODE_MMVQ=1` routes a one-token line through the old per-expert MMVQ calls instead.

KV cache: `[layer][position][kv head][128]`, one allocation per K and one for V, f16 by default (`--kv q8`: 4 Q8_0
blocks a head vector; `--kv f32`). At 8192 context and f16 that is 117 MiB.

Dev aids: `M5_DUMP=<prefix>` writes fp32 per-layer tensors beside a reference's dumps; nothing else reads it.

## Verified (both quants, GPU 0 of the .5 host, V100-32GB)

Against an isolated llama.cpp b12847 build (`ref/logits_ref`, same protocol) on the same tokens, teacher-forced so one
disagreement cannot hide the next:

| | Q8_0 | Q4_K_M |
|---|---|---|
| 86-token prompt, greedy top-1 agreement | 8/8 | 8/8 |
| 6-token prompt, 12 steps | 12/12 | — |
| worst &#124;Δlogit&#124; over the sequence | 1.61 | 0.98 |
| worst &#124;Δlogprob&#124; | 1.92 | 1.22 |
| top-1 probability, step 0 | 0.162 vs 0.150 | 0.270 vs 0.217 |

For scale: llama.cpp's **own** GPU and CPU paths differ by max &#124;Δlogit&#124; 0.54 and max &#124;Δlogprob&#124; 0.59
on the same prompt, and disagree on top-1 at a near-tie (0.241 vs 0.232). The engine's distance from the reference is
the same order as the reference's distance from itself.

Layer-level: layer 0 `attn_norm` matches the reference's dump exactly; q/k after RoPE and the attention-gate
projection agree to 1e-4 (the Q8_1 activation), attention output and the FFN to 5e-4 at layer 0, and the two agree to
~1e-3 relative per layer, accumulating to 0.07 rms (Q8_0) / 0.12 (Q4_K_M) on the last hidden state over 6 tokens.
The first divergence found this way was an unreduced cross-lane dot in the attention kernel, then a per-slot input row
missing from the down projection — both gone.

Consistency and protocol: prefill (one 1000-token line) and token-by-token decode agree on top-1 at every tested
length (86, 1000 tokens) with max &#124;Δlogit&#124; 0.94 (Q8_0) / 0.78 (Q4_K_M) — the two MoE paths' arithmetic differ
only in accumulation order; with `M5_DECODE_MMVQ=1` the difference is exactly 0.000000. `RESET` returns to position 0
and reproduces identical logits. A truncated file is refused at load. `--kv q8` and `--kv f32` both reproduce the f16
top-1.

Text: an 86-token question about the Michelson–Morley experiment, 64 greedy tokens from the engine alone, detokenised:

> [Answer] The Michelson-Morley experiment was important because it provided strong evidence against the existence of
> the luminiferous aether, the medium that was thought to be necessary for the propagation of light. The experiment
> attempted to detect the Earth's motion through the aether by measuring the speed of light in different …

## Measured on one V100-32GB (GPU 0, `--ctx-size 4096`)

| | mine | llama.cpp b12847 (llama-bench, same GPU) |
|---|---|---|
| Q8_0 decode, short context | 83.3 tok/s | 135.4 tok/s |
| Q8_0 prefill 1000 tokens | 351 tok/s (2.85 s) | 3389 tok/s (pp1024) |
| Q8_0 decode at ~1020 context | 27.0 tok/s | — |
| Q4_K_M prefill 1000 / decode at 1020 | 311 tok/s / 27.6 tok/s | — |
| Q4_K_M decode, short context | 88.3 tok/s | — |

Decode was 51.5 tok/s before the grouped expert GEMV (the expert FFN was 54 % of a token and launch-bound: 16 experts
× 3 matvecs a layer); the 3-launch version took it to 83 tok/s (88 for Q4_K_M). At 1 K context attention dominates and is the weak spot.

## Remaining work

1. **Prefill throughput**: MMVQ in 8-column chunks is ~10× off llama.cpp's MMQ tensor-core GEMM. A quantized expert
   GEMM (int8 mma over the gathered rows, `mul_mat_id`-shaped) is the single biggest win and is what makes the
   prefill-vs-decode spread disappear too.
2. **Attention at long context**: one warp a (token, head) with the key range walked serially. A split-K
   (flash-decoding) kernel with a combine pass, and reading the KV cache in half2/float4 rather than scalar halves,
   should recover most of the 1 K-context decode. Group-16 GQA also re-reads each KV head 16 times from L2 — a shared
   per-head tile would help.
3. **CUDA graphs**: the decode step is now a static sequence with device-side expert ids, so it is capturable once the
   position counter lives on the device (rope/KV/attention take `pos0` as a kernel argument today) and the head's
   D2H copy lands in pinned memory. Worth ~3 ms a token at short context (≈2.8 k launches).
4. **Context**: 8192 verified end-to-end (and 1000-token positions); the 524,288-token trained context is untested —
   f16 KV at 128 K is ~1.9 GiB, Q8_0 weights plus cache ~17 GiB, so it should fit, but only a full-depth run can say.
5. **Q4_K/Q6_K nuances**: the decode GEMV's `sum_x` term is `Σ q·d` rather than the Q8_1 block's stored float sum
   that MMVQ's Q4_K path uses; it agreed bit-for-bit on the tested layers but is not the same expression.

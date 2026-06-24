> # ⚠️ SUPERSEDED — use the current 2-Spark recipe
> This was an earlier 2-Spark build (160K context, 89.9 quality). The current, hardened 2-Spark recipe — **1M context, 97.8 quality** — is here:
> ## 👉 https://github.com/tonyd2wild/MiMo-V2.5-TP2-1M-NVFP4-KV-2xDGX-Spark

---

# MiMo V2.5 (NVFP4) on 2x DGX Spark, TP=2 — the tuned recipe

Running **Xiaomi MiMo V2.5** (310B MoE / ~15B active, natively omnimodal, 1M-context-class) as a fast, tool-calling daily driver on **two NVIDIA DGX Spark (GB10)** boxes over RoCE, with vLLM tensor-parallel=2.

This is the dialed-in config after a full tuning pass: **~32-33 tok/s single-stream, Quality 89.9/100 on a 69-scenario tool-calling eval, at the full 160K context, with multimodal + tool-calling working clean.** Built on the community NVFP4 work (credits at the bottom), then pushed further.

> TL;DR of the win: NVFP4 experts + MXFP8 dense, TP=2 over RoCE, MTP=2 speculative decode, **CUDA graphs ON (non-eager)**, fp8 KV cache, at 160K context.

---

## Hardware

- 2x NVIDIA DGX Spark (GB10, SM 12.1 / sm_121a, 128 GB unified memory each, ~118-121 GB usable)
- ConnectX-7 RoCE link between the two nodes (200G-class; we run a static /24 over the mesh)
- Head node (Bluey) + 1 worker (Reddie). Serves an OpenAI-compatible endpoint on the head, port 8000.

## Model

- **`lukealonso/MiMo-V2.5-NVFP4`** (~184 GB). NVFP4 experts + MXFP8 dense + the Omni (vision/audio) tower, ~92 GB resident per rank at TP=2.
- Use **this** repo, not `shadowlilac/MiMo-V2.5-NVFP4` (that one gave poor MTP acceptance, 15-31%, vs lukealonso's 46-87%).
- Gated model only in the sense of a normal HF license accept; pull with your HF token.

## Build

Stock vLLM does not support MiMo V2.5 on GB10. Use the **eugr/spark-vllm-docker** recipe (PR #251, "Add MiMo V2.5 NVFP4 DGX Spark recipe and mod fixes") which packages the working image plus the loader fixes.

Image used here: `vllm-node-mimo-v25-nvfp4` with

```
vLLM        0.21.1rc1.dev85+gd87ee1893
FlashInfer  0.6.13
transformers 5.12.1
torch       2.11.0+cu130
Ray         2.55.1
```

> Pin the vLLM version. The build script will happily try to auto-update to vLLM 0.23.x, which breaks this recipe. Keep it on the 0.21.1rc1 line.

### Source patches that make MiMo V2.5 run on sm_121 (all bundled in PR #251 + our adds)

1. **Triton DiffKV attention** (vLLM **PR #41797**, merged upstream). Stock MiMo-V2 forces FlashAttention-DiffKV which asserts FA3 for attention sinks. GB10 only has FA2, so first inference crashes. Run `--attention-backend triton_attn_diffkv`.
2. **MXFP8 dense dispatch fix.** MiMo is mixed quant (NVFP4 experts + MXFP8 dense). The `modelopt_mixed` path did not route dense layers through the MXFP8 kernels, producing garbage logits. Patch routes them; also do not reciprocal-invert `weight_scale_inv` for this checkpoint; add a parameter-aware loader for the deinterleaved QKV; remap quant metadata to the MTP/Omni modules.
3. **Disable the DiffKV quantized-KV guard.** `TRITON_ATTN_DIFFKV` raises `NotImplementedError` on any quantized `kv_cache_dtype`, but the store kernel already handles dtype + scales. Disable the guard to run `--kv-cache-dtype fp8_e4m3` (roughly doubles the KV pool).
4. **Prometheus instrumentator route fix.** `prometheus_fastapi_instrumentator` routing.py assumes every route has `.path`; FastAPI exposes `_IncludedRouter` without it, which 500s `/v1/models` and chat. Patch the helper to skip routes without `.path`.
5. **Per-node NCCL HCA keep.** A `ray-keep-node-nccl-hca` mod plus launcher support for `NODE_IB_IF_MAP` so vLLM Ray does not copy the head's `NCCL_IB_HCA` over the worker's (the two nodes face each other on asymmetric RoCE ports). See RoCE section.
6. Reasoning/tool hardening (a3refaat): prefill `<think>` for assistant turns, suppress synthetic empty reasoning blocks, thinking-token budget + repetition penalty, harden streaming deltas. Result: clean tool-calls, zero think-tag leak.

## Serve config (the tuned winner)

```
model:                lukealonso/MiMo-V2.5-NVFP4
served-model-name:    MiMo-V2.5-NVFP4
tensor-parallel-size: 2
distributed-executor-backend: ray
quant path:           NVFP4 experts + MXFP8 dense (FlashInfer-CUTLASS)
attention-backend:    triton_attn_diffkv
kv-cache-dtype:       fp8_e4m3
speculative-config:   {"method":"mtp","num_speculative_tokens":2}   # MTP=2 is THE lever
CUDA graphs:          ON  (do NOT pass --enforce-eager)             # the speed win, see Tuning
max-model-len:        163840    (160K)
gpu-memory-utilization: 0.89    (0.90 trips the GB10 startup guard)
load-format:          instanttensor
hf-overrides:         {"architectures":["MiMoV2OmniForCausalLM"]}
limit-mm-per-prompt:  {"image":4,"video":1,"audio":1}
parsers:              --reasoning-parser mimo --tool-call-parser mimo --enable-auto-tool-choice
```

Environment:

```
TORCH_CUDA_ARCH_LIST=12.1a
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VLLM_NVFP4_GEMM_BACKEND=flashinfer-cutlass
VLLM_USE_FLASHINFER_MOE_FP4=1
VLLM_FLASHINFER_MOE_BACKEND=throughput      # default throughput backend won; the MoE-latency + NVFP4-trtllm backends were slower
NCCL_NTHREADS=32                            # NCCL wants a multiple of 32; 8 logs invalid
VLLM_USE_RAY_V2_EXECUTOR_BACKEND=0          # each "1" costs ~12 GiB on node 2 then freezes
VLLM_USE_RAY_COMPILED_DAG_OVERLAP_COMM=0
NCCL_CUMEM_ENABLE=0
NCCL_NVLS_ENABLE=0
```

## RoCE / NCCL across the two nodes (the tricky part)

On a switchless 2-node Spark mesh the two nodes face each other on **asymmetric** HCA ports, and NCCL's 4-HCA auto-detect will poison `ncclCommInitRank` ("unhandled system error", not an OOM). The fix is a **per-node HCA map** so each node uses the port that actually faces its neighbor:

```
NODE_IB_IF_MAP="10.0.0.6=rocep1s0f1,10.0.0.9=rocep1s0f0"   # Bluey uses f1, Reddie uses f0
NCCL_IB_ADDR_RANGE=192.168.100.0/24
NCCL_IB_GID_INDEX=3
```

plus the `ray-keep-node-nccl-hca` mod so Ray does not clobber the worker's `NCCL_IB_HCA` with the head's. Verify with `NCCL_DEBUG=INFO` that it logs "Connected all rings/trees over NET/IB".

## Tuning results (how we got from "it loads" to the winner)

Single number that mattered: **going non-eager (CUDA graphs ON) was the only lever that improved both speed and quality** on the full eval. The community recipe ran `--enforce-eager` on the assumption that CUDA graphs would blow the KV budget at 160K. On this setup that is not true: CUDA graphs run fine at the full 160K and are faster.

| Config | Single-stream | Notes |
|---|---|---|
| Phase 1 base (enforce-eager, MTP=2) | ~29.3 t/s | first clean serve |
| + NCCL_NTHREADS=32 | ~30.7 t/s | small NCCL win |
| **+ non-eager (CUDA graphs ON)** | **~32-33 t/s** | **the winner** |
| MTP=3 | 28.5 t/s | slower; pos-2 acceptance collapses to ~17% |
| MTP=1 | 29.3 t/s | higher acceptance (75%) but slower; MTP=2 wins |
| MoE-latency backend | 31.4 t/s | slower than default throughput |
| NVFP4 flashinfer-trtllm backend | 31.3 t/s | did not move the mixed-MXFP8 path |
| short-context shape | 32.0 t/s | rejected, not worth losing the 160K |

**Full 69-scenario tool-calling eval of the winner:** Quality 89.9 / 100, 60 pass / 4 partial / 5 fail (124/138), decode 38.3 tok/s, effective 37.0 tok/s. Multimodal (image/video/audio in) and tool-calling both clean.

## Gotchas

- **Pin vLLM** to the 0.21.1rc1 line (the build tries to auto-update to 0.23.x and breaks).
- **GMU ceiling 0.89.** 0.90 trips the GB10 startup guard.
- **`drop_caches` on both nodes before launch** (the ~92 GB/rank load thrashes page cache otherwise).
- First start after a physical reboot can stall on `_load_w2`; a second stop + remove + start clears it.
- Stop the `earlyoom` daemon if present (it can kill the load mid-weight-load).
- Serve the absolute snapshot path for the Omni tower, and keep the `audio_tokenizer.` weights.
- Driver note: 595.71.05 gives a ~233K KV pool; the older 595.58.03 gives ~368K (same throughput). We serve at 160K to leave headroom.

## Context and scaling notes

- 160K is the served context here; the KV pool tops out around 233K-262K on 2 Sparks with fp8 KV. **1M context is the model's spec / a cloud number; it is not reachable on 2 Sparks** (needs 3+ nodes).
- **TP=3 across 3 Sparks:** MiMo's 64 attention heads / 4 KV heads are not divisible by 3 and this build uses exact-divisibility QKV sharding, so native TP=3 will not start. It is achievable with virtual-head padding (pad to 96 heads / 6 KV), the same trick used for MiniMax-M3 TP=3, but TP=3 single-stream does not get faster (it is bandwidth/compute bound); the payoff there is context + concurrency, not single-stream speed.

## Credits

- `lukealonso/MiMo-V2.5-NVFP4` (the quant)
- **eugr/spark-vllm-docker PR #251** (a3refaat) for the dual-Spark NVFP4 recipe + loader mods
- vLLM **PR #41797** (Triton DiffKV for SM 12.1) and **PR #41905** (MiMo 2.5 MTP > 1 token)
- The NVIDIA Developer Forums DGX Spark threads (renek's 31 t/s daily-driver config, a3refaat's recipe/benchmarks)
- Xiaomi MiMo team for the model

This recipe is published as a reference for the DGX Spark community. Numbers are from our 2-node setup; your mileage will vary with firmware, driver, and cabling.

# DreamZero-AgiBot on SM90 (H100)

DreamZero (`GEAR-Dreams/DreamZero-AgiBot`) is a 14B-class joint
video+action world-action model: a causal Wan2.1-I2V DiT (dim 5120, FFN
13824, 40 layers, 40 heads x 128) with an action/state register, run
autoregressively in 2-latent-frame chunks. One `infer()` prefills the
new observation frames into a per-layer KV cache, then denoises a
2-frame 352x640 video latent window and a 48-step action chunk together
on the 16-step UniPC flow schedule (8 DiT forwards, CFG 5.0 on video),
and returns the (48, 32) normalized AgiBot action chunk.

This binding is BF16 pointer-pipeline inference on Hopper: per-layer
GEMMs through `bf16_nt_bias` (cuBLASLt TN, fp32 accumulate), the three
attention sites through cuDNN's Hopper-native SDPA (vendored FA2 BF16
hdim128 fallback), fused
adaLN / gate-residual / GELU elementwise kernels, a vectorized Triton
RoPE apply (bit-exact with the prebuilt fused kernel), and sixteen
captured CUDA graphs — 8 denoise (4 AR cache positions x 2 CFG
branches) + 8 prefill (4 static prefill shapes x 2 branches). Text
encoding (umT5-xxl), CLIP image encode, the Wan2.1 VAE encode, the eval
transform chain and the UniPC scheduler stay on the upstream DreamZero
modules (Apache-2.0); the DiT denoising loop does not.

## Licensing gate (hard)

This port loads ONLY the Apache-2.0 `GEAR-Dreams/DreamZero-AgiBot`
checkpoint. The DROID checkpoint is **CC-BY-NC-4.0 (non-commercial)**
and is refused: `_validate_checkpoint` runs before any weight is read
and requires the metadata to contain exactly the `agibot` embodiment
(3 cameras: top_head / hand_left / hand_right) and the config to match
the AgiBot deploy contract. DROID, mixed co-training and any
config-drift checkpoint raise `ValueError`. No differently licensed
checkpoint is silently substituted. The benchmark materializes the Wan
component init files from the same AgiBot shards, so the whole path is
Apache-2.0 and offline (no Wan-AI download).

## What is refused, and what is not validated

* `(dreamzero, torch, rtx_sm90)` is the only routed combination; every
  other hardware raises in `resolve_pipeline_class`. The frontend also
  hard-checks compute capability (9, 0) at construction.
* The config gate hard-asserts the AgiBot deploy contract: action_dim
  32, action_horizon 48, max_state_dim 64, num_frames 33,
  num_frame_per_block 2, and the DiT kwargs (dim 5120 / ffn 13824 /
  40 layers / 40 heads / in 36 / out 16 / frame_seqlen 880 / i2v /
  max_chunk_size 4 / num_action_per_block 48 / num_state_per_block 1).
  Drift raises `ValueError`.
* Not validated: other resolutions/frame counts, other checkpoints of
  the family (DROID is refused outright), the dynamic DiT-step cache
  schedule, task-success rates on AgiBot. The parity readings below use
  seeded synthetic camera frames; they prove numerical equivalence of
  the graph, not policy quality.

## Build

```bash
git clone --depth 1 --branch v4.4.2 https://github.com/NVIDIA/cutlass.git third_party/cutlass
cmake -S . -B build -DGPU_ARCH=90 -DCMAKE_BUILD_TYPE=Release \
      -DFA2_HDIMS='128' -DFA2_DTYPES='bf16' -G Ninja
cmake --build build -j
```

The DreamZero package (Apache-2.0, `dreamzero0/dreamzero`) must be
importable: `pip install -e <checkout>` or point
`FLASH_RT_DREAMZERO_ROOT` (or `DREAMZERO_ROOT`) at the checkout root
(the directory containing `groot`). Its inference dependencies
(transformers, diffusers, einops, sentencepiece, omegaconf, hydra-core,
safetensors, tianshou, ...) are listed in its `pyproject.toml`. The
umT5-xxl tokenizer files (`google/umt5-xxl`, Apache-2.0) must be
available locally; pass `tokenizer_dir`.

## Use

Construct DreamZero through the pipeline resolver below.
`load_model(config="dreamzero")` is not wired up yet.

```python
from flash_rt.hardware import resolve_pipeline_class

cls = resolve_pipeline_class("dreamzero", "torch", "rtx_sm90")
fe = cls("<ckpt>/DreamZero-AgiBot", tokenizer_dir="/path/to/umt5-xxl")
out = fe.infer({
    "video.top_head": head_frames,        # (T, 480, 640, 3) uint8
    "video.hand_left": left_frames,
    "video.hand_right": right_frames,
    "state.left_arm_joint_position": la,  # (1, 7) float32
    "state.right_arm_joint_position": ra, # (1, 7)
    "state.left_effector_position": le,   # (1, 1)
    "state.right_effector_position": re,  # (1, 1)
    "state.head_position": head,          # (1, 2)
    "state.waist_pitch": wp,              # (1, 1)
    "state.waist_lift": wl,               # (1, 1)
    "language": "pick up the object",
})
actions = out["actions"]                  # (48, 32) normalized action chunk
```

`infer(seed=...)` overrides the noise seed (default 1140);
`use_cuda_graph=False` runs the identical pointer pipeline eagerly.
`calibrate(observation)` warms the kernels and captures ALL graphs by
walking one full AR cycle (4 infers, start frames 1/3/5/7). Denoise
graphs are keyed by AR cache position (880/2640/4400/6160 rows),
prefill graphs by (vid_rows, cache_rows) — (880, 0), (1760, 880),
(1760, 2640), (1760, 4400) — both captured lazily on first use if not
calibrated. Prefill replays write the KV cache exactly like the eager
path; the cache offset advances identically.
The frontend carries AR state across calls (start frame, KV cache,
CLIP features, first-frame latents) exactly like the upstream policy
head; a language change, a 1-frame window, or reaching local_attn_size
9 resets it. Bit-identical conditioning is memoized across calls: umT5
prompt embeddings on exact token equality, and per-branch cross-attn
K/V on source-embedding identity (text K/V survive AR resets; CLIP K/V
re-stage on every reset). A single frontend owns mutable buffers and
does not support concurrent requests.

## What the binding lowers

KV-cache inference runs ONE unmasked self-attention per layer
(`dz_self`): q = [new video 1760, action+state register 49], kv =
[cached observation video K/V (0..6160 rows), new video K/V, register
K/V]. Only video K/V are cached; the register rides the slab tail and
is overwritten by the next prefill; denoised video never enters the
cache. The blockwise-causal masks apply only in training / no-cache
paths. Two I2V cross-attentions (`dz_cross_txt` 512, `dz_cross_img`
257) are summed before the o projection (upstream
`WanI2VCrossAttention`); their K/V are cached per layer per branch by
an eager context forward (4 GEMMs + 2 RMS norms per layer), re-run
only when the source conditioning changes (text: per language; CLIP:
per AR reset).

Attention runs on cuDNN's Hopper-native SDPA by default
(`FLASH_RT_DREAMZERO_ATTN=auto|cudnn|fa2` overrides): the vendored FA2
instantiations are sm80-ISA kernels measuring ~290 TFLOPS at the deploy
shapes, while cuDNN measures 536-545 TFLOPS (~1.8x per op; saved
microbench at the deploy shapes). cuDNN is probed once at construction
and falls back to the vendored FA2 when unavailable. cuDNN sums in a
different order than FA2 (per-op cosine ~0.999995); CUDA-graph replay
stays bit-identical with eager, and the end-to-end deltas vs the
upstream reference remain inside the same tolerance as the FA2 path
(see Readings below).

Video state lives in the head's token layout: `(f h w)` tokens of 64
features in `(ph, pw, c)` order — the exact inverse of upstream
`CausalWanModel.unpatchify`. The Conv3d patch weight is permuted to
`(5120, 144)` so patchify is one `bf16_nt_bias` GEMM over the 36-channel
[x; y] concat (mathematically identical to the upstream Conv3d;
`tests/test_dreamzero_sm90_routing.py` checks it against `F.conv3d` on
CPU). CategorySpecificLinear `bmm` weights fold to `F.linear` layout
(embodiment id forced to 0). GEMM weights are consumed as stored
(`nn.Linear` `(out, in)`); the spec applies no transposes.

Per-step time conditioning (sinusoidal -> MLP -> modulation) is
precomputed eagerly on the spec weights in the upstream op order; only
3 distinct token timesteps exist (video / action / state=action), so
every adaLN / gate runs as three broadcast ranges. The t=0 modulation
used by every prefill and the position-only RoPE tables are cached
bit-identically (built once per distinct shape, then copied). RoPE
apply runs through a vectorized Triton kernel
(`flash_rt/models/dreamzero/_rope_triton.py`, ~2.6 TB/s vs ~1.2 TB/s
for the prebuilt scalar kernel) that reproduces the prebuilt kernel's
fp32 FMA order and FTZ behavior bit-for-bit; it falls back to the
prebuilt kernel when Triton is absent or the call shape differs. The
hot loop is 40 layers x (6 adaLN, 6 gated/plain residuals, 2 RoPE,
3 attention, 8 GEMMs, 1 GELU) plus the head and the action decoder.
CFG combine and the UniPC step run eagerly between graph replays (the
scheduler math is elementwise, so the token layout is carried through
it).

## Readings

Validated on a single idle NVIDIA H100 80GB HBM3 (driver 570.124.06,
torch 2.8.0+cu128, CUDA 12.8), batch 1 at the validated 352x640 /
33-frame contract, seeded synthetic observations, noise seed 1140.

Numerics vs the upstream BF16 reference (cuDNN attention):

| metric | reading |
|---|---|
| final normalized actions | cosine 0.999978, max abs 0.085938, mean abs 0.002051 |
| video velocity (cond/uncond, all 8 DiT steps) | cosine 0.9984-0.99999 |
| input video latents (step 0) | bit-exact (cosine 1.0) |
| final actions, FA2 fallback | cosine 0.999982, max abs 0.042969, mean abs 0.002087 |
| CUDA-graph replay vs eager | bit-identical (max abs 0.0; actions and video latents) |

The pass bar is cosine >= 0.995 on final actions.

Latency, same-session A/B (20 timed calls per mode, full-AR-cycle
warm-up; FA2 baseline vs cuDNN attention):

| mode | FA2 baseline | cuDNN | delta |
|---|---|---|---|
| CUDA graph total ms (median) | 2029.8 | 1841.1 | -9.3% |
| eager total ms (median) | 2086.7 | 1946.5 | -6.7% |

Peak memory 58.28 GiB, unchanged by the attention swap. Focused tests:
147 passed (`tests/test_dreamzero_sm90_routing.py`,
`tests/test_sm90_routing.py`, `tests/test_dreamzero_attn_cudnn.py`).

## Validation

```bash
FLASH_RT_DREAMZERO_ROOT=<dreamzero checkout> \
    python benchmarks/dreamzero_sm90_validate.py \
    --checkpoint <ckpt>/DreamZero-AgiBot \
    --tokenizer <local umt5-xxl dir> --mode all
python -m pytest tests/test_dreamzero_sm90_routing.py tests/test_sm90_routing.py \
    tests/test_dreamzero_attn_cudnn.py -q
```

The routing/spec/attention/launch-order/config-gate tests run without a
GPU or checkpoint; `test_dreamzero_attn_cudnn.py` (cuDNN-vs-FA2 parity,
graph replay bit-exactness, impl override) skips without CUDA; the
benchmark needs an H100 and the checkpoint.

## Attribution

The model architecture, weight layout, deploy preprocessing,
normalization, KV-cache semantics and schedule are adapted from
`dreamzero0/dreamzero` (Apache-2.0); the adapted files carry attribution
headers. The Wan2.1 video DiT derives from Wan-Video/Wan2.1
(Apache-2.0). The AgiBot checkpoint is Apache-2.0; the DROID checkpoint
(CC-BY-NC-4.0) is explicitly refused. See the upstream `LICENSE`/
`NOTICE` for the full attribution chain.
# Qwen4-35B-A3B `sm_89` GPU Decode Compute Optimizations

Work for [Issue #1](https://github.com/marcellobarile/Basalt-RTX40/issues/1): profiling and optimizing the NVIDIA Ada (`sm_89`) GPU decode compute path for `Qwen4-35B-A3B-MXFP8`.

## Hardware and revisions

- **Measured**: 29 December 2026 on Windows, Intel Core i9-13900KF, 64 GB DDR5 RAM, NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM, 56 SMs, 48 MB L2, 504 GB/s GDDR6X, 242 W power limit), CUDA driver 13.5 / runtime 13.0, Release `sm_89`.
- **Baseline (A)**: commit `429f47d60` (`Basalt-RTX40-v0.4.4-mb`, unmodified binary).
- **Candidate (B)**: this commit.
- **Models**:
  - `Qwen4-35B-A3B-MXFP8.basalt` (`--max-context 16384 --expert-profile data/profiles/qwen4exp-40x256.prof --decode-timing`)
  - `Mistral-5-Nano-Preview-MXFP4.basalt` (`--max-context 16384 --expert-profile data/profiles/mistral5-72x512.prof`, regression check)

## Step 0: Baseline GPU stage breakdown

`Engine::solo_leave` in `src/models/qwen4exp/serve/solo.cpp` now emits `ver.profile_report()` when `--profile` is active so solo serve runs print per-stage GPU timings.

Baseline (`struct`, `avg T 7.88`, `24.41 ms/window` GPU verify, `26.33 ms/window` total):

| Stage (40 layers, `struct`) | ms/window | Share |
|---|---:|---:|
| VRAM hits (MXFP8 MoE tiles) | 9.07 | 37.2% |
| HC reads + router (`hc_fused_read_a3b`) | 4.48 | 18.4% |
| Copy + combine (includes CPU-late wait) | 4.25 | 17.4% |
| GDN middle (30 layers) | 3.07 | 12.6% |
| QSA middle (10 layers; `q+q-idx` = 0.44 ms @ 405 GB/s) | 1.68 | 6.9% |
| LM head (`i8p_vhead`) | 0.91 | 3.7% |
| Shared expert + quant (unforked under `--profile`) | 0.84 | 3.4% |

## Summary of changes

All changes are strictly bit-exact against their reference paths (no FP8 MMA or precision changes).

1. **MXFP8 MoE decode tiles (`src/kernels/cuda/expert_tile.cuh`, `src/kernels/cuda/moe_tile.cu`)**
   - Enabled 16-byte `cp.async.cg.shared.global.L2::cache_hint` (`evict_first`) on `sm_89` for MXFP8 when `K % 512 == 0` (`WSZ = 144`, `WP = 9` instead of 17 × 8-byte `cp.async.ca`), plus `L2::cache_hint` on `cp_async8` on `sm_89`.
   - Switched MXFP8 `MxNarrow`, `MxSmall`, `LNarrow`, `LSmall`, and `LSmallGu` to `NS = 2` stages (`SMEM <= 44 KB`) and updated `ensure_smem()` to opt into `cudaSharedmemCarveoutMaxShared` (100 KB SMEM on `sm_89`) whenever `smem > 30 KB` so 2 CTAs/SM remain resident.
   - Microbenchmark (`moe_mxfp8_tile_parity.exe`, 256 experts): `4 rows` `558.2 -> 255.1 us` (`186 -> 407 GB/s`, 2.19x); `8 rows` `1006.1 -> 449.2 us` (`190 -> 426 GB/s`, 2.24x); `16..128 rows` `423..451 GB/s`.

2. **`mid_chain_ada` fixes, `N = 2048` support, and `skip_quant` (`include/basalt/models/qwen4exp/kernels/mid_chain.hpp`, `src/models/qwen4exp/kernels/mid_chain_ada.cu`, `src/models/qwen4exp/decode/verify/lifecycle.cpp`, `src/models/qwen4exp/decode/verify/record_gdn.cpp`, `tests/models/qwen4exp/kernels/mid_chain_parity_ada.inc`)**
   - Fixed three pre-existing bugs: `ab_rows_unrolled<kVerifyMaxT, NJ>` (256 instead of `kMidChainMaxT = 8`, which created a 2,896-byte local stack frame and ~24 KB of spill loads), `mid_chain_ada_enable()` called after `prepare_device()` in `lifecycle.cpp` (leaving `mid_ada_init()` unexecuted), and missing `ra.gate_act = gate_act;` in `record_gdn.cpp`.
   - Templated `k_mid_ada<TQ, TZ, TO, NJ, Z_DTC>` for `n_embd = 2048` (`NJ = 8`, `Z_DTC = true`).
   - Added `MidChainArgs::skip_quant` and enabled `mid_chain_ada` when `read_q8 == true` (skipping redundant phase-0 `q8_1` quantization and its grid barrier when `hc_fused_read_a3b` already wrote `xq`).
   - Microbenchmark (`mid_chain_parity.exe 2`, `2048 Q8_0` cold, 30-layer graph): `T=1` `95.14 -> 91.23 us`, `T=2` `97.08 -> 94.08 us`, `T=4` `99.46 -> 96.94 us`, `T=8` `110.41 -> 101.78 us` (92.2%).

3. **`hc_fused_a3b` `sm_89` scale-copy bounds fix and L2 `evict_first` (`src/models/qwen4exp/kernels/hc_fused_i8.cuh`, `src/models/qwen4exp/kernels/hc_fused_prims.cuh`)**
   - Fixed `hc_up_cp` hardcoding 2 × 16-byte scale copies per slot (32 B), which overlapped adjacent slots and read/wrote 16 B past the end for `LR = 256` (`SU8 = 8` = 16 B); now uses `kSc16 = (SU8 * 2) / 16`.
   - Added `L2::evict_first` hints on `sm_89` `cp.async.cg` weight loads in `cn_issue` and `hc_up_cp` so streaming hyper-connection weights do not evict `l2_ahead`'s prefetched dense projection weights.

### Investigated and not adopted

- **`hc_read_ada` at 2048/256**: Although faster than `hc8_gr` in isolation, replacing `hc_fused_read_a3b` regressed real `struct` decode by `+1.01 ms/window` (`23.03 -> 24.04 ms` verify, `298.5 -> 285.4 tok/s`) because `hc_fused_read_a3b` already uses tensor cores for up projections, writes `q8_1` inline, and overlaps without joining `l2_ahead`. Reverted to keep a single fast path.
- **`qsa_qproj_half` (`qsa_mid.cu`)**: Relies on `sm_90` TMA/mbarrier (`__CUDA_ARCH__ >= 900`, `sms >= 128`), and all 10 QSA layers' `q+q-idx` projections combined are only `0.44 ms/window` at `405 GB/s` (~80% of GDDR6X peak).

## Verification

### Unit and bit-exact parity tests

All 7 tests passed with 0 differing bytes:
- `moe_mxfp8_tile_parity.exe` — PASS (`ok`)
- `moe_mxfp8_test.exe` — PASS
- `moe_ffn_parity.exe` — PASS (`ok`)
- `dec_moe_peer_tile_parity.exe` — PASS (`ok`)
- `mid_chain_parity.exe 2` — PASS (`mid_chain_parity (sm_89): bitwise`, covering 2560, 2048, and `skip_quant=true` for Q8_0 and Q6_K)
- `hc_fused_parity.exe` — PASS (`0 differing cases`, `0 stuck reads`)
- `hc_read_ada_parity.exe 2` — PASS (`hc_read_ada_parity: bitwise`)

### Interleaved ABBA — `Qwen4-35B-A3B-MXFP8`

Run order: `A1, B1, B2, A2`. All 4 runs: 242 W power limit, 2392–2395 VRAM expert cache slots (7.23–7.24 GiB), 23 active CPU pool workers.

| Workload | Metric | A1 | A2 | **A mean** | B1 | B2 | **B mean** | **Delta (B vs A)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`struct`** | Wall tok/s | 287.5 | 290.4 | **289.0** | 302.7 | 296.8 | **299.8** | **+10.8 tok/s (+3.7%)** |
| | Window ms | 25.82 | 25.91 | **25.87** | 24.88 | 24.78 | **24.83** | **-1.04 ms (-4.0%)** |
| | Verify ms | 24.21 | 24.28 | **24.25** | 23.25 | 23.18 | **23.22** | **-1.03 ms (-4.2%)** |
| | Hit rate | 86.8% | 86.8% | 86.8% | 86.9% | 86.6% | 86.8% | 0.0% |
| **`conv`** | Wall tok/s | 135.9 | 137.9 | **136.9** | 138.6 | 132.7 | **135.7** | -1.2 tok/s (-0.9%)* |
| | Window ms | 19.08 | 19.13 | **19.11** | 18.35 | 18.75 | **18.55** | **-0.56 ms (-2.9%)** |
| | Verify ms | 17.02 | 17.20 | **17.11** | 16.37 | 16.72 | **16.55** | **-0.56 ms (-3.3%)** |
| | Hit rate | 78.4% | 77.8% | 78.1% | 79.4% | 77.3% | 78.4% | +0.3% |
| **`prose`** | Wall tok/s | 128.8 | 133.4 | **131.1** | 131.5 | 133.8 | **132.7** | **+1.6 tok/s (+1.2%)** |
| | Window ms | 15.33 | 15.56 | **15.45** | 15.13 | 15.08 | **15.11** | **-0.34 ms (-2.2%)** |
| | Verify ms | 13.71 | 13.91 | **13.81** | 13.52 | 13.46 | **13.49** | **-0.32 ms (-2.3%)** |
| | Hit rate | 86.5% | 86.5% | 86.5% | 86.9% | 87.3% | 87.1% | +0.6% |

Notes:
- Per-window and verify latencies improved with zero overlap between A and B on all three workloads.
- `*conv`: `B2` saw lower draft acceptance (`58.2%` vs `A2`'s `63.4%`) and lower cache hit rate (`77.3%` vs `78.4%`), lowering wall tok/s despite `-0.56 ms/window` faster verify windows.
- On 12 GB VRAM (~87% hit rate), `--wait-stats` showed ~98.5–99.6% of layers still wait 60–175 us/layer on the 23-worker CPU pool past CUDA0, which masks much of the 2.2x GPU tile speedup on high-miss layers; the remaining bottleneck is CPU-pool miss latency.

### Regression check — `Mistral-5-Nano-Preview-MXFP4`

242 W power limit, 23 active CPU pool workers:
- Baseline (A, 51 experts/layer, 1479 VRAM slots): `conv 113.7`, `struct 410.4`, `prose 116.5` tok/s.
- Candidate (B, 52 experts/layer, 1508 VRAM slots): `conv 124.8`, `struct 442.1`, `prose 126.4` tok/s.
- Zero regressions. The higher throughput in B reflects slightly more free VRAM at startup (+1 expert/layer, +1.2–1.7% hit rate, longer accepted drafts `17.22` vs `15.53` on `struct`), not shared-kernel changes.

## Reproduce

```powershell
$env:PATH = "C:\Users\marcello\source\Basalt-RTX40\build-local\toolchain\cuda\bin\x64;$env:PATH"
.\bin\basalt-bench.exe --model "$HOME\Documents\models\Qwen4-35B-A3B-MXFP8.basalt" `
  -t conv,struct,prose -r 1 --seed 42 --logs build-local\qwen4-run -- `
  --max-context 16384 --expert-profile data/profiles/qwen4exp-40x256.prof --decode-timing
```

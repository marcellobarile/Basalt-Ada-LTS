# CPU MoE Memory Handling, L3 Warming, and AVX2 Sparse Down

Documentation and ABBA verification for commit `6ef6fb515` (`cpu: optimize MoE memory handling, L3 warming, and AVX2 sparse down`).

## Hardware and revisions

- **Measured**: 28 December 2026 on Windows, Intel Core i9-13900KF (8 P-cores / 16 threads + 16 E-cores, AVX2 + AVX-VNNI, no AVX-512, 36 MB L3), 64 GB DDR5 RAM (`86.3 GB/s` peak read), NVIDIA GeForce RTX 4070 SUPER (12 GB VRAM, `sm_89`, 242 W limit, PCIe 4.0 x16 @ `24.0 GB/s` H2D), CUDA driver 13.5 / runtime 13.0, Release `sm_89`.
- **Baseline (A)**: commit `d06a4c7b4` (`Basalt-RTX40-v0.4.2-mb`).
- **Candidate (B)**: commit `6ef6fb515`.
- **Models**:
  - `Mistral-5-Nano-Preview-MXFP4.basalt` (`--expert-profile data/profiles/mistral5-72x512.prof`)
  - `Qwen4-35B-A3B-MXFP8.basalt` (`--expert-profile data/profiles/qwen4exp-40x256.prof`)
- **Command**: `.\bin\basalt-bench.exe -t conv,struct,prose -r 1 --seed 42 -- --max-context 16384` (interleaved ABBA: `A1, B1, B2, A2`).

## Summary of changes

All three optimizations are bit-exact against their reference paths (9 files, `+369 / -110` lines):

1. **Shared per-batch / per-expert MXFP8 activation prep + 1 KB L1-hot `ub` stack tile**
   - Files: `include/basalt/kernels/cpu/native_expert.hpp`, `src/kernels/cpu/native_expert.cpp`, `include/basalt/kernels/cpu/pool.hpp`, `src/kernels/cpu/pool.cpp`, `src/kernels/cpu/pool_native.cpp`.
   - Deduplicates `jobs[e].nact[t]` pointers and runs `ggml_mxfp8_q8_0_prep` once per batch in `ExpertPool::split_multi_batch` for gate/up and once per expert in `ExpertPool::native_quantize` for down (eliminating 128x–192x redundant preps per layer).
   - Replaces the 512 KB per-thread `thread_local std::vector<float> ub` (~12 MB across 24 threads) with a 1 KB stack tile (`alignas(32) float ub[kMx8Tok][32]`) in `native_mx8_gu_rows_prepped`.
   - Applies to all MXFP8 MoE models routed through `ExpertPool` on any CPU.

2. **Multi-expert L3 cache warming between layer doorbells (`CpuWarm`)**
   - Files: `src/models/qwen4exp/decode/verify/cpu_warm.hpp`, `src/models/qwen4exp/decode/verify/cpu_warm.cpp`, `src/models/qwen4exp/decode/verify/execution.cpp`.
   - Previously `warm_select` scored all 256 next-layer experts using the 4-bit router copy and warmed only 1 expert (3.24 MB, ~38 us), leaving all 23 CPU workers idle for the remaining ~150–300 us gap while the GPU ran attention/GDN.
   - Now warms up to `kWarmMax = 4` predicted next-layer CPU experts in descending score order, capped at `kWarmMaxBytes = 16 MiB` total to avoid thrashing smaller L3 caches, aborting every 4 KB on `stop` when the next doorbell fires.
   - Applies to all MoE models using the `qwen4exp` device-planned verify ring (read-only volatile loads, bit-exact).

3. **AVX2 branchless register-tiled column-major sparse `W_down`**
   - File: `src/kernels/cpu/mxfp4_avx2.cpp` (`mxfp4_256_sparse_down_rows`).
   - Single DRAM pass per 128-row (64 B full cache line) tile (`CH = 2` when `(r0 & 127) == 0 && (r1 & 127) == 0`, else `CH = 1`), keeping group accumulators in YMM registers (`NV_BAND = 4` for `NT = 2`, `2` for `NT = 3..5`, `1` for `NT = 6..8`), branchless over tokens per active column (`+0.0f` FMAs are bit-exact; eliminates branch mispredictions and L1 `gbuf` spills).
   - Applies to all gateless `sparse_down` MXFP4 MoE models on AVX2 CPUs.

## Verification

### Unit and bit-exact parity tests

All 5 tests passed on the committed diff:
- `pool_native_test`: `603 runs over 9 formats, 0 mismatches`
- `pool_shared_test`: `ok` (160 batches and 60 start/finish pairs)
- `mxfp8_cpu_rows_test`: `OK` (`0 not bit-identical` across widths 128..4096, modes 0/1, all 256 codes, row ranges × 1–8 tokens)
- `mxfp4_cpu_rows_test`: `PASS` (`batch bit_diff=0` on `1024x2048` and `768x4096`)
- `nvfp4_cpu_rows_test`: `PASS`

### Mistral 5 Nano MXFP4 — Interleaved ABBA

| Metric | A1 (base) | A2 (base) | **A mean** | B1 (cand) | B2 (cand) | **B mean** | **Delta** |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU pool `TIER final` (GB/s) | 112.0 | 111.7 | **111.85** | 123.4 | 123.6 | **123.50** | **+10.4%** |
| `tg conv` (tok/s) | 107.7 | 113.2 | **110.5** | 121.9 | 123.2 | **122.6** | **+11.0%** |
| `tg prose` (tok/s) | 118.1 | 112.2 | **115.2** | 126.6 | 128.2 | **127.4** | **+10.6%** |
| `tg struct` (tok/s) | 394.1 | 397.3 | **395.7** | 394.7* | 437.3 | — | **+10.5%** (matched) |

- Prompt prefill improved **+9.4% to +10.8%**.
- `*B1 struct` diverged a token via async VRAM promotion (7,768 tok / 920,992 lookups / 13.42 draft len vs ~7,448 / ~795k / 16.48–16.93 on `A1/A2/B2`), while its CPU pool still ran at `123.4 GB/s` (+10.3%).

### Qwen4-35B-A3B-MXFP8 — Interleaved ABBA

| Metric | A1 (base) | A2 (base) | **A mean** | B1 (cand) | B2 (cand) | **B mean** | **Delta** |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU pool autotuner (23W, ms/GB) | 14.242 | 14.082 | **14.162** (70.6 GB/s) | 12.698 | 12.957 | **12.828** (78.0 GB/s) | **-9.4% (+10.4% BW)** |
| `tg conv` (tok/s) | 133.7 | 124.0* | **128.9** | 138.1 | 131.7 | **134.9** | **+4.7%** (~+2.5–3.5% matched) |
| `tg struct` (tok/s) | 283.7 | 281.7 | **282.7** | 282.9 | 291.9* | **287.4** | **+1.7%** (~0–1% matched) |
| `tg prose` (tok/s) | 127.5 | 128.2 | **127.9** | 128.3 | 130.3* | **129.3** | **+1.1%** |
| VRAM hit rate (`conv / struct / prose`) | 77.3 / 86.5 / 86.2% | 77.1 / 86.6 / 86.1% | — | 78.1 / 86.7 / 86.5% | 76.5 / 86.7 / 86.3% | — | unchanged |

- Flagged anomalies: `A2 conv` had lower draft acceptance (58.4% vs 61.7%–62.6% on `A1/B1/B2`); `B2 struct` generated 7,630 tokens at 95.4% accept vs 7,230 at 92.4%–93.5% on `A1/B1/A2`; `B2 prose` stopped at 944 tokens vs 1,120–1,200 on `A1/A2/B1`.
- `--wait-stats --decode-timing` breakdown: CPU pool autotuner improved `14.143 -> 12.561 ms/GB` (+12.6% effective BW); `conv` block-1 CPU-late wait dropped `6.689 -> 5.560 ms/window` (-16.9%); `prose` block-1 CPU-late wait dropped `5.588 -> 3.817 ms/window` (-31.7%).
- Mistral 5 Nano is heavily CPU-memory-bandwidth bound on 12 GB VRAM (~44–60% VRAM hit rate), so the +10.4% CPU pool gain translated ~1-for-1 into +10.5–11.0% decode tok/s; Qwen4-35B-A3B already hits 77–87% VRAM residency, which led directly to the follow-up GPU decode work in [sm_89 decode benchmark](../qwen4-sm89-decode/benchmark.md).

## Tested and abandoned approaches

Recorded so future work does not repeat dead ends:

1. **Mistral 5 `mxfp4_avx2_rows.inc` scalar `dt * s0` + `kMaxFused2RowT = 4`**: regressed 1T by ~5–8% (cross-domain XMM-to-YMM broadcast vs memory-operand `vbroadcastss`).
2. **Mistral 5 branched `sparse_band` in `mxfp4_avx2.cpp`**: 4x branch mispredictions on independent masks (`39.3 -> 101.1 us`); replaced by the branchless version.
3. **Qwen4 backed-victim penalty (`kUnbackedVictimPenalty = 0.5f`) + `xq_stage = 1` skip**: did not reduce DDR5 contention (`14.83` vs `14.59 ms/GB`); H2D swaps still dominated.
4. **MXFP8 L1-packed `ggml_cpu_dots.c` (`mxfp8_chunk_mt_*`)**: bit-exact, but regressed `mxfp8_cpu_rows_test --bench` (`1T: 642 -> 692 us`, `4T: 1084 -> 1319 us`, `8T: 2075 -> 2206 us`) because original dual-half FMA interleaving hid latency better.
5. **Per-worker `TokBuf` cache in `mxfp4_avx2_rows.inc` + `nvfp4_avx2_rows.inc`**: flat noise (`123.7` vs `123.5 GB/s`).
6. **Qwen4 `--adapt-swaps 16 --adapt-every 4`**: raised CPU pool BW (`14.59 -> 12.97 ms/GB`) but dropped VRAM hit rate by 2–4%, regressing `struct` (275.3 tok/s) and `prose` (119.3 tok/s).
7. **PCIe full-blob staging / split-VRAM `W_up`-only / `--vram-reserve-mib 128` / `--exp solo_stage=1` (with `native_expert_grouped`)**: shared DDR5 contention with the CPU pool cancelled or regressed decode throughput.

## Reproduce

```powershell
$env:PATH = "C:\Users\marcello\source\Basalt-RTX40\build-local\toolchain\cuda\bin\x64;$env:PATH"
.\bin\basalt-bench.exe --model "$HOME\Documents\models\Mistral-5-Nano-Preview-MXFP4.basalt" `
  -t conv,struct,prose -r 1 --seed 42 --logs build-local\m5-cpu -- `
  --max-context 16384 --expert-profile data/profiles/mistral5-72x512.prof
.\bin\basalt-bench.exe --model "$HOME\Documents\models\Qwen4-35B-A3B-MXFP8.basalt" `
  -t conv,struct,prose -r 1 --seed 42 --logs build-local\qwen4-cpu -- `
  --max-context 16384 --expert-profile data/profiles/qwen4exp-40x256.prof --decode-timing
```

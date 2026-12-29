# Qwen4 spilled decode on a hybrid CPU

[Issue #2](https://github.com/marcellobarile/Basalt-RTX40/issues/2) investigates how long CUDA0 waits for CPU expert results on a 12 GB card.

With the expert cache fixed, the host spent 34.2% less time waiting for the last worker. The complete CPU phase improved 1.3%. Wall throughput rose 0.8% on conv and 0.4% on struct. Prose varied between runs. Automatic cache sizing produced larger gains but also changed expert placement.

## Setup

29 December 2026, Windows, i9-13900KF (8 P-cores, 16 E-cores), 64 GB DDR5, RTX 4070 SUPER (12 GB, 242 W), CUDA driver 13.5 and runtime 13.0. Release build for `sm_89`. The pool selected 23 workers with automatic affinity. All decode runs used the shipped expert profile for the respective model, one repetition and seed 42. Each run used a fresh process for all three fixtures in the order shown.

- A uses `e36858324da59aedfa1e18005be2c82ea8d7c999`.
- B uses `ac427067dfed80a48e24f5086076409e545baab9`. The engine was built from the working tree before committing. The SHA-256 of both the tested diff and `git diff --output=changes.patch e36858324 ac427067d` was `02BBFBD2FE3D38E8851E8CFCF80F5EBEDF658009D63CC92628CBAACE0A9D2882`.
- [Run output](runs.txt) records the engine hashes, placement, timing, draft acceptance and throughput. The bench banner identifies the common benchmark driver. The selected engine is passed separately with `--engine`.

## Diagnosis

The earlier [memory experiments](../cpu-moe-memory/benchmark.md) measured 86.3 GB/s peak RAM reads. On the baseline a temporary host profile of 68,961 nonempty batches recorded 0.36 / 1.00 / 2.67 µs from work publication to the first / median / last worker starting. The host then spent 21.22 µs on average in `wait_done` after draining its own work. An E-core finished last in 92.6% of batches. [Profile output](profile.txt) includes the distributions by distinct miss count and by layer.

| Distinct CPU jobs | Plan µs | Activation quantization µs | Pool call µs | Of which final host wait µs |
|---:|---:|---:|---:|---:|
| 1 | 2.1 | 1.6 | 49.0 | 2.5 |
| 2 | 2.4 | 2.7 | 83.6 | 5.7 |
| 3 | 2.6 | 3.7 | 120.4 | 9.3 |
| 7 | 3.1 | 6.1 | 278.4 | 23.4 |
| 12 | 3.4 | 7.5 | 487.3 | 40.9 |
| 15+ | 4.1 | 8.2 | 756.2 | 64.9 |

The GPU's `--wait-stats` buckets count routed CPU **entries**. Several tokens can share an expert. The GPU starts polling for completion after its own work (`dm_poll_tiers` in `dec_moe_plan.cuh`). A one-entry result observed at 101.5 µs can therefore coexist with a one-job host dispatch of 53.1 µs. The pool wake times above measure CPU publication to worker start. They do not measure GPU-to-host notification latency.

## Changes and experiments

- For prepped MXFP8 batches on hybrid CPUs, assign a down-projection cut across all experts before advancing to the next cut. This keeps the smaller cuts at the end of the layer, when idle workers can take them. Each cut still waits for its own expert to finish quantization. The task count, row boundaries and dot products stay the same.
- Skip the file read-ahead worker when all the requested experts already have RAM copies. Mixed requests still queue file-backed experts. The check runs under the lock that protects source shutdown.
- The first probe raised the minimum number of gate/up and down tasks per expert to 32 each on this model. The tuning sample took 15.164 ms/GB. A second probe used a minimum of 16 for down alone and took 14.485 ms/GB. Neither justified increasing the task count.
- `CpuWarm` predicted 84,481 of 257,714 proposed experts correctly (32.8% precision, 19.7% recall), with 10.9 MB read per gap. These are router predictions. The profile did not measure hardware L3 hits. Limiting warming to two experts in the second probe took 15.363 ms/GB. Its cache also shrank to 2,152 slots, so the comparison is inconclusive. The four-expert limit is unchanged.
- The default single-card path ranks swaps across layers with equal blob sizes. The first four layers saw at least seven jobs in 56.3%, 48.8%, 46.8% and 39.7% of windows. Layer 0 averaged 432.9 µs for 7.73 jobs (58 GB/s effective), versus 277.9 µs for 7.20 jobs on layer 25 (84 GB/s). This is consistent with competing swap traffic early in a window. A 24-swap probe reduced inbound struct copies from 38,208 to 32,806 MiB, but struct went from 299.6 to 295.1 tok/s. The policy is unchanged.
- At the measured 24 GB/s link rate, one 3.24 MB staging transfer takes at least 135 µs and also reads host RAM. With the pool already near peak RAM bandwidth on later layers and prior full-blob staging regressions, this pass stopped before changing the staged GPU kernels. High-miss-only staging with MXFP8 tiles remains untested.

## Requested Qwen4 comparison

Run order was A1, B1, B2, A2. Deltas compare the two means. The last row shows how much the elastic KV allocation changed placement during struct.

| Metric | A1 | B1 | B2 | A2 | B vs A |
|---|---:|---:|---:|---:|---:|
| conv tok/s | 125.2 | 126.8 | 127.5 | 125.7 | +1.4% |
| struct tok/s | 281.0 | 287.7 | 284.0 | 272.0 | +3.4% |
| prose tok/s | 120.9 | 127.2 | 127.7 | 129.6 | +1.8% |
| conv ms/window | 19.97 | 19.29 | 19.19 | 19.47 | −2.4% |
| struct ms/window | 26.18 | 25.62 | 25.87 | 26.71 | −2.6% |
| prose ms/window | 15.47 | 15.73 | 15.30 | 15.46 | +0.3% |
| Starting slots | 2374 | 2375 | 2375 | 2375 | |
| Slots after KV growth | 2316 | 2314 | 2316 | 2155 | |

A2 had 159 fewer slots than B1 after KV growth and a lower struct hit rate (86.0% vs 87.3%). That can inflate the apparent struct gain. The two prose baselines bracket both candidates. Draft acceptance varied from 47.8% to 52.7%, and average prose window time increased slightly. The earlier uninstrumented baseline also reached 299.6 tok/s on struct, faster than either candidate here. Its pool tuning sample was 13.383 ms/GB compared with 14.392–14.894 ms/GB on the new baselines. Only compare within the same series.

## CPU-late wait

Separate A and B runs added `--wait-stats`. Each reported ten consecutive 200-window blocks. A block can span a fixture boundary. The mean wait beyond CUDA0 was **5.078 → 4.870 ms/window** (−4.1%). B was lower in nine blocks. Both started with 2,375 slots and grew KV to 8,088 cells, leaving 2,145 slots on A and 2,163 on B. The timing instrumentation adds overhead, so these runs are excluded from the wall comparison.

| CPU entries | A layers/window | B layers/window | A observed µs | B observed µs |
|---|---:|---:|---:|---:|
| 1 | 3.76 | 3.81 | 120.0 | 119.9 |
| 2 | 3.73 | 3.74 | 147.2 | 144.9 |
| 3 | 3.63 | 3.56 | 175.7 | 174.3 |
| 4 | 3.35 | 3.38 | 202.7 | 199.8 |
| 5 | 3.18 | 3.20 | 228.9 | 226.7 |
| 6 | 2.88 | 2.92 | 259.2 | 254.9 |
| 7+ | 16.06 | 16.04 | 473.7 | 464.1 |

Observed times weight each reported bucket mean by its layers per window. They include GPU work up to the first poll. The 7+ bucket counts changed little.

## Fixed-cache diagnostic ABBA

To isolate the scheduling effect, a second series added `--expert-cache 2112` and the same temporary timer to both revisions. Each run held 2,112 slots throughout and produced the same 75,120 nonempty batches with the same counts in each bucket. The conv, struct and prose hit rates were 74.0%, 84.9% and 84.4% respectively on all four runs. Adaptive swaps stayed on.

| Metric | A1 | B1 | B2 | A2 | B vs A |
|---|---:|---:|---:|---:|---:|
| conv tok/s | 130.0 | 130.9 | 131.8 | 130.6 | +0.81% |
| struct tok/s | 268.8 | 269.6 | 270.6 | 269.2 | +0.41% |
| prose tok/s | 126.2 | 127.4 | 126.0 | 126.5 | +0.28% |
| Pool phase µs | 306.26 | 301.47 | 301.91 | 305.25 | −1.33% |
| Final host wait µs | 24.47 | 15.84 | 16.38 | 24.48 | −34.19% |

In `ExpertPool::run_phase` the diagnostic sampled `steady_clock` immediately before `begin_batch`, after `drain` and after `wait_done`. For mode 8 with MXFP8 down weights it accumulated the first-to-last and second-to-last intervals by `min(fused_n_, 15)`. The last bucket includes 15 or more jobs. The `phase` lines in [the output](runs.txt) show each bucket's count and means. All aggregates weight by batch count. The timers are absent from the committed engine.

| Jobs | Batches per run | A phase µs | B phase µs | A final wait µs | B final wait µs |
|---|---:|---:|---:|---:|---:|
| 1–3 | 22,152 | 90.44 | 89.44 | 6.42 | 4.43 |
| 4–6 | 20,325 | 219.61 | 216.11 | 17.76 | 11.38 |
| 7+ | 32,643 | 505.51 | 499.01 | 40.91 | 26.98 |

The host spent longer in the phase before reaching the final wait. Only 4.07 µs of the 8.37 µs reduction in that wait carries through to the complete phase. Both candidate runs beat both baselines on conv and struct. Prose overlaps. The short worker-count tuning sample ranged from 15.096 to 17.488 ms/GB even between the two baselines, so it is a poor proxy for whole-run throughput.

## Mistral 5 Nano MXFP4 regression check

The two pairs ran in opposite orders, separated by the fixed-cache Qwen series and parity tests. Both pairs used 1,479 slots (51 copies per layer), with 27 of 29 expert layers pinned. Throughput comes from the benchmark driver's per-run lines. On this model the engine's own rounded decode timing can differ slightly.

| Metric | A1 | B1 | B2 | A2 | B vs A |
|---|---:|---:|---:|---:|---:|
| conv tok/s | 110.7 | 107.8 | 107.7 | 109.3 | −2.0% |
| struct tok/s | 392.8 | 385.3 | 390.1 | 393.4 | −1.4% |
| prose tok/s | 116.6 | 114.0 | 118.4 | 114.5 | +0.6% |
| Effective CPU pool GB/s | 112.1 | 108.4 | 111.1 | 112.6 | −2.3% |

The MXFP8 ordering condition is false on MXFP4. The Mistral dispatch does not use Qwen's file advice. However, the worker loop is shared and the two candidate runs were slower on conv and struct. Promotions varied from 15,801 to 17,116 and conv draft acceptance ranged from 53.7% to 58.4%. Effective pool GB/s counts logical expert bytes, so it can exceed raw RAM bandwidth with sparse down projections and cache reuse.

### Promotions disabled

An uninterrupted ABBA added `--diag-tier-frozen` to the Mistral command. All runs had 1,479 slots and zero promotions. VRAM hit rates fell to 19.7–20.4%. This stresses the CPU pool but does not reproduce the normal adaptive workload.

| Metric | A1 | B1 | B2 | A2 | B vs A |
|---|---:|---:|---:|---:|---:|
| conv tok/s | 89.2 | 91.5 | 90.2 | 91.9 | +0.33% |
| struct tok/s | 237.8 | 239.0 | 238.8 | 239.6 | +0.08% |
| prose tok/s | 107.0 | 108.0 | 107.8 | 108.8 | 0.00% |
| Effective CPU pool GB/s | 104.7 | 105.9 | 105.4 | 105.3 | +0.62% |

### Uninterrupted repeat with normal promotions

All four runs again had 1,479 slots and 23 workers. The output labels these runs `normalA1` through `normalA2`. The initial pairs are `mA`, `mB`, `mB2`, `mA2`.

| Metric | A1 | B1 | B2 | A2 | B vs A |
|---|---:|---:|---:|---:|---:|
| conv tok/s | 106.0 | 111.0 | 109.2 | 102.6 | +5.56% |
| struct tok/s | 387.9 | 394.9 | 386.9 | 373.7 | +2.65% |
| prose tok/s | 113.9 | 115.8 | 116.5 | 114.7 | +1.62% |
| Effective CPU pool GB/s | 109.7 | 111.2 | 108.9 | 108.6 | +0.82% |

A2 produced 7,887 struct tokens versus 7,442–7,447 on the other runs, with a shorter average draft (15.68 vs 16.45–17.10). The two series disagree on the direction of the conv and struct changes. Across all eight normal runs the candidate averaged +1.66%, +0.61% and +1.09% respectively on conv, struct and prose, with −0.77% effective pool GB/s. There is no consistent wall regression here. The spread precludes a claim of zero regression or a Mistral speedup.

## Verification

The Release build ran this CTest selection on the RTX 4070 SUPER and AVX2 host.

```powershell
ctest --test-dir build -j 3 --output-on-failure -R 'parity|_cpu_rows_test|pool_stress|pool_native_test|pool_shared_test|file_expert_source_test|expert_source_reads_test|moe_mxfp8_test'
```

Of 215 tests, 209 passed, six skipped and none failed. The expanded `pool_native_test` reported 670 runs over 10 formats and zero mismatches against serial execution. Coverage includes 1–130 experts, up to 8 tokens per expert, changes in worker count, wake from sleep and the after-down callback. The MXFP8 row, tile and A3B decode tests passed. The change only affects scheduling and read-ahead. Rounding is unchanged and no KLD run was performed.

Two Mistral peer tests require two GPUs. `hc_fp8_mix_parity`, `mid_chain_parity_a3b` and `qsa_mid_parity` require features beyond compute capability 8.9. The sixth skip, `session_copy_parity`, requires a model argument. Running `build\session_copy_parity.exe "$HOME\Documents\models\Mistral-5-Nano-Preview-MXFP4.basalt" 1025` separately passed at 33 and 1,025 positions. Checkpoints, cells, greedy rows and batch continuations matched with a maximum absolute log-probability difference of zero.

## Reproduce

Build the two engine revisions with the same Release configuration, keep the executables in separate directories and run these commands from the repository root. Set `$engine` to the corresponding absolute path for each run. Give each invocation its own `$logs` directory. Run A, B, B, A consecutively for Qwen. For the separate wait pair append `--wait-stats` after `--decode-timing`.

```powershell
.\bin\basalt-bench.exe --engine $engine --model "$HOME\Documents\models\Qwen4-35B-A3B-MXFP8.basalt" `
  -t conv,struct,prose -r 1 --seed 42 --logs $logs -- `
  --max-context 16384 --expert-profile data/profiles/qwen4exp-40x256.prof --decode-timing

.\bin\basalt-bench.exe --engine $engine --model "$HOME\Documents\models\Mistral-5-Nano-Preview-MXFP4.basalt" `
  -t conv,struct,prose -r 1 --seed 42 --logs $logs -- `
  --max-context 16384 --expert-profile data/profiles/mistral5-72x512.prof
```

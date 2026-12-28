# Adaptive prompt routing

The default is automatic. Leave `short-read` out or use `"short-read": "auto"` in a model entry. A number fixes the limit. The setting controls how many fresh tokens in a segment the engine can read through decode windows before switching to batched prefill. Reused tokens are excluded. There are no synthetic calibration requests.

Where enabled, the engine starts with the previous cutoff. It times successful nearby text segments from ordinary requests. It compares the fastest recent batch with the fastest time per decode window (up to four samples per path). Once it has two of each, it estimates how many complete windows fit in the batch time. The limit can move between half and twice the starting value in steps of at least two windows. A workload using only one path can stay at the initial setting. Timing history resets on restart. Reproducible mode and numeric overrides disable timing-based changes.

## Hardware and revisions

Measured 28 December 2026 on Windows, i9-13900KF, 64 GB RAM, GeForce RTX 4070 SUPER (12 GB, 242 W limit), driver 621.47, CUDA 13.0.88, Release sm_89. Both binaries report `63ebd847e2-dirty` on commit `63ebd847e2c1584a58e26f75c85017b8e6450a29`. Use the [baseline patch](base.patch) for A or the [candidate patch](candidate.patch) plus [new header](header.patch) for B on that commit. The candidate includes final test, schema and documentation changes. The saved baseline binary matches the earlier fixed-cutoff build. See [SHA-256 hashes](hashes.txt).

## Mistral 5 Nano MXFP4

Mistral-5-Nano-Preview-MXFP4.basalt, 59,214,119,810 bytes. The engine used one slot, FP8 KV, 4,096 context, 23 initial CPU workers, 52 GPU copies per layer (1,508 total), 470 expert homes per layer in RAM and 42 on SSD (1,218 total, 3.8 GiB). Adaptive expert placement remained enabled.

A used the previous default of 320. B used [the JSON config](mistral5.json). All four processes initially reported 320. [B1](B1/engine.log) moved to 448, 512 then 544 rows and [B2](B2/engine.log) moved to 448, 512 then 560. Both made their first adjustment during repetition 2. A1 ran before the rebuild, B1, B2 and A2 followed sequentially. Some CPU tests overlapped B1 startup. Each process ran four repetitions at six fixture depths in ascending order, one generated token per request. No tokens were reused. The table averages repetitions 2 to 4, then weights the two runs of each arm equally. Fixture scaling and formatting affect the actual count.

Raw measurements in run order are [A1](A1/result.json), [B1](B1/result.json), [B2](B2/result.json), [A2](A2/result.json). Each directory also contains engine.log and progress.log.

| Depth | Actual tokens | First token, ms, A1 / B1 / B2 / A2 | A → B, ms | Time change | Engine tok/s, A1 / B1 / B2 / A2 | Rate change |
|---|---:|---|---:|---:|---|---:|
| pp256 | 263 | 1221.2 / 1229.7 / 1246.3 / 1245.4 | 1233.3 → 1238 | 0.4% | 219.3 / 218.7 / 215.4 / 216.6 | -0.4% |
| pp384 | 378 | 2387.2 / 1528.4 / 1547.1 / 2395.4 | 2391.3 → 1537.8 | -35.7% | 170 / 250.6 / 247.7 / 169.5 | 46.8% |
| pp448 | 436 | 2280.2 / 1752.7 / 1756.8 / 2296.8 | 2288.5 → 1754.8 | -23.3% | 207 / 251.6 / 250.8 / 205.5 | 21.8% |
| pp512 | 494 | 2279 / 1952.2 / 1963.1 / 2303.1 | 2291 → 1957.6 | -14.6% | 234.5 / 256 / 254.7 / 231.6 | 9.5% |
| pp640 | 610 | 2287.6 / 2545.2 / 2673.6 / 2307.2 | 2297.4 → 2609.4 | 13.6% | 289.1 / 259 / 245.8 / 286.5 | -12.3% |
| pp768 | 726 | 2294.8 / 2499.6 / 2380.9 / 2300.5 | 2297.7 → 2440.2 | 6.2% | 343.1 / 318.5 / 331.1 / 341.6 | -5.1% |

The warm sum of first-token times for one of each length fell 9.9%, from 12,799 to 11,538 ms. Run totals were 12,750 / 11,508 / 11,568 / 12,848 ms. Repetition 1 alone changed by −0.4% (16,601 / 16,668 / 16,668 / 16,869 ms). Across the three lengths that switched paths the warm total fell 24.7%, from 6,971 to 5,250 ms.

The unchanged 263-token path was within 0.4%. At 610 and 726 tokens both arms ran batches. These two sizes took 13.6% and 6.2% longer respectively with automatic tuning. At 610 tokens the candidate took 2.81 seconds on repetition 2 in both runs and 2.39 seconds on repetition 4. At 726 tokens B1 included a 2.92 second request on repetition 3. Logs show 749 / 2,031 / 2,037 / 755 expert reads into RAM through the file cache and 927–1,007 MiB of free VRAM at startup. The first batched prompt after several window reads changed from 378 to 610 tokens. Expert staging and cache history likely contribute to these slowdowns. The experiment cannot separate these effects from other variability. The result depends on the prompt mix and order.

## Qwen4-35B-A3B MXFP8

This smaller check compared two runs of the candidate using the same [Qwen config](qwen.json). The first used the CLI to pin 32 and the second used auto. One slot, 8,192 context, device INT8 KV, DFlash 2 at width 8, 2,050 expert slots, no spill to SSD, 23 initial workers. Both started at 32 and no changes were logged. For six sizes (37, 45, 53, 62, 70, 94 tokens) the warm totals were 1,328 ms [fixed](Q32/result.json) and 1,326 ms [automatic](Qauto/result.json). Individual warm totals were 1,414 / 1,277 / 1,293 ms and 1,404 / 1,300 / 1,273 ms respectively. The 0.2% difference is within run variation. There is no evidence of an additional Qwen gain here. This is a single pair, separate from the [prior comparison with 64](../short-read-96ca0ef/benchmark.md).

These are preliminary prefill measurements, with one token generated. They do not establish sustained decode speed or quality equivalence.

## Reproduce from the repository root in PowerShell

Use the release CUDA environment, with Python from the project virtual environment on PATH. The commands below give one process for each arm. Use a fresh log directory each time, in order A1, B1, B2, A2. Run A from the saved baseline directory and B from the rebuilt bin directory. Change the local pack path in both places if necessary. The saved JSON results use Windows PowerShell redirection (UTF-16LE).

```powershell
$d = "build-local/adaptive-63ebd84"
$m = "$HOME\Documents\models\Mistral-5-Nano-Preview-MXFP4.basalt"
& "$d/base/basalt-bench.exe" --model $m --fixtures data/bench/mistral5 -p 256,384,448,512,640,768 -r 4 --seed 42 -o json --logs "$d/A1" -- --expert-profile data/profiles/mistral5-72x512.prof --draft-vocab data/draft-vocab/mistral5-mtp.txt --kv fp8 --max-context 4096 --diag-tier-ram 470 --diag-tier-vram 52
& bin/basalt-bench.exe --config "$d/mistral5.json" --fixtures data/bench/mistral5 -p 256,384,448,512,640,768 -r 4 --seed 42 -o json --logs "$d/B1" -- --expert-profile data/profiles/mistral5-72x512.prof --draft-vocab data/draft-vocab/mistral5-mtp.txt --diag-tier-ram 470 --diag-tier-vram 52
```

The Qwen commands used the rebuilt engine for both runs.

```powershell
& bin/basalt-bench.exe --config "$d/qwen.json" -p 8,16,24,32,40,64 -r 4 --seed 42 -o json --logs "$d/Q32" -- --expert-profile data/profiles/qwen4exp-40x256.prof --short-read 32
& bin/basalt-bench.exe --config "$d/qwen.json" -p 8,16,24,32,40,64 -r 4 --seed 42 -o json --logs "$d/Qauto" -- --expert-profile data/profiles/qwen4exp-40x256.prof
```

All five [native tests](ctest.txt) passed and the [Python selection](pytest.txt) had 127 passes, two skips and four unrelated localhost tests deselected. The generated flag check and a schema check for automatic, numeric and invalid values passed. The project excludes flag_dump on Windows, so the new flag_dump cases were not run here. The JSON benchmark exercised both forms through the real engine.

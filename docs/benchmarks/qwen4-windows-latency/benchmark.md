# Qwen4 latency on Windows with an RTX 4070 SUPER

The two changes reduce different delays. On a 16,676-token prompt, the first token arrived
158 ms sooner and the 32-token request finished 163 ms sooner. On three decode fixtures,
parallel checkpoint copies reduced mean decode setup from 8.43 to 4.83 ms.
These are separate comparisons. Do not add the savings or extrapolate them to sustained decode.

[Raw measurements](measurements.txt) include the benchmark result arrays and selected engine
log lines in run order. The experiments used Windows, an RTX 4070 SUPER (sm_89, 242 W),
driver 621.47, CUDA toolkit 13.0.88, a Release build, 23 CPU workers and
`Qwen4-35B-A3B-MXFP8.basalt`. The engine used AVX2 for CPU experts.

## Revisions and method

| Build | Source revision | Engine SHA-256 |
|---|---|---|
| Original | `a94523be14e88cb6c50770e71bd4a83dc84dbeaa` | `C4A80076DEC18FAB4DE2215751181DD7AE416D602048514837D8D06A8C1A04F5` |
| Mixed restore | `6822fa63c1efd66d11f7d243a64b0a3f72261bef` | `E2E0770745F7F35DD18E99058CE50FDB0C67AB0830BB157579049F2413DC2BD6` |
| Both fixes | `520dd72e63c5655e80e25b779c8a53a6f3f7c9cf` | `78FE1424F775F6A2C50FE532CFAEE58C9288346FD5DFA5FBBA51CA64049E5AD4` |

The binaries predate the commits. Their embedded revision names the original checkout.
The saved patches match the committed source files. Each comparison used four fresh
engine processes in A1, B1, B2, A2 order. The reported differences compare the two means.
Two runs per build give limited evidence for small differences.

### Mixed restore after prefill

In `mixed-final`, A used the original build and B used the mixed restore build.
Both started with 2,300 GPU expert slots and 7,940 experts in RAM. The KV cache grew
before the longer prompt. Each build ran once with 2,256 slots and once with 2,238.

| Metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 8K wall tokens/s | 5910.89 | 5879.72 | 5877.32 | 5910.17 |
| 16K wall tokens/s | 6608.94 | 7009.13 | 7074.34 | 6595.79 |
| 16K prompt end (ms) | 457.2 | 272.4 | 248.1 | 462.5 |
| 16K first token (ms) | 2523.25 | 2379.18 | 2357.25 | 2528.28 |
| 16K engine decode, 32 tokens (ms) | 451 | 511 | 507 | 486 |
| 16K whole request (ms) | 2927.27 | 2802.63 | 2765.53 | 2966.07 |

The benchmark divides prompt tokens by time to first token for wall throughput.
Mean wall throughput rose 6.7% at 16K and fell 0.5% at 8K. The 16K improvement came
from the work after the prompt read. The engine previously waited for every borrowed
expert slot if any source lacked pinned memory.

The single-slot path now restores and publishes the unpinned entries first.
The existing worker restored 1,315 and 1,333 pinned entries during the first six and five
decode windows respectively. Until publication, the CPU can compute missing experts.
This can change rounding and increase CPU load. The engine measured 40.5 ms more
decode time on average. Its decode timer overlaps first-token work, so it cannot be
added to first-token latency. The whole-request measurement includes both effects.
Reproducible runs and multi-slot mixed restores still wait for all entries.

### Windows checkpoint copies

In `checkpoint-abba`, A used mixed restore and B used both fixes. Initial placement
matched the prefill comparison. A trace of a 66,179,112-byte checkpoint recorded
1.928 ms waiting for the device transfer and 5.579 ms copying into pageable RAM.
Windows now divides each copy of at least 32 MiB into eight disjoint ranges.
The caller waits for all ranges before reusing the pinned buffer. This briefly uses
more CPU without reserving more pinned memory.

| Decode setup (ms) | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Conversation | 8.2 | 5.7 | 5.2 | 8.6 |
| Structured | 8.0 | 4.7 | 4.6 | 8.2 |
| Prose | 8.6 | 4.4 | 4.4 | 9.0 |

The 3.60 ms saving averages the first three requests per run. It excludes the subsequent
prefill sweep. Output length varied on prose (1,052, 372, 1,058 and 1,058 tokens).
These runs do not establish a sustained throughput gain or identical generated text.

## Experiments that left production behavior unchanged

| Experiment and metric | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| MXFP8 tile time (µs) | 260.4275 | 259.4270 | 259.0164 | 260.3299 |
| Layer 0 conversation tokens/s | 138.382 | 138.632 | 138.839 | 138.062 |
| Layer 0 prose tokens/s | 140.944 | 141.055 | 140.729 | 141.132 |
| DFlash2 conversation tokens/s | 134.000 | 134.176 | 133.918 | 133.687 |
| DFlash2 structured tokens/s | 291.303 | 293.118 | 292.439 | 290.128 |
| DFlash2 prose tokens/s | 137.999 | 138.602 | 138.214 | 137.879 |

- **Startup.** Earlier runs took 13 s on `Basalt-RTX40-v0.4.7-mb` and 16 s on the original
  build. A separate trace attributed 6,031.59 ms to `cuMemSetAccess` for 28.70 GiB
  of host memory. The batching probe took 6,077.59 ms. These single observations
  do not justify changing Windows pinning.
- **MXFP8 conversion.** The packed conversion matched the existing conversion for
  256 scales, 65,536 byte pairs and eight positions. B reduced mean tile time by 0.44%.
  Each cell averages five repetitions at each width from one to eight rows with rotating
  expert selections. This missed the 3% threshold for an end-to-end trial.
- **Layer 0.** In `l0-warm`, B added predictive CPU reads to the build with both fixes.
  With reproducible mode and 2,300 GPU slots, conversation improved 0.37% and prose
  fell 0.10%. The extra memory traffic had no consistent benefit.
- **DFlash2.** In `df-fixed`, both arms ran the same binary with both fixes.
  A raised the graph threshold to 2,048 MiB to force fallback. B used the 256 MiB
  Windows default and captured the graph. The gains were 0.15%, 0.71% and 0.34%.
  All four runs matched on logged draft choices and counts across 1,979 windows each.
  An earlier comparison allowed KV growth to change expert placement and was excluded.
  The repeat reserved KV at startup and held 2,050 GPU slots and 8,190 RAM experts.

An earlier diagnostic skipped capture at 254 MiB free. After a refusal, the engine
skips further solo capture attempts until it clears the graphs. A separate probe forced
fallback and sampled free VRAM every 64 rounds. Its 29 samples ranged from 319 to
439 MiB. It did not observe a natural crossing of the default threshold. The controlled
test measures fallback cost. The frequency of useful retries remains unknown.

## Reproduce the production comparisons

Build the three revisions separately for Windows Release `sm_89`. Set `$model` to the
pack path. For each run, set `$engine` to the corresponding executable and `$logs` to a
fresh directory. Set `$arm` to `A1`, `B1`, `B2` or `A2`. Run one command per process in the order above. Use the same
`basalt-bench.exe` and profile throughout. The experimental probes were local builds.

```powershell
$common = @('--engine', $engine, '--model', $model, '--max-context', '16720',
            '--seed', '1', '--logs', $logs, '-o', 'json')
$flags = @('--decode-timing', '--expert-profile', "$PWD\data\profiles\qwen4exp-40x256.prof")

# Mixed restore
.\bin\basalt-bench.exe @common -p 8192,16384 -- @flags --expert-cache 2300

# Checkpoint copies
.\bin\basalt-bench.exe @common -t conv,struct,prose -p 128,256,512,1024,2048,8192,16384 -- @flags --expert-cache 2300

# DFlash2. Use the extra flag only for A1 and A2.
$extra = @()
if ($arm -like 'A*') { $extra = @('--exp', 'df_graph_min_mb=2048') }
.\bin\basalt-bench.exe @common -t conv,struct,prose -- @flags @extra --reproducible --kv-pool full --expert-cache 2050
```

Check `engine.log` for actual placement, graph capture, prompt end and decode setup.
Use the benchmark JSON for first-token time, wall time and throughput.
The focused native suite passed all eight tests, including mixed loan recovery,
checkpoint byte equality, Qwen4 verification, MXFP8 tile parity and prefill parity.

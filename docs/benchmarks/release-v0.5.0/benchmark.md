# Release v0.5.0 against v0.5.0-mb.4

These are the raw results behind the [Basalt-Ada-LTS-v0.5.0](https://github.com/marcellobarile/Basalt-Ada-LTS/releases/tag/Basalt-Ada-LTS-v0.5.0) release notes. No test passed the release limits: a throughput drop over 3%, or a draft-acceptance drop over 2 percentage points.

## Hardware and revisions

Measured 31 December 2026 on Windows, 13th Gen Intel(R) Core(TM) i9-13900KF, 64 GB RAM, GeForce RTX 4070 SUPER (12 GB, 242 W limit), driver 621.47.

- **A (baseline):** the published `Basalt-RTX40-v0.5.0-mb.4` Windows archive, commit `95bf869ce`.
- **B (candidate):** a local build of `686b0c242` with the release build flags. The release tag points to `c474119cd`. The engine sources are identical in both commits.

`tools/release_bench.py` ran A1, B1, B2, A2 with three repetitions a run. The candidate's `basalt-bench` drove both engines. The field `engine_info.engine` in each file names the engine under test. The top-level `engine_version` and `commit` name the benchmark program, so they are the same in all runs.

The expert placement was the same in both arms. For Qwen4, 2,363 of 10,240 experts were in VRAM (2,364 in A1) and the rest in RAM. None were on SSD.

## Qwen4-35B-A3B MXFP8

Raw runs: [A1](qwen4/A1.json), [B1](qwen4/B1.json), [B2](qwen4/B2.json), [A2](qwen4/A2.json).

| Test | Baseline (t/s) | Candidate (t/s) | Delta | Accept % (Base -> Cand) | Status |
|---|---:|---:|---:|---:|---|
| `pp8192` | 6262.9 | 6399.4 | +2.2% | - | OK |
| `pp16384` | 7056.9 | 7743.6 | +9.7% | - | OK |
| `tg conv` | 142.4 | 144.3 | +1.3% | 60.8% -> 61.5% (+0.7 pp) | OK |
| `tg struct` | 312.6 | 312.7 | +0.1% | 92.2% -> 92.4% (+0.1 pp) | OK |
| `tg prose` | 141.7 | 142.8 | +0.7% | 50.9% -> 52.4% (+1.6 pp) | OK |

## Mistral 5 Nano MXFP4

Raw runs: [A1](mistral5/A1.json), [B1](mistral5/B1.json), [B2](mistral5/B2.json), [A2](mistral5/A2.json).

| Test | Baseline (t/s) | Candidate (t/s) | Delta | Accept % (Base -> Cand) | Status |
|---|---:|---:|---:|---:|---|
| `pp8192` | 3035.0 | 3034.4 | -0.0% | - | OK |
| `pp16384` | 4603.8 | 4540.7 | -1.4% | - | OK |
| `tg conv` | 126.5 | 125.0 | -1.2% | 55.8% -> 55.2% (-0.6 pp) | OK |
| `tg struct` | 447.2 | 447.0 | -0.0% | 97.7% -> 97.7% (-0.0 pp) | OK |
| `tg prose` | 128.9 | 127.6 | -1.0% | 52.2% -> 51.2% (-1.0 pp) | OK |

The last `pp16384` repetition of B2 was slower than all others (4,058 t/s by wall clock, against 4,535 to 4,627). It causes the -1.4%: without it, B is 0.6% faster than A. Its cause is not known.

## Prompt reading by wall clock (t/s)

| Test | A1 / B1 / B2 / A2 | A | B | Delta |
|---|---|---:|---:|---:|
| Qwen4 `pp8192` | 5702 / 5910 / 5893 / 5865 | 5784 | 5902 | +2.0% |
| Qwen4 `pp16384` | 6741 / 7200 / 7190 / 6685 | 6713 | 7195 | +7.2% |
| Mistral 5 `pp8192` | 2997 / 3012 / 2999 / 3016 | 3006 | 3006 | -0.0% |
| Mistral 5 `pp16384` | 4571 / 4602 / 4413 / 4565 | 4568 | 4508 | -1.3% |

The `pp` rows in the model tables use the engine's own prompt timer. This table uses wall-clock time, which compares better across releases. The first `pp8192` repetition of each run is the slowest one. For Qwen4 it is slower in A than in B, and this accounts for the +2.0%.

## Quality change

Both engines scored the same text (temperature 0, top 256 log-probabilities a position). The prompt rows score 127 positions after each 4,096-token prompt. This measures change between releases. It does not measure quality against the BF16 models.

| Model | Path | Positions | Perplexity A -> B | Mean KLD | Same top token |
|---|---|---:|---:|---:|---:|
| Qwen4 | token by token | 14,328 | 2.0476 -> 2.0476 | 0 | 100% |
| Qwen4 | after a prompt | 1,397 | 1.2877 -> 1.2851 | 0.0049 | 98.78% |
| Qwen4, A against A | after a prompt | 1,397 | 1.2877 -> 1.2861 | 0.0035 | 99.07% |
| Mistral 5 | token by token | 10,220 | 2.0131 -> 2.0131 | 0 | 100% |
| Mistral 5 | after a prompt | 1,143 | 1.8908 -> 1.8908 | 0 | 100% |

For Qwen4 after a prompt, the mean change in negative log-likelihood is -0.00202 +/- 0.00385, so it is within the error. The per-position scores were not kept.

## Limits

One GPU and one Windows PC. No Linux GPU and no 24 GB card was tested.

## Reproduce from the repository root

Put the CUDA libraries on PATH. Local folders were removed from the paths in the JSON files. No measurement was changed.

```bash
python tools/release_bench.py run --baseline-engine <mb.4>/bin/basalt.exe --candidate-engine <candidate>/bin/basalt.exe \
  --bench-bin <candidate>/bin/basalt-bench.exe --model models/Qwen4-35B-A3B-MXFP8.basalt \
  --baseline-label Basalt-RTX40-v0.5.0-mb.4 --candidate-label Basalt-Ada-LTS-v0.5.0 --out-dir out/qwen4 --reps 3 \
  -- --kv int8 --ple-io direct --max-context 16720 --gpu 0 --expert-profile data/profiles/qwen4exp-40x256.prof
```

For Mistral 5, use `models/Mistral-5-Nano-Preview-MXFP4.basalt` and these engine arguments:

```bash
--max-context 16720 --gpu 0 --expert-profile data/profiles/mistral5-72x512.prof --draft-vocab data/draft-vocab/mistral5-mtp.txt
```

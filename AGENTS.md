# AGENTS.md

Basalt-Ada-LTS is an independent, verification-gated Ada Lovelace (`sm_89`) release line derived from Basalt that runs
on Linux and Windows. This project targets NVIDIA Ada Lovelace (`sm_89`) GPUs only. Its mission is predictable
correctness, measurable performance, and verifiable release security. The C++/CUDA engine is in `src/` and `include/`,
each model's own code under `src/models/<model>`, and the Python server with an OpenAI- and Anthropic-compatible API is
in `serve/`.

## Engineering Principles

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model
layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are
mandatory for agents.

### 1. Upstream Intake & `sm_89` Correctness Gate
- **Never merge upstream blindly.** Upstream Basalt primarily targets `sm_90+`/Blackwell. Treat every upstream sync or
  cherry-pick as untrusted until audited on `sm_89`.
- **Preserve our better fixes.** When upstream brings a fix similar to one this fork already has, compare the two. If
  ours is better, keep ours and do not overwrite it with the upstream version.
- **Audit every architecture boundary.** When a diff touches CUDA kernels, PTX helpers, or `verify/` runtime code,
  inspect every `__CUDA_ARCH__ >= 900`, `BASALT_CUDA_CC >= 90`, and `major >= 9` guard (including `ptx_async.cuh`,
  heads, MoE tiles, GDN/attention fallbacks, and stream setup). Verify that `sm_89` fallback kernels still match any
  updated contract and that `sm_80+` PTX primitives are not accidentally gated behind `sm_90`.
- **Require hardware parity on `sm_89`.** Compiling is not verification. Run the affected model and kernel parity tests
  (including `qwen4exp_sm89_verify_regression_test` and relevant `*_parity` binaries) on an Ada (`sm_89`) GPU before
  claiming a change or sync is ready.
- **Add a regression test for every bug fix.** Every correctness or performance regression fix must add a focused test
  that fails without the fix.

### 2. Scientific Performance Discipline
- **Benchmark every release in ABBA order.** Before tagging or publishing a release, run `tools/release_bench.py` on
  Ada (`sm_89`) against the previous release in interleaved `A1, B1, B2, A2` order and include the Markdown comparison
  table in the release notes.
- **Enforce regression thresholds.** Any throughput drop over 3% or draft-acceptance drop over 2 percentage points
  blocks release until its root cause is isolated and either fixed or documented with verifiable evidence tied to exact
  commits.
- **Flag odd numbers.** Sanity-check every measurement (size against speed, stage timings, cache hit rates, run-to-run
  spread, power limit) before reporting it. Trace anomalies to their hardware or kernel root cause instead of dismissing
  them as noise.
- **Require verifiable evidence.** Never claim ABBA, parity, or KLD validation is complete unless the underlying run
  output is available, reproducible, and tied to the candidate and baseline revisions.

### 3. Security & Supply-Chain Assurance
- **Keep every release gate intact.** Releases must flow through `.github/workflows/release.yml` with clean uncached
  builds, Windows Defender scanning (`tools/scan_release.ps1`) digest-pinned to the uploaded Windows archive,
  `release.json` manifest generation, and Ed25519 `minisign` signing (`release.json.minisig`).
- **Never weaken security controls.** Do not bypass Defender scans, disable signature or SHA-256 checks, unlock
  `uv.lock`, weaken Docker or server auth defaults, or advise users to disable antivirus protection.
- **Audit supply-chain and script surfaces.** Review every edit to installers (`install.*`, `uninstall.*`), workflows,
  network fetches, or subprocess execution for injection, path traversal, unpinned downloads, and unsafe defaults.

### 4. Architecture, Hygiene & Git Workflow
- **Design the end state first.** Read similar code and design the architecture before editing. Reuse or share existing
  implementations instead of duplicating fast paths. Do not propose features or optimizations before checking the
  architecture and testing them.
- **Read before answering.** Verify every claim against source code, logs, or measurements before stating a fact.
- **Run repository gates before committing.** Keep `tools/check_file_lines.py`, `tools/check_model_layering.py`, and
  `pytest tools/test_release_manifest.py tools/test_release_bench.py` passing. Keep `version-ada-lts.txt` pure LF and
  matching the `Basalt-Ada-LTS-v*` tag format.
- **Prevent duplicate work.** Check open issues and PRs before opening a new one.
- **Keep the model registry synchronized.** When adding a row to `src/models/registry_table.cpp`, update `shapes[]` in `tests/program/model_registry_test.cpp`, `MODELS` in `tools/check_benchmarks.py`, `docs/models/models.json` and `docs/models/index.md`. Place specific `hf_config` matches before the fallback for identical shapes. Run `tools/test_model_registry.py` and `tools/test_model_metadata.py`.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge for larger commits so commit titles stay intact; squash is fine for small fixes.
- **Keep changes public-ready.** Do not push, tag, or publish releases without maintainer approval.
- **Don't write tools nobody asked for.**

## Where things live

| Path | What it holds |
|---|---|
| `src\`, `include\`, `cmake\`, `tests\`, `tools\`, `data\`, `assets\`, `serve\` | the engine, its tests, each model's code and the server |
| `docs\` | model, configuration and platform pages |
| `notes\` | `ADA_PORT_NOTES.md` (the sm_89 port's decisions); a working checkout also keeps its own status notes here |

`CONTRIBUTING.md` remains the engineering rulebook. Model packs and serve profiles are machine-local and are not
tracked: pass the pack path to `basalt serve`.

## Agent skills

### Issue tracker

GitHub Issues on this repository, driven through the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical defaults, label strings equal to their role names. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.


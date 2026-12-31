# Basalt-Ada-LTS

**Verification-gated, security-hardened local LLM inference engine for NVIDIA Ada Lovelace (`sm_89`) GPUs.**

`Basalt-Ada-LTS` ([marcellobarile/Basalt-Ada-LTS](https://github.com/marcellobarile/Basalt-Ada-LTS)) is an independent, stability-focused Ada Lovelace (`sm_89`) release line built on native C++/CUDA 13 kernels, multi-tier memory management, speculative decoding, and an OpenAI- and Anthropic-compatible serving stack.

> **Why an independent LTS line?**
> This project originated from [FahadAlAlawi/Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40) and upstream [Basalt](https://github.com/jesdga95/basalt), both of which move rapidly with upstream primarily targeting `sm_90+`/Blackwell. To give Ada (`sm_89`) users predictable quality, measurable speed, and verifiable binaries, `Basalt-Ada-LTS` ingests upstream changes selectively and gates every release on four engineering checks:
> 1. **Bit-exact `sm_89` kernel parity** across model heads, GDN/attention, and MoE kernels before release.
> 2. **Interleaved ABBA performance regression checks** ([tools/release_bench.py](tools/release_bench.py), `A1, B1, B2, A2` against the previous release on Ada hardware; throughput drops over 3% or acceptance drops over 2 pp are investigated before shipping, with full tables in every release note).
> 3. **Automated Windows Defender scanning** ([tools/scan_release.ps1](tools/scan_release.ps1)) on both the archive and extracted files, digest-pinned to the uploaded artifact.
> 4. **Signed release manifests** (`release.json` + Ed25519 `minisign` signature `release.json.minisig` with commit SHA, byte sizes, and SHA-256 digests).

[Installation](#installation) | [Quick Start](#quick-start) | [Security & Verification](#security--supply-chain-verification) | [Performance](#performance) | [Supported Hardware & Models](#supported-hardware--models) | [Interface](#interface--visual-preview) | [Documentation](#documentation)

<br />

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/img/console-light.webp">
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/console-dark.webp">
    <img src="docs/img/console-dark.webp" alt="Basalt-Ada-LTS Web Console — Ada Lithograph Dual Theme with Adaptive Prompt Routing Telemetry" width="100%" />
  </picture>
</p>

---

## At a Glance

| Specification | Details |
| :--- | :--- |
| **Target Architecture** | NVIDIA Ada Lovelace (`sm_89` only) — GeForce RTX 40-Series, RTX 6000 Ada, L4, L40, L40S |
| **Runtime & Platforms** | Windows 10/11 x64, Linux x64 (glibc 2.38+), Linux Arm64 (discrete Ada GPU), Docker (CUDA 13) |
| **API Compatibility** | OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`), Anthropic (`/v1/messages`), OpenAPI 3.1 (`/openapi.json`, `/docs`) |
| **Core Engine** | C++/CUDA 13.0+, AVX2 / AVX-512 / NEON CPU MoE pool, multi-GPU peer/split/tensor modes |
| **Memory & KV Cache** | 3-tier placement (GPU VRAM, System RAM, NVMe SSD); 6 KV-cache formats (`fp16`, `int8`, `nvfp4`, `q4_0`, `k8v4`, `k8v5`) |
| **Speculative Decoding** | DFlash 2, MTP, adaptive wide suffix/tree drafting, grammar-constrained verification |
| **Release Assurance** | `sm_89` parity suite + interleaved ABBA benchmark gate (`tools/release_bench.py`) + Windows Defender scan (`tools/scan_release.ps1`) + Ed25519 `minisign` signed manifests |
| **License** | MIT ([LICENSE](LICENSE)) |

---

## Key Capabilities

| Capability | Description |
| :--- | :--- |
| **Ada-Tuned CUDA Kernels** | Dedicated `sm_89` compute paths including INT8 tensor-core MXFP8/MXFP4 prefill, 2-stage L2-hinted MXFP8 MoE decode tiles, Ada 2a STQ prompt GEMM, and fused GDN/attention kernels. |
| **Bit-Exact CPU MoE Acceleration** | Shared per-batch/per-expert MXFP8 activation prep, next-layer L3 expert warming between layer doorbells, and register-tiled AVX2 sparse down projections for VRAM-spilled MoE models. |
| **Multi-Tier Memory & Elastic KV** | Distributes model experts and KV cache across GPU VRAM, System RAM, and NVMe SSD with elastic KV pools, prompt checkpoints, and conversation caching. |
| **Continuous Multi-Agent Batching** | Concurrent slot scheduling (`--max-running`), session affinity headers for agentic workflows, and background prompt reads alongside active decode slots. |
| **Standards-Based Serving & Controls** | OpenAI, Anthropic, Responses, and llama.cpp/KoboldCpp routes; API-key authentication (`--api-key` / `--api-key-file`); operational endpoints (`/health`, `/metrics`, `/pause`, `/wake`, `/v1/load`, `/v1/unload`). |
| **Multimodal & Tool Calling** | Native text, image, and optional FFmpeg-backed video input, structured JSON/GBNF grammar enforcement, reasoning/thinking controls, and a built-in multilingual web console (including RTL Arabic). |

---

## Installation

Choose the deployment path that matches your environment. For complete step-by-step instructions, manual/air-gapped setup, and troubleshooting, see the [Installation Guide](docs/install.md).

### Prerequisites

| Requirement | Minimum |
| :--- | :--- |
| **GPU** | NVIDIA Ada Lovelace (`sm_89`) — see [Supported GPUs](#supported-gpus) |
| **NVIDIA Driver** | R580+ (Linux: `580.95.05+`; on Linux 615-series, `615.71.09+` is required) |
| **CUDA Runtime Libraries** | cuBLAS 13 (`cublas64_13.dll` + `cublasLt64_13.dll` on Windows; `libcublas.so.13` + `libcublasLt.so.13` on Linux) — installed automatically by the setup script |
| **Operating System** | Windows 10 1903+ x64 (with [VC++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)) or Linux x64/Arm64 with glibc 2.38+ / `GLIBCXX_3.4.32` (Ubuntu 24.04+) |
| **Python Environment** | Python 3.12–3.14 managed via [uv](https://docs.astral.sh/uv/getting-started/installation/) (`uv sync --locked`) — installed automatically by the setup script |

### Option 1: Prebuilt Release Archive (Recommended)

Release archives do not bundle NVIDIA CUDA runtime libraries or a Python environment. Each archive includes an automated setup script that provisions cuBLAS 13, optional FFmpeg shared libraries (for video input), `uv`, and `.venv`, then runs `basalt doctor`.

1. **Download and verify** the archive for your platform (`windows-x64`, `linux-x64`, or `linux-arm64`) along with `release.json` and `release.json.minisig` from [GitHub Releases](https://github.com/marcellobarile/Basalt-Ada-LTS/releases). Verify the signature and SHA-256 hash before extraction ([Release Manifest Verification](docs/release-manifest.md)).
2. **Extract the archive** and run the setup script from the extracted root directory:

   **Windows (PowerShell or Command Prompt):**
   ```powershell
   .\Install-Basalt.bat
   # or, directly via PowerShell (bypasses default Restricted policy for this command only):
   powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1
   ```
   *(Or double-click `Install-Basalt.bat` in File Explorer. Flags such as `-SkipFfmpeg` can be passed to either command.)*

   **Linux (x64 / Arm64, no `sudo` required):**
   ```bash
   ./install.sh
   ```

   Common installer options:
   - Skip optional FFmpeg video libraries: `.\Install-Basalt.bat -SkipFfmpeg` / `./install.sh --skip-ffmpeg`
   - Force re-install of cuBLAS/FFmpeg into `bin/`: `.\Install-Basalt.bat -Force` / `./install.sh --force`
   - Skip `uv` or `basalt doctor`: `-SkipUv` / `--skip-uv`, `-SkipDoctor` / `--skip-doctor`
   - Uninstall runtime artifacts (preserving `models/` and `basalt_config.json`): `.\Uninstall-Basalt.bat` (or `powershell -NoProfile -ExecutionPolicy Bypass -File .\uninstall.ps1`) / `./uninstall.sh` (supports `-DryRun`/`--dry-run`, `-Yes`/`--yes`, `-RemoveUv`/`--remove-uv`; see [Uninstalling](docs/install.md#7-uninstalling))

### Option 2: Docker (Hardened Container)

Build a self-contained CUDA 13 image with the compiled engine, server, `.venv`, and FFmpeg libraries (no GPU required at build time):

```bash
docker build -t basalt .
docker run -d --name basalt --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=0 \
  --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges --pids-limit 2048 \
  -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" -v "$PWD/secrets:/run/secrets:ro" \
  -p 127.0.0.1:8080:8080 basalt --api-key-file /run/secrets/api_key
```

Ensure `appdata/basalt` is writable by uid/gid `1000` (`sudo chown -R 1000:1000 appdata/basalt`). See [Container Image](docs/platforms.md#container-image) for rootless Docker, Podman, and multi-GPU details.

### Option 3: Build from Source

Recommended for Ubuntu 22.04 (glibc 2.35), custom toolchains, or environments requiring full build provenance from reviewed source. See [Building from Source](docs/building.md) (requires CMake 3.30+ for presets or 3.24+ manual, CUDA Toolkit 13.0+, Ninja, and GCC 13+ on Linux or Visual Studio 2022 / MSVC 19.44+ on Windows).

---

## Quick Start

From your extracted release (or built repository) directory:

### 1. Verify the Runtime Environment

```powershell
# Windows
.\bin\basalt.exe doctor
```
```bash
# Linux
./bin/basalt doctor
```

Resolve any reported driver, cuBLAS, or Python dependency issues before loading a model.

### 2. Download a Model Pack

Download a `.basalt` pack into `models/` (check available packs and disk requirements in [Supported Models](#supported-models)):

```bash
uv tool run --from huggingface-hub hf download \
  jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

Community GSQ-RCO GGUFs can also be converted locally with `tools/convert/convert.py` ([Model Files](docs/model-file.md)).

### 3. Create `basalt_config.json`

Create `basalt_config.json` alongside `pyproject.toml`:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen4-35B-A3B-NVFP4.basalt",
      "alias": "qwen4",
      "gpu": 0,
      "kv": "int8",
      "max-context": 8192
    }
  ],
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```

### 4. Start the Server

```powershell
# Windows
.\bin\basalt.exe serve --config basalt_config.json
```
```bash
# Linux
./bin/basalt serve --config basalt_config.json
```

For production or networked deployments, pass `--api-key-file /path/to/key` (or `--api-key`) and `--health-loading 503` for readiness probes. See [Configuration](docs/configuration/index.md) and [Running Basalt](docs/running.md).

### 5. Verify Health and Send a Request

Poll `/health` until `"loaded": true`, then query the OpenAI-compatible API:

```bash
curl -s http://127.0.0.1:8080/health

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Summarize NVIDIA Ada Lovelace in two sentences."}],
    "max_tokens": 128
  }'
```

Open `http://127.0.0.1:8080` for the web console, or `http://127.0.0.1:8080/docs` for the interactive OpenAPI 3.1 reference.

---

## Security & Supply-Chain Verification

- **Signed Release Manifests:** Every release produced by [.github/workflows/release.yml](.github/workflows/release.yml) generates `release.json` (schema 1, tag, commit SHA, minimum driver, exact byte sizes, and SHA-256 digests) and signs it with an Ed25519 `minisign` key (`release.json.minisig`). Always verify the signature against the maintainer's independently obtained public key and validate archive hashes before extraction ([Release Manifest Guide](docs/release-manifest.md)).
- **Automated Windows Defender Scanning:** Before any draft assets are uploaded, a dedicated Windows CI job updates Defender intelligence and runs custom `DisableRemediation` scans on both the Windows ZIP archive and its extracted contents ([tools/scan_release.ps1](tools/scan_release.ps1)), cross-checking the scanned SHA-256 digest during upload.
- **Upstream Issue #118 Transparency:** [Upstream issue #118](https://github.com/FahadAlAlawi/Basalt-RTX40/issues/118) reported a Windows Defender alert on upstream `v0.3.18` whose root cause remained unresolved upstream. Keep Windows Defender enabled at all times, verify signed release manifests before running prebuilt binaries, or [build from reviewed source](docs/building.md) if your security policy requires local compilation.
- **Runtime Hardening:** Use `--api-key-file` for authentication, bind to `127.0.0.1` behind a TLS reverse proxy, and use `POST /pause` (`{"unload": true}`) / `POST /wake` when coordinating exclusive GPU ownership with other workloads.

---

## Performance

> **Note:** Benchmark figures are reproducible measurements on specific hardware configurations and depend on model pack, quantization, KV format, context length, power limit, and expert placement.

### Basalt-Ada-LTS Optimizations & Regression Gates (RTX 4070 SUPER + i9-13900KF)

All optimizations below are bit-exact against reference kernels and validated with interleaved ABBA benchmarks:

| Optimization | Scope | Measured Impact | Report |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B Hybrid-CPU MXFP8 Miss Scheduling** (`ac427067d`, [#2](https://github.com/marcellobarile/Basalt-Ada-LTS/issues/2)) | Spread MXFP8 down-projection cuts across experts on hybrid CPUs so short cuts run last; skip file read-ahead worker when all routed misses are in RAM | Fixed-cache `Qwen4-35B-A3B-MXFP8` (2,112 slots): final host wait `-34.2%` (`24.48 -> 16.11 us`), CPU phase `-1.3%`, wall tok/s `+0.81%` conv / `+0.41%` struct / `+0.28%` prose; `--wait-stats` CPU-late wait `-4.1%` | [Benchmark](docs/benchmarks/qwen4-cpu-misses/benchmark.md) |
| **Qwen4-35B-A3B `sm_89` GPU Decode Path** (`f41047ca2`, [#1](https://github.com/marcellobarile/Basalt-Ada-LTS/issues/1)) | 16B `cp.async.cg.L2::cache_hint` (`evict_first`) 2-stage MXFP8 MoE tiles + 100 KB SMEM carveout, `mid_chain_ada` 2048 + `skip_quant`, `hc_fused_a3b` fixes | MXFP8 4–8 row tile microbench `186–190 -> 407–426 GB/s`; `Qwen4-35B-A3B-MXFP8` `struct` `289.0 -> 299.8 tok/s` (`-1.04 ms/window`, `-4.0%`), `conv` `-0.56 ms/window`, `prose` `-0.34 ms/window` | [Benchmark](docs/benchmarks/qwen4-sm89-decode/benchmark.md) |
| **CPU MoE Memory, L3 Warming & AVX2 Sparse Down** (`6ef6fb515`) | Shared MXFP8 activation prep with 1 KB L1 tile, multi-expert `CpuWarm` (up to 4 experts / 16 MiB), branchless register-tiled AVX2 sparse `W_down` | Mistral 5 Nano MXFP4 `+10.4%` CPU pool BW / `+10.5% to +11.0%` decode tok/s (`conv 110.5 -> 122.6`, `prose 115.2 -> 127.4`, matched `struct 395.7 -> 437.3`); Qwen4-35B-A3B-MXFP8 `+10.4%` pool BW (`-17% to -32%` CPU-late waits) | [Benchmark](docs/benchmarks/cpu-moe-memory/benchmark.md) |
| **Adaptive Prompt Routing (`--short-read auto`)** (`2374a9e38`) | Dynamically routes short vs. long fresh prompt segments between decode windows and batched prefill from live timings | Mistral 5 Nano warm TTFT `-9.9%` across 6 prompt sizes (`-24.7%` on medium sizes; `6–14%` regression on two longer sizes); Qwen4 stays at 32 tokens within run variation | [Benchmark](docs/benchmarks/adaptive-short-read/benchmark.md) |

#### Configuring Adaptive Prompt Routing

Omit `short-read` (or set `"short-read": "auto"` to override a numeric `engine` default) to let supported Mistral 5 and Qwen4 setups tune their prompt-segment cutoff from live timings (disabled under `--reproducible`; set `"short-read": 0` to always prefer batched prefill, or pin a token count such as `320`). Live cutoff moves, calibration ring progress, best window/batch timings, and per-path throughput are tracked in the **Web Console** (**Prefill** badge and **Stats** tab), `GET /metrics` (`short_read`), and Prometheus (`basalt_short_read_*`):

```json
{
  "models": [
    {
      "model": "path/to/Mistral-5-Nano-Preview-MXFP4.basalt",
      "short-read": "auto"
    }
  ]
}
```

### Upstream Reference Benchmarks (RTX 4080 16 GB, v0.3.19)

Warm/steady-state results from the [upstream v0.3.19 benchmark update](https://github.com/FahadAlAlawi/Basalt-RTX40/commit/0788289a0) measured on an NVIDIA GeForce RTX 4080 16 GB, Intel Core i9-14900K, 64 GB DDR5, Windows 11 (cold startup pass excluded; see [upstream v0.3.19 release notes](https://github.com/FahadAlAlawi/Basalt-RTX40/releases/tag/Basalt-RTX40-v0.3.19) for full methodology):

| Model / Pack | Prefill 32K (tok/s) | Decode: Conversation (tok/s) |
| :--- | ---: | ---: |
| Swift-Qwen4-35B-A3B NVFP4 (int8 KV) | 15,373.9 | 273.5 |
| [Qwen4-35B-A3B NVFP4](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40/blob/main/Qwen4-35B-A3B-NVFP4.basalt) (int8 KV) | 15,328.0 | 268.7 |
| Qwen4-35B-A3B GSQ-RCO-IQ3_S (int8 KV, MTP) | 11,107.7 | 272.0 |
| [Qwen4-35B-A3B MXFP8](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40/blob/main/Qwen4-35B-A3B-MXFP8.basalt) (int8 KV) | 12,069.4 | 197.6 |
| [Inkling 2 Mini](https://huggingface.co/FahadAlAlawi/Inkling-2-Mini-Basalt-RTX40/blob/main/Inkling-2-Mini-NVFP4-MX8.basalt) (fp8 KV) | 6,274.5 | 152.4 |
| [Qwen3.8-Flash-Next UD IQ3_XXS](https://huggingface.co/FahadAlAlawi/Qwen3.8-Flash-Next-Basalt-RTX40/blob/main/Qwen3.8-FN-UD-IQ3_XXS.basalt) (int8 KV) | 3,959.0 | 93.8 |
| Swift Qwen3.8-Flash-Next IQ3_S (int8 KV) | 4,370.3 | 96.0 |
| [Mistral 5 Nano Preview MXFP4](https://huggingface.co/FahadAlAlawi/Mistral-5-Nano-Basalt-RTX40) (fp8 KV) | 6,393.3 | 86.7 |
| [Muse Glimmer 1.5 30B IQ3_S](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-IQ3_S-Basalt-RTX40) (nvfp4 KV, spec 8) | 1,820.2 | 60.3 |
| [Gemma 4 26B A4B](https://huggingface.co/FahadAlAlawi/Gemma-4-Basalt-RTX40/blob/main/Gemma-4-26B-A4B-it-NVFP4-F8.basalt) (fp8 KV) | 7,967.6 | 210.4 |

<details>
<summary><strong>Qwen4-35B-A3B KV-Cache Format Benchmark at 256K Context (RTX 4080 16 GB, upstream v0.3.19)</strong></summary>

Measured on the RTX 4080 16 GB with `Qwen4-35B-A3B-NVFP4`, 262,144 context (sorted by KV cache VRAM at 256K):

| KV format | KV cache VRAM at 256K | Prefill 8K / 16K / 32K tok/s | Decode conv / struct / prose tok/s |
| :--- | ---: | ---: | ---: |
| `fp16` | 5.29 GiB | 11,375 / 14,438 / 14,814 | 263.6 / 563.6 / 210.1 |
| `int8` | 2.90 GiB | 11,461 / 14,936 / 15,328 | 280.7 / 589.3 / 217.1 |
| `k8v5` | 2.60 GiB | 10,863 / 14,253 / 14,787 | 260.8 / 564.4 / 211.6 |
| `k8v4` | 2.33 GiB | 11,136 / 14,520 / 15,434 | 247.7 / 567.5 / 221.2 |
| `nvfp4` | 1.75 GiB | 11,364 / 14,660 / 15,528 | 274.1 / 587.3 / 219.6 |
| `q4_0` | 1.75 GiB | 11,239 / 14,590 / 15,353 | 280.5 / 584.8 / 214.6 |

</details>

### Offline Benchmark Runner (Windows)

Windows release archives bundle `Run-Basalt-Ada-LTS-Bench.bat` and `Basalt-Ada-LTS-offline-bench-v1.ps1` at the archive root. Run it to benchmark any pack in `models\` across 8K/16K/32K prefill and `conv`/`struct`/`prose` decode (3 passes, seed 1) and export JSON and Markdown reports into `benchmarks\`. See [Offline Benchmark](docs/offline-benchmark.md).

---

## Memory Architecture & KV Cache

### Memory Tiers

| Tier | Role |
| :--- | :--- |
| **GPU VRAM** | Primary residence for dense weights, hot MoE experts, active KV cache, and scratch buffers. |
| **System RAM** | Hosts overflow MoE experts (computed via AVX2/AVX-512/NEON CPU pool or streamed over PCIe), prompt checkpoints, and parked conversations. |
| **NVMe SSD** | Storage-backed tier for supported conversation caches and disk-streamed KV workloads (`--kv-disk`). |

### KV-Cache Formats

| Format | Bytes / Cell / Layer | KV at 256K (Qwen4-35B-A3B) | Operational Profile |
| :--- | ---: | ---: | :--- |
| `fp16` | 2,048 | 5.44 GiB | Maximum fidelity; default |
| `int8` | 1,056 | 3.01 GiB | Recommended balance of VRAM, speed, and quality |
| `nvfp4` | 576 | 1.85 GiB | Compact 4-bit cache |
| `q4_0` | 576 | 1.85 GiB | Rotated 4-bit cache |
| `k8v4` | 816 | 2.44 GiB | Compact cache with distinct resident and streamed modes |
| `k8v5` | 928 | 2.71 GiB | Compressed on-card cache (does not support `--kv-resident`) |

See [Qwen4-35B-A3B Guide](docs/models/qwen4-35b-a3b.md) and [Placement & Memory](docs/configuration/placement.md) for model-specific format compatibility.

---

## Supported Hardware & Models

### Supported GPUs

Basalt-Ada-LTS targets NVIDIA Ada Lovelace (`sm_89`) exclusively:

| Segment | Supported GPUs |
| :--- | :--- |
| **Desktop** | GeForce RTX 4090, 4080 SUPER, 4080, 4070 Ti SUPER, 4070 Ti, 4070 SUPER, 4070, 4060 Ti, 4060 |
| **Laptop** | GeForce RTX 4090, 4080, 4070, 4060, 4050 Laptop GPUs |
| **Workstation & Data Center** | NVIDIA RTX 6000 Ada Generation, L40S, L40, L4 |

### Supported Models

Model packs are maintained by their respective authors and communities. Verify pack availability, hardware sizing, and licensing at each source.

| Model | Context | Input | Available pack(s) | Source |
| :--- | :--- | :--- | :--- | :--- |
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K | text, image, video | `Qwen3.8-FN-NVFP4-DQ6_K`, `Qwen3.8-FN-UD-IQ3_XXS` | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt), [RTX40 build](https://huggingface.co/FahadAlAlawi/Qwen3.8-Flash-Next-Basalt-RTX40) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | text, image | `DeepSeek-V4.1-Flash-1214-UD-IQ1_M`, `DeepSeek-V4.1-Flash-1214-01` + `-02` | [Hugging Face](https://huggingface.co/FahadAlAlawi/DeepSeek-V4.1-Flash-1214-Basalt-RTX40) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | text, image, video | `Qwen3.8-27B-QUASAR-NVFP4` | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | text, image, video | `Qwen4-35B-A3B-NVFP4`, `Qwen4-35B-A3B-MXFP8`, `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt), [RTX40 build](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Basalt-RTX40), [GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | text, image, video | `Qwen3.6-35B-A3B-NVFP4` | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | text, image | `Hy4-flash-NVFP4` | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | text, image | `Hy4.1-flash-NVFP4` | [Hugging Face](https://huggingface.co/jesdga/Hy4.1-flash-Basalt); [convert from BF16](docs/models/hy41-flash.md#pack) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | text, image | `Inkling-2-Mini-NVFP4-MX8` | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt), [RTX40 build](https://huggingface.co/FahadAlAlawi/Inkling-2-Mini-Basalt-RTX40) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | text | `ERNIE-5.5-Flash-Preview-MXFP4` | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) |
| [Gemma 4](docs/models/gemma4.md) | 262K | text, image | `Gemma-4-26B-A4B-it-NVFP4-F8`, `Gemma-4-31B-it-NVFP4-F8`, `Gemma-4-12B-it-F8` | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt), [RTX40 build](https://huggingface.co/FahadAlAlawi/Gemma-4-Basalt-RTX40) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | text | `GLM5.3-Flash-UD-IQ1_S`, `GLM5.3-Flash-UD-IQ2_XXS` | Converted from Unsloth GGUFs |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | text, image | `Mistral-5-Nano-Preview-MXFP4` | [Hugging Face](https://huggingface.co/FahadAlAlawi/Mistral-5-Nano-Basalt-RTX40) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | text, image, video | `Muse-Glimmer-1.5-30B-NVFP4`, `Muse-Glimmer-1.5-30B-STQ-*`, `Muse-Glimmer-1.5-30B-IQ3_S*` | [Hugging Face](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-Basalt-RTX40), [STQ packs](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt), [IQ3_S](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-IQ3_S-Basalt-RTX40), [IQ3_S uncensored](https://huggingface.co/FahadAlAlawi/Muse-Glimmer-1.5-30B-Uncensored-IQ3_S-Basalt-RTX40) |

Additional community packs:
- **Qwen4-35B-A3B Unbound v2.0** (`NVFP4`, `NVFP4-PLE-Q8_0`, `MXFP8`, `MXFP8-PLE-Q8_0`): [Hugging Face](https://huggingface.co/FahadAlAlawi/Qwen4-35B-A3B-Unbound-v2.0-Basalt-RTX40).
- **Mistral 5 Nano Preview:** 55.15 GiB MXFP4 pack; runs on 16 GB RTX 40-Series cards with expert homes in system RAM, supporting text, images (`--vision dynamic`), tool calling, MTP drafting, and up to 1M context ([Mistral 5 guide](docs/models/mistral5.md)).
- **Muse Glimmer 1.5 30B:** Supports NVFP4, dense STQ (`PAIR1`), and 16 GB IQ3_S packs (text-only and text + vision) with DFlash 2 drafting ([Muse Glimmer guide](docs/models/museglimmer.md)).
- **DeepSeek-V4.1-Flash:** Available as `UD-IQ1_M` (~260 GB) and two-part native MXFP4 (`-01` + `-02`, ~511 GB) with Engram table, DSpark drafter, and vision projector ([DeepSeek-V4.1 guide](docs/models/deepseek41.md)).

---

## Interface & Visual Preview

The built-in web console ships with the **Ada Lithograph** dual dark/light theme, a 3-column telemetry bench (**Decode**, **Prefill** with live adaptive cutoff badge, and **Basalt Strata** hexagonal expert map), an inline **GPU Vitals** strip, **Adaptive Prompt Routing** breakdown in **Stats**, and a full **Requests Inspector** for conversations, reasoning traces, and tool calls.

| Dark Console — Stats & Adaptive Prompt Routing | Light Console — Live Requests |
| :---: | :---: |
| ![Basalt-Ada-LTS Dark Console](docs/img/console-dark.webp) | ![Basalt-Ada-LTS Light Console](docs/img/console-light.webp) |

<p align="center">
  <img src="docs/img/requests-dark.webp" alt="Basalt-Ada-LTS Requests Inspector — Messages, Thinking, and Tool Calls" width="88%" />
</p>

<details>
<summary><strong>Benchmark &amp; Legacy Previews</strong></summary>
<br />
<div align="center">
  <img src="docs/img/Benchmark_EN.gif" alt="Basalt-Ada-LTS Benchmark Preview" width="700" />
  <br />
  <img src="docs/img/basalt-qwen4-35b-a3b.webp" alt="Qwen4-35B-A3B Benchmark Summary" width="400" />
</div>
</details>

---

## Documentation

| Category | Guide | Description |
| :--- | :--- | :--- |
| **Deployment** | [Installation Guide](docs/install.md) | Automated, manual, offline, and container installation walkthroughs. |
| | [Release Verification](docs/release-manifest.md) | `minisign` signature checks, SHA-256 verification, and Defender scan policy. |
| | [Supported Platforms](docs/platforms.md) | OS/glibc/driver baselines, Docker hardening, FFmpeg, and WSL2 notes. |
| | [Building from Source](docs/building.md) | Toolchain setup, CMake presets, and single-model builds. |
| **Operations** | [Running Basalt](docs/running.md) | Server lifecycle, concurrency, session affinity, logging, and GPU pause/wake. |
| | [Configuration Reference](docs/configuration/index.md) | `basalt_config.json` v2 schema, CLI flags, placement, and diagnostics. |
| | [Example Configurations](docs/configuration/examples.md) | Production-ready single-model and multi-model configuration templates. |
| | [API Reference](docs/api.md) | OpenAI, Anthropic, Responses, streaming, auth, and OpenAPI 3.1 endpoints. |
| | [Metrics](docs/metrics.md) | Prometheus `/metrics` and `/v1/status` observability reference. |
| **Models & Tools** | [Models Overview](docs/models/index.md) | Architecture matrix, context limits, drafters, vision, and KV support. |
| | [Model Files & Conversion](docs/model-file.md) | `.basalt` container format and GGUF/checkpoint conversion workflow. |
| | [Offline Benchmark](docs/offline-benchmark.md) | Windows offline benchmark runner parameters and outputs. |
| **Architecture** | [Multi-GPU Execution](docs/architecture/multi-gpu.md) | Peer, split, and tensor-parallel execution across Ada cards. |
| | [Continuous Batching](docs/architecture/batching.md) | Slot scheduling, KV pooling, and lossless identity rules. |

---

## Project Background & Attribution

- Ada Lovelace (`sm_89`) adaptation originated from [FahadAlAlawi/Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40).
- Core inference engine adapted from [Basalt](https://github.com/jesdga95/basalt).

Acknowledgments to the projects that made this work possible: [Basalt](https://github.com/jesdga95/basalt), [Strata](https://github.com/Niko1221/Strata), [Infernix](https://github.com/Wallawalla47/Infernix), [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), and [NInfer](https://github.com/Neroued/ninfer).

Contributions are welcome — please review [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue or pull request.

## License

MIT License. See [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for details.

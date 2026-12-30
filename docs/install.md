# Installation Guide

This guide covers installing **Basalt-Ada-LTS** from a verified release archive, configuring runtime dependencies (automatically or manually), deploying via Docker, and validating your first served model.

If your environment requires building from source (for example, Ubuntu 22.04 with glibc 2.35, custom toolchains, or strict source-only provenance policies), follow [Building from Source](building.md).

---

## 1. System Requirements

Verify your host meets the Ada Lovelace (`sm_89`) baseline before installing:

| Component | Windows x64 | Linux x64 / Arm64 |
| :--- | :--- | :--- |
| **GPU** | NVIDIA Ada Lovelace (`sm_89`) — RTX 40-Series, RTX 6000 Ada, L4, L40, L40S | NVIDIA Ada Lovelace (`sm_89`) |
| **NVIDIA Driver** | Current R580+ driver | `580.95.05+` (on 615-series drivers, `615.71.09+` is required to avoid reply looping) |
| **OS & System Runtime** | Windows 10 1903+ x64 + [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) | glibc `2.38+` and `GLIBCXX_3.4.32` (Ubuntu 24.04+ or equivalent) |
| **CUDA Runtime** | `cublas64_13.dll`, `cublasLt64_13.dll` (CUDA 13) | `libcublas.so.13`, `libcublasLt.so.13` (CUDA 13) |
| **Python Runtime** | Python 3.12–3.14 via [uv](https://docs.astral.sh/uv/getting-started/installation/) | Python 3.12–3.14 via [uv](https://docs.astral.sh/uv/getting-started/installation/) |
| **Video Input (Optional)** | FFmpeg 6–9 shared DLLs | FFmpeg 6–9 shared libraries |

Run `nvidia-smi` first to confirm your GPU and driver version. Note that the CUDA version printed by `nvidia-smi` reflects driver capability only — it does not guarantee cuBLAS 13 libraries are installed. See [Platforms](platforms.md) for WSL2 and Arm64 notes.

---

## 2. Download and Verify the Release Archive

1. Open [Basalt-Ada-LTS Releases](https://github.com/marcellobarile/Basalt-Ada-LTS/releases) and expand **Assets**.
2. Download the archive for your platform (`windows-x64.zip`, `linux-x64.tar.gz`, or `linux-arm64.tar.gz`) together with `release.json` and `release.json.minisig`.
3. **Verify before extracting** (see [Release Manifest](release-manifest.md) for full details):
   - Verify the Ed25519 manifest signature with the maintainer's independently obtained minisign public key:
     ```bash
     minisign -Vm release.json -x release.json.minisig -P TRUSTED_PUBLIC_KEY
     ```
   - Compare the archive's SHA-256 hash and exact byte size against its entry in `release.json`:
     ```powershell
     # Windows (PowerShell)
     Get-FileHash -Algorithm SHA256 -LiteralPath .\basalt-ada-lts-vX.Y.Z-windows-x64.zip
     (Get-Item .\basalt-ada-lts-vX.Y.Z-windows-x64.zip).Length
     ```
     ```bash
     # Linux
     sha256sum basalt-ada-lts-vX.Y.Z-linux-x64.tar.gz
     stat -c %s basalt-ada-lts-vX.Y.Z-linux-x64.tar.gz
     ```
4. Extract the archive and open a terminal in the extracted top-level directory containing `bin/`, `serve/`, `pyproject.toml`, and `uv.lock`.

---

## 3. Install Runtime Dependencies

Release archives intentionally exclude NVIDIA cuBLAS libraries, FFmpeg, and the Python `.venv` environment to keep downloads portable and license-clean.

### Option A: Automated Setup Script (Recommended)

Run the bundled setup script from the extracted archive root:

| Platform | Command |
| :--- | :--- |
| **Windows (Recommended)** | `.\Install-Basalt.bat` *(or double-click `Install-Basalt.bat` in File Explorer)* |
| **Windows (PowerShell direct)** | `powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1` |
| **Linux (x64 / Arm64)** | `./install.sh` *(portable; requires no `sudo`)* |

> **Windows PowerShell Execution Policy:** Default Windows systems have PowerShell script execution set to `Restricted` (or `RemoteSigned` with Mark-of-the-Web on downloaded ZIPs), so running `.\install.ps1` directly fails with `running scripts is disabled on this system`. Use `.\Install-Basalt.bat` or `powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1`—both scope the bypass to that single command without changing your system execution policy. You can pass any `install.ps1` flags directly to `Install-Basalt.bat` (for example, `.\Install-Basalt.bat -SkipFfmpeg`). On enterprise hosts where Group Policy (`MachinePolicy` / `UserPolicy`) blocks all unsigned scripts, use [Option B: Manual or Air-Gapped Setup](#option-b-manual-or-air-gapped-setup).

**What the setup script performs:**

1. **cuBLAS 13 (`bin/`):** Copies `cublas64_13.dll` + `cublasLt64_13.dll` (Windows) or `libcublas.so.13` + `libcublasLt.so.13` (Linux) from an existing local CUDA 13 installation if found; otherwise downloads NVIDIA's official CUDA 13.0.2 redistributable, verifies its SHA-256 checksum, and extracts the runtime libraries into `bin/`.
2. **Optional FFmpeg Runtime (`bin/`):** Downloads compatible LGPL FFmpeg shared libraries (with SHA-256 verification) into `bin/` to enable video input. Skip with `-SkipFfmpeg` / `--skip-ffmpeg` if video input is not needed.
3. **Python Environment (`.venv/`):** Installs `uv` if missing and runs `uv sync --locked` against `uv.lock` to provision an isolated Python 3.12–3.14 environment in `.venv/`. Keep `.venv/` in place beside `pyproject.toml`.
4. **Preflight Diagnostics:** Executes `basalt doctor` to validate the GPU, NVIDIA driver, cuBLAS 13, FFmpeg, and Python runtime packages.

#### Setup Script Options

| Windows (`install.ps1`) | Linux (`install.sh`) | Behavior |
| :--- | :--- | :--- |
| `-Root DIR` | `--root DIR` | Target Basalt installation directory (default: script directory). |
| `-CudaVersion VER` | `--cuda-version VER` | NVIDIA CUDA redistributable version for cuBLAS 13 (default: `13.0.2`). |
| `-Force` | `--force` | Re-copy or re-download cuBLAS and FFmpeg libraries even if already present in `bin/`. |
| `-SkipFfmpeg` | `--skip-ffmpeg` | Do not install optional FFmpeg shared libraries for video input. |
| `-SkipUv` | `--skip-uv` | Skip installing `uv` and running `uv sync --locked`. |
| `-SkipDoctor` | `--skip-doctor` | Skip running `basalt doctor` at completion. |
| `-Help` | `-h`, `--help` | Display usage help and exit. |

### Option B: Manual or Air-Gapped Setup

Use these steps if you manage dependencies through corporate mirrors, system packages, or offline hosts:

1. **Provision cuBLAS 13:**
   - **Windows:** Copy `cublas64_13.dll` and `cublasLt64_13.dll` (from CUDA Toolkit 13 or NVIDIA's `libcublas` redistributable) into `bin\` beside `basalt.exe`, or ensure the CUDA 13 `bin` directory is on `PATH`.
   - **Linux:** Place `libcublas.so.13` and `libcublasLt.so.13` in `bin/` (release binaries include `$ORIGIN` in `RUNPATH` and search `bin/` via `DynLib::open_app`), or install them on the system loader path (`ldconfig` / `LD_LIBRARY_PATH`).
2. **Optional FFmpeg 6–9 (for video input):**
   - **Windows:** Place shared FFmpeg 6–9 DLLs (`avformat-*.dll`, `avcodec-*.dll`, `avutil-*.dll`, `swscale-*.dll`) in `bin\` or on `PATH`.
   - **Linux:** Install your distribution's runtime packages (for example, `libavformat60` and siblings on Ubuntu 24.04) or place shared `.so` libraries in `bin/`.
3. **Create the locked Python environment:**
   ```bash
   uv sync --locked
   ```
4. **Run diagnostics:**
   ```powershell
   # Windows
   .\bin\basalt.exe doctor
   ```
   ```bash
   # Linux
   ./bin/basalt doctor
   ```

Resolve any failed check before proceeding to model setup.

---

## 4. Container Deployment (Docker / Podman)

To deploy in a containerized environment on a CUDA 13 base image (with `.venv` and FFmpeg preinstalled):

```bash
docker build -t basalt .
mkdir -p appdata/basalt models
sudo chown -R 1000:1000 appdata/basalt

docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" \
  -p 127.0.0.1:8080:8080 basalt
```

Place `basalt_config.json` in `appdata/basalt/` and reference packs by their container mount path (`/models/<pack>.basalt`). For read-only root filesystems, `--cap-drop ALL`, `--api-key-file`, and rootless Podman instructions, see [Container Image](platforms.md#container-image).

---

## 5. Download a Model and Launch the Server

1. **Download a `.basalt` pack** into `models/` (verify free disk space against the [pack listing](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/main)):
   ```bash
   uv tool run --from huggingface-hub hf download \
     jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
   ```
2. **Create `basalt_config.json`** next to `pyproject.toml` (on Windows, ensure File Explorer does not append `.txt`):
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
3. **Check the configuration and start the server** ([configuration check](configuration/config-check.md)):
   ```powershell
   # Windows
   .\bin\basalt.exe config check basalt_config.json
   .\bin\basalt.exe serve --config basalt_config.json
   ```
   ```bash
   # Linux
   ./bin/basalt config check basalt_config.json
   ./bin/basalt serve --config basalt_config.json
   ```

---

## 6. Validate the Deployment

Leave the server terminal open and verify readiness from a second terminal:

1. **Check `/health`** until `"loaded": true` (the HTTP listener binds immediately while weights load in the background):
   ```bash
   curl -s http://127.0.0.1:8080/health
   ```
2. **Send a test completion request:**
   ```bash
   curl -s http://127.0.0.1:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen4",
       "messages": [{"role": "user", "content": "Reply with OK if you are ready."}],
       "max_tokens": 32
     }'
   ```
3. **Connect clients or open the console:**
   - **Web Console:** `http://127.0.0.1:8080`
   - **OpenAPI 3.1 Docs:** `http://127.0.0.1:8080/docs`
   - **OpenAI Clients:** Base URL `http://127.0.0.1:8080/v1`, model `qwen4`
   - **Anthropic Clients:** Base URL `http://127.0.0.1:8080`, route `/v1/messages`

Stop the server with `Ctrl+C`. On subsequent runs, start directly from Step 5.3.

---

## 7. Uninstalling

Basalt-Ada-LTS is portable and creates no Windows Registry entries, system services, or root-owned files.

### Automated Uninstall Script

Stop any running `basalt` server, then run the bundled uninstaller from the installation root:

| Platform | Command |
| :--- | :--- |
| **Windows (Recommended)** | `.\Uninstall-Basalt.bat` *(or double-click `Uninstall-Basalt.bat`)* |
| **Windows (PowerShell direct)** | `powershell -NoProfile -ExecutionPolicy Bypass -File .\uninstall.ps1` |
| **Linux (x64 / Arm64)** | `./uninstall.sh` |

By default, the uninstaller removes:
- the private Python environment (`.venv/`),
- installed cuBLAS 13 and FFmpeg shared libraries in `bin/`, and
- user runtime logs and disk-tier caches (`%USERPROFILE%\.cache\basalt` on Windows; `~/.cache/basalt` on Linux).

To prevent accidental data loss, `models/`, `basalt_config.json`, and `bin/basalt*` executables are **preserved**. After uninstalling, back up any model packs or configs you want to keep and delete the installation folder manually if you want a full removal.

#### Uninstaller Options

| Windows (`uninstall.ps1`) | Linux (`uninstall.sh`) | Behavior |
| :--- | :--- | :--- |
| `-Root DIR` | `--root DIR` | Target Basalt installation directory (default: script directory). |
| `-KeepCache` | `--keep-cache` | Preserve user logs and disk-tier cache (`~/.cache/basalt`). |
| `-KeepVenv` | `--keep-venv` | Preserve `.venv/`. |
| `-KeepLibs` | `--keep-libs` | Preserve installed cuBLAS 13 and FFmpeg libraries in `bin/`. |
| `-RemoveUv` | `--remove-uv` | Also clean `uv` cache and remove `uv` / `uvx` binaries from user bin directories (opt-in). |
| `-DryRun` | `--dry-run` | Preview what would be removed without deleting any files. |
| `-Yes` | `-y`, `--yes` | Skip the confirmation prompt for unattended automation. |
| `-Help` | `-h`, `--help` | Display usage help and exit. |

### Manual Uninstall

```powershell
# Windows (PowerShell)
Remove-Item -LiteralPath "$env:USERPROFILE\.cache\basalt" -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath "C:\path\to\basalt-ada-lts-vX.Y.Z-windows-x64" -Recurse -Force
```

```bash
# Linux
rm -rf ~/.cache/basalt
rm -rf /path/to/basalt-ada-lts-vX.Y.Z-linux-x64
```

For Docker deployments, remove the container and image (`docker rm -f basalt && docker rmi basalt`), and delete your mounted `appdata/basalt/` directory if you no longer need the logs or conversation cache.

---

## 8. Troubleshooting

| Symptom | Cause & Resolution |
| :--- | :--- |
| **PowerShell blocks `.\install.ps1` (`running scripts is disabled on this system`)** | Run `.\Install-Basalt.bat` or `powershell -NoProfile -ExecutionPolicy Bypass -File .\install.ps1` (scopes bypass to that command only). If your policy is `RemoteSigned` and the downloaded ZIP carries Mark-of-the-Web, run `Unblock-File .\install.ps1, .\uninstall.ps1` first. If enterprise Group Policy enforces `AllSigned` / `Restricted`, follow [Option B: Manual Setup](#option-b-manual-or-air-gapped-setup). |
| **Missing `cublas64_13.dll` or `libcublas.so.13`** | Re-run `.\Install-Basalt.bat -Force` / `./install.sh --force`, or verify the CUDA 13 library path is in `bin/`, `PATH` (Windows), or `ldconfig` / `LD_LIBRARY_PATH` (Linux) and reopen your terminal. |
| **Windows binary fails before `doctor` runs** | Install the [Visual C++ v14 Redistributable (x64)](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). |
| **`GLIBC_2.38` or `GLIBCXX_3.4.32` not found (Linux)** | Release archives are built on Ubuntu 24.04. On Ubuntu 22.04 or older distributions, use the [Docker image](platforms.md#container-image) or [build from source](building.md). |
| **Linux replies loop or output garbled text** | Upgrade NVIDIA 615-series drivers to `615.71.09` or newer (or use an R580 `580.95.05+` driver). |
| **`SIGSEGV` on startup under WSL2** | Remove any Linux `libnvidia-compute-*` package installed inside WSL2 so the Windows driver's `/usr/lib/wsl/lib` is used cleanly ([WSL2 notes](platforms.md#wsl2)). |
| **Video input disabled** | Run `basalt doctor` to inspect FFmpeg loading, or re-run the setup script without `-SkipFfmpeg` / `--skip-ffmpeg`. |
| **Server exits immediately on model load** | Check the first error in the terminal log: verify the pack path inside `basalt_config.json` and ensure VRAM/RAM fits your configured `--max-context` and `--kv` format. |

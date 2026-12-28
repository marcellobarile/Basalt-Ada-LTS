# Install Basalt from a release

## 1. Check your computer

Run `nvidia-smi`. If it cannot see your card, install or update the NVIDIA driver first. Check the GPU, driver,
CUDA 13 runtime libraries and operating system against the [platform requirements](platforms.md).
The CUDA version in the driver report alone does not tell you whether cuBLAS is installed.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), reopen the terminal and run `uv --version`.
The release contains a compiled engine. You can skip the compiler and CMake steps.

## 2. Verify and extract the engine

Use a [source build](building.md) if a signed release or trusted public key is unavailable.
Otherwise, open [this fork’s releases](https://github.com/marcellobarile/Basalt-RTX40/releases) and expand **Assets**. Choose the archive
whose name contains `windows-x64`, `linux-x64` or `linux-arm64` for your system.
[Verify the signed manifest and archive](release-manifest.md) before extracting anything.
Use **Extract All** on Windows or your archive manager on Linux. Open a terminal in the extracted folder
where you see `bin`, `serve`, `pyproject.toml` and `uv.lock` together.

Run the included setup script to install the remaining runtime dependencies in one step:

| System | Automatic setup |
| --- | --- |
| Windows | `.\install.ps1` (or double-click `Install-Basalt.bat`) |
| Linux (x64 / arm64) | `./install.sh` |

The setup script:
- copies NVIDIA cuBLAS 13 (`cublas64_13.dll` + `cublasLt64_13.dll` on Windows; `libcublas.so.13` + `libcublasLt.so.13` on Linux) from a local CUDA 13 installation if present, or downloads NVIDIA's official CUDA 13.0.2 redistributable with SHA-256 verification and places the runtime libraries into `bin/`;
- downloads compatible shared FFmpeg LGPL runtime libraries into `bin/` for video input (pass `-SkipFfmpeg` / `--skip-ffmpeg` to skip);
- installs `uv` if missing and runs `uv sync --locked` to create the private Python environment in `.venv` (leave `.venv` in place);
- runs `basalt doctor` to verify the GPU, driver, cuBLAS, FFmpeg and Python environment.

To set up manually instead, run `uv sync --locked`, place the cuBLAS 13 libraries in `bin/` (or on `PATH` / the system loader path), and check the installation before downloading a model:

| System | Command |
| --- | --- |
| Windows | `.\bin\basalt.exe doctor` |
| Linux | `./bin/basalt doctor` |

Resolve any failed check first. If Windows reports a missing cuBLAS DLL, re-run `.\install.ps1` or check that the CUDA 13 library folder
is on PATH and reopen PowerShell after changing it.

## 3. Load one model

Check free disk space against the [pack size](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/tree/main).
In the same folder, run the download command below. It creates the `models` folder.

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

Create a plain text file named `basalt_config.json` next to `pyproject.toml`. On Windows, show file extensions
and check that the name does not end in `.txt`. Paste the following into the file and save it.

```json
{
  "version": 2,
  "models": [{"model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192}],
  "server": {"port": 8080}
}
```

| System | Start the server |
| --- | --- |
| Windows | `.\bin\basalt.exe serve --config basalt_config.json` |
| Linux | `./bin/basalt serve --config basalt_config.json` |

## 4. Check that it works

Leave the terminal open. Visit <http://127.0.0.1:8080/health> in a browser. The server can answer before the
weights are ready. Refresh until `loaded` is true. If the server exits, look for the first error in the terminal.
For a missing pack, check the filename inside `models` against the path in the JSON file.

Set your OpenAI-compatible client's base URL to `http://127.0.0.1:8080/v1` and model to `qwen4`.
Or send the [sample request](../README.md#quick-start) from a second terminal. Stop the server with Ctrl+C
in the first terminal. Next time, reopen the same folder and run only the start command in step 3.

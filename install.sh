#!/usr/bin/env bash
# Installs Basalt-Ada-LTS runtime dependencies on Linux (x64 and arm64):
#   - uv (if missing) and the locked Python environment (.venv via `uv sync --locked`)
#   - NVIDIA cuBLAS 13 runtime libraries (libcublas.so.13, libcublasLt.so.13) into bin/
#   - Optional FFmpeg 6-9 shared libraries (video input) into bin/
#   - Runs ./bin/basalt doctor to verify the installation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_VERSION="13.0.2"
FORCE=0
SKIP_FFMPEG=0
SKIP_UV=0
SKIP_DOCTOR=0

usage() {
    cat <<'EOF'
Basalt-Ada-LTS Linux Installer

Usage:
  ./install.sh [--root DIR] [--cuda-version 13.0.2] [--force] [--skip-ffmpeg] [--skip-uv] [--skip-doctor]

Options:
  --root DIR          Basalt installation root (default: script directory).
  --cuda-version VER  NVIDIA CUDA redistributable version for cuBLAS 13 (default: 13.0.2).
  --force             Re-copy or re-download cuBLAS / FFmpeg libraries even if already present.
  --skip-ffmpeg       Skip installing optional FFmpeg shared libraries for video input.
  --skip-uv           Skip installing uv and running 'uv sync --locked'.
  --skip-doctor       Skip running './bin/basalt doctor' at the end.
  -h, --help          Show this message.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)
            [[ $# -ge 2 ]] || { echo "error: --root requires a directory" >&2; exit 2; }
            ROOT="$(cd "$2" && pwd)"; shift 2 ;;
        --cuda-version)
            [[ $# -ge 2 ]] || { echo "error: --cuda-version requires a value" >&2; exit 2; }
            CUDA_VERSION="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        --skip-ffmpeg) SKIP_FFMPEG=1; shift ;;
        --skip-uv) SKIP_UV=1; shift ;;
        --skip-doctor) SKIP_DOCTOR=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

BIN_DIR="$ROOT/bin"
mkdir -p "$BIN_DIR"

TMP_DIRS=()
cleanup() {
    for d in "${TMP_DIRS[@]:-}"; do
        [[ -n "$d" && -d "$d" ]] && rm -rf "$d"
    done
}
trap cleanup EXIT

step() { printf '\n==> %s\n' "$1"; }
info() { printf '    %s\n' "$1"; }
warn() { printf '    [WARN] %s\n' "$1" >&2; }

ARCH_RAW="$(uname -m)"
case "$ARCH_RAW" in
    x86_64|amd64)
        CUDA_ARCH="linux-x86_64"
        FFMPEG_ARCH="linux64"
        SYS_LIB_DIRS=("/usr/lib/x86_64-linux-gnu" "/usr/lib64" "/usr/lib")
        ;;
    aarch64|arm64)
        CUDA_ARCH="linux-sbsa"
        FFMPEG_ARCH="linuxarm64"
        SYS_LIB_DIRS=("/usr/lib/aarch64-linux-gnu" "/usr/lib64" "/usr/lib")
        ;;
    *)
        echo "error: unsupported Linux architecture: $ARCH_RAW (expected x86_64 or aarch64)" >&2
        exit 1
        ;;
esac

download_file() {
    local url="$1" dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --retry-delay 2 --progress-bar -A "basalt-ada-lts-install" -o "$dest" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --show-progress -U "basalt-ada-lts-install" -O "$dest" "$url"
    else
        echo "error: curl or wget is required to download $url" >&2
        return 1
    fi
}

find_python() {
    if [[ -x "$ROOT/.venv/bin/python" ]]; then
        printf '%s\n' "$ROOT/.venv/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        command -v python3
    else
        echo "error: Python 3 is required (install python3 or run without --skip-uv)" >&2
        return 1
    fi
}

verify_sha256() {
    local file="$1" expected="$2" label="$3"
    [[ -n "$expected" ]] || return 0
    local actual=""
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$file" | awk '{print tolower($1)}')"
    else
        local py; py="$(find_python)"
        actual="$("$py" -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$file")"
    fi
    local want="${expected,,}"
    if [[ "$actual" != "$want" ]]; then
        echo "error: SHA-256 mismatch for $label: expected $want, got $actual" >&2
        return 1
    fi
    info "Verified SHA-256 (${actual:0:16}...)"
}

check_driver() {
    step "Checking NVIDIA GPU driver"
    if command -v nvidia-smi >/dev/null 2>&1; then
        local line
        line="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || true)"
        if [[ -n "$line" ]]; then
            info "Detected GPU / driver: $line"
        else
            warn "nvidia-smi did not report a GPU. Verify your NVIDIA driver (R580 or newer)."
        fi
    else
        warn "nvidia-smi not found. Install or update the NVIDIA driver (R580 or newer) before running Basalt."
    fi
    if [[ -d /usr/lib/wsl/lib && -f /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1 ]]; then
        warn "WSL2 detected with Linux libnvidia-ptxjitcompiler.so.1 in /usr/lib/x86_64-linux-gnu; see docs/platforms.md#wsl2 if startup crashes."
    fi
}

resolve_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
        return 0
    fi
    for p in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
        if [[ -x "$p" ]]; then
            export PATH="$(dirname "$p"):$PATH"
            printf '%s\n' "$p"
            return 0
        fi
    done
    return 1
}

install_python_env() {
    if [[ "$SKIP_UV" -eq 1 ]]; then
        step "Skipping uv and Python environment (--skip-uv)"
        return
    fi
    step "Setting up Python environment with uv sync --locked"
    local uv_bin=""
    if ! uv_bin="$(resolve_uv)"; then
        info "uv not found; installing uv from https://astral.sh/uv/install.sh ..."
        if command -v curl >/dev/null 2>&1; then
            curl -LsSf https://astral.sh/uv/install.sh | sh
        elif command -v wget >/dev/null 2>&1; then
            wget -qO- https://astral.sh/uv/install.sh | sh
        else
            echo "error: curl or wget is required to install uv" >&2
            exit 1
        fi
        uv_bin="$(resolve_uv)" || { echo "error: uv installed, but not found on PATH; reopen your shell and re-run ./install.sh" >&2; exit 1; }
    fi
    info "Using uv: $uv_bin"
    (cd "$ROOT" && "$uv_bin" sync --locked)
}

find_local_cublas_dir() {
    local candidates=()
    [[ -n "${CUDA_PATH:-}" ]] && candidates+=("$CUDA_PATH/lib64" "$CUDA_PATH/targets/x86_64-linux/lib" "$CUDA_PATH/targets/sbsa-linux/lib")
    [[ -n "${CUDA_HOME:-}" ]] && candidates+=("$CUDA_HOME/lib64")
    local d
    for d in /usr/local/cuda-13*/lib64 /usr/local/cuda/lib64 "${SYS_LIB_DIRS[@]}"; do
        [[ -d "$d" ]] && candidates+=("$d")
    done
    for d in "${candidates[@]}"; do
        if [[ -f "$d/libcublas.so.13" && -f "$d/libcublasLt.so.13" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    return 1
}

install_cublas() {
    step "Installing NVIDIA cuBLAS 13 libraries into bin/"
    if [[ "$FORCE" -eq 0 && -f "$BIN_DIR/libcublas.so.13" && -f "$BIN_DIR/libcublasLt.so.13" ]]; then
        info "libcublas.so.13 and libcublasLt.so.13 are already in $BIN_DIR (use --force to replace)."
        return
    fi
    if [[ "$FORCE" -eq 0 ]] && command -v ldconfig >/dev/null 2>&1; then
        local cache
        cache="$(ldconfig -p 2>/dev/null || true)"
        if grep -q 'libcublas\.so\.13' <<<"$cache" && grep -q 'libcublasLt\.so\.13' <<<"$cache"; then
            info "System cuBLAS 13 is already registered with ldconfig (use --force to copy into $BIN_DIR)."
            return
        fi
    fi

    local local_dir=""
    if local_dir="$(find_local_cublas_dir)"; then
        info "Copying cuBLAS 13 libraries from $local_dir"
        cp -L "$local_dir/libcublas.so.13" "$BIN_DIR/libcublas.so.13"
        cp -L "$local_dir/libcublasLt.so.13" "$BIN_DIR/libcublasLt.so.13"
        info "Installed libcublas.so.13 and libcublasLt.so.13 into $BIN_DIR"
        return
    fi

    local py base_url manifest_url meta rel_path sha256
    py="$(find_python)"
    base_url="https://developer.download.nvidia.com/compute/cuda/redist"
    manifest_url="$base_url/redistrib_${CUDA_VERSION}.json"
    info "Fetching NVIDIA CUDA $CUDA_VERSION redistributable manifest ($CUDA_ARCH)..."
    meta="$("$py" - "$manifest_url" "$CUDA_ARCH" <<'PY'
import json, sys, urllib.request
req = urllib.request.Request(sys.argv[1], headers={"User-Agent": "basalt-ada-lts-install"})
with urllib.request.urlopen(req, timeout=60) as r:
    data = json.load(r)
pkg = data.get("libcublas", {}).get(sys.argv[2])
if not pkg or not pkg.get("relative_path"):
    sys.exit(f"libcublas entry for {sys.argv[2]} not found in {sys.argv[1]}")
print(pkg["relative_path"])
print(pkg.get("sha256", ""))
PY
)"
    rel_path="$(printf '%s\n' "$meta" | sed -n '1p')"
    sha256="$(printf '%s\n' "$meta" | sed -n '2p')"

    local tmpdir archive
    tmpdir="$(mktemp -d)"
    TMP_DIRS+=("$tmpdir")
    archive="$tmpdir/libcublas.tar.xz"
    info "Downloading $rel_path..."
    download_file "$base_url/$rel_path" "$archive"
    verify_sha256 "$archive" "$sha256" "NVIDIA libcublas archive"

    mkdir -p "$tmpdir/extract"
    tar -xJf "$archive" -C "$tmpdir/extract" --wildcards --no-anchored 'libcublas.so.13*' 'libcublasLt.so.13*'
    local src_a src_b
    src_a="$(find "$tmpdir/extract" -name 'libcublas.so.13' | head -n 1)"
    src_b="$(find "$tmpdir/extract" -name 'libcublasLt.so.13' | head -n 1)"
    if [[ -z "$src_a" || -z "$src_b" ]]; then
        echo "error: expected libcublas.so.13 and libcublasLt.so.13 not found in archive" >&2
        exit 1
    fi
    cp -L "$src_a" "$BIN_DIR/libcublas.so.13"
    cp -L "$src_b" "$BIN_DIR/libcublasLt.so.13"
    info "Installed libcublas.so.13 and libcublasLt.so.13 into $BIN_DIR"
}

ffmpeg_present() {
    local pairs=("63:63:61:10" "62:62:60:9" "61:61:59:8" "60:60:58:7")
    local row f c u s
    for row in "${pairs[@]}"; do
        IFS=':' read -r f c u s <<<"$row"
        if [[ -e "$BIN_DIR/libavformat.so.$f" && -e "$BIN_DIR/libavcodec.so.$c" && \
              -e "$BIN_DIR/libavutil.so.$u" && -e "$BIN_DIR/libswscale.so.$s" ]]; then
            return 0
        fi
    done
    if command -v ldconfig >/dev/null 2>&1; then
        local cache
        cache="$(ldconfig -p 2>/dev/null || true)"
        for row in "${pairs[@]}"; do
            IFS=':' read -r f c u s <<<"$row"
            if grep -q "libavformat\.so\.$f" <<<"$cache" && grep -q "libavcodec\.so\.$c" <<<"$cache" && \
               grep -q "libavutil\.so\.$u" <<<"$cache" && grep -q "libswscale\.so\.$s" <<<"$cache"; then
                return 0
            fi
        done
    fi
    return 1
}

install_ffmpeg() {
    if [[ "$SKIP_FFMPEG" -eq 1 ]]; then
        step "Skipping optional FFmpeg libraries (--skip-ffmpeg)"
        return
    fi
    step "Installing FFmpeg shared libraries into bin/ (video input)"
    if [[ "$FORCE" -eq 0 ]] && ffmpeg_present; then
        info "Compatible FFmpeg 6-9 libraries are already available (use --force to replace)."
        return
    fi

    local py meta name url digest
    if ! py="$(find_python)"; then
        warn "Skipping FFmpeg download (Python 3 unavailable). Install your distro's ffmpeg package for video input."
        return
    fi
    info "Checking latest compatible FFmpeg LGPL shared build ($FFMPEG_ARCH)..."
    if ! meta="$("$py" - "$FFMPEG_ARCH" <<'PY'
import json, re, sys, urllib.request
arch = sys.argv[1]
pat = re.compile(rf"^ffmpeg-n([6-9])\.[0-9]+-latest-{re.escape(arch)}-lgpl-shared-.*\.tar\.xz$")
req = urllib.request.Request(
    "https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/tags/latest",
    headers={"User-Agent": "basalt-ada-lts-install"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    data = json.load(r)
matches = []
for a in data.get("assets", []):
    m = pat.match(a.get("name", ""))
    if m:
        matches.append((int(m.group(1)), a))
if not matches:
    sys.exit("no matching FFmpeg 6-9 LGPL shared archive found")
matches.sort(key=lambda x: x[0], reverse=True)
asset = matches[0][1]
digest = asset.get("digest") or ""
if digest.startswith("sha256:"):
    digest = digest[7:]
print(asset["name"])
print(asset["browser_download_url"])
print(digest)
PY
)"; then
        warn "Could not query FFmpeg release metadata (video input will remain disabled)."
        warn "On Debian/Ubuntu you can instead run: sudo apt-get install -y ffmpeg"
        return
    fi
    name="$(printf '%s\n' "$meta" | sed -n '1p')"
    url="$(printf '%s\n' "$meta" | sed -n '2p')"
    digest="$(printf '%s\n' "$meta" | sed -n '3p')"

    local tmpdir archive
    tmpdir="$(mktemp -d)"
    TMP_DIRS+=("$tmpdir")
    archive="$tmpdir/$name"
    info "Downloading $name..."
    if ! download_file "$url" "$archive"; then
        warn "Failed to download $name (video input will remain disabled)."
        return
    fi
    if ! verify_sha256 "$archive" "$digest" "$name"; then
        warn "FFmpeg checksum verification failed; skipping FFmpeg installation."
        return
    fi
    mkdir -p "$tmpdir/extract"
    if ! tar -xJf "$archive" -C "$tmpdir/extract" --wildcards --no-anchored 'lib/*.so*'; then
        warn "Failed to extract FFmpeg libraries (video input will remain disabled)."
        return
    fi
    local libdir
    libdir="$(find "$tmpdir/extract" -type d -name 'lib' | head -n 1)"
    if [[ -n "$libdir" ]]; then
        cp -a "$libdir"/lib*.so* "$BIN_DIR/"
        info "Installed FFmpeg shared libraries into $BIN_DIR"
    else
        warn "No lib/ directory found in $name."
    fi
}

run_doctor() {
    if [[ "$SKIP_DOCTOR" -eq 1 ]]; then
        step "Skipping basalt doctor (--skip-doctor)"
        return
    fi
    if [[ ! -x "$BIN_DIR/basalt" ]]; then
        warn "$BIN_DIR/basalt not found; skipping doctor check."
        return
    fi
    step "Verifying installation with basalt doctor"
    "$BIN_DIR/basalt" doctor
}

check_driver
install_python_env
install_cublas
install_ffmpeg
run_doctor

printf '\nBasalt-Ada-LTS setup complete.\n'

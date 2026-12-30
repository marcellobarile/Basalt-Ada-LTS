#!/usr/bin/env bash
# Removes Basalt-Ada-LTS installed runtime artifacts on Linux (x64 and arm64):
#   - Private Python environment (.venv/)
#   - Installed NVIDIA cuBLAS 13 and FFmpeg shared libraries in bin/
#   - User runtime cache and engine logs (~/.cache/basalt)
#   - Optionally uv itself (only when --remove-uv is passed)
#
# Preserves models/, basalt_config.json, and bin/basalt* executables so user data is not deleted accidentally.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KEEP_CACHE=0
KEEP_VENV=0
KEEP_LIBS=0
REMOVE_UV=0
DRY_RUN=0
ASSUME_YES=0

usage() {
    cat <<'EOF'
Basalt-Ada-LTS Linux Uninstaller

Usage:
  ./uninstall.sh [--root DIR] [--keep-cache] [--keep-venv] [--keep-libs] [--remove-uv] [--dry-run] [-y|--yes]

Options:
  --root DIR     Basalt installation root (default: script directory).
  --keep-cache   Keep user logs and disk-tier cache (~/.cache/basalt).
  --keep-venv    Keep the private Python environment (.venv/).
  --keep-libs    Keep installed cuBLAS 13 and FFmpeg shared libraries in bin/.
  --remove-uv    Also clean uv cache and remove uv / uvx from ~/.local/bin or ~/.cargo/bin.
  --dry-run      Show what would be removed without deleting anything.
  -y, --yes      Skip the confirmation prompt.
  -h, --help     Show this message.

Note: models/, basalt_config.json, and bin/basalt* executables are never deleted by this script.
To remove the installation folder completely after uninstalling, delete the directory manually.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --root)
            [[ $# -ge 2 ]] || { echo "error: --root requires a directory" >&2; exit 2; }
            ROOT="$(cd "$2" && pwd)"; shift 2 ;;
        --keep-cache) KEEP_CACHE=1; shift ;;
        --keep-venv) KEEP_VENV=1; shift ;;
        --keep-libs) KEEP_LIBS=1; shift ;;
        --remove-uv) REMOVE_UV=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -y|--yes) ASSUME_YES=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

BIN_DIR="$ROOT/bin"
VENV_DIR="$ROOT/.venv"
CACHE_DIR="${HOME:+${HOME}/.cache/basalt}"

step() { printf '\n==> %s\n' "$1"; }
info() { printf '    %s\n' "$1"; }
warn() { printf '    [WARN] %s\n' "$1" >&2; }

check_running_processes() {
    if command -v pgrep >/dev/null 2>&1; then
        local pids=""
        pids="$(pgrep -x basalt 2>/dev/null | tr '\n' ' ' || true)"
        if [[ -n "${pids// }" ]]; then
            if [[ "$DRY_RUN" -eq 1 ]]; then
                warn "Running basalt process(es) detected (PID: ${pids}). Stop the server before uninstalling."
            else
                echo "error: basalt is currently running (PID: ${pids}). Stop the server before uninstalling." >&2
                exit 1
            fi
        fi
    fi
}

collect_installed_libs() {
    LIBS=()
    [[ "$KEEP_LIBS" -eq 1 || ! -d "$BIN_DIR" ]] && return 0
    local f name
    shopt -s nullglob
    for f in "$BIN_DIR"/libcublas.so.13* "$BIN_DIR"/libcublasLt.so.13* \
             "$BIN_DIR"/libavformat.so* "$BIN_DIR"/libavcodec.so* \
             "$BIN_DIR"/libavutil.so* "$BIN_DIR"/libswscale.so* \
             "$BIN_DIR"/libswresample.so* "$BIN_DIR"/libavfilter.so* \
             "$BIN_DIR"/libavdevice.so* "$BIN_DIR"/libpostproc.so*; do
        name="$(basename "$f")"
        [[ -n "$name" ]] && LIBS+=("$f")
    done
    shopt -u nullglob
}

collect_uv_files() {
    UV_FILES=()
    [[ "$REMOVE_UV" -eq 1 && -n "${HOME:-}" ]] || return 0
    local d exe
    for d in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
        for exe in uv uvx; do
            [[ -e "$d/$exe" || -L "$d/$exe" ]] && UV_FILES+=("$d/$exe")
        done
    done
}

remove_path() {
    local target="$1" label="$2"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        info "[dry-run] Would remove ${label}: ${target}"
        return 0
    fi
    rm -rf -- "$target"
    info "Removed ${label}: ${target}"
}

check_running_processes

LIBS=()
collect_installed_libs
UV_FILES=()
collect_uv_files

HAS_VENV=0
[[ "$KEEP_VENV" -eq 0 && -d "$VENV_DIR" ]] && HAS_VENV=1
HAS_CACHE=0
[[ "$KEEP_CACHE" -eq 0 && -n "$CACHE_DIR" && -d "$CACHE_DIR" ]] && HAS_CACHE=1

step "Basalt-Ada-LTS uninstall plan (root: $ROOT)"
[[ "$HAS_VENV" -eq 1 ]] && info "Python environment: $VENV_DIR"
[[ "${#LIBS[@]}" -gt 0 ]] && info "Runtime libraries in bin/: ${#LIBS[@]} file(s)"
[[ "$HAS_CACHE" -eq 1 ]] && info "User cache and logs: $CACHE_DIR"
if [[ "$REMOVE_UV" -eq 1 ]]; then
    if [[ "${#UV_FILES[@]}" -gt 0 ]]; then
        info "uv binaries: ${UV_FILES[*]}"
    else
        info "uv binaries: none found in ~/.local/bin or ~/.cargo/bin"
    fi
fi
info "Preserved: models/, basalt_config.json, and bin/basalt* executables"

if [[ "$HAS_VENV" -eq 0 && "${#LIBS[@]}" -eq 0 && "$HAS_CACHE" -eq 0 && "$REMOVE_UV" -eq 0 ]]; then
    printf '\nNothing to remove. Basalt-Ada-LTS runtime artifacts are already clean.\n'
    exit 0
fi

if [[ "$DRY_RUN" -eq 0 && "$ASSUME_YES" -eq 0 ]]; then
    printf '\nProceed with removing the items listed above? [y/N] '
    read -r reply
    case "$reply" in
        [yY]|[yY][eE][sS]) ;;
        *) printf 'Uninstall cancelled.\n'; exit 0 ;;
    esac
fi

if [[ "$HAS_VENV" -eq 1 ]]; then
    step "Removing private Python environment (.venv/)"
    remove_path "$VENV_DIR" "Python environment"
fi

if [[ "${#LIBS[@]}" -gt 0 ]]; then
    step "Removing installed cuBLAS / FFmpeg libraries from bin/"
    for lib in "${LIBS[@]}"; do
        remove_path "$lib" "runtime library"
    done
fi

if [[ "$HAS_CACHE" -eq 1 ]]; then
    step "Removing user cache and engine logs"
    remove_path "$CACHE_DIR" "user cache"
fi

if [[ "$REMOVE_UV" -eq 1 ]]; then
    step "Removing uv (--remove-uv)"
    if command -v uv >/dev/null 2>&1; then
        if [[ "$DRY_RUN" -eq 1 ]]; then
            info "[dry-run] Would run: uv cache clean"
        else
            uv cache clean >/dev/null 2>&1 && info "Cleaned uv cache" || true
        fi
    fi
    for f in "${UV_FILES[@]}"; do
        remove_path "$f" "uv binary"
    done
fi

printf '\n'
if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'Dry run complete. No files were deleted.\n'
else
    printf 'Basalt-Ada-LTS runtime artifacts removed.\n'
    printf 'To delete the remaining folder (after backing up models/ and basalt_config.json if needed), run:\n'
    printf '  rm -rf %q\n' "$ROOT"
fi

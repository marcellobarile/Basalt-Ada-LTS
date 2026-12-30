#!/usr/bin/env python3
"""Packs a built tree into the release archive: basalt-ada-lts-<version>-<platform>.tar.gz (linux-*) or .zip (windows-*).

Run from a tree that has been built (the executables are in bin/). The archive holds one top-level directory with the
executables, the server and the Python files it imports, the expert profiles, draft vocabularies and bench fixtures,
pyproject.toml and uv.lock (`uv sync` in the unpacked folder makes the server's environment), the licences and the docs.
No CUDA libraries and no Python environment are packed.

    python tools/package_release.py --tag Basalt-Ada-LTS-v0.5.0 --platform linux-x64 [--root DIR] [--out DIR]

This line's tags are `Basalt-Ada-LTS-v<major>.<minor>.<patch>` (an optional pre-release suffix such as `-beta.1` is
allowed) and must equal `version-ada-lts.txt` (the string the binaries report); the archive is
`basalt-ada-lts-v<major>.<minor>.<patch>[-<suffix>]-<platform>`. An older upstream-style tag
(`v0.3.1`, `v0.5.7-ada.0.3`) still packs as `basalt-<tag>-<platform>` against project()'s version.

Prints the archive's path.
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from pathlib import Path

EXECUTABLES = ("basalt", "basalt-bench", "basalt-device", "basalt-vision")
ADA_LTS_TAG = re.compile(r"Basalt-Ada-LTS-(v\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?)")   # this line's releases, optional -pre-release suffix
LEGACY_TAG = re.compile(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?")     # upstream-style tags from before the Ada-LTS names
PLATFORMS = ("linux-x64", "linux-arm64", "windows-x64", "windows-arm64")
TOOLS = ("tools/tokenizer.py", "tools/model_file.py", "tools/migrations/config_v1_to_v2.py",
         "tools/gguf_reader.py", "tools/gguf_writer.py", "tools/ggufq.py")   # the converter's own imports
FILES = ("pyproject.toml", "uv.lock", "LICENSE", "THIRD_PARTY_LICENSES", "README.md", "data/flags.toml")
# Windows archives carry the setup/uninstall scripts and offline benchmark wrapper at the root; Linux carries .sh scripts.
WINDOWS_FILES = (
    "Install-Basalt.bat",
    "install.ps1",
    "Uninstall-Basalt.bat",
    "uninstall.ps1",
    "Run-Basalt-Ada-LTS-Bench.bat",
    "Basalt-Ada-LTS-offline-bench-v1.ps1",
)
LINUX_FILES = ("install.sh", "uninstall.sh")
TREES = ("serve", "data/profiles", "data/draft-vocab", "data/bench", "docs", "tools/convert")
SKIP_DIRS = {"__pycache__", "tests", "img", "community", "assets"}   # docs/img, docs/community, docs/assets are web-only
SKIP_SUFFIXES = (".pyc", ".dll", ".lib", ".exp", ".pdb")           # build artifacts of the converter's optional DLL


def archive_name(tag: str, platform: str) -> str:
    """The packager and signer must agree on the exact filename, including prerelease suffixes."""
    if platform not in PLATFORMS or not (ADA_LTS_TAG.fullmatch(tag) or LEGACY_TAG.fullmatch(tag)):
        raise ValueError(f"invalid tag or platform: {tag!r}, {platform!r}")
    prefix = f"basalt-{tag}"
    if ADA_LTS_TAG.fullmatch(tag):
        prefix = "basalt-ada-lts-" + tag.removeprefix("Basalt-Ada-LTS-")
    return f"{prefix}-{platform}" + (".zip" if platform.startswith("windows") else ".tar.gz")


def members(root: Path, windows: bool) -> list[tuple[Path, str, bool]]:
    """(source, archive path inside the top directory, executable) for every file, in a fixed order."""
    out: list[tuple[Path, str, bool]] = []
    for name in EXECUTABLES:
        rel = f"bin/{name}{'.exe' if windows else ''}"
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing; build first")
        out.append((root / rel, rel, True))
    for rel in FILES + TOOLS:
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing")
        out.append((root / rel, rel, False))
    if windows:
        for rel in WINDOWS_FILES:
            if not (root / rel).is_file():
                sys.exit(f"package_release: {root / rel} is missing")
            out.append((root / rel, rel, False))
    else:
        for rel in LINUX_FILES:
            if not (root / rel).is_file():
                sys.exit(f"package_release: {root / rel} is missing")
            out.append((root / rel, rel, True))
    for tree in TREES:
        base = root / tree
        if not base.is_dir():
            sys.exit(f"package_release: {base} is missing")
        for p in sorted(base.rglob("*")):
            rel_parts = p.relative_to(root).parts
            if not p.is_file() or p.suffix in SKIP_SUFFIXES:
                continue
            # the skip list applies below the tree's own directory, not to the tree itself
            if any(part in SKIP_DIRS for part in p.relative_to(base).parts[:-1]):
                continue
            out.append((p, "/".join(rel_parts), False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="the release tag, v<major>.<minor>.<patch>")
    ap.add_argument("--platform", required=True,
                    choices=PLATFORMS)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="the built tree")
    ap.add_argument("--out", type=Path, default=Path("dist"))
    a = ap.parse_args()
    ada_lts = ADA_LTS_TAG.fullmatch(a.tag)
    if not ada_lts and not LEGACY_TAG.fullmatch(a.tag):
        sys.exit(f"package_release: tag {a.tag!r} is not of the form Basalt-Ada-LTS-v0.5.0")
    if ada_lts:
        # this line's own number is what the binaries report, in version-ada-lts.txt; project() stays upstream's
        reported = a.root / "version-ada-lts.txt"
        shown = reported.read_text(encoding="utf-8").strip() if reported.is_file() else "missing"
        if shown != a.tag:
            sys.exit(f"package_release: tag {a.tag} does not match version-ada-lts.txt ({shown})")
    else:
        cmake_text = (a.root / "CMakeLists.txt").read_text(encoding="utf-8")
        version = re.search(r"project\(basalt VERSION (\S+)", cmake_text)
        if not version or a.tag[1:].split("-")[0] != version.group(1):
            sys.exit(f"package_release: tag {a.tag} does not match the CMakeLists version {version and version.group(1)}")
    windows = a.platform.startswith("windows")
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / archive_name(a.tag, a.platform)
    top = path.name.removesuffix(".zip" if windows else ".tar.gz")
    files = members(a.root.resolve(), windows)
    if windows:
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for src, rel, _ in files:
                z.write(src, f"{top}/{rel}")
    else:
        with tarfile.open(path, "w:gz") as t:
            for src, rel, exe in files:
                info = t.gettarinfo(str(src), f"{top}/{rel}")
                info.uid = info.gid = 0
                info.uname = info.gname = "root"
                info.mode = 0o755 if exe else 0o644
                with open(src, "rb") as f:
                    t.addfile(info, f)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

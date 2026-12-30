#!/usr/bin/env python3
"""Writes release.json, the manifest of a release: the version, tag and commit, the CUDA toolkit and the lowest NVIDIA driver
release it needs, and the name, size and SHA-256 of every archive attached to the release.

    python tools/release_manifest.py --tag Basalt-Ada-LTS-v0.5.0 --commit SHA --assets DIR --meta DIR --out release.json

Every file in --assets is an asset; the manifest and its signature are written elsewhere. --meta holds one
`<platform>.json` per archive, written by that archive's build job: {"cuda_version": "13.0.2"}, the toolkit it was built
with. The lowest driver is the number in data/min-driver.txt. The format is described in docs/release-manifest.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from package_release import ADA_LTS_TAG, LEGACY_TAG, PLATFORMS, archive_name


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def manifest(tag: str, commit: str, assets: Path, meta: Path, min_driver: int) -> dict:
    m = ADA_LTS_TAG.fullmatch(tag)
    if not m and not LEGACY_TAG.fullmatch(tag):
        raise ValueError(f"invalid release tag {tag!r}")
    version = (m[1] if m else tag)[1:]
    expected = {archive_name(tag, platform): platform for platform in PLATFORMS}
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"commit {commit!r} is not a full SHA-1")
    files = sorted(assets.iterdir())
    if not files:
        raise ValueError(f"{assets} holds no files")
    out = []
    for p in files:
        if p.name not in expected or p.is_symlink() or not p.is_file():
            raise ValueError(f"{p.name} is not a release archive for {tag}")
        platform = expected[p.name]
        sidecar = meta / f"{platform}.json"
        if not sidecar.is_file():
            raise ValueError(f"{sidecar} is missing: the build of {p.name} wrote no toolkit version")
        cuda = json.loads(sidecar.read_text(encoding="utf-8")).get("cuda_version")
        if not isinstance(cuda, str) or not cuda:
            raise ValueError(f"{sidecar} has no cuda_version")
        out.append({"name": p.name, "platform": platform, "size": p.stat().st_size, "sha256": sha256_of(p),
                    "cuda_version": cuda})
    return {"schema": 1, "version": version, "tag": tag, "commit": commit, "min_driver": min_driver, "assets": out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--assets", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path, help="the folder of <platform>.json build sidecars")
    ap.add_argument("--min-driver-file", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "min-driver.txt",
                    help="the file holding the lowest NVIDIA driver release")
    a = ap.parse_args()
    try:
        doc = manifest(a.tag, a.commit, a.assets, a.meta, int(a.min_driver_file.read_text().strip()))
    except (ValueError, OSError) as e:
        sys.exit(f"release_manifest: {e}")
    a.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

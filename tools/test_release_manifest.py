import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import package_release as package
import release_manifest as rm

SHA = "a" * 40


@pytest.mark.parametrize("windows", [False, True])
def test_package_includes_bench_device_helper(tmp_path, windows, monkeypatch):
    suffix = ".exe" if windows else ""
    (tmp_path / "bin").mkdir()
    for name in set(package.EXECUTABLES) | {"basalt-device"}:
        (tmp_path / "bin" / (name + suffix)).touch()
    for rel in package.FILES + package.TOOLS + package.WINDOWS_FILES + package.LINUX_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for tree in package.TREES:
        (tmp_path / tree).mkdir(parents=True, exist_ok=True)

    entries = package.members(tmp_path, windows)
    executables = {rel for _, rel, exe in entries if exe}
    names = {rel for _, rel, _ in entries}
    assert f"bin/basalt-bench{suffix}" in executables
    assert f"bin/basalt-device{suffix}" in executables
    for rel in package.WINDOWS_FILES:
        assert (rel in names) == windows
    for rel in package.LINUX_FILES:
        assert (rel in names) == (not windows)
        assert (rel in executables) == (not windows)

    tag = "Basalt-Ada-LTS-v0.5.0-beta.1"
    (tmp_path / "version-ada-lts.txt").write_text(tag)
    platform = "windows-x64" if windows else "linux-arm64"
    out = tmp_path / "dist"
    monkeypatch.setattr(sys, "argv", ["package_release", "--tag", tag, "--root", str(tmp_path),
                                     "--platform", platform, "--out", str(out)])
    assert package.main() == 0
    (tmp_path / f"{platform}.json").write_text('{"cuda_version":"13.0.2"}')
    manifest = rm.manifest(tag, SHA, out, tmp_path, 580)
    assert manifest["version"] == "0.5.0-beta.1"
    asset, = manifest["assets"]
    top = f"basalt-ada-lts-v0.5.0-beta.1-{platform}"
    assert asset["name"] == top + (".zip" if windows else ".tar.gz")
    archive = out / asset["name"]
    assert asset["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) if windows else tarfile.open(archive) as packed:
        paths = packed.namelist() if windows else packed.getnames()
        assert set(paths) == {f"{top}/{name}" for name in names}


def test_container_image_ships_every_release_tree():
    dockerfile = (Path(__file__).parents[1] / "Dockerfile").read_text(encoding="utf-8").replace("\\\n", "")
    copied = {src for line in dockerfile.splitlines() if line.startswith("COPY --from=builder ") for src in line.split()[2:-1]}
    readable = dockerfile.split("chmod -R a+rX,go-w ")[1].split("&&")[0].split()
    trees = {tree.split("/")[0] for tree in package.TREES}
    assert {f"/opt/basalt/{tree}" for tree in trees} <= copied
    assert trees <= set(readable)


def folder(tmp_path):
    a, meta = tmp_path / "a", tmp_path / "meta"
    a.mkdir(); meta.mkdir()
    (a / "basalt-v1.2.3-linux-x64.tar.gz").write_bytes(b"abc")
    (a / "basalt-v1.2.3-windows-arm64.zip").write_bytes(b"")
    (meta / "linux-x64.json").write_text('{"cuda_version": "13.0.2"}')
    (meta / "windows-arm64.json").write_text('{"cuda_version": "13.5.0"}')
    return a, meta


def test_manifest_lists_every_asset_with_size_hash_and_toolkit(tmp_path):
    a, meta = folder(tmp_path)
    m = rm.manifest("v1.2.3", SHA, a, meta, 580)
    assert m["version"] == "1.2.3" and m["tag"] == "v1.2.3" and m["commit"] == SHA and m["min_driver"] == 580
    linux, win = m["assets"]
    assert linux["name"] == "basalt-v1.2.3-linux-x64.tar.gz" and linux["size"] == 3
    assert linux["sha256"] == hashlib.sha256(b"abc").hexdigest() and linux["cuda_version"] == "13.0.2"
    assert win["sha256"] == hashlib.sha256(b"").hexdigest() and win["cuda_version"] == "13.5.0"
    json.dumps(m)


@pytest.mark.parametrize("tag,commit", [("0.1.2", SHA), ("v1.2", SHA), ("v1.2.3", "abc")])
def test_bad_tag_or_commit(tmp_path, tag, commit):
    a, meta = folder(tmp_path)
    with pytest.raises(ValueError):
        rm.manifest(tag, commit, a, meta, 580)


def test_stray_file_missing_sidecar_and_empty_folder(tmp_path):
    a, meta = folder(tmp_path)
    (meta / "windows-arm64.json").unlink()
    with pytest.raises(ValueError, match="no.*toolkit"):
        rm.manifest("v1.2.3", SHA, a, meta, 580)
    (meta / "windows-arm64.json").write_text('{"cuda_version": "13.5.0"}')
    (a / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="not a release archive"):
        rm.manifest("v1.2.3", SHA, a, meta, 580)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no files"):
        rm.manifest("v1.2.3", SHA, empty, meta, 580)


@pytest.mark.parametrize("filename", [
    "basalt-ada-lts-v0.4.9-windows-x64.zip", "basalt-v0.5.0-windows-x64.zip",
    "basalt-ada-lts-v0.5.0-windows-x64.tar.gz", "basalt-ada-lts-v0.5.0-linux-x64.zip",
    "basalt-ada-lts-v0.5.0-unknown.zip",
])
def test_ada_lts_manifest_refuses_mismatched_asset(tmp_path, filename):
    (tmp_path / filename).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="not a release archive"):
        rm.manifest("Basalt-Ada-LTS-v0.5.0", SHA, tmp_path, tmp_path, 580)


@pytest.mark.skipif(not shutil.which("jq") or not shutil.which("bash"), reason="requires release runner tools")
def test_release_requires_all_platforms_and_exact_scanned_zip(tmp_path):
    root = Path(__file__).parents[1]
    jobs = yaml.safe_load((root / ".github/workflows/release.yml").read_text())["jobs"]
    upload = jobs["upload"]
    assert "defender" in upload["needs"]
    check = next(step for step in upload["steps"] if "WINDOWS_SHA256" in step.get("env", {}))
    assert check["env"]["WINDOWS_SHA256"] == "${{ needs.defender.outputs.digest }}"
    dist = tmp_path / "dist"
    meta = tmp_path / "meta"
    dist.mkdir()
    meta.mkdir()
    tag = "Basalt-Ada-LTS-v0.5.0"
    for row in jobs["build"]["strategy"]["matrix"]["include"]:
        platform = row["platform"]
        (dist / package.archive_name(tag, platform)).write_bytes(platform.encode())
        (meta / f"{platform}.json").write_text('{"cuda_version":"13.0.2"}')
    win = dist / package.archive_name(tag, "windows-x64")
    scanned = rm.sha256_of(win).upper()

    def run(digest):
        env = dict(os.environ, WINDOWS_SHA256=digest, TAG=tag, GITHUB_SHA=SHA)
        command = check["run"].replace("python3 tools/release_manifest.py", '"$PYTHON" "$MANIFEST"')
        env.update(PYTHON=sys.executable, MANIFEST=str(root / "tools/release_manifest.py"))
        return subprocess.run(["bash", "-c", command], cwd=tmp_path, env=env).returncode

    assert run(scanned) == 0
    assert run("") != 0
    win.write_bytes(b"changed")
    assert run(scanned) != 0
    (dist / package.archive_name(tag, "linux-x64")).unlink()
    assert run(rm.sha256_of(win)) != 0


@pytest.mark.skipif(not shutil.which("minisign") or not shutil.which("bash"), reason="requires minisign and bash")
def test_release_signs_and_verifies_the_named_signature(tmp_path):
    root = Path(__file__).parents[1]
    jobs = yaml.safe_load((root / ".github/workflows/release.yml").read_text())["jobs"]
    sign = next(step for step in jobs["upload"]["steps"] if "SIGN_KEY" in step.get("env", {}))
    # Minisign 2 defaults to .minisig2. Both the workflow and readers must use the attached .minisig.
    secret = tmp_path / "disposable.key"
    try:
        subprocess.run(["minisign", "-G", "-W", "-s", secret, "-p", "test.pub"], cwd=tmp_path, check=True)
        public = (tmp_path / "test.pub").read_text().splitlines()[-1]
        env = dict(os.environ, SIGN_KEY=secret.read_text(), PUBLIC_KEY=public, RUNNER_TEMP=".",
                   TAG="Basalt-Ada-LTS-v0.5.0")
    finally:
        secret.unlink(missing_ok=True)
    manifest = tmp_path / "release.json"
    manifest.write_text('{"schema":1}')
    subprocess.run(["bash", "-c", sign["run"]], env=env, cwd=tmp_path, check=True)
    assert not (tmp_path / "sign.key").exists()
    verify = ["minisign", "-Vm", "release.json", "-x", "release.json.minisig", "-P", public]
    subprocess.run(verify, cwd=tmp_path, check=True)
    manifest.write_text('{"schema":2}')
    assert subprocess.run(verify, cwd=tmp_path).returncode != 0


@pytest.mark.skipif(sys.platform != "win32" or not shutil.which("powershell.exe"), reason="Windows PowerShell test")
def test_install_ps1_copies_local_cublas_into_bin(tmp_path):
    root = Path(__file__).parents[1]
    script = root / "install.ps1"
    help_run = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Help"],
        capture_output=True, text=True, check=False,
    )
    assert help_run.returncode == 0 and "Basalt-Ada-LTS Windows Installer" in help_run.stdout

    fake_cuda = tmp_path / "cuda"
    (fake_cuda / "bin" / "x64").mkdir(parents=True)
    (fake_cuda / "bin" / "x64" / "cublas64_13.dll").write_bytes(b"cublas-test")
    (fake_cuda / "bin" / "x64" / "cublasLt64_13.dll").write_bytes(b"cublasLt-test")
    install_root = tmp_path / "install"
    install_root.mkdir()
    copied_script = install_root / "install.ps1"
    shutil.copy2(script, copied_script)
    env = dict(os.environ, CUDA_PATH=str(fake_cuda))
    # Run without -Root to verify default $PSScriptRoot resolution under Windows PowerShell 5.1 + [CmdletBinding()]
    run = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(copied_script),
         "-SkipFfmpeg", "-SkipUv", "-SkipDoctor"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stdout + "\n" + run.stderr
    assert (install_root / "bin" / "cublas64_13.dll").read_bytes() == b"cublas-test"
    assert (install_root / "bin" / "cublasLt64_13.dll").read_bytes() == b"cublasLt-test"


@pytest.mark.skipif(not shutil.which("bash"), reason="requires bash")
def test_install_sh_syntax_and_help():
    root = Path(__file__).parents[1]
    script = root / "install.sh"
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0
    if sys.platform != "win32":
        help_run = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True, check=False)
        assert help_run.returncode == 0 and "Basalt-Ada-LTS Linux Installer" in help_run.stdout


@pytest.mark.skipif(sys.platform != "win32" or not shutil.which("powershell.exe"), reason="Windows PowerShell test")
def test_uninstall_ps1_removes_runtime_and_preserves_user_data(tmp_path):
    root = Path(__file__).parents[1]
    script = root / "uninstall.ps1"
    help_run = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Help"],
        capture_output=True, text=True, check=False,
    )
    assert help_run.returncode == 0 and "Basalt-Ada-LTS Windows Uninstaller" in help_run.stdout

    install_root = tmp_path / "install"
    (install_root / "bin").mkdir(parents=True)
    copied_script = install_root / "uninstall.ps1"
    shutil.copy2(script, copied_script)
    (install_root / ".venv").mkdir()
    (install_root / ".venv" / "pyvenv.cfg").write_text("home = test\n")
    (install_root / "models").mkdir()
    (install_root / "models" / "pack.basalt").write_bytes(b"weights")
    (install_root / "basalt_config.json").write_text('{"version":2}\n')
    (install_root / "bin" / "basalt.exe").write_bytes(b"exe")
    (install_root / "bin" / "cublas64_13.dll").write_bytes(b"cublas")
    (install_root / "bin" / "cublasLt64_13.dll").write_bytes(b"cublasLt")
    (install_root / "bin" / "avformat-62.dll").write_bytes(b"ffmpeg")
    fake_home = tmp_path / "home"
    cache_dir = fake_home / ".cache" / "basalt"
    cache_dir.mkdir(parents=True)
    (cache_dir / "engine.log").write_text("log\n")

    env = dict(os.environ, USERPROFILE=str(fake_home))
    # Run without -Root to verify default $PSScriptRoot resolution under Windows PowerShell 5.1 + [CmdletBinding()]
    dry = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(copied_script), "-DryRun"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert dry.returncode == 0 and "Dry run complete" in dry.stdout, dry.stdout + "\n" + dry.stderr
    assert (install_root / ".venv").exists()
    assert (install_root / "bin" / "cublas64_13.dll").exists()
    assert cache_dir.exists()

    run = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(copied_script), "-Yes"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stdout + "\n" + run.stderr
    assert not (install_root / ".venv").exists()
    assert not (install_root / "bin" / "cublas64_13.dll").exists()
    assert not (install_root / "bin" / "cublasLt64_13.dll").exists()
    assert not (install_root / "bin" / "avformat-62.dll").exists()
    assert not cache_dir.exists()
    # User data and engine executables must remain untouched
    assert (install_root / "bin" / "basalt.exe").exists()
    assert (install_root / "models" / "pack.basalt").exists()
    assert (install_root / "basalt_config.json").exists()


@pytest.mark.skipif(not shutil.which("bash"), reason="requires bash")
def test_uninstall_sh_syntax_and_help():
    root = Path(__file__).parents[1]
    script = root / "uninstall.sh"
    assert subprocess.run(["bash", "-n", str(script)], check=False).returncode == 0
    if sys.platform != "win32":
        help_run = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True, check=False)
        assert help_run.returncode == 0 and "Basalt-Ada-LTS Linux Uninstaller" in help_run.stdout

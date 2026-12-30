# Release manifest

This fork's [release workflow](../.github/workflows/release.yml) requires a signed manifest.
A signature authenticates the manifest. The hash identifies the exact bytes that were signed.
Neither establishes that software is safe. Stop if your security software raises an alert.

## Verify before extraction

1. Obtain the fork maintainer’s minisign public key through an independently trusted channel.
   There is no verified public key for this fork in this checkout. Until you have one,
   [build from source](building.md). The original Basalt key belongs to a different project.
2. Download `release.json`, `release.json.minisig` and your archive from the same
   [Basalt-Ada-LTS release](https://github.com/marcellobarile/Basalt-Ada-LTS/releases).
3. Run `minisign -Vm release.json -x release.json.minisig -P TRUSTED_PUBLIC_KEY` with that key.
   Stop on any error. Check schema 1, the intended tag and its commit against the source you selected.
4. Find the exact archive name and platform in `assets`. Compare its byte size and full SHA-256
   with the signed values. On Windows use `Get-FileHash -Algorithm SHA256 -LiteralPath .\ARCHIVE.zip`
   and `(Get-Item .\ARCHIVE.zip).Length`. On Linux use `sha256sum ARCHIVE.tar.gz` and
   `stat -c %s ARCHIVE.tar.gz`. Substitute the actual filename. Reject missing or mismatched values.

## Format

```json
{
  "schema": 1,
  "version": "0.5.0",
  "tag": "Basalt-Ada-LTS-v0.5.0",
  "commit": "<40 hex digits>",
  "min_driver": 580,
  "assets": [
    {"name": "basalt-ada-lts-v0.5.0-linux-x64.tar.gz", "platform": "linux-x64", "size": 123456789,
     "sha256": "<64 hex digits>", "cuda_version": "13.0.2"}
  ]
}
```

- `schema` is the version of this format; a reader refuses a number it does not know.
- `version`, `tag` and `commit` name the release; `commit` is the commit the tag points to.
- `min_driver` is the lowest NVIDIA driver release (the major number, as in 580.xx) the archives run on; it is the number in `data/min-driver.txt`.
- `assets` has one entry per archive attached to the release, the manifest and signature excluded. `size` is in bytes. `cuda_version` is the CUDA toolkit that archive was built with, written by its build job from the build matrix.

`tools/release_manifest.py` writes the file from the folder of archives; `.github/workflows/release.yml` runs it and signs the result.

## Maintainer setup

Generate a dedicated [minisign](https://jedisct1.github.io/minisign/) Ed25519 key pair in a secure
environment for compatibility with the Ubuntu signing job. Use `minisign -G -E -W` on minisign 2
or `minisign -G -W` on 0.12. Keep the unencrypted secret key out of Git.
Configure the full private key file as the Actions secret `BASALT_SIGN_KEY` and its matching
one-line public key as the variable `BASALT_SIGN_PUBLIC_KEY`. Publish the public key independently
before distributing binaries. Restrict changes to main, tags and signing credentials.

Before relying on a Windows runner image, run `tools/scan_release.ps1` on a harmless text ZIP
there. Check for a successful update and both custom scans with unchanged engine and intelligence.
The [hosted image configuration](https://github.com/actions/runner-images/blob/main/images/windows/scripts/build/Configure-WindowsDefender.ps1)
disables real-time monitoring. [Custom scans with DisableRemediation](https://learn.microsoft.com/en-us/defender-endpoint/command-line-arguments-microsoft-defender-antivirus)
ignore file exclusions and scan archives. Capture their console output because detections from
these scans do not appear in Defender history. If the image cannot run the scans, keep uploads
blocked until a suitable runner is available.

Create the tag named in `version-ada-lts.txt` at the reviewed main commit and an empty draft release
for that tag. Dispatch the release workflow from main at that same commit. A separate Windows job runs
[Defender](../tools/scan_release.ps1) on the ZIP and its extracted files. If the scanner cannot
update, fails or reports a detection, investigate the run before retrying. The upload job checks
the scanned digest, verifies the manifest signature and attaches the three archives and both
manifest files. Review the draft before publishing. Investigate any partial upload before retrying.
The manifest signature is separate from Windows Authenticode.

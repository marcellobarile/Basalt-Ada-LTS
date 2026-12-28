# Release manifest

This fork's [release workflow](../.github/workflows/release.yml) requires a signed manifest.
A signature authenticates the manifest. The hash identifies the exact bytes that were signed.
Neither establishes that software is safe. Stop if your security software raises an alert.

## Verify before extraction

1. Obtain the fork maintainer’s minisign public key through an independently trusted channel.
   There is no verified public key for this fork in this checkout. Until you have one,
   [build from source](building.md). The original Basalt key belongs to a different project.
2. Download `release.json`, `release.json.minisig` and your archive from the same
   [fork release](https://github.com/marcellobarile/Basalt-RTX40/releases).
3. Run `minisign -Vm release.json -P TRUSTED_PUBLIC_KEY` with that key.
   Stop on any error. Check schema 1, the intended tag and its commit against the source you selected.
4. Find the exact archive name and platform in `assets`. Compare its byte size and full SHA-256
   with the signed values. On Windows use `Get-FileHash -Algorithm SHA256 -LiteralPath .\ARCHIVE.zip`
   and `(Get-Item .\ARCHIVE.zip).Length`. On Linux use `sha256sum ARCHIVE.tar.gz` and
   `stat -c %s ARCHIVE.tar.gz`. Substitute the actual filename. Reject missing or mismatched values.

## Format

```json
{
  "schema": 1,
  "version": "0.3.21",
  "tag": "Basalt-RTX40-v0.3.21",
  "commit": "<40 hex digits>",
  "min_driver": 580,
  "assets": [
    {"name": "basalt-rtx40-v0.3.21-linux-x64.tar.gz", "platform": "linux-x64", "size": 123456789,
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

Generate a dedicated [minisign](https://jedisct1.github.io/minisign/) key pair in a secure environment
(`minisign -G -W` for unattended signing). Keep the unencrypted secret key out of Git.
Configure the full private key file as the Actions secret `BASALT_SIGN_KEY` and its matching
one-line public key as the variable `BASALT_SIGN_PUBLIC_KEY`. Publish the public key independently
before distributing binaries. Restrict changes to main, tags and signing credentials.

Create the tag named in `version-rtx40.txt` at the reviewed main commit and an empty draft release
for that tag. Dispatch the release workflow from main at that same commit. A separate Windows job runs
[Defender](../tools/scan_release.ps1) on the ZIP and its extracted files. If the scanner cannot
update, fails or reports a detection, investigate the run before retrying. The upload job checks
the scanned digest, verifies the manifest signature and attaches the three archives and both
manifest files. Review the draft before publishing. Investigate any partial upload before retrying.
The manifest signature is separate from Windows Authenticode.

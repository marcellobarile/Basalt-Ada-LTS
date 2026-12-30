<#
.SYNOPSIS
    Installs Basalt-Ada-LTS runtime dependencies on Windows:
      - NVIDIA cuBLAS 13 DLLs (cublas64_13.dll, cublasLt64_13.dll) into bin\
      - Optional FFmpeg shared DLLs (video input) into bin\
      - uv (if missing) and the locked Python environment (.venv via uv sync --locked)
      - Runs bin\basalt.exe doctor to verify the installation.
#>
[CmdletBinding()]
param(
    [string]$Root = '',
    [string]$CudaVersion = '13.0.2',
    [switch]$Force,
    [switch]$SkipFfmpeg,
    [switch]$SkipUv,
    [switch]$SkipDoctor,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($Help) {
    Write-Host @"
Basalt-Ada-LTS Windows Installer

Usage:
  .\install.ps1 [-Root DIR] [-CudaVersion 13.0.2] [-Force] [-SkipFfmpeg] [-SkipUv] [-SkipDoctor]

Options:
  -Root DIR          Basalt installation root (default: script directory).
  -CudaVersion VER   NVIDIA CUDA redistributable version for cuBLAS 13 (default: 13.0.2).
  -Force             Re-copy or re-download cuBLAS / FFmpeg DLLs even if already present in bin\.
  -SkipFfmpeg        Skip installing optional FFmpeg shared DLLs for video input.
  -SkipUv            Skip installing uv and running 'uv sync --locked'.
  -SkipDoctor        Skip running 'bin\basalt.exe doctor' at the end.
  -Help              Show this message.
"@
    exit 0
}

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13
} catch {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
}

if ([string]::IsNullOrWhiteSpace($Root)) {
    if (-not [string]::IsNullOrWhiteSpace($PSScriptRoot)) {
        $Root = $PSScriptRoot
    } elseif ($MyInvocation.MyCommand.Path) {
        $Root = Split-Path -Parent $MyInvocation.MyCommand.Path
    } else {
        $Root = (Get-Location).Path
    }
}
$Root = (Resolve-Path -LiteralPath $Root).Path
$BinDir = Join-Path $Root 'bin'
if (-not (Test-Path -LiteralPath $BinDir)) {
    New-Item -ItemType Directory -Path $BinDir -Force | Out-Null
}

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-Info([string]$Message) {
    Write-Host "    $Message"
}

function Write-Warn([string]$Message) {
    Write-Host "    [WARN] $Message" -ForegroundColor Yellow
}

function Download-File([string]$Url, [string]$DestPath) {
    $curl = Get-Command 'curl.exe' -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -fL --retry 3 --retry-delay 2 --progress-bar -o $DestPath $Url
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed (curl exit $LASTEXITCODE): $Url"
        }
        return
    }
    $prev = $ProgressPreference
    $ProgressPreference = 'SilentlyContinue'
    try {
        Invoke-WebRequest -Uri $Url -OutFile $DestPath -UseBasicParsing -Headers @{ 'User-Agent' = 'basalt-ada-lts-install' }
    } finally {
        $ProgressPreference = $prev
    }
}

function Assert-Sha256([string]$FilePath, [string]$ExpectedHex, [string]$Label) {
    if ([string]::IsNullOrWhiteSpace($ExpectedHex)) {
        return
    }
    $actual = (Get-FileHash -LiteralPath $FilePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $want = $ExpectedHex.Trim().ToLowerInvariant()
    if ($actual -ne $want) {
        throw "SHA-256 mismatch for ${Label}: expected $want, got $actual"
    }
    Write-Info "Verified SHA-256 ($($actual.Substring(0, 16))...)"
}

function Extract-ZipEntries([string]$ZipPath, [string]$DestDir, [scriptblock]$MatchEntry) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $extracted = New-Object System.Collections.Generic.List[string]
    $zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($entry in $zip.Entries) {
            if ([string]::IsNullOrEmpty($entry.Name)) { continue }
            if (& $MatchEntry $entry) {
                $target = Join-Path $DestDir $entry.Name
                $tmp = "$target.tmp.$PID"
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $tmp, $true)
                Move-Item -LiteralPath $tmp -Destination $target -Force
                $extracted.Add($entry.Name)
            }
        }
    } finally {
        $zip.Dispose()
    }
    return $extracted
}

function Check-NvidiaDriver {
    Write-Step "Checking NVIDIA GPU driver"
    $smiCmd = Get-Command 'nvidia-smi' -ErrorAction SilentlyContinue
    $smiPath = $null
    if ($smiCmd) {
        $smiPath = $smiCmd.Source
    } else {
        $fallback = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
        if (Test-Path -LiteralPath $fallback) { $smiPath = $fallback }
    }
    if (-not $smiPath) {
        Write-Warn "nvidia-smi not found. Install or update the NVIDIA driver (R580 or newer) before running Basalt."
        return
    }
    try {
        $line = & $smiPath --query-gpu=name,driver_version --format=csv,noheader 2>$null | Select-Object -First 1
        if ($line) {
            Write-Info "Detected GPU / driver: $line"
        } else {
            Write-Warn "nvidia-smi did not report a GPU. Verify your NVIDIA driver installation."
        }
    } catch {
        Write-Warn "nvidia-smi failed: $($_.Exception.Message)"
    }
}

function Find-LocalCublasDir {
    $candidates = New-Object System.Collections.Generic.List[string]
    if ($env:CUDA_PATH) {
        $candidates.Add((Join-Path $env:CUDA_PATH 'bin\x64'))
        $candidates.Add((Join-Path $env:CUDA_PATH 'bin'))
    }
    Get-ChildItem Env:CUDA_PATH_V13_* -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object {
        $candidates.Add((Join-Path $_.Value 'bin\x64'))
        $candidates.Add((Join-Path $_.Value 'bin'))
    }
    $cudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path -LiteralPath $cudaRoot) {
        Get-ChildItem -LiteralPath $cudaRoot -Directory -Filter 'v13.*' -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | ForEach-Object {
                $candidates.Add((Join-Path $_.FullName 'bin\x64'))
                $candidates.Add((Join-Path $_.FullName 'bin'))
            }
    }
    foreach ($dir in $candidates) {
        if (-not $dir -or -not (Test-Path -LiteralPath $dir)) { continue }
        $a = Join-Path $dir 'cublas64_13.dll'
        $b = Join-Path $dir 'cublasLt64_13.dll'
        if ((Test-Path -LiteralPath $a) -and (Test-Path -LiteralPath $b)) {
            return $dir
        }
    }
    return $null
}

function Install-Cublas {
    Write-Step "Installing NVIDIA cuBLAS 13 DLLs into bin\"
    $dllNames = @('cublas64_13.dll', 'cublasLt64_13.dll')
    $allPresent = @($dllNames | Where-Object { -not (Test-Path -LiteralPath (Join-Path $BinDir $_)) }).Count -eq 0
    if ($allPresent -and -not $Force) {
        Write-Info "cublas64_13.dll and cublasLt64_13.dll are already in $BinDir (use -Force to replace)."
        return
    }

    $localDir = Find-LocalCublasDir
    if ($localDir) {
        Write-Info "Copying cuBLAS 13 DLLs from local CUDA toolkit: $localDir"
        foreach ($name in $dllNames) {
            Copy-Item -LiteralPath (Join-Path $localDir $name) -Destination (Join-Path $BinDir $name) -Force
        }
        Write-Info "Copied cublas64_13.dll and cublasLt64_13.dll into $BinDir"
        return
    }

    $baseUrl = 'https://developer.download.nvidia.com/compute/cuda/redist'
    $manifestUrl = "$baseUrl/redistrib_$CudaVersion.json"
    Write-Info "Fetching NVIDIA CUDA $CudaVersion redistributable manifest..."
    $manifest = Invoke-RestMethod -Uri $manifestUrl -UseBasicParsing -Headers @{ 'User-Agent' = 'basalt-ada-lts-install' }
    $pkg = $manifest.libcublas.'windows-x86_64'
    if (-not $pkg -or -not $pkg.relative_path) {
        throw "Could not find libcublas windows-x86_64 entry in $manifestUrl"
    }

    $archiveUrl = "$baseUrl/$($pkg.relative_path)"
    $tempZip = Join-Path ([IO.Path]::GetTempPath()) ("basalt-libcublas-$PID.zip")
    try {
        Write-Info "Downloading $($pkg.relative_path)..."
        Download-File -Url $archiveUrl -DestPath $tempZip
        Assert-Sha256 -FilePath $tempZip -ExpectedHex $pkg.sha256 -Label 'NVIDIA libcublas archive'
        $want = [System.Collections.Generic.HashSet[string]]::new([string[]]$dllNames, [System.StringComparer]::OrdinalIgnoreCase)
        $got = @(Extract-ZipEntries -ZipPath $tempZip -DestDir $BinDir -MatchEntry { param($e) $want.Contains($e.Name) })
        foreach ($name in $dllNames) {
            if (-not (Test-Path -LiteralPath (Join-Path $BinDir $name))) {
                throw "Expected $name was not found in NVIDIA libcublas archive."
            }
        }
        Write-Info "Installed $($got -join ', ') into $BinDir"
    } finally {
        Remove-Item -LiteralPath $tempZip -Force -ErrorAction SilentlyContinue
    }
}

function Test-FfmpegPresent {
    $rows = @(
        @('avformat-63.dll', 'avcodec-63.dll', 'avutil-61.dll', 'swscale-10.dll'),
        @('avformat-62.dll', 'avcodec-62.dll', 'avutil-60.dll', 'swscale-9.dll'),
        @('avformat-61.dll', 'avcodec-61.dll', 'avutil-59.dll', 'swscale-8.dll'),
        @('avformat-60.dll', 'avcodec-60.dll', 'avutil-58.dll', 'swscale-7.dll')
    )
    foreach ($row in $rows) {
        $missing = @($row | Where-Object { -not (Test-Path -LiteralPath (Join-Path $BinDir $_)) })
        if ($missing.Count -eq 0) { return $true }
    }
    return $false
}

function Install-Ffmpeg {
    if ($SkipFfmpeg) {
        Write-Step "Skipping optional FFmpeg DLLs (-SkipFfmpeg)"
        return
    }
    Write-Step "Installing FFmpeg shared DLLs into bin\ (video input)"
    if ((Test-FfmpegPresent) -and -not $Force) {
        Write-Info "Compatible FFmpeg shared DLLs are already in $BinDir (use -Force to replace)."
        return
    }
    $tempZip = Join-Path ([IO.Path]::GetTempPath()) ("basalt-ffmpeg-$PID.zip")
    try {
        $apiUrl = 'https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/tags/latest'
        Write-Info "Checking latest compatible FFmpeg LGPL shared build..."
        $release = Invoke-RestMethod -Uri $apiUrl -UseBasicParsing -Headers @{ 'User-Agent' = 'basalt-ada-lts-install' }
        $asset = $release.assets |
            Where-Object { $_.name -match '^ffmpeg-n([6-9])\.[0-9]+-latest-win64-lgpl-shared-.*\.zip$' } |
            Sort-Object { [int]([regex]::Match($_.name, '^ffmpeg-n([6-9])\.').Groups[1].Value) } -Descending |
            Select-Object -First 1
        if (-not $asset) {
            throw "No supported FFmpeg 6-9 win64-lgpl-shared zip found in $apiUrl"
        }
        Write-Info "Downloading $($asset.name)..."
        Download-File -Url $asset.browser_download_url -DestPath $tempZip
        if ($asset.PSObject.Properties['digest'] -and $asset.digest -like 'sha256:*') {
            Assert-Sha256 -FilePath $tempZip -ExpectedHex ($asset.digest.Substring(7)) -Label $asset.name
        }
        $got = @(Extract-ZipEntries -ZipPath $tempZip -DestDir $BinDir -MatchEntry {
            param($e) ($e.FullName -match '(^|/)bin/[^/]+\.dll$')
        })
        if ($got.Count -eq 0 -or -not (Test-FfmpegPresent)) {
            throw "FFmpeg archive did not yield a supported set of DLLs."
        }
        Write-Info "Installed $($got.Count) FFmpeg DLLs into $BinDir"
    } catch {
        Write-Warn "FFmpeg installation failed (video input will remain disabled): $($_.Exception.Message)"
        Write-Warn "You can re-run later or copy shared FFmpeg 6-9 DLLs into $BinDir manually."
    } finally {
        Remove-Item -LiteralPath $tempZip -Force -ErrorAction SilentlyContinue
    }
}

function Resolve-Uv {
    $cmd = Get-Command 'uv' -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $paths = New-Object System.Collections.Generic.List[string]
    if ($env:USERPROFILE) {
        $paths.Add((Join-Path $env:USERPROFILE '.local\bin\uv.exe'))
        $paths.Add((Join-Path $env:USERPROFILE '.cargo\bin\uv.exe'))
    }
    if ($env:LOCALAPPDATA) {
        $paths.Add((Join-Path $env:LOCALAPPDATA 'uv\uv.exe'))
    }
    foreach ($p in $paths) {
        if ($p -and (Test-Path -LiteralPath $p)) {
            $dir = Split-Path -Parent $p
            if ($env:PATH -notlike "*$dir*") { $env:PATH = "$dir;$env:PATH" }
            return $p
        }
    }
    return $null
}

function Install-PythonEnv {
    if ($SkipUv) {
        Write-Step "Skipping uv and Python environment (-SkipUv)"
        return
    }
    Write-Step "Setting up Python environment with uv sync --locked"
    $uv = Resolve-Uv
    if (-not $uv) {
        Write-Info "uv not found; installing uv from https://astral.sh/uv/install.ps1 ..."
        Invoke-RestMethod -Uri 'https://astral.sh/uv/install.ps1' -UseBasicParsing | Invoke-Expression
        $uv = Resolve-Uv
        if (-not $uv) {
            throw "uv installed, but uv.exe was not found on PATH. Reopen PowerShell and re-run .\install.ps1."
        }
    }
    Write-Info "Using uv: $uv"
    Push-Location -LiteralPath $Root
    try {
        & $uv sync --locked
        if ($LASTEXITCODE -ne 0) {
            throw "uv sync --locked failed with exit code $LASTEXITCODE"
        }
    } finally {
        Pop-Location
    }
}

function Run-Doctor {
    if ($SkipDoctor) {
        Write-Step "Skipping basalt doctor (-SkipDoctor)"
        return
    }
    $exe = Join-Path $BinDir 'basalt.exe'
    if (-not (Test-Path -LiteralPath $exe)) {
        Write-Warn "$exe not found; skipping doctor check."
        return
    }
    Write-Step "Verifying installation with basalt doctor"
    & $exe doctor
    if ($LASTEXITCODE -ne 0) {
        throw "basalt doctor reported problems (exit code $LASTEXITCODE). Review the messages above."
    }
}

Check-NvidiaDriver
Install-Cublas
Install-Ffmpeg
Install-PythonEnv
Run-Doctor

Write-Host ""
Write-Host "Basalt-Ada-LTS setup complete." -ForegroundColor Green

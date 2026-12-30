<#
.SYNOPSIS
    Removes Basalt-Ada-LTS installed runtime artifacts on Windows:
      - Private Python environment (.venv\)
      - Installed NVIDIA cuBLAS 13 and FFmpeg shared DLLs in bin\
      - User runtime cache and engine logs (%USERPROFILE%\.cache\basalt)
      - Optionally uv itself (only when -RemoveUv is passed)

    Preserves models\, basalt_config.json, and the Basalt binaries so user data is never lost accidentally.
#>
[CmdletBinding()]
param(
    [string]$Root = '',
    [switch]$KeepCache,
    [switch]$KeepVenv,
    [switch]$KeepLibs,
    [switch]$RemoveUv,
    [switch]$DryRun,
    [switch]$Yes,
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if ($Help) {
    Write-Host @"
Basalt-Ada-LTS Windows Uninstaller

Usage:
  .\uninstall.ps1 [-Root DIR] [-KeepCache] [-KeepVenv] [-KeepLibs] [-RemoveUv] [-DryRun] [-Yes]

Options:
  -Root DIR     Basalt installation root (default: script directory).
  -KeepCache    Keep user logs and disk-tier cache (%USERPROFILE%\.cache\basalt).
  -KeepVenv     Keep the private Python environment (.venv\).
  -KeepLibs     Keep installed cuBLAS 13 and FFmpeg DLLs in bin\.
  -RemoveUv     Also clean uv cache and remove uv.exe / uvx.exe from user bin directories.
  -DryRun       Show what would be removed without deleting anything.
  -Yes          Skip the confirmation prompt.
  -Help         Show this message.

Note: models\, basalt_config.json, and bin\basalt*.exe are never deleted by this script.
To remove the installation folder completely after uninstalling, delete the directory manually.
"@
    exit 0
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
$VenvDir = Join-Path $Root '.venv'
$CacheDir = if ($env:USERPROFILE) { Join-Path $env:USERPROFILE '.cache\basalt' } else { $null }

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

function Check-RunningProcesses {
    $running = @(Get-Process -Name 'basalt', 'basalt-bench', 'basalt-vision' -ErrorAction SilentlyContinue)
    if ($running.Count -gt 0) {
        $pids = ($running | ForEach-Object { "$($_.ProcessName) (PID $($_.Id))" }) -join ', '
        if ($DryRun) {
            Write-Warn "Running Basalt processes detected: $pids. Stop them before uninstalling."
        } else {
            throw "Basalt processes are currently running ($pids). Stop the server before uninstalling."
        }
    }
}

function Get-InstalledBinLibs {
    $found = New-Object System.Collections.Generic.List[string]
    if (-not (Test-Path -LiteralPath $BinDir)) {
        return $found
    }
    $exactNames = @('cublas64_13.dll', 'cublasLt64_13.dll')
    foreach ($name in $exactNames) {
        $p = Join-Path $BinDir $name
        if (Test-Path -LiteralPath $p) { $found.Add($p) }
    }
    $ffmpegPatterns = @(
        '^avformat-\d+\.dll$',
        '^avcodec-\d+\.dll$',
        '^avutil-\d+\.dll$',
        '^swscale-\d+\.dll$',
        '^swresample-\d+\.dll$',
        '^avfilter-\d+\.dll$',
        '^avdevice-\d+\.dll$',
        '^postproc-\d+\.dll$'
    )
    Get-ChildItem -LiteralPath $BinDir -File -Filter '*.dll' -ErrorAction SilentlyContinue | ForEach-Object {
        $n = $_.Name
        foreach ($pat in $ffmpegPatterns) {
            if ($n -imatch $pat) {
                $found.Add($_.FullName)
                break
            }
        }
    }
    return $found
}

function Get-UvFiles {
    $found = New-Object System.Collections.Generic.List[string]
    $dirs = @()
    if ($env:USERPROFILE) {
        $dirs += (Join-Path $env:USERPROFILE '.local\bin')
        $dirs += (Join-Path $env:USERPROFILE '.cargo\bin')
    }
    if ($env:LOCALAPPDATA) {
        $dirs += (Join-Path $env:LOCALAPPDATA 'uv')
    }
    foreach ($d in $dirs) {
        if (-not (Test-Path -LiteralPath $d)) { continue }
        foreach ($exe in @('uv.exe', 'uvx.exe', 'uvw.exe')) {
            $p = Join-Path $d $exe
            if (Test-Path -LiteralPath $p) { $found.Add($p) }
        }
    }
    return $found
}

function Remove-Target([string]$Path, [string]$Label) {
    if ($DryRun) {
        Write-Info "[dry-run] Would remove ${Label}: $Path"
        return
    }
    Remove-Item -LiteralPath $Path -Recurse -Force
    Write-Info "Removed ${Label}: $Path"
}

Check-RunningProcesses

$libs = if ($KeepLibs) { @() } else { @(Get-InstalledBinLibs) }
$hasVenv = (-not $KeepVenv) -and (Test-Path -LiteralPath $VenvDir)
$hasCache = (-not $KeepCache) -and $CacheDir -and (Test-Path -LiteralPath $CacheDir)
$uvFiles = if ($RemoveUv) { @(Get-UvFiles) } else { @() }

Write-Step "Basalt-Ada-LTS uninstall plan (root: $Root)"
if ($hasVenv) { Write-Info "Python environment: $VenvDir" }
if ($libs.Count -gt 0) { Write-Info "Runtime libraries in bin\: $($libs.Count) file(s)" }
if ($hasCache) { Write-Info "User cache and logs: $CacheDir" }
if ($RemoveUv) {
    if ($uvFiles.Count -gt 0) {
        Write-Info "uv binaries: $($uvFiles -join ', ')"
    } else {
        Write-Info "uv binaries: none found in standard user directories"
    }
}
Write-Info "Preserved: models\, basalt_config.json, and bin\basalt*.exe"

if (-not $hasVenv -and $libs.Count -eq 0 -and -not $hasCache -and -not $RemoveUv) {
    Write-Host ""
    Write-Host "Nothing to remove. Basalt-Ada-LTS runtime artifacts are already clean." -ForegroundColor Green
    exit 0
}

if (-not $DryRun -and -not $Yes) {
    Write-Host ""
    $reply = Read-Host "Proceed with removing the items listed above? [y/N]"
    if ($reply -notmatch '^(?i)y(es)?$') {
        Write-Host "Uninstall cancelled." -ForegroundColor Yellow
        exit 0
    }
}

if ($hasVenv) {
    Write-Step "Removing private Python environment (.venv\)"
    Remove-Target -Path $VenvDir -Label 'Python environment'
}

if ($libs.Count -gt 0) {
    Write-Step "Removing installed cuBLAS / FFmpeg DLLs from bin\"
    foreach ($lib in $libs) {
        Remove-Target -Path $lib -Label 'runtime DLL'
    }
}

if ($hasCache) {
    Write-Step "Removing user cache and engine logs"
    Remove-Target -Path $CacheDir -Label 'user cache'
}

if ($RemoveUv) {
    Write-Step "Removing uv (-RemoveUv)"
    $uvCmd = Get-Command 'uv' -ErrorAction SilentlyContinue
    if ($uvCmd) {
        if ($DryRun) {
            Write-Info "[dry-run] Would run: uv cache clean"
        } else {
            & $uvCmd.Source cache clean 2>$null
            if ($LASTEXITCODE -eq 0) { Write-Info "Cleaned uv cache" }
        }
    }
    foreach ($f in $uvFiles) {
        Remove-Target -Path $f -Label 'uv binary'
    }
}

Write-Host ""
if ($DryRun) {
    Write-Host "Dry run complete. No files were deleted." -ForegroundColor Green
} else {
    Write-Host "Basalt-Ada-LTS runtime artifacts removed." -ForegroundColor Green
    Write-Host "To delete the remaining folder (after backing up models\ and basalt_config.json if needed), run:"
    Write-Host "  Remove-Item -LiteralPath '$Root' -Recurse -Force"
}

# Scan one or more release ZIPs with one Defender intelligence version. Never run their contents.
[CmdletBinding()]
param([Parameter(Mandatory)][string[]]$Archive)
$ErrorActionPreference = 'Stop'

function Get-ReleaseScanStatus {
    $state = Get-MpComputerStatus
    Write-Host "$([datetime]::UtcNow.ToString('o')) Defender mode $($state.AMRunningMode), real-time $($state.RealTimeProtectionEnabled)"
    Write-Host "Defender engine $($state.AMEngineVersion), intelligence $($state.AntivirusSignatureVersion) ($($state.AntivirusSignatureLastUpdated))"
    if (!$state.AntivirusEnabled -or !$state.AMServiceEnabled -or !$state.AMEngineVersion -or
        !$state.AntivirusSignatureVersion -or $state.DefenderSignaturesOutOfDate -ne $false -or
        $null -eq $state.AntivirusSignatureAge -or $state.AntivirusSignatureAge -gt 1) {
        throw 'Defender is unavailable or its security intelligence is stale'
    }
    return $state
}

$platform = Join-Path $env:ProgramData 'Microsoft\Windows Defender\Platform'
$scanner = Get-ChildItem -LiteralPath $platform -Directory |
    Sort-Object LastWriteTime -Descending |
    ForEach-Object { Join-Path $_.FullName 'MpCmdRun.exe' } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
    Select-Object -First 1
if (!$scanner) { throw 'Defender command-line scanner unavailable' }
& $scanner -SignatureUpdate
Write-Host "$([datetime]::UtcNow.ToString('o')) Defender update exit $LASTEXITCODE"
if ($LASTEXITCODE -ne 0) { throw "Defender update failed ($LASTEXITCODE)" }
$status = Get-ReleaseScanStatus
$failed = @()
foreach ($item in $Archive) {
    $file = Get-Item -LiteralPath $item
    $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    Write-Host "$($file.Name) SHA256 $hash"
    # Custom, non-remediating scans include archives and return nonzero on detection or error.
    & $scanner -Scan -ScanType 3 -File $file.FullName -DisableRemediation
    Write-Host "$([datetime]::UtcNow.ToString('o')) $($file.Name) ZIP exit $LASTEXITCODE"
    if ($LASTEXITCODE -ne 0) {
        $failed += "$($file.Name) (ZIP, exit $LASTEXITCODE)"
        continue
    }
    $temp = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
    try {
        Expand-Archive -LiteralPath $file.FullName -DestinationPath $temp
        & $scanner -Scan -ScanType 3 -File $temp -DisableRemediation
        Write-Host "$([datetime]::UtcNow.ToString('o')) $($file.Name) expanded exit $LASTEXITCODE"
        if ($LASTEXITCODE -ne 0) { $failed += "$($file.Name) (expanded, exit $LASTEXITCODE)" }
    } finally {
        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
    }
    if ((Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -ne $hash) {
        throw 'ZIP changed during scan'
    }
}
$after = Get-ReleaseScanStatus
if ($after.AntivirusSignatureVersion -ne $status.AntivirusSignatureVersion -or $after.AMEngineVersion -ne $status.AMEngineVersion) {
    $failed += 'Defender changed during scan. Results are not comparable.'
}
if ($failed.Count) { throw "Defender scan failed (detection or error). Check console output. $($failed -join ', ')" }

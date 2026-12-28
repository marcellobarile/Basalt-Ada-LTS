# Scan one or more release ZIPs with one Defender intelligence version. Never run their contents.
[CmdletBinding()]
param([Parameter(Mandatory)][string[]]$Archive)
$ErrorActionPreference = 'Stop'

$platform = Join-Path $env:ProgramData 'Microsoft\Windows Defender\Platform'
$scanner = Get-ChildItem -LiteralPath $platform -Directory |
    Sort-Object LastWriteTime -Descending |
    ForEach-Object { Join-Path $_.FullName 'MpCmdRun.exe' } |
    Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } |
    Select-Object -First 1
if (!$scanner) { throw 'Defender command-line scanner unavailable' }
& $scanner -SignatureUpdate
if ($LASTEXITCODE -ne 0) { throw "Defender update failed ($LASTEXITCODE)" }
$status = Get-MpComputerStatus
if (!$status.AntivirusEnabled -or !$status.AMServiceEnabled -or !$status.AntivirusSignatureVersion -or
    $status.DefenderSignaturesOutOfDate -or $status.AntivirusSignatureAge -gt 1) {
    throw 'Defender is unavailable or its security intelligence is stale'
}
Write-Host "Defender engine $($status.AMEngineVersion), intelligence $($status.AntivirusSignatureVersion) ($($status.AntivirusSignatureLastUpdated))"
$failed = @()
foreach ($item in $Archive) {
    $file = Get-Item -LiteralPath $item
    $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    Write-Host "$($file.Name) SHA256 $hash"
    # Custom, non-remediating scans include archives and return nonzero on detection or error.
    & $scanner -Scan -ScanType 3 -File $file.FullName -DisableRemediation
    if ($LASTEXITCODE -ne 0) {
        $failed += "$($file.Name) (ZIP, exit $LASTEXITCODE)"
        continue
    }
    $temp = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
    try {
        Expand-Archive -LiteralPath $file.FullName -DestinationPath $temp
        & $scanner -Scan -ScanType 3 -File $temp -DisableRemediation
        if ($LASTEXITCODE -ne 0) { $failed += "$($file.Name) (expanded, exit $LASTEXITCODE)" }
    } finally {
        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
    }
    if ((Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -ne $hash) {
        throw 'ZIP changed during scan'
    }
}
if ($failed.Count) { throw "Defender reported detections or errors for $($failed -join ', ')" }
$after = Get-MpComputerStatus
if ($after.AntivirusSignatureVersion -ne $status.AntivirusSignatureVersion -or $after.AMEngineVersion -ne $status.AMEngineVersion) {
    throw 'Defender changed during scan. Repeat with the same definitions.'
}

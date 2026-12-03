[CmdletBinding()]
param(
    [string]$Dataset = "datasets\pixel_ro4003c_2port_v3_10k",
    [int]$ExamplesPerGroup = 5,
    [switch]$ShowExamples
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$DatasetPath = if ([System.IO.Path]::IsPathRooted($Dataset)) {
    $Dataset
} else {
    Join-Path $RepoRoot $Dataset
}
$DatasetPath = [System.IO.Path]::GetFullPath($DatasetPath)
$DesignRoot = Join-Path $DatasetPath "designs"

function Read-JsonSafe {
    param([string]$Path)
    try {
        return Get-Content $Path -Raw | ConvertFrom-Json
    } catch {
        return $null
    }
}

function First-MatchingLine {
    param(
        [string]$Text,
        [string[]]$Patterns
    )
    if (-not $Text) {
        return ""
    }
    $lines = $Text -split "`r?`n"
    foreach ($pattern in $Patterns) {
        $match = $lines | Where-Object { $_ -match $pattern } | Select-Object -First 1
        if ($match) {
            return $match.Trim()
        }
    }
    return ($lines | Where-Object { $_.Trim() -ne "" } | Select-Object -First 1).Trim()
}

function Classify-Failure {
    param(
        [object]$Status,
        [string]$DesignDir
    )

    $text = @(
        $Status.status
        $Status.stderr
        $Status.stdout
    ) -join "`n"

    $simDir = Join-Path $DesignDir "ads_simulation"
    foreach ($logName in @("proj.log", "proj.mrp", "write_momentum_inputs.stderr.txt", "write_momentum_inputs.stdout.txt")) {
        $logPath = Join-Path $simDir $logName
        if (Test-Path $logPath) {
            $text += "`n"
            $text += Get-Content $logPath -Raw -ErrorAction SilentlyContinue
        }
    }

    if ($Status.status -eq "skipped_missing_momentum_inputs") {
        return "missing_momentum_inputs"
    }
    if ($text -match "license|checkout|licensed|LM_|FLEX|Feature") {
        return "license_checkout"
    }
    if ($text -match "out of memory|not enough memory|memory allocation|cannot allocate") {
        return "memory"
    }
    if ($text -match "Access is denied|Permission denied|cannot access|sharing violation") {
        return "filesystem_permission"
    }
    if ($text -match "timeout|timed out") {
        return "timeout"
    }
    if ($text -match "No such file|not found|cannot find|missing") {
        return "missing_file"
    }
    if ($text -match "port|pin|calibration") {
        return "port_or_pin"
    }
    if ($Status.returncode -ne $null) {
        return "returncode_$($Status.returncode)"
    }
    return "unknown"
}

if (-not (Test-Path $DesignRoot)) {
    throw "Dataset designs folder was not found at $DesignRoot"
}

$records = @()
$statusFiles = Get-ChildItem -Path $DesignRoot -Recurse -Filter ads_momentum_run_status.json -File
foreach ($statusFile in $statusFiles) {
    $status = Read-JsonSafe $statusFile.FullName
    $designDir = Split-Path -Parent $statusFile.FullName
    $designId = Split-Path -Leaf $designDir
    if ($null -eq $status) {
        $records += [pscustomobject]@{
            design_id = $designId
            ok = $false
            status = "invalid_status_json"
            reason = "invalid_status_json"
            returncode = ""
            message = ""
            status_file = $statusFile.FullName
        }
        continue
    }
    if ($status.ok -eq $true -and $status.status -eq "momentum_run_complete") {
        continue
    }
    $reason = Classify-Failure -Status $status -DesignDir $designDir
    $message = First-MatchingLine -Text (($status.stderr, $status.stdout) -join "`n") -Patterns @(
        "license|checkout|LM_|FLEX|Feature",
        "error|failed|fatal|exception",
        "timeout|timed out",
        ".+"
    )
    $records += [pscustomobject]@{
        design_id = $designId
        ok = $status.ok
        status = $status.status
        reason = $reason
        returncode = $status.returncode
        message = $message
        status_file = $statusFile.FullName
    }
}

$totalDesigns = @(Get-ChildItem -Path $DesignRoot -Directory).Count
$runStatusCount = @($statusFiles).Count
$failedCount = @($records).Count

Write-Host ""
Write-Host "Dataset: $DatasetPath"
Write-Host "Designs: $totalDesigns"
Write-Host "Run status files: $runStatusCount"
Write-Host "Failed/incomplete run statuses: $failedCount"
Write-Host ""

if ($failedCount -eq 0) {
    Write-Host "No failed Momentum run statuses found."
    exit 0
}

Write-Host "Failure groups:"
$records |
    Group-Object reason |
    Sort-Object Count -Descending |
    Select-Object Count,Name |
    Format-Table -AutoSize

Write-Host ""
Write-Host "Recent failed examples:"
$records |
    Sort-Object design_id -Descending |
    Select-Object -First 20 design_id,status,reason,returncode,message |
    Format-Table -AutoSize -Wrap

if ($ShowExamples) {
    Write-Host ""
    Write-Host "Examples by group:"
    foreach ($group in ($records | Group-Object reason | Sort-Object Count -Descending)) {
        Write-Host ""
        Write-Host "[$($group.Name)]"
        $group.Group |
            Select-Object -First $ExamplesPerGroup design_id,status,returncode,message,status_file |
            Format-List
    }
}

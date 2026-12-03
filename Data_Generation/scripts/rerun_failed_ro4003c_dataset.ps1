[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$Dataset = "datasets\pixel_ro4003c_2port_v1",
    [string]$AdsRoot = "C:\Program Files\Keysight\ADS2025_Update1",
    [int]$MaxThreads = 16,
    [int]$ParallelJobs = 1,
    [int]$Limit = 0,
    [int]$MomentumTimeoutS = 0,
    [switch]$Collect,
    [switch]$RunEvenIfInputsMissing,
    [switch]$IncludeNeverRun,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if ($MaxThreads -lt 1) {
    throw "MaxThreads must be at least 1."
}
if ($ParallelJobs -lt 1) {
    throw "ParallelJobs must be at least 1."
}

$python = Join-Path $AdsRoot "tools\python\python.exe"
if (-not (Test-Path $python)) {
    throw "ADS Python was not found at $python"
}

function Get-MomentumRunStatusCounts {
    param([string]$DatasetPath)

    $designRoot = Join-Path $DatasetPath "designs"
    if (-not (Test-Path $designRoot)) {
        return @()
    }

    Get-ChildItem -Path $designRoot -Recurse -Filter ads_momentum_run_status.json |
        ForEach-Object {
            try {
                $status = Get-Content $_.FullName -Raw | ConvertFrom-Json
                if ($status.ok -eq $true -and $status.status -eq "momentum_run_complete") {
                    "complete"
                } else {
                    "failed_or_incomplete"
                }
            } catch {
                "invalid_status_json"
            }
        } |
        Group-Object |
        Select-Object Name, Count
}

$args = @(
    "-m", "nl_rf_agent.ads_interface.run_momentum_batch",
    $Dataset,
    "--ads-root", $AdsRoot,
    "--max-threads", "$MaxThreads",
    "--parallel-jobs", "$ParallelJobs",
    "--only-failed"
)

if ($Limit -gt 0) {
    $args += @("--limit", "$Limit")
}

if ($MomentumTimeoutS -gt 0) {
    $args += @("--timeout-s", "$MomentumTimeoutS")
}

if ($RunEvenIfInputsMissing) {
    $args += "--run-even-if-inputs-missing"
}

if ($IncludeNeverRun) {
    $args += "--include-never-run"
}

Write-Host "Re-running failed ADS Momentum jobs: $Dataset"
Write-Host "ADS root: $AdsRoot"
Write-Host "Momentum maxThreads: $MaxThreads"
Write-Host "Parallel Momentum jobs: $ParallelJobs"

$counts = Get-MomentumRunStatusCounts -DatasetPath $Dataset
if ($counts) {
    Write-Host "Existing run-status counts:"
    $counts | Format-Table -AutoSize | Out-String | Write-Host
}

if ($DryRun -or $WhatIfPreference) {
    Write-Host "Command:"
    Write-Host "$python $($args -join ' ')"
    if ($Collect) {
        Write-Host "Collection command:"
        Write-Host "$python -m nl_rf_agent.dataset.collect_ads_results $Dataset"
    }
    exit 0
}

if (-not $PSCmdlet.ShouldProcess($Dataset, "Re-run failed ADS Momentum jobs with maxThreads=$MaxThreads, parallelJobs=$ParallelJobs")) {
    exit 0
}

& $python @args
$solveExitCode = $LASTEXITCODE

if ($Collect) {
    $collectArgs = @(
        "-m", "nl_rf_agent.dataset.collect_ads_results",
        $Dataset
    )
    & $python @collectArgs
    $collectExitCode = $LASTEXITCODE
    if ($collectExitCode -ne 0) {
        Write-Warning "Collection reported an incomplete dataset. This is expected if some jobs still failed or have no S-parameter output."
    }
}

if ($solveExitCode -ne 0) {
    Write-Warning "Some failed jobs are still unresolved after the rerun."
}

exit $solveExitCode

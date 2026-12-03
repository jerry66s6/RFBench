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

$args = @(
    "-m", "nl_rf_agent.ads_interface.run_momentum_batch",
    $Dataset,
    "--ads-root", $AdsRoot,
    "--max-threads", "$MaxThreads",
    "--parallel-jobs", "$ParallelJobs"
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

Write-Host "Solving ADS Momentum dataset: $Dataset"
Write-Host "ADS root: $AdsRoot"
Write-Host "Momentum maxThreads: $MaxThreads"
Write-Host "Parallel Momentum jobs: $ParallelJobs"

if ($DryRun -or $WhatIfPreference) {
    Write-Host "Command:"
    Write-Host "$python $($args -join ' ')"
    if ($Collect) {
        Write-Host "Collection will run after successful solves."
    }
    exit 0
}

if (-not $PSCmdlet.ShouldProcess($Dataset, "Run ADS Momentum solves with maxThreads=$MaxThreads, parallelJobs=$ParallelJobs")) {
    exit 0
}

& $python @args
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if ($Collect) {
    $collectArgs = @(
        "-m", "nl_rf_agent.dataset.collect_ads_results",
        $Dataset
    )
    if ($Limit -gt 0) {
        $collectArgs += @("--limit", "$Limit")
    }
    & $python @collectArgs
    exit $LASTEXITCODE
}

exit 0

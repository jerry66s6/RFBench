[CmdletBinding()]
param(
    [string]$Dataset = "datasets\pixel_ro4003c_2port_v3_10k",
    [string]$AdsRoot = "C:\Program Files\Keysight\ADS2026_Update2",
    [int]$ServerCores = 72,
    [int]$MaxThreads = 12,
    [int]$ParallelJobs = 6,
    [int]$RetryFailedPasses = 2,
    [int]$Limit = 0,
    [int]$MomentumTimeoutS = 0,
    [bool]$IncludeNeverRunOnRetry = $true,
    [switch]$RunEvenIfInputsMissing,
    [switch]$SkipCollect,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$AdsPython = Join-Path $AdsRoot "tools\python\python.exe"
$PackageRoot = Join-Path $RepoRoot "nl_rf_agent"

function Format-CommandLine {
    param([string[]]$Parts)

    ($Parts | ForEach-Object {
        if ($_ -match "[\s']") {
            "'" + ($_ -replace "'", "''") + "'"
        } else {
            $_
        }
    }) -join " "
}

function Invoke-AdsPython {
    param(
        [string[]]$Arguments,
        [switch]$AllowNonzero
    )

    Write-Host ""
    Write-Host ("Command: " + (Format-CommandLine -Parts (@($AdsPython) + $Arguments)))

    if ($DryRun) {
        return 0
    }

    & $AdsPython @Arguments
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0 -and -not $AllowNonzero) {
        exit $exitCode
    }
    return $exitCode
}
if (-not $DryRun -and -not (Test-Path $AdsPython)) {
    throw "ADS Python was not found at $AdsPython"
}
if (-not (Test-Path $PackageRoot)) {
    throw "Python package folder was not found at $PackageRoot. Copy/sync the full repository to the server, not only script_server."
}
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$RepoRoot;$env:PYTHONPATH" } else { "$RepoRoot" }
if ($MaxThreads -lt 1) {
    throw "MaxThreads must be at least 1."
}
if ($ParallelJobs -lt 1) {
    throw "ParallelJobs must be at least 1."
}
if ($RetryFailedPasses -lt 0) {
    throw "RetryFailedPasses must be at least 0."
}

$CoreBudget = $MaxThreads * $ParallelJobs
Write-Host "Solving RO4003C 2-port ADS Momentum dataset."
Write-Host "Dataset: $Dataset"
Write-Host "ADS root: $AdsRoot"
Write-Host "Parallel jobs: $ParallelJobs"
Write-Host "Momentum maxThreads per job: $MaxThreads"
Write-Host "Requested solver thread budget: $CoreBudget / $ServerCores"
Write-Host "Repo root on PYTHONPATH: $RepoRoot"
if ($CoreBudget -gt $ServerCores) {
    Write-Warning "Requested Momentum threads exceed the declared server core count."
}
if ($ParallelJobs -gt 1) {
    Write-Host "Note: each parallel adsMomWrapper process may need a separate available Momentum license checkout."
}

$SolveArgs = @(
    "-m", "nl_rf_agent.ads_interface.run_momentum_batch",
    $Dataset,
    "--ads-root", $AdsRoot,
    "--max-threads", "$MaxThreads",
    "--parallel-jobs", "$ParallelJobs"
)

if ($Limit -gt 0) {
    $SolveArgs += @("--limit", "$Limit")
}
if ($MomentumTimeoutS -gt 0) {
    $SolveArgs += @("--timeout-s", "$MomentumTimeoutS")
}
if ($RunEvenIfInputsMissing) {
    $SolveArgs += "--run-even-if-inputs-missing"
}

Push-Location $RepoRoot
try {
    $solveExitCode = Invoke-AdsPython -Arguments $SolveArgs -AllowNonzero

    for ($pass = 1; $pass -le $RetryFailedPasses; $pass++) {
        if ($solveExitCode -eq 0) {
            break
        }

        Write-Host ""
        Write-Host "Retry pass $pass of $RetryFailedPasses for failed or incomplete Momentum jobs."
        $RetryArgs = $SolveArgs + "--only-failed"
        if ($IncludeNeverRunOnRetry) {
            $RetryArgs += "--include-never-run"
        }
        $solveExitCode = Invoke-AdsPython -Arguments $RetryArgs -AllowNonzero
    }

    if (-not $SkipCollect) {
        $CollectArgs = @(
            "-m", "nl_rf_agent.dataset.collect_ads_results",
            $Dataset
        )
        if ($Limit -gt 0) {
            $CollectArgs += @("--limit", "$Limit")
        }
        $null = Invoke-AdsPython -Arguments $CollectArgs
    }
}
finally {
    Pop-Location
}

if ($solveExitCode -ne 0) {
    Write-Warning "Some Momentum jobs are still failed or incomplete. Run this script again, or lower -ParallelJobs if license checkout failures are visible."
}

exit $solveExitCode

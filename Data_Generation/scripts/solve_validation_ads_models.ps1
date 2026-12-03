[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$Dataset = "",
    [string]$AdsRoot = "C:\Program Files\Keysight\ADS2025_Update1",
    [int]$MaxThreads = 16,
    [int]$ParallelJobs = 1,
    [int]$Limit = 0,
    [int]$MomentumTimeoutS = 0,
    [string]$DesignGlob = "",
    [string]$FilterCsv = "",
    [string]$FilterKey = "auto",
    [int]$StartIndex = -1,
    [int]$SparseFrequencyPoints = 0,
    [switch]$Reverse,
    [switch]$OnlyFailed,
    [switch]$IncludeNeverRun,
    [switch]$RunEvenIfInputsMissing,
    [switch]$Collect,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DataGenerationRoot = Split-Path -Parent $ScriptDir
$WorkspaceRoot = Split-Path -Parent $DataGenerationRoot

if ([string]::IsNullOrWhiteSpace($Dataset)) {
    $Dataset = Join-Path $WorkspaceRoot "validation_dataset\ads_validation_t1b"
}

$Dataset = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dataset)

if ($MaxThreads -lt 1) {
    throw "MaxThreads must be at least 1."
}
if ($ParallelJobs -lt 1) {
    throw "ParallelJobs must be at least 1."
}
if (-not (Test-Path $Dataset)) {
    throw "Dataset directory does not exist: $Dataset"
}

$designRoot = Join-Path $Dataset "designs"
if (-not (Test-Path $designRoot)) {
    throw "Dataset designs directory does not exist: $designRoot"
}

$python = Join-Path $AdsRoot "tools\python\python.exe"
if (-not (Test-Path $python)) {
    throw "ADS Python was not found at $python"
}

$env:PYTHONPATH = if ([string]::IsNullOrWhiteSpace($env:PYTHONPATH)) {
    $DataGenerationRoot
} else {
    "$DataGenerationRoot;$env:PYTHONPATH"
}

$jobs = @(Get-ChildItem -Path $designRoot -Directory | Where-Object {
    (Test-Path (Join-Path $_.FullName "ads_job.json")) -and (
        [string]::IsNullOrWhiteSpace($DesignGlob) -or $_.Name -like $DesignGlob
    )
})
if ($jobs.Count -eq 0) {
    throw "No ads_job.json files were found under $designRoot"
}

$requiredInputs = @("proj.ltd", "proj.sti", "proj.opt", "proj_a", "proj.prt", "proj.pin", "proj.cfg")
$missingInputs = @(
    foreach ($job in $jobs) {
        foreach ($name in $requiredInputs) {
            $path = Join-Path $job.FullName "ads_simulation\$name"
            if (-not (Test-Path $path)) {
                [pscustomobject]@{
                    design = $job.Name
                    missing = $name
                }
            }
        }
    }
)

Write-Host "Validation ADS Momentum solve"
Write-Host "Dataset: $Dataset"
Write-Host "ADS root: $AdsRoot"
Write-Host "Design jobs found: $($jobs.Count)"
if (-not [string]::IsNullOrWhiteSpace($DesignGlob)) {
    Write-Host "Design glob: $DesignGlob"
}
if (-not [string]::IsNullOrWhiteSpace($FilterCsv)) {
    $FilterCsv = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($FilterCsv)
    Write-Host "Filter CSV: $FilterCsv"
    Write-Host "Filter key: $FilterKey"
}
Write-Host "Momentum maxThreads per job: $MaxThreads"
Write-Host "Parallel Momentum jobs: $ParallelJobs"
if ($StartIndex -ge 0) {
    Write-Host "Start index: $StartIndex"
}
if ($Reverse) {
    Write-Host "Order: reverse"
}
if ($SparseFrequencyPoints -gt 0) {
    Write-Host "Sparse frequency solve points: $SparseFrequencyPoints (collector interpolates to original grid)"
}
if ($Limit -gt 0) {
    Write-Host "Limit: $Limit"
}

if ($missingInputs.Count -gt 0 -and -not $RunEvenIfInputsMissing) {
    Write-Warning "Missing Momentum input files: $($missingInputs.Count)"
    $missingInputs | Select-Object -First 20 | Format-Table -AutoSize | Out-String | Write-Host
    throw "Run Data_Generation\nl_rf_agent.ads_interface.build_momentum_inputs_batch first, or pass -RunEvenIfInputsMissing."
}

$solveArgs = @(
    "-m", "nl_rf_agent.ads_interface.run_momentum_batch",
    $Dataset,
    "--ads-root", $AdsRoot,
    "--max-threads", "$MaxThreads",
    "--parallel-jobs", "$ParallelJobs"
)

if ($Limit -gt 0) {
    $solveArgs += @("--limit", "$Limit")
}
if ($MomentumTimeoutS -gt 0) {
    $solveArgs += @("--timeout-s", "$MomentumTimeoutS")
}
if (-not [string]::IsNullOrWhiteSpace($DesignGlob)) {
    $solveArgs += @("--design-glob", $DesignGlob)
}
if (-not [string]::IsNullOrWhiteSpace($FilterCsv)) {
    $solveArgs += @("--filter-csv", $FilterCsv, "--filter-key", $FilterKey)
}
if ($StartIndex -ge 0) {
    $solveArgs += @("--start-index", "$StartIndex")
}
if ($SparseFrequencyPoints -gt 0) {
    $solveArgs += @("--sparse-frequency-points", "$SparseFrequencyPoints")
}
if ($Reverse) {
    $solveArgs += "--reverse"
}
if ($OnlyFailed) {
    $solveArgs += "--only-failed"
}
if ($IncludeNeverRun) {
    $solveArgs += "--include-never-run"
}
if ($RunEvenIfInputsMissing) {
    $solveArgs += "--run-even-if-inputs-missing"
}

$collectArgs = @(
    "-m", "nl_rf_agent.dataset.collect_ads_results",
    $Dataset
)
if ($Limit -gt 0) {
    $collectArgs += @("--limit", "$Limit")
}

if ($DryRun -or $WhatIfPreference) {
    Write-Host ""
    Write-Host "Solve command:"
    Write-Host "$python $($solveArgs -join ' ')"
    if ($Collect) {
        Write-Host ""
        Write-Host "Collect command:"
        Write-Host "$python $($collectArgs -join ' ')"
    }
    exit 0
}

if (-not $PSCmdlet.ShouldProcess($Dataset, "Run ADS Momentum solves")) {
    exit 0
}

Push-Location $DataGenerationRoot
try {
    & $python @solveArgs
    $solveExitCode = $LASTEXITCODE

    if ($Collect) {
        & $python @collectArgs
        $collectExitCode = $LASTEXITCODE
        if ($collectExitCode -ne 0) {
            Write-Warning "Collection did not complete for every design. Check ads_results_index.csv and per-design ads_result_collect_status.json."
        }
    }
}
finally {
    Pop-Location
}
if ($solveExitCode -ne 0) {
    Write-Warning "Some Momentum solves failed or were incomplete. Re-run with -OnlyFailed -IncludeNeverRun after checking licenses/resources."
}

exit $solveExitCode

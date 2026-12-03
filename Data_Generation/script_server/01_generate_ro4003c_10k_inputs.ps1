[CmdletBinding()]
param(
    [int]$Count = 10000,
    [string]$Out = "datasets\pixel_ro4003c_2port_v3_10k",
    [string]$Config = "configs\dataset_2port_ro4003c.json",
    [string]$AdsRoot = "C:\Program Files\Keysight\ADS2026_Update2",
    [int]$Seed = 7,
    [int]$AdsMacroTimeoutS = 600,
    [int]$LayoutParallelJobs = 6,
    [int]$InputParallelJobs = 4,
    [int]$Limit = 0,
    [switch]$RegenerateDesigns,
    [switch]$AdaptiveStimulus,
    [switch]$NoClean,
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

function Invoke-PipelineStage {
    param(
        [string]$StepList,
        [string[]]$CommonArgs
    )

    $childArgs = @(
        "-m", "nl_rf_agent.dataset.run_ads_dataset_pipeline"
    ) + $CommonArgs + @("--steps", $StepList)

    Write-Host ""
    Write-Host "Running generation stage(s): $StepList"
    Write-Host ("Command: " + (Format-CommandLine -Parts (@($AdsPython) + $childArgs)))

    if ($DryRun) {
        return
    }

    & $AdsPython @childArgs
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if (-not $DryRun -and -not (Test-Path $AdsPython)) {
    throw "ADS Python was not found at $AdsPython"
}
if (-not (Test-Path $PackageRoot)) {
    throw "Python package folder was not found at $PackageRoot. Copy/sync the full repository to the server, not only script_server."
}
if ($LayoutParallelJobs -lt 1) {
    throw "LayoutParallelJobs must be at least 1."
}
if ($InputParallelJobs -lt 1) {
    throw "InputParallelJobs must be at least 1."
}
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$RepoRoot;$env:PYTHONPATH" } else { "$RepoRoot" }

$CommonArgs = @(
    "--count", "$Count",
    "--out", $Out,
    "--config", $Config,
    "--ads-root", $AdsRoot,
    "--seed", "$Seed",
    "--ads-macro-timeout-s", "$AdsMacroTimeoutS",
    "--layout-parallel-jobs", "$LayoutParallelJobs",
    "--input-parallel-jobs", "$InputParallelJobs",
    "--balance-distributions"
)

if ($Limit -gt 0) {
    $CommonArgs += @("--limit", "$Limit")
}
if ($RegenerateDesigns) {
    $CommonArgs += "--regenerate-designs"
}
if ($AdaptiveStimulus) {
    $CommonArgs += "--adaptive-stimulus"
}
if ($NoClean) {
    $CommonArgs += "--no-clean"
}

Write-Host "Preparing RO4003C 2-port dataset inputs for ADS Momentum."
Write-Host "Dataset: $Out"
Write-Host "Requested designs: $Count"
Write-Host "ADS root: $AdsRoot"
Write-Host "ADS macro timeout: $AdsMacroTimeoutS seconds"
Write-Host "Layout parallel jobs: $LayoutParallelJobs"
Write-Host "Momentum-input parallel jobs: $InputParallelJobs"
Write-Host "Balanced distributions: enabled"
Write-Host "Repo root on PYTHONPATH: $RepoRoot"

Push-Location $RepoRoot
try {
    Invoke-PipelineStage -StepList "verify,designs" -CommonArgs $CommonArgs
    Invoke-PipelineStage -StepList "layouts" -CommonArgs $CommonArgs
    Invoke-PipelineStage -StepList "inputs" -CommonArgs $CommonArgs
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Input generation complete. Momentum proj.* files should now be ready under:"
Write-Host (Join-Path $RepoRoot $Out)
exit 0

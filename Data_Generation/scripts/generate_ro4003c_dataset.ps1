param(
    [int]$Count = 128,
    [string]$Out = "datasets\pixel_ro4003c_2port_v1",
    [string]$Config = "configs\dataset_2port_ro4003c.json",
    [string]$AdsRoot = "C:\Program Files\Keysight\ADS2025_Update1",
    [int]$Seed = 7,
    [string]$Steps = "all",
    [int]$Limit = 0,
    [int]$AdsMacroTimeoutS = 300,
    [int]$MomentumTimeoutS = 0,
    [int]$MomentumMaxThreads = 0,
    [int]$MomentumParallelJobs = 1,
    [switch]$RegenerateDesigns,
    [switch]$BalanceDistributions,
    [switch]$AdaptiveStimulus,
    [switch]$NoClean,
    [switch]$SingleProcess
)

$ErrorActionPreference = "Stop"

$python = Join-Path $AdsRoot "tools\python\python.exe"
if (-not (Test-Path $python)) {
    throw "ADS Python was not found at $python"
}
if ($MomentumParallelJobs -lt 1) {
    throw "MomentumParallelJobs must be at least 1."
}

function New-PipelineArgs {
    param([string]$StepList)

    $args = @(
        "-m", "nl_rf_agent.dataset.run_ads_dataset_pipeline",
        "--config", $Config,
        "--out", $Out,
        "--count", "$Count",
        "--seed", "$Seed",
        "--ads-root", $AdsRoot,
        "--steps", $StepList,
        "--ads-macro-timeout-s", "$AdsMacroTimeoutS"
    )

    if ($Limit -gt 0) {
        $args += @("--limit", "$Limit")
    }
    if ($MomentumTimeoutS -gt 0) {
        $args += @("--momentum-timeout-s", "$MomentumTimeoutS")
    }
    if ($MomentumMaxThreads -gt 0) {
        $args += @("--momentum-max-threads", "$MomentumMaxThreads")
    }
    $args += @("--momentum-parallel-jobs", "$MomentumParallelJobs")
    if ($RegenerateDesigns) {
        $args += "--regenerate-designs"
    }
    if ($BalanceDistributions) {
        $args += "--balance-distributions"
    }
    if ($AdaptiveStimulus) {
        $args += "--adaptive-stimulus"
    }
    if ($NoClean) {
        $args += "--no-clean"
    }
    return $args
}

if ($Steps -eq "all" -and -not $SingleProcess) {
    $stageGroups = @("verify,designs", "layouts", "inputs", "simulate,collect")
    foreach ($stageGroup in $stageGroups) {
        Write-Host "Running dataset pipeline stage(s): $stageGroup"
        & $python @(New-PipelineArgs -StepList $stageGroup)
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
    exit 0
}

& $python @(New-PipelineArgs -StepList $Steps)
exit $LASTEXITCODE

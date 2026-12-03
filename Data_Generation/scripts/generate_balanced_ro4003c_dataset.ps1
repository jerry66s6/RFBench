param(
    [int]$Count = 1024,
    [string]$Out = "datasets\pixel_ro4003c_2port_v2_1k",
    [string]$Config = "configs\dataset_2port_ro4003c.json",
    [string]$AdsRoot = "C:\Program Files\Keysight\ADS2025_Update1",
    [int]$Seed = 7,
    [string]$Steps = "designs",
    [int]$Limit = 0,
    [int]$AdsMacroTimeoutS = 300,
    [int]$MomentumTimeoutS = 0,
    [int]$MomentumMaxThreads = 16,
    [int]$MomentumParallelJobs = 4,
    [switch]$RegenerateDesigns,
    [switch]$AdaptiveStimulus,
    [switch]$NoClean,
    [switch]$SingleProcess
)

$ErrorActionPreference = "Stop"

$script = Join-Path $PSScriptRoot "generate_ro4003c_dataset.ps1"
$scriptArgs = @{
    Count = $Count
    Out = $Out
    Config = $Config
    AdsRoot = $AdsRoot
    Seed = $Seed
    Steps = $Steps
    AdsMacroTimeoutS = $AdsMacroTimeoutS
    MomentumMaxThreads = $MomentumMaxThreads
    MomentumParallelJobs = $MomentumParallelJobs
    BalanceDistributions = $true
}

if ($Limit -gt 0) {
    $scriptArgs["Limit"] = $Limit
}
if ($MomentumTimeoutS -gt 0) {
    $scriptArgs["MomentumTimeoutS"] = $MomentumTimeoutS
}
if ($RegenerateDesigns) {
    $scriptArgs["RegenerateDesigns"] = $true
}
if ($AdaptiveStimulus) {
    $scriptArgs["AdaptiveStimulus"] = $true
}
if ($NoClean) {
    $scriptArgs["NoClean"] = $true
}
if ($SingleProcess) {
    $scriptArgs["SingleProcess"] = $true
}

Write-Host "Generating balanced RO4003C dataset: $Out"
Write-Host "Count: $Count"
Write-Host "Steps: $Steps"
& $script @scriptArgs
exit $LASTEXITCODE

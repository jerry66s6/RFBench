[CmdletBinding()]
param(
    [int]$Count = 1000,
    [string]$Out = "datasets\pixel_ro4003c_2port_multipath_1k",
    [string]$Config = "configs\dataset_2port_ro4003c.json",
    [string]$AdsRoot = "C:\Program Files\Keysight\ADS2026_Update2",
    [int]$Seed = 77,
    [int]$MinPaths = 3,
    [int]$AdsMacroTimeoutS = 600,
    [int]$LayoutParallelJobs = 6,
    [int]$InputParallelJobs = 4,
    [int]$Limit = 0,
    [switch]$SkipAdsInputs,
    [switch]$Clean,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$AdsPython = Join-Path $AdsRoot "tools\python\python.exe"
$PackageRoot = Join-Path $RepoRoot "nl_rf_agent"

function Resolve-AdsInstallRoot {
    param([string]$PreferredRoot)
    $candidates = @()
    if ($PreferredRoot -ne "") { $candidates += $PreferredRoot }
    if ($env:HPEESOF_DIR) { $candidates += $env:HPEESOF_DIR }
    foreach ($base in @("C:\Program Files\Keysight", "D:\Program Files\Keysight")) {
        if (Test-Path $base) {
            $candidates += Get-ChildItem $base -Directory -Filter "ADS*" |
                Sort-Object LastWriteTime -Descending |
                ForEach-Object { $_.FullName }
        }
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if ((Test-Path (Join-Path $candidate "tools\python\python.exe")) -and
            (Test-Path (Join-Path $candidate "bin\ads.exe"))) {
            return (Resolve-Path $candidate).Path
        }
    }
    return $PreferredRoot
}

function Format-CommandLine {
    param([string[]]$Parts)
    ($Parts | ForEach-Object {
        if ($_ -match "[\s']") { "'" + ($_ -replace "'", "''") + "'" } else { $_ }
    }) -join " "
}

function Invoke-Step {
    param([string[]]$CommandParts)
    Write-Host ""
    Write-Host ("Command: " + (Format-CommandLine -Parts $CommandParts))
    if ($DryRun) { return }
    $exe = $CommandParts[0]
    $args = $CommandParts[1..($CommandParts.Count - 1)]
    & $exe @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$AdsRoot = Resolve-AdsInstallRoot -PreferredRoot $AdsRoot
$AdsPython = Join-Path $AdsRoot "tools\python\python.exe"

if (-not (Test-Path $PackageRoot)) {
    throw "Python package folder was not found at $PackageRoot. Run this from a full repository checkout."
}
if (-not $DryRun -and -not (Test-Path $AdsPython)) {
    throw "ADS Python was not found at $AdsPython"
}
if ($LayoutParallelJobs -lt 1) { throw "LayoutParallelJobs must be at least 1." }
if ($InputParallelJobs -lt 1) { throw "InputParallelJobs must be at least 1." }
if ($MinPaths -lt 3) { throw "MinPaths should be at least 3 for this dataset." }

$env:PYTHONPATH = if ($env:PYTHONPATH) { "$RepoRoot;$env:PYTHONPATH" } else { "$RepoRoot" }

Write-Host "Generating RO4003C multipath dataset."
Write-Host "Dataset: $Out"
Write-Host "Count: $Count"
Write-Host "Minimum edge-disjoint paths: $MinPaths"
Write-Host "ADS root: $AdsRoot"
Write-Host "Layout parallel jobs: $LayoutParallelJobs"
Write-Host "Momentum-input parallel jobs: $InputParallelJobs"

Push-Location $RepoRoot
try {
    if ($Clean -and (Test-Path $Out)) {
        $resolvedOut = Resolve-Path $Out
        if (-not $resolvedOut.Path.StartsWith($RepoRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Refusing to clean output outside repo: $($resolvedOut.Path)"
        }
        if (-not $DryRun) {
            Remove-Item -LiteralPath $resolvedOut.Path -Recurse -Force
        }
    }

    $genArgs = @(
        $AdsPython,
        "-m", "nl_rf_agent.dataset.generate_multipath_designs",
        "--config", $Config,
        "--out", $Out,
        "--count", "$Count",
        "--seed", "$Seed",
        "--min-paths", "$MinPaths"
    )
    Invoke-Step -CommandParts $genArgs

    if (-not $SkipAdsInputs) {
        $layoutArgs = @(
            $AdsPython,
            "-m", "nl_rf_agent.ads_interface.build_layout_batch",
            $Out,
            "--ads-root", $AdsRoot,
            "--parallel-jobs", "$LayoutParallelJobs"
        )
        if ($Limit -gt 0) { $layoutArgs += @("--limit", "$Limit") }
        Invoke-Step -CommandParts $layoutArgs

        $inputArgs = @(
            $AdsPython,
            "-m", "nl_rf_agent.ads_interface.build_momentum_inputs_batch",
            $Out,
            "--ads-root", $AdsRoot,
            "--ads-macro-timeout-s", "$AdsMacroTimeoutS",
            "--parallel-jobs", "$InputParallelJobs"
        )
        if ($Limit -gt 0) { $inputArgs += @("--limit", "$Limit") }
        Invoke-Step -CommandParts $inputArgs
    }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Multipath dataset generation complete."
Write-Host "Dataset: $Out"
exit 0

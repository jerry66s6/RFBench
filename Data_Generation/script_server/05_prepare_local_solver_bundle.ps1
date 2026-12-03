[CmdletBinding()]
param(
    [int]$Count = 10000,
    [string]$Dataset = "datasets\pixel_ro4003c_2port_v3_10k",
    [string]$BundleOut = "datasets\pixel_ro4003c_2port_v3_10k_solver_bundle",
    [string]$Config = "configs\dataset_2port_ro4003c.json",
    [string]$AdsRoot = "C:\Program Files\Keysight\ADS2026_Update2",
    [int]$Seed = 7,
    [int]$AdsMacroTimeoutS = 600,
    [int]$LayoutParallelJobs = 6,
    [int]$InputParallelJobs = 4,
    [int]$Limit = 0,
    [string]$ServerDatasetPath = "",
    [switch]$SkipGenerate,
    [switch]$RegenerateDesigns,
    [switch]$CleanBundle,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$GenerateScript = Join-Path $PSScriptRoot "01_generate_ro4003c_10k_inputs.ps1"
$PackageRoot = Join-Path $RepoRoot "nl_rf_agent"

function Resolve-AdsInstallRoot {
    param([string]$PreferredRoot)

    $candidates = @()
    if ($PreferredRoot -ne "") {
        $candidates += $PreferredRoot
    }
    if ($env:HPEESOF_DIR) {
        $candidates += $env:HPEESOF_DIR
    }
    foreach ($base in @("C:\Program Files\Keysight", "D:\Program Files\Keysight")) {
        if (Test-Path $base) {
            $candidates += Get-ChildItem $base -Directory -Filter "ADS*" |
                Sort-Object LastWriteTime -Descending |
                ForEach-Object { $_.FullName }
        }
    }
    $candidates += @(
        "C:\Program Files\Keysight\ADS2026_Update2",
        "C:\Program Files\Keysight\ADS2026_Update1",
        "C:\Program Files\Keysight\ADS2026",
        "C:\Program Files\Keysight\ADS2025_Update1",
        "C:\Program Files\Keysight\ADS2025",
        "C:\Program Files\Keysight\ADS2024_Update1",
        "D:\Program Files\Keysight\ADS2026_Update2",
        "D:\Program Files\Keysight\ADS2025_Update1"
    )

    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if ((Test-Path (Join-Path $candidate "tools\python\python.exe")) -and
            (Test-Path (Join-Path $candidate "bin\ads.exe"))) {
            return (Resolve-Path $candidate).Path
        }
    }
    return $null
}

$ResolvedAdsRoot = Resolve-AdsInstallRoot -PreferredRoot $AdsRoot
if ($ResolvedAdsRoot) {
    $AdsRoot = $ResolvedAdsRoot
}
$AdsPython = Join-Path $AdsRoot "tools\python\python.exe"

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

function Invoke-CommandChecked {
    param([string[]]$CommandParts)

    Write-Host ""
    Write-Host ("Command: " + (Format-CommandLine -Parts $CommandParts))
    if ($DryRun) {
        return
    }
    $exe = $CommandParts[0]
    $args = $CommandParts[1..($CommandParts.Count - 1)]
    & $exe @args
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if (-not (Test-Path $GenerateScript)) {
    throw "Local generation wrapper was not found at $GenerateScript"
}
if (-not $DryRun -and -not (Test-Path $AdsPython)) {
    throw "ADS Python was not found. Pass your local install root with -AdsRoot, for example -AdsRoot 'C:\Program Files\Keysight\ADS2025_Update1'. Tried resolved path: $AdsPython"
}
if (-not (Test-Path $PackageRoot)) {
    throw "Python package folder was not found at $PackageRoot. Run this from a full repository checkout."
}

$env:PYTHONPATH = if ($env:PYTHONPATH) { "$RepoRoot;$env:PYTHONPATH" } else { "$RepoRoot" }

Write-Host "Preparing local ADS Momentum solver bundle."
Write-Host "Dataset: $Dataset"
Write-Host "Bundle output: $BundleOut"
Write-Host "ADS root: $AdsRoot"
Write-Host "Requested count: $Count"
Write-Host "Repo root on PYTHONPATH: $RepoRoot"

Push-Location $RepoRoot
try {
    if (-not $SkipGenerate) {
        $genArgs = @(
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-File", $GenerateScript,
            "-Count", "$Count",
            "-Out", $Dataset,
            "-Config", $Config,
            "-AdsRoot", $AdsRoot,
            "-Seed", "$Seed",
            "-AdsMacroTimeoutS", "$AdsMacroTimeoutS",
            "-LayoutParallelJobs", "$LayoutParallelJobs",
            "-InputParallelJobs", "$InputParallelJobs"
        )
        if ($Limit -gt 0) {
            $genArgs += @("-Limit", "$Limit")
        }
        if ($RegenerateDesigns) {
            $genArgs += "-RegenerateDesigns"
        }
        Invoke-CommandChecked -CommandParts $genArgs
    }

    $RequiredCount = if ($Limit -gt 0) { $Limit } else { $Count }
    $bundleArgs = @(
        $AdsPython,
        "-m", "nl_rf_agent.dataset.prepare_solver_bundle",
        $Dataset,
        "--out", $BundleOut,
        "--require-count", "$RequiredCount"
    )
    if ($Limit -gt 0) {
        $bundleArgs += @("--limit", "$Limit")
    }
    if ($CleanBundle) {
        $bundleArgs += "--clean"
    }
    Invoke-CommandChecked -CommandParts $bundleArgs

    if ($ServerDatasetPath -ne "") {
        $SourcePath = if (Test-Path $BundleOut) { (Resolve-Path $BundleOut).Path } else { $BundleOut }
        $robocopyArgs = @(
            "robocopy.exe",
            $SourcePath,
            $ServerDatasetPath,
            "/E",
            "/MT:32",
            "/R:2",
            "/W:2"
        )
        Write-Host ""
        Write-Host "Uploading bundle with robocopy. This copies into the destination but does not delete extra destination files."
        Write-Host ("Command: " + (Format-CommandLine -Parts $robocopyArgs))
        if (-not $DryRun) {
            & robocopy.exe @($robocopyArgs[1..($robocopyArgs.Count - 1)])
            if ($LASTEXITCODE -gt 7) {
                exit $LASTEXITCODE
            }
        }
    }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Solver bundle is ready."
Write-Host "Local bundle: $BundleOut"
if ($ServerDatasetPath -ne "") {
    Write-Host "Server copy target: $ServerDatasetPath"
    Write-Host "Next on the server: run script_server\06_relocate_uploaded_solver_bundle.ps1, then script_server\02_solve_ro4003c_10k.ps1."
}
else {
    Write-Host "Upload this bundle folder to the server dataset location, then run script_server\06_relocate_uploaded_solver_bundle.ps1 there."
}

exit 0

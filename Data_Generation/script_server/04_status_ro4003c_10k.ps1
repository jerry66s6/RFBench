[CmdletBinding()]
param(
    [string]$Dataset = "datasets\pixel_ro4003c_2port_v3_10k"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$DatasetPath = Join-Path $RepoRoot $Dataset
$DesignRoot = Join-Path $DatasetPath "designs"

function Count-Files {
    param([string]$Filter)

    if (-not (Test-Path $DesignRoot)) {
        return 0
    }
    return @(Get-ChildItem -Path $DesignRoot -Recurse -Filter $Filter -File).Count
}

function Count-JsonStatus {
    param(
        [string]$Filter,
        [scriptblock]$Predicate
    )

    if (-not (Test-Path $DesignRoot)) {
        return 0
    }

    $count = 0
    foreach ($statusFile in Get-ChildItem -Path $DesignRoot -Recurse -Filter $Filter -File) {
        try {
            $payload = Get-Content $statusFile.FullName -Raw | ConvertFrom-Json
            if (& $Predicate $payload) {
                $count += 1
            }
        } catch {
        }
    }
    return $count
}

function Count-CsvRows {
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        return 0
    }

    $lineCount = @(Get-Content $Path).Count
    if ($lineCount -le 1) {
        return 0
    }
    return $lineCount - 1
}

$DesignCount = Count-Files -Filter "ads_job.json"
$InputStatusCount = Count-Files -Filter "ads_momentum_setup_status.json"
$InputOkCount = Count-JsonStatus -Filter "ads_momentum_setup_status.json" -Predicate {
    param($payload)
    return $payload.ok -eq $true
}
$RunStatusCount = Count-Files -Filter "ads_momentum_run_status.json"
$RunOkCount = Count-JsonStatus -Filter "ads_momentum_run_status.json" -Predicate {
    param($payload)
    return $payload.ok -eq $true -and $payload.status -eq "momentum_run_complete"
}
$CollectStatusCount = Count-Files -Filter "ads_result_collect_status.json"
$CollectedCount = Count-JsonStatus -Filter "ads_result_collect_status.json" -Predicate {
    param($payload)
    return $payload.status -eq "sparameters_collected"
}
$NpzCount = Count-Files -Filter "sparameters.npz"
$DatasetIndexRows = Count-CsvRows -Path (Join-Path $DatasetPath "dataset_index.csv")
$AdsResultsRows = Count-CsvRows -Path (Join-Path $DatasetPath "ads_results_index.csv")

[pscustomobject]@{
    Dataset = $DatasetPath
    Designs = $DesignCount
    DatasetIndexRows = $DatasetIndexRows
    MomentumInputStatusFiles = $InputStatusCount
    MomentumInputsOk = $InputOkCount
    MomentumRunStatusFiles = $RunStatusCount
    MomentumRunsOk = $RunOkCount
    CollectStatusFiles = $CollectStatusCount
    CollectedSParameters = $CollectedCount
    SParameterNpzFiles = $NpzCount
    AdsResultsIndexRows = $AdsResultsRows
} | Format-List

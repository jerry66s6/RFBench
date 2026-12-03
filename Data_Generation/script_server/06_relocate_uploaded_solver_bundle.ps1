[CmdletBinding()]
param(
    [string]$Dataset = "datasets\pixel_ro4003c_2port_v3_10k",
    [string]$AdsRoot = "C:\Program Files\Keysight\ADS2026_Update2",
    [switch]$KeepRunResults,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$DatasetPath = if ([System.IO.Path]::IsPathRooted($Dataset)) {
    $Dataset
} else {
    Join-Path $RepoRoot $Dataset
}
$DatasetPath = [System.IO.Path]::GetFullPath($DatasetPath)
$DesignRoot = Join-Path $DatasetPath "designs"

function Write-JsonFile {
    param(
        [string]$Path,
        [object]$Payload
    )
    $json = $Payload | ConvertTo-Json -Depth 64
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $json + [Environment]::NewLine, $utf8NoBom)
}

function Read-JsonFile {
    param([string]$Path)
    return Get-Content $Path -Raw | ConvertFrom-Json
}

function Remove-RunArtifacts {
    param([string]$DesignDir)

    $removed = @()
    foreach ($name in @("ads_momentum_run_status.json", "ads_result_collect_status.json", "sparameters.npz", "sparameter_qc.json")) {
        $path = Join-Path $DesignDir $name
        if (Test-Path $path) {
            Remove-Item -LiteralPath $path -Force
            $removed += $name
        }
    }

    $adsResults = Join-Path $DesignDir "ads_results"
    if (Test-Path $adsResults) {
        Get-ChildItem -Path $adsResults -Recurse -File | Remove-Item -Force
        $removed += "ads_results/*"
    }
    return $removed
}

function Update-Manifest {
    $manifestPath = Join-Path $DatasetPath "dataset_manifest.json"
    if (-not (Test-Path $manifestPath)) {
        return
    }
    try {
        $manifest = Read-JsonFile $manifestPath
        $manifest | Add-Member -NotePropertyName output_dir -NotePropertyValue $DatasetPath -Force
        $manifest | Add-Member -NotePropertyName relocated_utc -NotePropertyValue ([DateTime]::UtcNow.ToString("s") + "Z") -Force
        Write-JsonFile -Path $manifestPath -Payload $manifest
    } catch {
        Write-Warning "Could not update dataset_manifest.json: $($_.Exception.Message)"
    }
}

function Update-Index {
    $indexPath = Join-Path $DatasetPath "dataset_index.csv"
    if (-not (Test-Path $indexPath)) {
        return 0
    }
    try {
        $rows = Import-Csv $indexPath
        foreach ($row in $rows) {
            if ($row.PSObject.Properties.Name -contains "file_path" -and $row.design_id) {
                $row.file_path = Join-Path $DatasetPath ("designs\{0}\metadata.json" -f $row.design_id)
            }
        }
        $rows | Export-Csv -Path $indexPath -NoTypeInformation -Encoding UTF8
        return @($rows).Count
    } catch {
        Write-Warning "Could not update dataset_index.csv: $($_.Exception.Message)"
        return 0
    }
}

if (-not (Test-Path $DesignRoot)) {
    throw "Dataset designs folder was not found at $DesignRoot"
}

Write-Host "Relocating uploaded ADS Momentum solver bundle."
Write-Host "Dataset: $DatasetPath"
Write-Host "Repo root: $RepoRoot"
Write-Host "Clear stale run results: $(-not $KeepRunResults)"

if ($DryRun) {
    $count = @(Get-ChildItem -Path $DesignRoot -Directory).Count
    Write-Host "Dry run: would relocate $count design folders."
    exit 0
}

$relocated = @()
$removedByDesign = @{}
$jobFiles = Get-ChildItem -Path $DesignRoot -Recurse -Filter ads_job.json -File | Sort-Object FullName
if (-not $jobFiles) {
    throw "No ads_job.json files found under $DesignRoot"
}

foreach ($jobFile in $jobFiles) {
    $designDir = Split-Path -Parent $jobFile.FullName
    $designId = Split-Path -Leaf $designDir
    $workspaceDir = Join-Path $designDir "ads_workspace"
    $simulationDir = Join-Path $designDir "ads_simulation"

    $job = Read-JsonFile $jobFile.FullName
    $job | Add-Member -NotePropertyName design_id -NotePropertyValue $designId -Force
    $job | Add-Member -NotePropertyName workspace_dir -NotePropertyValue $workspaceDir -Force
    $job | Add-Member -NotePropertyName simulation_dir -NotePropertyValue $simulationDir -Force

    if (-not ($job.PSObject.Properties.Name -contains "expected_outputs") -or $null -eq $job.expected_outputs) {
        $job | Add-Member -NotePropertyName expected_outputs -NotePropertyValue ([pscustomobject]@{}) -Force
    }
    $job.expected_outputs | Add-Member -NotePropertyName citifile -NotePropertyValue "proj.cti" -Force
    $job.expected_outputs | Add-Member -NotePropertyName dataset -NotePropertyValue "$designId.ds" -Force
    $job.expected_outputs | Add-Member -NotePropertyName touchstone -NotePropertyValue "$designId.s2p" -Force
    Write-JsonFile -Path $jobFile.FullName -Payload $job

    $setupPath = Join-Path $designDir "ads_momentum_setup_status.json"
    if (Test-Path $setupPath) {
        try {
            $setup = Read-JsonFile $setupPath
            $setup | Add-Member -NotePropertyName workspace_dir -NotePropertyValue $workspaceDir -Force
            $setup | Add-Member -NotePropertyName simulation_dir -NotePropertyValue $simulationDir -Force
            $setup | Add-Member -NotePropertyName relocated_utc -NotePropertyValue ([DateTime]::UtcNow.ToString("s") + "Z") -Force
            Write-JsonFile -Path $setupPath -Payload $setup
        } catch {
            Write-Warning "Could not update $setupPath`: $($_.Exception.Message)"
        }
    }

    if (-not $KeepRunResults) {
        $removed = Remove-RunArtifacts -DesignDir $designDir
        if ($removed.Count -gt 0) {
            $removedByDesign[$designId] = $removed
        }
    }

    $relocated += [pscustomobject]@{
        design_id = $designId
        job_json = $jobFile.FullName
        workspace_dir = $workspaceDir
        simulation_dir = $simulationDir
    }
}

Update-Manifest
$indexRows = Update-Index

$status = [pscustomobject]@{
    status = "relocated"
    dataset_dir = $DatasetPath
    count = $relocated.Count
    index_rows = $indexRows
    clear_run_results = (-not $KeepRunResults)
    removed_result_design_count = $removedByDesign.Count
    updated_utc = ([DateTime]::UtcNow.ToString("s") + "Z")
}
Write-JsonFile -Path (Join-Path $DatasetPath "dataset_relocation_status.json") -Payload $status

Write-Host ""
$status | Format-List

$StatusScript = Join-Path $PSScriptRoot "04_status_ro4003c_10k.ps1"
if (Test-Path $StatusScript) {
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File $StatusScript -Dataset $Dataset
}

exit 0

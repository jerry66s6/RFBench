# Server ADS Dataset Scripts

These wrappers are for the 72-core ADS server with ADS installed at:

```powershell
C:\Program Files\Keysight\ADS2026_Update2
```

Run from the repository root:

```powershell
cd E:\Agents4RF
```

## 1. Generate 10k geometry/layout/Momentum inputs

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\script_server\01_generate_ro4003c_10k_inputs.ps1
```

This writes:

```text
datasets\pixel_ro4003c_2port_v3_10k
```

It runs `verify,designs`, then `layouts`, then `inputs`, so it is resumable. If the run is interrupted, run the same command again. To intentionally replace the generated geometries, add `-RegenerateDesigns`.

The server wrappers call the repository Python modules directly with ADS Python. They do not require the older `scripts\*.ps1` wrappers to exist.

The input-preparation script parallelizes ADS layout creation and Momentum input generation by default:

```text
layout creation:       6 parallel ADS Python jobs
Momentum input export: 4 parallel ADS macro jobs
```

For a 72-core machine, you can try a more aggressive setup if ADS memory and licenses are stable:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\script_server\01_generate_ro4003c_10k_inputs.ps1 -LayoutParallelJobs 8 -InputParallelJobs 6
```

If ADS starts failing during workspace or macro startup, reduce `-InputParallelJobs` first.

If ADS Python reports `No module named nl_rf_agent`, make sure the full repository is on the server and not just this folder:

```powershell
Test-Path .\nl_rf_agent
Test-Path .\configs\dataset_2port_ro4003c.json
```

The scripts add the repository root to `PYTHONPATH` automatically, but the `nl_rf_agent` package still has to exist beside `script_server`.

## 2. Solve and collect with 72-core defaults

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\script_server\02_solve_ro4003c_10k.ps1
```

Default solver split:

```text
6 parallel Momentum jobs x 12 threads/job = 72 requested solver threads
```

If Momentum license checkout failures appear, reduce parallel jobs first:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\script_server\02_solve_ro4003c_10k.ps1 -ParallelJobs 4 -MaxThreads 16
```

The solve script collects S-parameters after solving and retries failed or incomplete jobs twice by default.

## Alternative: prepare locally, solve on server

If the server is awkward for ADS layout/input generation, generate the geometry and Momentum `proj.*` inputs on the local machine, then upload only the solver-ready bundle.

On the local machine:

```powershell
cd E:\Agents4RF

powershell.exe -ExecutionPolicy Bypass -File .\script_server\05_prepare_local_solver_bundle.ps1 `
  -Dataset datasets\pixel_ro4003c_2port_v3_10k `
  -BundleOut datasets\pixel_ro4003c_2port_v3_10k_solver_bundle `
  -Count 10000 `
  -CleanBundle
```

The script tries to auto-detect ADS from `HPEESOF_DIR` and common Keysight install folders. To list local ADS installs:

```powershell
Get-ChildItem "C:\Program Files\Keysight" -Directory -Filter "ADS*" |
  Select-Object FullName
```

If needed, pass the local ADS root explicitly:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\script_server\05_prepare_local_solver_bundle.ps1 `
  -AdsRoot "C:\Program Files\Keysight\ADS2025_Update1" `
  -Dataset datasets\pixel_ro4003c_2port_v3_10k `
  -BundleOut datasets\pixel_ro4003c_2port_v3_10k_solver_bundle `
  -Count 10000 `
  -CleanBundle
```

This bundle contains the generated design metadata, geometry arrays, and per-design `ads_simulation\proj.*` Momentum input files. It intentionally does not require ADS workspace regeneration on the server.

If the local machine can reach a server share, copy directly:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\script_server\05_prepare_local_solver_bundle.ps1 `
  -Dataset datasets\pixel_ro4003c_2port_v3_10k `
  -BundleOut datasets\pixel_ro4003c_2port_v3_10k_solver_bundle `
  -Count 10000 `
  -CleanBundle `
  -ServerDatasetPath "\\SERVER\share\Agents4RF\datasets\pixel_ro4003c_2port_v3_10k"
```

On the server, after the bundle folder is copied into `D:\RFBench\datasets\pixel_ro4003c_2port_v3_10k`, rewrite moved paths:

```powershell
cd D:\RFBench

powershell.exe -ExecutionPolicy Bypass -File .\script_server\06_relocate_uploaded_solver_bundle.ps1 `
  -Dataset datasets\pixel_ro4003c_2port_v3_10k
```

Then solve as usual:

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\script_server\02_solve_ro4003c_10k.ps1 `
  -Dataset datasets\pixel_ro4003c_2port_v3_10k `
  -ParallelJobs 6 `
  -MaxThreads 12
```

## 3. Check progress

```powershell
powershell.exe -ExecutionPolicy Bypass -File .\script_server\04_status_ro4003c_10k.ps1
```

## 4. Generate the QC report

```powershell
& 'C:\Program Files\Keysight\ADS2026_Update2\tools\python\python.exe' `
  -m nl_rf_agent.dataset.qc_report `
  datasets\pixel_ro4003c_2port_v3_10k
```

Use `-DryRun` on any script to print the underlying commands without launching ADS.

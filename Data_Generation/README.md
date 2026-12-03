# RFBench Data Generation

This directory contains the source and configuration used to construct the
RFBench two-port pixel-layout corpus. The resulting 10,000-design simulated corpus is
published on Hugging Face as the `designs` config of
[`Jerry1030/RFBench`](https://huggingface.co/datasets/Jerry1030/RFBench).

## Paper-aligned configuration

`configs/dataset_2port_ro4003c.json` specifies:

- a 16 x 16 binary pixel region on a 30 mm x 24 mm board;
- a 20 mm x 20 mm design region with 1.15 mm feeds;
- Rogers RO4003C (`er=3.55`, loss tangent `0.0027`, height `0.508 mm`,
  copper thickness `35 um`);
- 201 frequency samples from 1 GHz through 10 GHz;
- connectivity, feed-contact, fill-ratio, and isolated-metal checks; and
- five balanced structure families: `edge_connected_random`, `symmetric_lr`,
  `symmetric_tb`, `rot180`, and `microstrip_primitives`.

The fixed geometry-generation seed used by the commands below is `7`.

## Generate the 10,000 geometries

Run from this directory with Python 3.10 or newer and NumPy installed:

```bash
python3 -m pip install -r requirements.txt

python3 -m nl_rf_agent.dataset.generate_designs \
  --config configs/dataset_2port_ro4003c.json \
  --count 10000 \
  --seed 7 \
  --balance-distributions \
  --out datasets/pixel_ro4003c_2port_10k
```

Each accepted design contains the binary grid, token representation, preview,
metadata, and an ADS job manifest. `dataset_index.csv` and
`dataset_manifest.json` summarize the generated corpus. Absolute paths that
appear in newly generated manifests describe only the local output location;
they are not inputs to the geometry algorithm.

## Build and solve the simulator jobs

ADS/Momentum is proprietary software and is not included. On a Windows
machine with a licensed ADS installation, the supplied PowerShell pipeline
performs layout creation, Momentum input creation, simulation, result
collection, and quality control:

```powershell
powershell.exe -ExecutionPolicy Bypass `
  -File .\scripts\generate_ro4003c_dataset.ps1 `
  -Count 10000 `
  -Out datasets\pixel_ro4003c_2port_10k `
  -BalanceDistributions `
  -Steps all
```

The equivalent staged workflow is:

1. `nl_rf_agent.dataset.generate_designs` generates and validates layouts.
2. `nl_rf_agent.ads_interface.build_layout_batch` creates ADS layouts.
3. `nl_rf_agent.ads_interface.build_momentum_inputs_batch` writes `proj.*`
   Momentum inputs.
4. `nl_rf_agent.ads_interface.run_momentum_batch` solves the jobs.
5. `nl_rf_agent.dataset.collect_ads_results` parses S-parameter outputs and
   applies quality-control checks.
6. `nl_rf_agent.dataset.qc_report` summarizes collected results and QC.

The `script_server/` wrappers expose the same stages for batch execution,
status inspection, failed-job diagnosis, and resumable solving. Raw HDF5
packaging is outside the scope of this size-limited supplement.

## Tests

The geometry, topology, parsing, pipeline, ADS-configuration, and Momentum
setup tests do not launch a full 10,000-job simulation:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
python3 -m unittest discover -s tests -p 'test_*.py'
```

Matplotlib is optional and is used only for QC plots. Without it, the JSON,
CSV, and Markdown QC summaries are still generated.

For a small geometry-only smoke test:

```bash
python3 -m nl_rf_agent.dataset.generate_designs \
  --config configs/dataset_2port_ro4003c.json \
  --count 10 \
  --seed 7 \
  --balance-distributions \
  --out /tmp/rfbench_generation_smoke
```

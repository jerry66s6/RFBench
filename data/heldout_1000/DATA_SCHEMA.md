# Held-Out Data Schema

All canonical T1, T2, T3, T6, and T7 records join one-to-one on `design_id`.
The exact set of keys is listed in `index.csv` and
`../splits/official_test_ids.txt`. There are 1,000 unique designs: 200 from
each of the five structural categories.

## Canonical tables

| File under `evaluation/ground_truth/` | Canonical content |
| --- | --- |
| `task1_ground_truth.csv` | Structured RF target specification, category, and response type shared by T1a and T1b |
| `task2a_ground_truth.csv` | Layout primitives and 16 x 16 binary geometry target |
| `task2b_ground_truth.csv` | Canonical image filename and 16 x 16 binary geometry target |
| `task3_ground_truth.csv` | Complete complex two-port response at 201 frequencies |
| `task6_ground_truth.csv` | Structural category and feature labels |
| `task7_ground_truth.csv` | Overall response class and frequency grid |

T1a and T1b intentionally share `task1_ground_truth.csv`: every target
specification and metadata value is the same, while the task prompts and saved
model predictions are different.

For each Task 3 design, `frequency_ghz` contains 201 points from 1 through
10 GHz. `gt_sreal_simg` stores `s_real` and `s_imag`, and
`gt_smagdb_sphase` stores `s_mag_db` and `s_phase_rad`. Each representation
contains 201 values for S11, S12, S21, and S22.

## Shared assets and configuration

- `../images/<image_filename>` contains the only stored copy of each layout
  image.
- `../../Data_Generation/configs/dataset_2port_ro4003c.json` contains the
  shared substrate, geometry, topology, and frequency configuration.
- T4 and T5 use their separate fixed 250-row and 100-row canonical tables.

## Derived records

`RFbench_sft/data_converted/test.jsonl.gz` is an intentionally derived,
model-ready conversation view of the canonical panel. It is retained because
it fixes the exact prompt/message formatting and Task 3 frequency
segmentation used by SFT. It does not contain another image bundle: all image
records reference `data/images/`.

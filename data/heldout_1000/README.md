# 1,000-Design Held-Out Panel

The shared 1,000-design panel is used by T1, T2, T3, T6, and T7. `index.csv` lists one row per design and maps the
design identifier to its structural category, layout image, and response
class.

Common assets and dense labels are stored once. Run
`python scripts/download_data.py` from the repository root to fetch them from
Hugging Face:

- images: `../images/<image_filename>`;
- fixed identifiers: `../splits/official_test_ids.txt`;
- T1a/T1b structured specifications:
  `../../evaluation/ground_truth/task1_ground_truth.csv` (shared because the
  specifications and metadata are identical; their prompts differ);
- layout targets: `../../evaluation/ground_truth/task2a_ground_truth.csv` and
  `task2b_ground_truth.csv`;
- numeric and text representation targets:
  `task2a_ground_truth.csv` and `task2b_ground_truth.csv`;
- complex S-parameter targets: `task3_ground_truth.csv`;
- structural labels: `task6_ground_truth.csv`; and
- response classes: `task7_ground_truth.csv`.

The panel is balanced across the five paper categories, with 200 designs from
each category. T4 and T5 use separate fixed panels of 250 and 100 rows,
respectively, under `../../evaluation/ground_truth/`.

See `DATA_SCHEMA.md` for the join keys, exact S-parameter representation, and
the distinction between canonical data and intentionally derived SFT records.

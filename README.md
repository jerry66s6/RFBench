# RFBench

**RFBench: A Simulator-Grounded Multimodal Benchmark for Passive RF Layout Design and Understanding**

Jiarui Cui, Boxun Yan

**Accepted at AAAI-27** (the 41st AAAI Conference on Artificial Intelligence)

Paper: [arXiv:2611.23410](https://arxiv.org/abs/2611.23410) · Data: [Hugging Face](https://huggingface.co/datasets/Jerry1030/RFBench)

RFBench is a dataset and benchmark for evaluating whether multimodal language models can connect passive RF design intent, layout geometry and electromagnetic behavior. It contains 10,000 two-port planar layouts simulated with ADS Momentum. Each design is stored as editable geometric primitives, a rendered image, a 16×16 occupancy grid, and the full complex 2×2 S-parameter matrix at 201 frequencies from 1 to 10 GHz, together with a structural category and an RF response label.

This repository contains the evaluator, the exact task prompts, the task-data builders, the SFT and GRPO adaptation recipes, and the data-generation source. The data and evaluation panels are hosted on Hugging Face.

## Tasks

| ID | Ability | Input | Output | Test *n* |
|---|---|---|---|---|
| T1a | Layout generation | RF response specification | Primitive layout | 1,000 |
| T1b | Category-constrained generation | RF specification + category | Primitive layout | 1,000 |
| T2a / T2b | Representation translation | Primitive layout / layout image | 16×16 binary grid | 1,000 |
| T3a / T3b | Response prediction | Primitive layout / layout image | Complex 2×2 S-parameter sweep | 1,000 |
| T4 | Simulator execution | T1a-generated layout | ADS run + simulated response | 250 |
| T5 | Improvement diagnosis | Layout + response + target | Decision + proposed redesign | 100 |
| T6a / T6b | Structural understanding | Primitive layout / layout image | Category + 10 feature flags | 1,000 |
| T7 | Response classification | Complex S-parameter sweep | One of six response types | 1,000 |

T1, T2, T3, T6 and T7 share the same 1,000 held-out designs (200 per structural category).

## Quick start

```bash
git clone https://github.com/jerry66s6/RFBench.git
cd RFBench
pip install -r requirements-evaluation.txt
python3 scripts/download_data.py
python3 verify_data.py
```

`scripts/download_data.py` writes the evaluation panels to `evaluation/ground_truth/` and the 1,000 held-out layout images to `data/images/`; `verify_data.py` checks the panels and split exclusions. The evaluator itself needs only the Python 3.10+ standard library. `evaluation/reported_results/` holds the per-model summaries behind the paper's tables.

To use the dataset directly:

```python
from datasets import load_dataset

designs = load_dataset("Jerry1030/RFBench", "designs")           # train: 9,000, test: 1,000
t3_panel = load_dataset("Jerry1030/RFBench", "task3", split="test")
```

## Evaluating a new model

1. Build the model inputs with the exact prompt templates in `task<N>/code/prompt_*.py`. The `build_task*_dataset.py` scripts show how each task record is assembled.
2. Save the outputs as `task<N>/output/<Model>_<Task>.csv`, for example `task7/output/MyModel_T7.csv`, with one row per panel item. Copy `sample_id` and `design_id` from the panel and put the model's answer in the columns below.

| Task | File | Columns |
|---|---|---|
| T1a, T1b | `<Model>_T1a.csv`, `<Model>_T1b.csv` | `sample_id`, `design_id`, `output` (primitive lines) |
| T2a, T2b | `<Model>_T2a.csv`, `<Model>_T2b.csv` | `sample_id`, `design_id`, `output_token` (16 lines of 16 binary digits) |
| T3a, T3b | `<Model>_T3a.csv`, `<Model>_T3b.csv` | `sample_id`, `design_id`, `pred_sreal_simg` (JSON laid out like the panel's `gt_sreal_simg`), `pred_response_type` |
| T4 | `<Model>_T4.csv` | `sample_id`, `design_id`, `simulation_success`, `failure_reason`, `sim_smagdb_sphase` (your ADS result, laid out like `gt_smagdb_sphase` in the T3 panel) |
| T5 | `<Model>_T5.csv` | `sample_id`, `needs_improvement`, `improved_design`, `reasoning` |
| T6a, T6b | `<Model>_T6a.csv`, `<Model>_T6b.csv` | `sample_id`, `design_id`, `category`, and the ten feature flags `feed_to_feed_connected` … `diagonal_connected_blocks` |
| T7 | `<Model>_T7.csv` | `sample_id`, `design_id`, `pred_response_type` |

3. Run the evaluator:

```bash
python3 evaluation/evaluate_metrics.py \
  --repo-root . \
  --ground-truth-dir evaluation/ground_truth \
  --results-dir results \
  --use-existing-ground-truth
```

Per-model summaries are written to `results/task*_summary.csv` and `results/task*_1000_design_summary.csv`. `bash run_reproduction.sh` runs the download, the checks and the evaluator in one step. T4 and the T5 redesign step require simulating the generated layouts in ADS Momentum, which is not redistributed.

## Repository layout

```text
evaluation/
  evaluate_metrics.py          metric entry point
  rfbench_eval/                T1–T7 metric implementation
  ground_truth/                evaluation panels (downloaded)
  reported_results/            summaries behind the paper's tables
  TASK5_IMPROVEMENT_METRICS.md paired ADS metrics for T5 redesigns
task1/ ... task7/
  code/                        task-data builders and exact prompt templates
  output/                      your model outputs, one CSV per model and task
data/
  heldout_1000/                index and schema of the 1,000 held-out designs
  splits/                      fixed test, SFT/GRPO, surrogate and T5 ID lists
  images/                      held-out layout images (downloaded)
Data_Generation/               geometry generators, ADS Momentum setup, parsing and QC
RFbench_sft/                   SFT data conversion, validation and QLoRA training
Reinforcement_learning/        GRPO rewards, reward surrogate and launch scripts
scripts/
  download_data.py             fetch panels and images from Hugging Face
  build_hf_dataset.py          build the Hugging Face dataset from the raw simulation stores
```

## Adaptation recipes

**SFT.** Qwen3-VL-8B-Instruct is adapted with 4-bit QLoRA for one epoch over 225,000 task conversations built from the 9,000 training designs (LoRA rank 16, alpha 32, dropout 0.05; see `RFbench_sft/configs/sft_config.json`). `RFbench_sft/scripts/build_sft_dataset.py` materializes the conversations from the task prompt modules, and `RFbench_sft/data_converted/test.jsonl.gz` holds the 25,000 held-out conversations. The configuration can be checked without loading weights:

```bash
python3 RFbench_sft/scripts/train_lora_sft.py \
  --sft-root RFbench_sft \
  --config RFbench_sft/configs/smoke_config.json \
  --dry-run
```

**GRPO.** Starting from the merged SFT model, GRPO trains a fresh rank-16 LoRA adapter with four completions per prompt and the task-specific reward router in `Reinforcement_learning/src/rewards/reward_router.py`. The reported two-GPU launch is `Reinforcement_learning/scripts/reported_run_step1100.sh` (VERL v0.8.0). The frozen grid surrogate used for T1a/T5 reward shaping is included and can be checked with:

```bash
PYTHONPATH=Reinforcement_learning/src \
RFBENCH_SURROGATE_PATH=Reinforcement_learning/outputs/surrogate/best_surrogate_real_imag.pt \
python3 Reinforcement_learning/src/rewards/self_test.py
```

Training dependencies are listed in `requirements-training.txt`.

## Data generation

`Data_Generation/` contains the five geometry generators, topology constraints, ADS Momentum layout and solve code, S-parameter parsers and quality-control utilities, with the fixed-seed recipe for regenerating the 10,000 geometries (see its README). Simulation requires a licensed installation of Keysight ADS, which is not distributed here.

## License

Code is released under the [MIT License](LICENSE). The dataset is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Citation

```bibtex
@misc{rfbench2026,
  title  = {RFBench: A Simulator-Grounded Multimodal Benchmark for Passive RF Layout Design and Understanding},
  author = {Cui, Jiarui and Yan, Boxun},
  year   = {2026},
  eprint = {2611.23410},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url    = {https://arxiv.org/abs/2611.23410},
  note   = {Accepted at AAAI-27}
}
```

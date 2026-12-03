from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import (
    CANVAS_X_MAX,
    CANVAS_X_MIN,
    CANVAS_Y_MAX,
    CANVAS_Y_MIN,
    CATEGORY_TRUE_FEATURES,
    EXPECTED_PORT_RADIUS,
    FEATURE_COLUMNS_FOR_SCORING,
    IMPLEMENTED_CATEGORY_FEATURES,
    LEFT_PORT,
    RIGHT_PORT,
    write_json,
)
from .ground_truth import build_ground_truth_files
from .task1 import build_task1_reference, evaluate_task1
from .task2 import evaluate_task2
from .task3 import evaluate_task3
from .task4 import evaluate_task4
from .task5 import evaluate_task5
from .task6 import evaluate_task6
from .task7 import evaluate_task7


def parse_thresholds(raw: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise ValueError("At least one dB threshold is required.")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute RFBench evaluation metrics from existing output CSV files."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="RFBench repository root. Defaults to this script's parent repo.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory for evaluation result CSV/JSON files.",
    )
    parser.add_argument(
        "--ground-truth-dir",
        type=Path,
        default=None,
        help="Directory for materialized ground-truth CSV files.",
    )
    parser.add_argument(
        "--port-position-tolerance",
        type=float,
        default=0.5,
        help="Tolerance in layout units for matching expected Task 1 port centers.",
    )
    parser.add_argument(
        "--symmetry-tolerance",
        type=float,
        default=1e-3,
        help="Coordinate tolerance for deterministic symmetry checks.",
    )
    parser.add_argument(
        "--db-thresholds",
        default="0.5,1.0,2.0",
        help="Comma-separated absolute dB thresholds for Task 3 within-tolerance rates.",
    )
    parser.add_argument(
        "--task4-db-thresholds",
        default="1.0,2.0,3.0",
        help="Comma-separated absolute dB thresholds for Task 4 specification-satisfaction rates.",
    )
    parser.add_argument(
        "--use-existing-ground-truth",
        action="store_true",
        help="Use the packaged ground-truth CSV files instead of rebuilding them.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    results_dir = (
        args.results_dir.resolve()
        if args.results_dir is not None
        else repo_root / "evaluation" / "results"
    )
    ground_truth_dir = (
        args.ground_truth_dir.resolve()
        if args.ground_truth_dir is not None
        else repo_root / "evaluation" / "ground_truth"
    )
    thresholds = parse_thresholds(args.db_thresholds)
    task4_thresholds = parse_thresholds(args.task4_db_thresholds)
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.use_existing_ground_truth:
        manifest_path = ground_truth_dir / "manifest.json"
        ground_truth_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        ground_truth_manifest = build_ground_truth_files(repo_root, ground_truth_dir)
    task1_refs, response_by_design = build_task1_reference(
        repo_root,
        ground_truth_dir=ground_truth_dir,
    )
    if not task1_refs:
        raise RuntimeError("No Task 1 reference rows found.")

    combined = {
        "config": {
            "repo_root": str(repo_root),
            "results_dir": str(results_dir),
            "ground_truth_dir": str(ground_truth_dir),
            "port_position_tolerance": args.port_position_tolerance,
            "expected_ports": {
                "left": {
                    "cx": LEFT_PORT[0],
                    "cy": LEFT_PORT[1],
                    "r": EXPECTED_PORT_RADIUS,
                },
                "right": {
                    "cx": RIGHT_PORT[0],
                    "cy": RIGHT_PORT[1],
                    "r": EXPECTED_PORT_RADIUS,
                },
            },
            "canvas": {
                "x": CANVAS_X_MIN,
                "y": CANVAS_Y_MIN,
                "width": CANVAS_X_MAX - CANVAS_X_MIN,
                "height": CANVAS_Y_MAX - CANVAS_Y_MIN,
            },
            "task3_db_thresholds": thresholds,
            "task4_db_thresholds": task4_thresholds,
            "category_features_implemented": sorted(IMPLEMENTED_CATEGORY_FEATURES),
            "category_features_not_measured": sorted(
                {
                    feature
                    for features in CATEGORY_TRUE_FEATURES.values()
                    for feature in features
                    if feature not in IMPLEMENTED_CATEGORY_FEATURES
                }
            ),
            "task6_feature_columns_scored": list(FEATURE_COLUMNS_FOR_SCORING),
            "task6_feature_columns_reported_not_scored": [
                "diagonal_connected_blocks"
            ],
            "notes": [
                "Task 4 uses a common matched panel of 250 Task 1 targets (50 per category) for all seven models; missing ADS datasets count as simulation failures.",
                "Task 5 evaluates only the Stage A needs_improvement decision; generated recommendation text is retained for audit but is not scored.",
                "T1a/T1b exact_two_port_rate treats exactly two circles as exactly two ports; left/right circle position is not required.",
                "Task 1 reports whether both parsed port-marker centers lie on generated metal; this is diagnostic and does not retroactively change the established structural-validity conjunction.",
                "Task 1 metric CSVs retain identifiers and computed values but do not duplicate the large source spec and primitive payload columns; those remain in task1 dataset/output CSVs.",
                "Tasks 1, 2, 3, 6, and 7 include separate summaries on the canonical 1000-design SFT test set; Task 5 uses its separate 100-design evaluation subset.",
                "Task 1 in-canvas checks circle centers rather than circle radius because generated port circles may be centered on the canvas boundary.",
                "T1b category_compliance_score uses all required constraints in the denominator; unmeasured required constraints are reported separately and are not counted as satisfied.",
                "T1b measurable_category_compliance_score is also reported over implemented deterministic required constraints only.",
                "Malformed Task 2 token predictions are counted explicitly and treated as empty predictions for pixel counts.",
                "Task 6 compares category plus feature flags against task6_ground_truth.csv; diagonal_connected_blocks is reported but excluded from the main feature score.",
                "Task 7 compares pred_response_type against task7_ground_truth.csv.",
            ],
        },
        "ground_truth": ground_truth_manifest,
        "task1": evaluate_task1(
            repo_root,
            results_dir,
            port_tol=args.port_position_tolerance,
            symmetry_tol=args.symmetry_tolerance,
            ground_truth_dir=ground_truth_dir,
        ),
        "task2": evaluate_task2(repo_root, results_dir, ground_truth_dir=ground_truth_dir),
        "task3": evaluate_task3(
            repo_root,
            results_dir,
            response_by_design,
            thresholds,
            ground_truth_dir=ground_truth_dir,
        ),
        "task4": evaluate_task4(
            repo_root,
            results_dir,
            task4_thresholds,
            ground_truth_dir=ground_truth_dir,
        ),
        "task5": evaluate_task5(repo_root, results_dir, ground_truth_dir=ground_truth_dir),
        "task6": evaluate_task6(repo_root, results_dir, ground_truth_dir=ground_truth_dir),
        "task7": evaluate_task7(repo_root, results_dir, ground_truth_dir=ground_truth_dir),
    }
    write_json(results_dir / "evaluation_results.json", combined)
    print(f"Wrote evaluation results to {results_dir}")
    if args.use_existing_ground_truth:
        print(f"Used packaged ground truth from {ground_truth_dir}")
    else:
        print(f"Wrote ground truth files to {ground_truth_dir}")
    return 0

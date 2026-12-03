from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .collected_designs import load_collected_design, successful_design_dirs


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _stats(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0, "min": None, "max": None, "mean": None, "median": None}
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
    }


def _finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _load_successful_designs(dataset_dir: Path) -> list[dict[str, Any]]:
    design_dirs = successful_design_dirs(dataset_dir)
    if not design_dirs:
        raise FileNotFoundError(f"No successful collected designs found under {dataset_dir}")
    return [load_collected_design(design_dir) for design_dir in design_dirs]


def _per_design_rows(designs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for design in designs:
        metadata = design["metadata"]
        qc = design["qc"]
        collect = design["collect_status"]
        freq_ghz = design["freq_hz"] / 1e9
        s_db = design["s_mag_db"]
        s11 = s_db[:, 0, 0]
        s21 = s_db[:, 1, 0] if s_db.shape[1] >= 2 else np.full(s11.shape, np.nan, dtype=np.float32)
        min_s11_idx = int(np.nanargmin(s11))
        max_s21_idx = int(np.nanargmax(s21)) if np.isfinite(s21).any() else 0
        rows.append(
            {
                "design_id": design["design_id"],
                "distribution": metadata.get("distribution", ""),
                "fill_ratio": f"{_finite_float(metadata.get('topology', {}).get('fill_ratio')):.8g}",
                "topology_valid": metadata.get("topology", {}).get("valid", ""),
                "source_format": collect.get("source_format", ""),
                "num_frequency_points": int(design["freq_hz"].size),
                "passivity_flag": qc.get("passivity_flag", ""),
                "finite_values": qc.get("finite_values", ""),
                "max_singular_value": f"{_finite_float(qc.get('max_singular_value')):.8g}",
                "reciprocity_error": f"{_finite_float(qc.get('reciprocity_error')):.8g}",
                "min_S11_dB": f"{float(s11[min_s11_idx]):.8g}",
                "freq_at_min_S11_GHz": f"{float(freq_ghz[min_s11_idx]):.8g}",
                "max_S21_dB": f"{float(s21[max_s21_idx]):.8g}",
                "freq_at_max_S21_GHz": f"{float(freq_ghz[max_s21_idx]):.8g}",
            }
        )
    return rows


def _load_plotting():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _plot_distribution(out_dir: Path, rows: list[dict[str, Any]]) -> str:
    plt = _load_plotting()
    counts = Counter(row["distribution"] for row in rows)
    labels = list(counts.keys())
    values = [counts[label] for label in labels]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(labels, values, color="#2563eb")
    ax.set_ylabel("Count")
    ax.set_title("Geometry distribution")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    path = out_dir / "plots" / "distribution_counts.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def _plot_histogram(out_dir: Path, rows: list[dict[str, Any]], field: str, title: str, xlabel: str) -> str:
    plt = _load_plotting()
    values = [_finite_float(row[field]) for row in rows]
    values = [value for value in values if np.isfinite(value)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(values, bins=min(24, max(6, int(np.sqrt(max(len(values), 1))))), color="#16a34a", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    fig.tight_layout()
    path = out_dir / "plots" / f"{field}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def _plot_sparameter_overlay(out_dir: Path, designs: list[dict[str, Any]]) -> str:
    plt = _load_plotting()
    freq_ghz = designs[0]["freq_hz"] / 1e9
    s11_all = np.stack([design["s_mag_db"][:, 0, 0] for design in designs])
    s21_all = np.stack([design["s_mag_db"][:, 1, 0] for design in designs])
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.0), sharex=True)
    for trace in s11_all:
        axes[0].plot(freq_ghz, trace, color="#94a3b8", alpha=0.22, linewidth=0.8)
    axes[0].plot(freq_ghz, np.median(s11_all, axis=0), color="#dc2626", linewidth=2.0, label="median")
    axes[0].set_ylabel("|S11| dB")
    axes[0].set_title("S11 overlay")
    axes[0].legend(loc="best")
    for trace in s21_all:
        axes[1].plot(freq_ghz, trace, color="#94a3b8", alpha=0.22, linewidth=0.8)
    axes[1].plot(freq_ghz, np.median(s21_all, axis=0), color="#2563eb", linewidth=2.0, label="median")
    axes[1].set_ylabel("|S21| dB")
    axes[1].set_xlabel("Frequency (GHz)")
    axes[1].set_title("S21 overlay")
    axes[1].legend(loc="best")
    fig.tight_layout()
    path = out_dir / "plots" / "sparameter_overlay.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def _plot_sample_gallery(out_dir: Path, designs: list[dict[str, Any]], sample_count: int, seed: int) -> str:
    plt = _load_plotting()
    rng = np.random.default_rng(seed)
    count = min(sample_count, len(designs))
    selected = rng.choice(len(designs), size=count, replace=False) if count else []
    fig, axes = plt.subplots(count, 2, figsize=(9.0, max(2.2 * count, 3.0)))
    if count == 1:
        axes = np.asarray([axes])
    for row_idx, design_idx in enumerate(selected):
        design = designs[int(design_idx)]
        freq_ghz = design["freq_hz"] / 1e9
        image_ax = axes[row_idx, 0]
        image_ax.imshow(design["image"], cmap="Greys", interpolation="nearest", vmin=0, vmax=1)
        image_ax.set_title(f"{design['design_id']}  {design['metadata'].get('distribution', '')}")
        image_ax.set_xticks([])
        image_ax.set_yticks([])

        s_ax = axes[row_idx, 1]
        s_ax.plot(freq_ghz, design["s_mag_db"][:, 0, 0], label="S11", color="#dc2626")
        s_ax.plot(freq_ghz, design["s_mag_db"][:, 1, 0], label="S21", color="#2563eb")
        s_ax.set_ylim(-60, 5)
        s_ax.set_xlabel("GHz")
        s_ax.set_ylabel("dB")
        s_ax.grid(True, alpha=0.25)
        s_ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path = out_dir / "plots" / "sample_gallery.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def _write_markdown(out_dir: Path, summary: dict[str, Any], plot_paths: list[str]) -> str:
    lines = [
        "# RF Pixel Dataset QC Report",
        "",
        f"Dataset: `{summary['dataset_dir']}`",
        f"Created UTC: `{summary['created_utc']}`",
        "",
        "## Counts",
        "",
        f"- Collected designs: {summary['count']}",
        f"- Passivity-pass designs: {summary['passivity_pass_count']} / {summary['count']}",
        f"- Finite-value designs: {summary['finite_values_count']} / {summary['count']}",
        "",
        "## Frequency Grid",
        "",
        f"- Start: {summary['frequency']['start_GHz']:.6g} GHz",
        f"- Stop: {summary['frequency']['stop_GHz']:.6g} GHz",
        f"- Points: {summary['frequency']['points']}",
        "",
        "## Distribution Counts",
        "",
    ]
    for name, count in summary["distribution_counts"].items():
        lines.append(f"- {name}: {count}")
    lines.extend(["", "## Key Ranges", ""])
    for name in ("fill_ratio", "max_singular_value", "reciprocity_error", "min_S11_dB", "max_S21_dB"):
        stats = summary["stats"][name]
        lines.append(
            f"- {name}: min={stats['min']}, median={stats['median']}, mean={stats['mean']}, max={stats['max']}"
        )
    lines.extend(["", "## Plots", ""])
    for path in plot_paths:
        lines.append(f"- `{Path(path).name}`")
    path = out_dir / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def generate_qc_report(
    dataset_dir: Path,
    out_dir: Path | None = None,
    sample_count: int = 8,
    seed: int = 7,
) -> dict[str, Any]:
    dataset_dir = dataset_dir.resolve()
    out_dir = (out_dir or dataset_dir / "reports" / "qc_report").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    designs = _load_successful_designs(dataset_dir)
    rows = _per_design_rows(designs)
    _write_csv(out_dir / "per_design_summary.csv", rows)

    freq_hz = designs[0]["freq_hz"]
    distribution_counts = dict(Counter(row["distribution"] for row in rows))
    summary = {
        "status": "qc_report_written",
        "ok": True,
        "dataset_dir": str(dataset_dir),
        "report_dir": str(out_dir),
        "created_utc": _utc_now(),
        "count": len(rows),
        "frequency": {
            "start_GHz": float(freq_hz[0] / 1e9),
            "stop_GHz": float(freq_hz[-1] / 1e9),
            "points": int(freq_hz.size),
        },
        "distribution_counts": distribution_counts,
        "passivity_pass_count": sum(1 for design in designs if _truthy(design["qc"].get("passivity_flag"))),
        "finite_values_count": sum(1 for design in designs if _truthy(design["qc"].get("finite_values"))),
        "stats": {
            "fill_ratio": _stats([_finite_float(row["fill_ratio"]) for row in rows]),
            "max_singular_value": _stats([_finite_float(row["max_singular_value"]) for row in rows]),
            "reciprocity_error": _stats([_finite_float(row["reciprocity_error"]) for row in rows]),
            "min_S11_dB": _stats([_finite_float(row["min_S11_dB"]) for row in rows]),
            "max_S21_dB": _stats([_finite_float(row["max_S21_dB"]) for row in rows]),
        },
    }

    try:
        _load_plotting()
        plot_paths = [
            _plot_distribution(out_dir, rows),
            _plot_histogram(out_dir, rows, "fill_ratio", "Metal fill ratio", "Fill ratio"),
            _plot_histogram(out_dir, rows, "min_S11_dB", "Minimum S11 across sweep", "min |S11| (dB)"),
            _plot_histogram(out_dir, rows, "max_S21_dB", "Maximum S21 across sweep", "max |S21| (dB)"),
            _plot_sparameter_overlay(out_dir, designs),
            _plot_sample_gallery(out_dir, designs, sample_count=sample_count, seed=seed),
        ]
        summary["plot_status"] = "written"
    except ImportError:
        # CSV, JSON, and Markdown QC remain available without plotting extras.
        plot_paths = []
        summary["plot_status"] = "skipped_matplotlib_unavailable"
    summary["plots"] = plot_paths
    summary["per_design_summary_csv"] = str(out_dir / "per_design_summary.csv")
    summary["summary_markdown"] = _write_markdown(out_dir, summary, plot_paths)
    _write_json(out_dir / "summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate QC summaries and plots for a collected RF pixel dataset.")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = generate_qc_report(args.dataset_dir, out_dir=args.out, sample_count=args.sample_count, seed=args.seed)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

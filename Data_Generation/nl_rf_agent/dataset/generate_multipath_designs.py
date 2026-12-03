from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from nl_rf_agent.geometry.pixel_grid import PixelGridSpec, geometry_to_tokens, rectangles_to_svg
from nl_rf_agent.geometry.topology_checks import EDGE_NEIGHBORS, evaluate_topology

from .generate_designs import DEFAULT_CONFIG, DatasetGenerationSummary, _load_config, _make_ads_job, _write_index, _write_json, _write_text


def _node_id(row: int, col: int, n: int) -> int:
    return row * n + col


def _add_edge(graph: list[dict[int, int]], src: int, dst: int, capacity: int = 1) -> None:
    graph[src][dst] = graph[src].get(dst, 0) + capacity
    graph[dst].setdefault(src, 0)


def _max_flow(graph: list[dict[int, int]], source: int, sink: int) -> int:
    flow = 0
    while True:
        parent = [-1] * len(graph)
        parent[source] = source
        queue = [source]
        for current in queue:
            for nxt, capacity in graph[current].items():
                if capacity > 0 and parent[nxt] < 0:
                    parent[nxt] = current
                    if nxt == sink:
                        break
                    queue.append(nxt)
            if parent[sink] >= 0:
                break
        if parent[sink] < 0:
            return flow

        bottleneck = 10**9
        node = sink
        while node != source:
            prev = parent[node]
            bottleneck = min(bottleneck, graph[prev][node])
            node = prev
        node = sink
        while node != source:
            prev = parent[node]
            graph[prev][node] -= bottleneck
            graph[node][prev] = graph[node].get(prev, 0) + bottleneck
            node = prev
        flow += bottleneck


def edge_disjoint_left_right_paths(image: np.ndarray) -> int:
    """Count edge-disjoint metal paths between left and right pixel-region edges."""

    arr = (np.asarray(image, dtype=np.uint8) > 0).astype(np.uint8)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("Expected a square 2-D binary image.")
    n = arr.shape[0]
    source = n * n
    sink = source + 1
    graph: list[dict[int, int]] = [dict() for _ in range(n * n + 2)]

    for row in range(n):
        for col in range(n):
            if not arr[row, col]:
                continue
            node = _node_id(row, col, n)
            if col == 0:
                _add_edge(graph, source, node, 1)
            if col == n - 1:
                _add_edge(graph, node, sink, 1)
            for dr, dc in EDGE_NEIGHBORS:
                nr, nc = row + dr, col + dc
                if nr < 0 or nr >= n or nc < 0 or nc >= n or not arr[nr, nc]:
                    continue
                _add_edge(graph, node, _node_id(nr, nc, n), 1)
    return _max_flow(graph, source, sink)


def _choose_path_rows(rng: np.random.Generator, n: int, min_paths: int, feed_rows: list[int]) -> list[int]:
    path_count = int(rng.integers(min_paths, min(max(min_paths + 3, min_paths + 1), n - 3) + 1))
    usable = list(range(2, n - 2))
    center = n // 2
    scored = sorted(usable, key=lambda row: (abs(row - center), row))
    required = sorted(set(int(row) for row in feed_rows if 0 <= int(row) < n))
    rows = list(required)

    while len(rows) < path_count and scored:
        candidate = int(scored.pop(int(rng.integers(0, min(len(scored), 6)))))
        if candidate not in rows:
            rows.append(candidate)
    rows = sorted(set(rows))
    while len(rows) < min_paths:
        candidate = int(rng.choice(usable))
        rows.append(candidate)
        rows = sorted(set(rows))
    return rows[: max(path_count, min_paths)]


def generate_multipath_ladder(
    rng: np.random.Generator,
    *,
    n: int,
    min_paths: int,
    feed_rows: list[int],
) -> np.ndarray:
    """Create a connected two-port layout with three or more parallel branches."""

    image = np.zeros((n, n), dtype=np.uint8)
    rows = _choose_path_rows(rng, n, min_paths, feed_rows)
    left_bus_cols = [0, 1]
    right_bus_cols = [n - 2, n - 1]
    r0, r1 = min(rows), max(rows)

    for row in rows:
        image[row, :] = 1
        if rng.random() < 0.45 and row + 1 < n - 1:
            c0 = int(rng.integers(2, n // 2))
            c1 = int(rng.integers(n // 2, n - 2))
            image[row + 1, c0:c1] = 1

    for col in left_bus_cols + right_bus_cols:
        image[r0 : r1 + 1, col] = 1

    for row in feed_rows:
        if 0 <= row < n:
            image[row, 0 : max(left_bus_cols) + 1] = 1
            image[row, min(right_bus_cols) : n] = 1
            image[min(row, r0) : max(row, r1) + 1, 0] = 1
            image[min(row, r0) : max(row, r1) + 1, n - 1] = 1

    connector_count = int(rng.integers(2, 6))
    for _ in range(connector_count):
        col = int(rng.integers(3, n - 3))
        a, b = sorted(rng.choice(rows, size=2, replace=False))
        image[a : b + 1, col] = 1
        if rng.random() < 0.35 and col + 1 < n - 2:
            image[a : b + 1, col + 1] = 1

    return image.astype(np.uint8)


def generate_multipath_dataset(
    config_path: Path,
    out_dir: Path,
    count: int,
    seed: int,
    *,
    min_paths: int = 3,
    max_attempts_per_design: int = 2000,
) -> DatasetGenerationSummary:
    config = _load_config(config_path)
    config["name"] = "pixel_ro4003c_2port_multipath"
    config.setdefault("generation", {})["distributions"] = ["multi_path_ladder"]
    geom_cfg = config["geometry"]
    constraint_cfg = config["constraints"]
    grid_spec = PixelGridSpec(**geom_cfg)
    feed_rows = grid_spec.feed_contact_rows()
    topology_kwargs = {
        "fill_ratio_min": float(constraint_cfg["fill_ratio_min"]),
        "fill_ratio_max": float(constraint_cfg["fill_ratio_max"]),
        "require_left_right_path": True,
        "feed_contact_rows": feed_rows,
        "require_feed_launch_contact": bool(constraint_cfg.get("require_feed_launch_contact", True)),
        "feed_launch_contact_all_rows": bool(constraint_cfg.get("feed_launch_contact_all_rows", True)),
        "allow_isolated_metal": False,
        "allow_corner_only_contacts": False,
        "min_metal_run_px": int(constraint_cfg.get("min_metal_run_px", 1)),
    }

    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict[str, Any]] = []
    created_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    accepted = 0
    attempts = 0
    while accepted < count and attempts < count * max_attempts_per_design:
        attempts += 1
        image = generate_multipath_ladder(rng, n=grid_spec.grid_n, min_paths=min_paths, feed_rows=feed_rows)
        topology = evaluate_topology(image, **topology_kwargs)
        path_count = edge_disjoint_left_right_paths(image)
        if not topology.valid or path_count < min_paths:
            continue

        design_id = f"{accepted:012d}"
        design_dir = out_dir / "designs" / design_id
        design_dir.mkdir(parents=True, exist_ok=True)

        rectangles = grid_spec.metal_rectangles_mm(image)
        all_copper_rectangles = rectangles + [
            {k: v for k, v in feed.items() if k.endswith("_mm")} for feed in grid_spec.feed_rectangles_mm()
        ]

        np.save(design_dir / "image_binary.npy", image)
        _write_text(design_dir / "geometry_tokens.txt", geometry_to_tokens(image))
        _write_text(design_dir / "layout_preview.svg", rectangles_to_svg(all_copper_rectangles, grid_spec))

        topology_data = topology.as_dict() | {"edge_disjoint_left_right_paths": path_count}
        metadata = {
            "design_id": design_id,
            "created_utc": created_utc,
            "dataset_name": config["name"],
            "template_type": config["template_type"],
            "ports": config["ports"],
            "distribution": "multi_path_ladder",
            "generation_attempt": attempts,
            "min_required_paths": min_paths,
            "topology": topology_data,
            "geometry": grid_spec.as_dict(),
            "substrate": config["substrate"],
            "frequency": config["frequency"],
        }
        _write_json(design_dir / "metadata.json", metadata)
        _write_json(
            design_dir / "ads_job.json",
            _make_ads_job(
                design_id=design_id,
                design_dir=design_dir,
                config=config,
                grid_spec=grid_spec,
                rectangles=rectangles,
            ),
        )

        index_rows.append(
            {
                "design_id": design_id,
                "port_count": config["ports"],
                "template_type": config["template_type"],
                "grid_N": grid_spec.grid_n,
                "frequency_start_GHz": config["frequency"]["start_GHz"],
                "frequency_stop_GHz": config["frequency"]["stop_GHz"],
                "num_freq_points": config["frequency"]["points"],
                "substrate": config["substrate"]["name"],
                "metal_fill_ratio": f"{topology.fill_ratio:.6f}",
                "edge_disjoint_left_right_paths": path_count,
                "topology_valid": topology.valid,
                "drc_valid": topology.valid,
                "sim_success": False,
                "distribution": "multi_path_ladder",
                "file_path": str((design_dir / "metadata.json").resolve()),
            }
        )
        accepted += 1

    if accepted < count:
        raise RuntimeError(f"Only generated {accepted}/{count} multipath designs after {attempts} attempts.")

    _write_index(out_dir / "dataset_index.csv", index_rows)
    summary = DatasetGenerationSummary(
        name=config["name"],
        created_utc=created_utc,
        count=count,
        output_dir=str(out_dir.resolve()),
        config_path=str(config_path.resolve()),
        ads_status="pending_ads_workspace_and_momentum_run",
        balance_distributions=False,
    )
    _write_json(
        out_dir / "dataset_manifest.json",
        asdict(summary)
        | {
            "config": config,
            "distribution": "multi_path_ladder",
            "min_required_paths": min_paths,
            "path_count_definition": "edge-disjoint 4-neighbor metal paths from left pixel edge to right pixel edge",
        },
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate RO4003C two-port layouts with >=3 conductive paths.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=Path("datasets/pixel_ro4003c_2port_multipath_1k"))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--min-paths", type=int, default=3)
    parser.add_argument("--max-attempts-per-design", type=int, default=2000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = generate_multipath_dataset(
        args.config,
        args.out,
        args.count,
        args.seed,
        min_paths=args.min_paths,
        max_attempts_per_design=args.max_attempts_per_design,
    )
    print(asdict(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

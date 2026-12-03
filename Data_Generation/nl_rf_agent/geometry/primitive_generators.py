from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .topology_checks import evaluate_topology, keep_largest_component


DistributionName = str


@dataclass(frozen=True)
class GeneratedGeometry:
    image: np.ndarray
    distribution: str
    attempt: int
    topology: dict


def random_binary(rng: np.random.Generator, n: int, p: float | None = None) -> np.ndarray:
    if p is None:
        p = float(rng.uniform(0.2, 0.8))
    return (rng.random((n, n)) < p).astype(np.uint8)


def _random_walk_backbone(rng: np.random.Generator, n: int) -> np.ndarray:
    image = np.zeros((n, n), dtype=np.uint8)
    row = int(rng.integers(max(1, n // 3), max(2, 2 * n // 3)))
    image[row, 0] = 1
    for col in range(1, n):
        row += int(rng.choice([-1, 0, 0, 1]))
        row = max(1, min(n - 2, row))
        image[row, col] = 1
        if rng.random() < 0.35:
            image[row - 1, col] = 1
        if rng.random() < 0.35:
            image[row + 1, col] = 1
    return image


def edge_connected_random(rng: np.random.Generator, n: int) -> np.ndarray:
    image = _random_walk_backbone(rng, n)
    fill = random_binary(rng, n, p=float(rng.uniform(0.08, 0.25)))
    image = np.maximum(image, fill)
    if rng.random() < 0.75:
        image = keep_largest_component(image)
    return image.astype(np.uint8)


def symmetric_random(rng: np.random.Generator, n: int, mode: str) -> np.ndarray:
    base = edge_connected_random(rng, n)
    if mode == "symmetric_lr":
        left = base[:, : (n + 1) // 2]
        return np.concatenate([left, np.fliplr(left[:, : n // 2])], axis=1).astype(np.uint8)
    if mode == "symmetric_tb":
        top = base[: (n + 1) // 2, :]
        return np.concatenate([top, np.flipud(top[: n // 2, :])], axis=0).astype(np.uint8)
    if mode == "rot180":
        return np.maximum(base, np.rot90(base, 2)).astype(np.uint8)
    raise ValueError(f"Unknown symmetry mode: {mode}")


def microstrip_primitives(rng: np.random.Generator, n: int) -> np.ndarray:
    """Generate simple RF-inspired connected patterns.

    This intentionally stays pixel-native: center traces, stubs, gaps and
    resonator-like protrusions give the initial ADS corpus more useful
    examples than pure Bernoulli noise.
    """

    image = np.zeros((n, n), dtype=np.uint8)
    center = n // 2
    width = int(rng.integers(1, 3))
    image[center - width + 1 : center + width, :] = 1

    stub_count = int(rng.integers(2, 7))
    for _ in range(stub_count):
        col = int(rng.integers(1, n - 1))
        direction = int(rng.choice([-1, 1]))
        length = int(rng.integers(2, max(3, n // 2)))
        stub_width = int(rng.integers(1, 3))
        c0 = max(0, col - stub_width // 2)
        c1 = min(n, c0 + stub_width)
        if direction < 0:
            r0 = max(0, center - length)
            r1 = center + 1
        else:
            r0 = center
            r1 = min(n, center + length + 1)
        image[r0:r1, c0:c1] = 1

    if rng.random() < 0.55:
        gap_col = int(rng.integers(2, n - 2))
        gap_height = int(rng.integers(1, 3))
        image[center - gap_height + 1 : center + gap_height, gap_col] = 0
        image[center - width + 1 : center + width, gap_col - 1] = 1
        image[center - width + 1 : center + width, gap_col + 1] = 1

    return keep_largest_component(image)


def generate_candidate(rng: np.random.Generator, n: int, distribution: str) -> np.ndarray:
    if distribution == "random_binary":
        return random_binary(rng, n)
    if distribution == "edge_connected_random":
        return edge_connected_random(rng, n)
    if distribution in {"symmetric_lr", "symmetric_tb", "rot180"}:
        return symmetric_random(rng, n, distribution)
    if distribution == "microstrip_primitives":
        return microstrip_primitives(rng, n)
    raise ValueError(f"Unknown distribution: {distribution}")


def force_feed_launch_pixels(
    image: np.ndarray,
    contact_rows: Iterable[int] | None,
) -> np.ndarray:
    """Reserve metal pixels at both launch edges for Momentum port stability."""

    arr = np.asarray(image, dtype=np.uint8).copy()
    if arr.ndim != 2:
        raise ValueError("Expected a 2-D binary image.")
    for row in contact_rows or ():
        r = int(row)
        if 0 <= r < arr.shape[0]:
            arr[r, 0] = 1
            arr[r, -1] = 1
    return arr


def generate_valid_geometries(
    *,
    count: int,
    grid_n: int,
    seed: int,
    distributions: Iterable[DistributionName],
    topology_kwargs: dict,
    force_feed_launch_contact: bool = False,
    max_attempts_per_design: int = 1000,
    balance_distributions: bool = False,
) -> list[GeneratedGeometry]:
    rng = np.random.default_rng(seed)
    distribution_list = list(distributions)
    if not distribution_list:
        raise ValueError("At least one distribution is required.")

    if balance_distributions:
        return generate_balanced_valid_geometries(
            count=count,
            grid_n=grid_n,
            rng=rng,
            distributions=distribution_list,
            topology_kwargs=topology_kwargs,
            force_feed_launch_contact=force_feed_launch_contact,
            max_attempts_per_design=max_attempts_per_design,
        )

    designs: list[GeneratedGeometry] = []
    attempts = 0
    while len(designs) < count and attempts < count * max_attempts_per_design:
        attempts += 1
        distribution = str(rng.choice(distribution_list))
        image = generate_candidate(rng, grid_n, distribution)
        if force_feed_launch_contact:
            image = force_feed_launch_pixels(image, topology_kwargs.get("feed_contact_rows"))
        report = evaluate_topology(image, **topology_kwargs)
        if report.valid:
            designs.append(
                GeneratedGeometry(
                    image=image.astype(np.uint8),
                    distribution=distribution,
                    attempt=attempts,
                    topology=report.as_dict(),
                )
            )
    if len(designs) < count:
        raise RuntimeError(
            f"Only generated {len(designs)} valid designs after {attempts} attempts. "
            "Relax constraints or add better generators."
        )
    return designs


def balanced_distribution_targets(count: int, distributions: Iterable[DistributionName]) -> dict[str, int]:
    distribution_list = [str(distribution) for distribution in distributions]
    if count < 0:
        raise ValueError("count must be >= 0.")
    if not distribution_list:
        raise ValueError("At least one distribution is required.")

    base = count // len(distribution_list)
    remainder = count % len(distribution_list)
    return {
        distribution: base + (1 if idx < remainder else 0)
        for idx, distribution in enumerate(distribution_list)
    }


def generate_balanced_valid_geometries(
    *,
    count: int,
    grid_n: int,
    rng: np.random.Generator,
    distributions: Iterable[DistributionName],
    topology_kwargs: dict,
    force_feed_launch_contact: bool = False,
    max_attempts_per_design: int = 1000,
) -> list[GeneratedGeometry]:
    targets = balanced_distribution_targets(count, distributions)
    designs: list[GeneratedGeometry] = []

    for distribution, target in targets.items():
        accepted = 0
        attempts = 0
        attempt_limit = max(1, target) * max_attempts_per_design
        while accepted < target and attempts < attempt_limit:
            attempts += 1
            image = generate_candidate(rng, grid_n, distribution)
            if force_feed_launch_contact:
                image = force_feed_launch_pixels(image, topology_kwargs.get("feed_contact_rows"))
            report = evaluate_topology(image, **topology_kwargs)
            if not report.valid:
                continue
            accepted += 1
            designs.append(
                GeneratedGeometry(
                    image=image.astype(np.uint8),
                    distribution=distribution,
                    attempt=attempts,
                    topology=report.as_dict(),
                )
            )
        if accepted < target:
            raise RuntimeError(
                f"Only generated {accepted}/{target} valid designs for distribution {distribution!r} "
                f"after {attempts} attempts. Relax constraints, increase max_attempts_per_design, "
                "or improve that distribution generator."
            )

    if len(designs) != count:
        raise RuntimeError(f"Generated {len(designs)} designs, expected {count}.")

    order = rng.permutation(len(designs))
    return [designs[int(idx)] for idx in order]

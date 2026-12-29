"""
Binary Particle Swarm Optimization (BPSO) — JIE42903 Group Project.

Multi-Objective Swarm Intelligence Feature Selection for Lightweight
Phishing Website Detection.

This module implements the supplied team template. Feature evaluation,
classification metrics and objective cost calculations are delegated to core.py.
The shared objective is MINIMIZED (lower fitness/cost is better).
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Callable, Dict, Optional

import numpy as np

from core import FeatureSelectionEvaluator


IS_IMPLEMENTED: bool = True

ProgressCallback = Callable[[int, int, float, float, int], None]


def _resolve_alpha(evaluator: FeatureSelectionEvaluator,
                   alpha: Optional[float]) -> float:
    """Use the explicit weight, then a shared evaluator default if exposed."""
    if alpha is None:
        alpha = getattr(evaluator, "alpha", None)
    if alpha is None:
        alpha = getattr(evaluator, "default_alpha", None)
    if alpha is None:
        # Fallback when neither default is exposed by the shared evaluator.
        alpha = 0.8
    value = float(alpha)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("alpha must be a finite number between 0 and 1.")
    return value


def _feature_count(evaluator: FeatureSelectionEvaluator) -> int:
    """Prefer the evaluator's feature count; the supplied dataset has 30."""
    for attr in ("n_features", "num_features"):
        value = getattr(evaluator, attr, None)
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            if value > 0:
                return int(value)
    names = getattr(evaluator, "feature_names", None)
    if names is not None and len(names) > 0:
        return len(names)
    return 30


def _repair_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ensure that every particle selects at least one feature."""
    mask = np.asarray(mask, dtype=np.int8).copy()
    if not mask.any():
        mask[rng.integers(mask.size)] = 1
    return mask


def run_pso(
    evaluator: FeatureSelectionEvaluator,
    population_size: int = 30,
    max_iter: int = 50,
    alpha: Optional[float] = None,
    seed: int = 42,
    w: float = 0.72,
    c1: float = 1.49,
    c2: float = 1.49,
    progress_callback: Optional[ProgressCallback] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Run sigmoid-based BPSO using the team's shared fitness evaluator.

    Each particle has one binary decision per feature. The velocity update
    uses inertia (w), cognitive attraction (c1) toward pBest, and social
    attraction (c2) toward gBest. Sigmoid-transformed velocities are sampled
    to obtain the next binary position.

    alpha=1.0 requests classification-error minimization. Lower weights
    request weighted-sum error/feature-count minimization from the evaluator.
    A lower fitness (objective cost) is always better. The optimizer does not
    train or evaluate a separate classifier or change the shared fitness.

    The first population is evaluated before max_iter update iterations.
    The total number of evaluator calls is population_size * (max_iter + 1).
    convergence_curve contains exactly max_iter best-so-far fitness values.
    """
    if (not isinstance(population_size, (int, np.integer)) or
            isinstance(population_size, bool) or population_size < 1):
        raise ValueError("population_size must be a positive integer.")
    if (not isinstance(max_iter, (int, np.integer)) or
            isinstance(max_iter, bool) or max_iter < 1):
        raise ValueError("max_iter must be a positive integer.")

    population_size = int(population_size)
    max_iter = int(max_iter)
    w, c1, c2 = float(w), float(c1), float(c2)
    if not all(np.isfinite(v) and v >= 0 for v in (w, c1, c2)):
        raise ValueError("w, c1 and c2 must be finite and non-negative.")

    start_time = perf_counter()
    rng = np.random.default_rng(seed)
    eff_alpha = _resolve_alpha(evaluator, alpha)
    n_features = _feature_count(evaluator)

    # A binary mask has one index for every input feature.
    positions = rng.integers(
        0, 2, size=(population_size, n_features), dtype=np.int8
    )
    velocities = rng.uniform(
        -1.0, 1.0, size=(population_size, n_features)
    )

    pbest_positions = np.zeros_like(positions)
    pbest_fitness = np.full(population_size, np.inf, dtype=float)

    gbest: Optional[Dict[str, Any]] = None
    convergence_curve: list[float] = []
    # Key by the actual evaluated mask, not the pre-repair proposal.
    evaluated: Dict[tuple[int, ...], Dict[str, Any]] = {}

    def evaluate_particle(mask: np.ndarray) -> Dict[str, Any]:
        repaired = _repair_mask(mask, rng)
        raw = evaluator.evaluate(repaired.copy(), alpha=eff_alpha, rng=rng)
        actual = np.asarray(raw["mask"])
        if (actual.shape != (n_features,) or
                not np.all(np.isin(actual, [0, 1])) or not actual.any()):
            raise ValueError("The evaluator returned an invalid binary mask.")

        actual_mask = [int(bit) for bit in actual]
        count = int(raw["num_features"])
        if count != sum(actual_mask):
            raise ValueError("Evaluator feature count does not match its mask.")

        record = {
            "mask": actual_mask,
            "num_features": count,
            "fitness": float(raw["fitness"]),
            "accuracy": float(raw["accuracy"]),
            "f1_score": float(raw["f1_score"]),
            "precision": float(raw["precision"]),
            "recall": float(raw["recall"]),
        }
        if not all(np.isfinite(record[k]) for k in (
            "fitness", "accuracy", "f1_score", "precision", "recall"
        )):
            raise ValueError("Evaluator returned a non-finite score.")

        # Keep one record per unique mask for the Pareto Explorer.
        key = tuple(actual_mask)
        if key not in evaluated or record["fitness"] < evaluated[key]["fitness"]:
            evaluated[key] = record
        return record

    def update_bests(i: int, record: Dict[str, Any]) -> None:
        nonlocal gbest
        # Match the particle to the evaluator's actual repaired solution.
        positions[i] = np.asarray(record["mask"], dtype=np.int8)
        fit = record["fitness"]
        if fit < pbest_fitness[i]:
            pbest_fitness[i] = fit
            pbest_positions[i] = positions[i].copy()
        # Strict cost decreases only; no undeclared tie-break objective.
        if gbest is None or fit < gbest["fitness"]:
            gbest = record

    # Step 1: evaluate the initial population and establish pBest / gBest.
    for i in range(population_size):
        update_bests(i, evaluate_particle(positions[i]))

    # Step 2: update all velocities and positions using a snapshot of gBest.
    for it in range(max_iter):
        assert gbest is not None
        global_position = np.asarray(gbest["mask"], dtype=float)
        current = positions.astype(float)

        r1 = rng.random(positions.shape)
        r2 = rng.random(positions.shape)

        velocities = (
            w * velocities
            + c1 * r1 * (pbest_positions.astype(float) - current)
            + c2 * r2 * (global_position - current)
        )

        # Bound velocities for numerical stability and continued exploration.
        velocities = np.clip(velocities, -6.0, 6.0)
        probabilities = 1.0 / (1.0 + np.exp(-velocities))
        positions = (rng.random(probabilities.shape) < probabilities).astype(
            np.int8
        )

        # Step 3: score the new positions and update both bests.
        for i in range(population_size):
            update_bests(i, evaluate_particle(positions[i]))

        # Step 4: log the best fitness and notify the dashboard.
        assert gbest is not None
        convergence_curve.append(float(gbest["fitness"]))
        if progress_callback is not None:
            progress_callback(
                it + 1,
                max_iter,
                float(gbest["fitness"]),
                float(gbest["accuracy"]),
                int(gbest["num_features"]),
            )

    assert gbest is not None
    best_mask = list(gbest["mask"])
    selected_features = list(evaluator.mask_to_feature_names(best_mask))
    if len(selected_features) != gbest["num_features"]:
        raise ValueError("Feature names do not match the selected feature count.")

    # Return the standardized schema expected by the team's Streamlit app.
    return {
        "algorithm": "PSO",
        "best_mask": best_mask,
        "selected_features": [str(name) for name in selected_features],
        "num_features": int(gbest["num_features"]),
        "best_fitness": float(gbest["fitness"]),
        "accuracy": float(gbest["accuracy"]),
        "f1_score": float(gbest["f1_score"]),
        "precision": float(gbest["precision"]),
        "recall": float(gbest["recall"]),
        "convergence_curve": convergence_curve,
        "runtime_sec": float(perf_counter() - start_time),
        "evaluated_solutions": list(evaluated.values()),
        "alpha": float(eff_alpha),
        "seed": int(seed),
        "cache_stats": evaluator.cache_stats(),
    }

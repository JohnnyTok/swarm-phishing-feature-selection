from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from core import FeatureSelectionEvaluator

# Flip to True once `run_fa` is implemented so app.py activates FA automatically.
IS_IMPLEMENTED: bool = True

# Optional progress hook signature:
# (current_iter_1_based, max_iter, best_fitness, best_accuracy, best_num_features)
ProgressCallback = Callable[[int, int, float, float, int], None]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid transfer function."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _position_to_mask(pos: np.ndarray, rng: np.random.Generator) -> List[int]:
    """Convert a continuous firefly position vector to a valid binary feature mask."""
    probs = _sigmoid(pos)
    mask = (rng.random(len(pos)) < probs).astype(int)
    # Guarantee at least one feature is selected
    if int(mask.sum()) == 0:
        mask[int(rng.integers(0, len(pos)))] = 1
    return mask.tolist()


def run_fa(
    evaluator: FeatureSelectionEvaluator,
    population_size: int = 30,
    max_iter: int = 50,
    alpha: Optional[float] = None,
    seed: int = 42,
    beta0: float = 1.0,
    gamma: float = 1.0,
    step_alpha: float = 0.25,
    progress_callback: Optional[ProgressCallback] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Run Binary Firefly Algorithm (FA) for phishing website feature selection.
    """
    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Number of features (30 for phishing.csv) and effective objective weight
    n_features = int(getattr(evaluator, "n_features", 30))
    eff_alpha = 0.90 if alpha is None else float(alpha)

    # 1. Initialize fireflies in continuous space [-2, 2]
    positions = rng.uniform(-2.0, 2.0, size=(population_size, n_features))
    masks: List[List[int]] = []
    fitnesses = np.zeros(population_size, dtype=float)

    # Track unique evaluated subsets for Pareto plotting
    seen_masks = set()
    evaluated_solutions: List[Dict[str, Any]] = []

    best_fitness = float("inf")
    best_mask: List[int] = []
    best_res: Dict[str, Any] = {}

    def _eval_and_record(mask: List[int]) -> Dict[str, Any]:
        nonlocal best_fitness, best_mask, best_res
        res = evaluator.evaluate(mask, alpha=eff_alpha, rng=rng)
        fit = float(res["fitness"])

        mask_key = tuple(mask)
        if mask_key not in seen_masks:
            seen_masks.add(mask_key)
            evaluated_solutions.append(
                {
                    "mask": list(mask),
                    "num_features": int(sum(mask)),
                    "accuracy": float(res["accuracy"]),
                    "f1_score": float(res["f1_score"]),
                    "precision": float(res["precision"]),
                    "recall": float(res["recall"]),
                    "fitness": fit,
                    "alpha": eff_alpha,
                }
            )

        if fit < best_fitness:
            best_fitness = fit
            best_mask = list(mask)
            best_res = res

        return res

    # Initial population evaluation
    for i in range(population_size):
        m = _position_to_mask(positions[i], rng)
        masks.append(m)
        fitnesses[i] = float(_eval_and_record(m)["fitness"])

    convergence_curve: List[float] = []
    alpha_damp = float(kwargs.get("alpha_damp", 0.98))
    current_step_alpha = float(step_alpha)

    # 2. Main Firefly Algorithm optimization loop
    for it in range(max_iter):
        for i in range(population_size):
            for j in range(population_size):
                # Move firefly i toward brighter (lower minimization fitness) firefly j
                if fitnesses[j] < fitnesses[i]:
                    diff = positions[j] - positions[i]
                    r_sq = float(np.dot(diff, diff)) / n_features  # normalized distance^2
                    beta = beta0 * np.exp(-gamma * r_sq)
                    noise = current_step_alpha * (rng.random(n_features) - 0.5)

                    positions[i] = np.clip(positions[i] + beta * diff + noise, -5.0, 5.0)
                    new_mask = _position_to_mask(positions[i], rng)
                    new_res = _eval_and_record(new_mask)
                    new_fit = float(new_res["fitness"])

                    # Greedy acceptance
                    if new_fit < fitnesses[i]:
                        masks[i] = new_mask
                        fitnesses[i] = new_fit

        # Gradually damp exploration noise across iterations
        current_step_alpha *= alpha_damp
        convergence_curve.append(best_fitness)

        if progress_callback is not None:
            progress_callback(
                it + 1,
                max_iter,
                best_fitness,
                float(best_res["accuracy"]),
                int(sum(best_mask)),
            )

    runtime_sec = time.perf_counter() - start_time

    return {
        "algorithm": "FA",
        "best_mask": best_mask,
        "selected_features": evaluator.mask_to_feature_names(best_mask),
        "num_features": int(sum(best_mask)),
        "best_fitness": float(best_fitness),
        "accuracy": float(best_res["accuracy"]),
        "f1_score": float(best_res["f1_score"]),
        "precision": float(best_res["precision"]),
        "recall": float(best_res["recall"]),
        "convergence_curve": convergence_curve,
        "runtime_sec": float(runtime_sec),
        "evaluated_solutions": evaluated_solutions,
        "alpha": eff_alpha,
        "seed": int(seed),
        "cache_stats": evaluator.cache_stats(),
    }

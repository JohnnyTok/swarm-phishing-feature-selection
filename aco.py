"""
Ant Colony Optimization (ACO)
JIE42903 - Evolutionary Computing

Binary ACO for phishing website feature selection.
Uses the shared fitness evaluator from core.py.
"""

from __future__ import annotations

import time
import numpy as np

from typing import Any, Callable, Dict, Optional
from sklearn.feature_selection import mutual_info_classif
from core import FeatureSelectionEvaluator


IS_IMPLEMENTED: bool = True

ProgressCallback = Callable[
    [int, int, float, float, int], None
]


def run_aco(
    evaluator: FeatureSelectionEvaluator,
    population_size: int = 30,
    max_iter: int = 50,
    alpha: Optional[float] = None,
    seed: int = 42,
    rho: float = 0.20,
    tau0: float = 1.0,
    beta: float = 1.0,
    progress_callback: Optional[ProgressCallback] = None,
    **kwargs: Any,
) -> Dict[str, Any]:

    """Run Binary ACO for feature subset optimization."""

    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Objective trade-off weight
    eff_alpha = evaluator.alpha if alpha is None else float(alpha)

    # Validate parameters
    if population_size < 1 or max_iter < 1:
        raise ValueError(
            "Population size and iterations must be positive."
        )

    if not 0.0 <= eff_alpha <= 1.0:
        raise ValueError("Alpha must be between 0 and 1.")

    if not 0.0 < rho < 1.0:
        raise ValueError("Rho must be between 0 and 1.")

    if tau0 <= 0 or beta < 0:
        raise ValueError("Invalid tau0 or beta value.")

    n_features = evaluator.n_features

    # 1. Initialize pheromones
    # Column 0 = exclude feature
    # Column 1 = include feature
    pheromone = np.full(
        (n_features, 2),
        tau0,
        dtype=float
    )

    # 2. Calculate heuristic information
    # Mutual information uses training data only.
    relevance = mutual_info_classif(
        evaluator.data.X_train,
        evaluator.data.y_train,
        discrete_features=True,
        random_state=seed
    )

    if relevance.max() > 0:
        relevance = relevance / relevance.max()

    heuristic = np.ones((n_features, 2), dtype=float)
    heuristic[:, 1] = 1.0 + relevance

    # Store optimization results
    best_result = None
    convergence_curve = []
    evaluated_solutions = {}

    # 3. Main ACO optimization loop
    for iteration in range(max_iter):

        iteration_results = []

        # Calculate binary selection probabilities
        weights = pheromone * (heuristic ** beta)

        probabilities = (
            weights[:, 1] / weights.sum(axis=1)
        )

        # Maintain exploration
        probabilities = np.clip(
            probabilities, 0.05, 0.95
        )

        # 4. Construct solutions using ants
        for ant in range(population_size):

            mask = (
                rng.random(n_features) < probabilities
            ).astype(np.int8)

            # At least one feature must be selected
            if mask.sum() == 0:
                mask[rng.integers(n_features)] = 1

            # 5. Evaluate using shared fitness function
            result = evaluator.evaluate(
                mask,
                alpha=eff_alpha,
                rng=rng
            )

            # Convert mask to a serializable list
            result = dict(result)
            result["mask"] = [
                int(bit) for bit in result["mask"]
            ]

            mask_key = tuple(result["mask"])

            evaluated_solutions[mask_key] = result
            iteration_results.append(result)

            # Update global best solution
            if (
                best_result is None
                or result["fitness"] < best_result["fitness"]
            ):
                best_result = result.copy()

        # 6. Identify iteration-best solution
        iteration_best = min(
            iteration_results,
            key=lambda result: result["fitness"]
        )

        # 7. Pheromone evaporation
        pheromone *= (1.0 - rho)

        # 8. Pheromone reinforcement
        # Reward both iteration-best and global-best masks
        for solution in (iteration_best, best_result):

            solution_mask = np.asarray(
                solution["mask"],
                dtype=int
            )

            deposit = 1.0 / (
                1.0 + solution["fitness"]
            )

            pheromone[
                np.arange(n_features),
                solution_mask
            ] += deposit

        # Prevent excessive pheromone accumulation
        pheromone = np.clip(
            pheromone,
            0.01 * tau0,
            10.0 * tau0
        )

        # 9. Record convergence
        convergence_curve.append(
            float(best_result["fitness"])
        )

        # Update Streamlit progress if provided
        if progress_callback is not None:
            progress_callback(
                iteration + 1,
                max_iter,
                float(best_result["fitness"]),
                float(best_result["accuracy"]),
                int(best_result["num_features"])
            )

    # 10. Return standardized algorithm results
    best_mask = best_result["mask"]

    return {
        "algorithm": "ACO",
        "best_mask": best_mask,
        "selected_features":
            evaluator.mask_to_feature_names(best_mask),
        "num_features":
            int(best_result["num_features"]),
        "best_fitness":
            float(best_result["fitness"]),
        "accuracy":
            float(best_result["accuracy"]),
        "f1_score":
            float(best_result["f1_score"]),
        "precision":
            float(best_result["precision"]),
        "recall":
            float(best_result["recall"]),
        "convergence_curve": convergence_curve,
        "runtime_sec":
            float(time.perf_counter() - start_time),
        "evaluated_solutions":
            list(evaluated_solutions.values()),
        "alpha": float(eff_alpha),
        "seed": int(seed),
        "cache_stats": evaluator.cache_stats(),
    }

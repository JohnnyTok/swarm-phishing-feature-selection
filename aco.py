"""
Ant Colony Optimization (ACO) — Teammate Module Template
JIE42903 Evolutionary Computing Group Project:
"Multi-Objective Swarm Intelligence Feature Selection for Lightweight Phishing Website Detection."

HOW TO PLUG IN YOUR ACO CODE (No edits to app.py required):
  1. Implement `run_aco(...)` below using the shared `evaluator` from `core.py`.
  2. Set `IS_IMPLEMENTED = True` right below this docstring.
  3. Refresh Streamlit (`app.py`) — ACO will activate automatically in the
     Sidebar, Live Swarm Studio, Pareto Explorer, and Head-to-Head Comparison!
  4. To populate the offline 5-seed Lab Report comparison, save your aggregated
     results to `results/aco_summary.json` using the schema in `core.py`
     (see `run_abc_experiments.py` as a complete reference).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from core import FeatureSelectionEvaluator

# Flip to True once `run_aco` is implemented so app.py activates ACO automatically.
IS_IMPLEMENTED: bool = False

# Optional progress hook signature:
# (current_iter_1_based, max_iter, best_fitness, best_accuracy, best_num_features)
ProgressCallback = Callable[[int, int, float, float, int], None]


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
    """
    Run Ant Colony Optimization (ACO) for phishing website feature selection.

    Parameters
    ----------
    evaluator : FeatureSelectionEvaluator
        Shared evaluator from `core.py`. Call `evaluator.evaluate(mask, alpha=eff_alpha, rng=rng)`
        to obtain `{"mask", "num_features", "fitness", "accuracy", "f1_score", "precision", "recall"}`.
    population_size : int, default=30
        Number of ants constructing candidate feature subsets per iteration.
    max_iter : int, default=50
        Number of pheromone construction and evaporation iterations.
    alpha : float or None, optional
        Multi-objective trade-off weight in [0, 1] (`1.0` = accuracy only).
    seed : int, default=42
        Random seed for reproducibility (`rng = np.random.default_rng(seed)`).
    rho : float, default=0.20
        Pheromone evaporation rate in (0, 1).
    tau0 : float, default=1.0
        Initial pheromone level assigned to each feature.
    beta : float, default=1.0
        Heuristic information weighting exponent.
    progress_callback : Callable, optional
        Call `progress_callback(it + 1, max_iter, best_fit, best_acc, best_nf)`
        at the end of each iteration to update the Streamlit progress bar.

    Returns
    -------
    Dict[str, Any]
        Must contain all standardized keys expected by `core.validate_algorithm_result`:
        {
            "algorithm": "ACO",
            "best_mask": List[int],              # length 30 binary list (at least one 1)
            "selected_features": List[str],      # evaluator.mask_to_feature_names(best_mask)
            "num_features": int,
            "best_fitness": float,
            "accuracy": float,
            "f1_score": float,
            "precision": float,
            "recall": float,
            "convergence_curve": List[float],    # length max_iter (best fitness per iter)
            "runtime_sec": float,
            "evaluated_solutions": List[Dict],   # unique evaluated dicts for Pareto plotting
            "alpha": float,
            "seed": int,
            "cache_stats": evaluator.cache_stats(),
        }
    """
    raise NotImplementedError(
        "ACO module (`aco.py`) is not implemented yet. "
        "Implement `run_aco(...)` in `aco.py` and set `IS_IMPLEMENTED = True`."
    )

"""
Binary Artificial Bee Colony (BABC) algorithm for Multi-Objective Feature Selection
in Lightweight Phishing Website Detection (JIE42903 Evolutionary Computing).

Implemented from scratch using NumPy (no external metaheuristic libraries) so every
evolutionary mechanic is transparent, reproducible, and easy to inspect:
  - Continuous food source representation in [-4, 4]^D mapped to binary {0, 1}^D
    via the Sigmoid transfer function S(v) = 1 / (1 + exp(-v)) with stochastic
    or threshold binarization.
  - Fair evaluation budget: `num_food_sources = population_size // 2`, giving
    approximately `population_size` fitness evaluations per iteration across the
    Employed + Onlooker phases (matching PSO, ACO, and Firefly Algorithm).
  - Three canonical ABC phases:
      1. Employed Bee Phase  — local neighbor exploration + greedy selection
      2. Onlooker Bee Phase  — nectar-quality roulette-wheel exploitation
      3. Scout Bee Phase     — stagnation abandonment (`trial >= limit`) & restart

Note on importing `abc.py`:
    Because Python's standard library includes a built-in `abc` module loaded at
    interpreter startup, scripts in this project should import this file via
    `core.load_abc_module()` (which uses `importlib.util.spec_from_file_location`)
    rather than `from abc import run_abc`.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from core import FeatureSelectionEvaluator, enforce_min_features

# Flag read by core.discover_algorithm_plugins() so Streamlit activates ABC automatically.
IS_IMPLEMENTED: bool = True

# Type alias for optional progress callbacks (e.g., Streamlit progress bars).
# Signature: (current_iter, max_iter, best_fitness, best_accuracy, best_num_features)
ProgressCallback = Callable[[int, int, float, float, int], None]


# ---------------------------------------------------------------------------
# Transfer Function & Binarization Utilities
# ---------------------------------------------------------------------------


def sigmoid(v: np.ndarray) -> np.ndarray:
    """Numerically stable Sigmoid transfer function S(v) = 1 / (1 + exp(-v))."""
    clipped = np.clip(v, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def binarize_position(
    position: np.ndarray,
    rng: np.random.Generator,
    method: str = "stochastic",
) -> np.ndarray:
    """
    Map a continuous food source position in [-4, 4]^D to a valid binary mask in {0, 1}^D.

    Parameters
    ----------
    position : np.ndarray
        1D continuous vector of shape (D,).
    rng : np.random.Generator
        Random generator used for stochastic binarization and zero-mask repair.
    method : {"stochastic", "threshold"}, default="stochastic"
        - "stochastic": x_j = 1 if U(0, 1) < S(v_j) else 0
        - "threshold":  x_j = 1 if S(v_j) >= 0.5 else 0

    Returns
    -------
    np.ndarray
        Valid 1D binary mask of dtype int8 with at least one selected feature.
    """
    probs = sigmoid(position)
    mode = method.strip().lower()
    if mode == "stochastic":
        raw_mask = (rng.random(position.shape) < probs).astype(np.int8)
    elif mode == "threshold":
        raw_mask = (probs >= 0.5).astype(np.int8)
    else:
        raise ValueError(
            f"Unknown binarization method '{method}'. Choose 'stochastic' or 'threshold'."
        )
    return enforce_min_features(raw_mask, rng=rng)


def cost_to_nectar_quality(costs: np.ndarray) -> np.ndarray:
    """
    Convert minimization objective costs f_i into maximization nectar quality fit_i.

    Standard Karaboga (2005) fitness transformation:
        fit_i = 1 / (1 + f_i)   for f_i >= 0
        fit_i = 1 + |f_i|       for f_i < 0
    """
    return np.where(costs >= 0.0, 1.0 / (1.0 + costs), 1.0 + np.abs(costs))


def _is_better_solution(
    cand_fitness: float,
    cand_num_features: int,
    cand_f1: float,
    curr_fitness: float,
    curr_num_features: int,
    curr_f1: float,
    tol: float = 1e-12,
) -> bool:
    """
    Determine whether a candidate solution strictly improves on the current solution.

    Primary criterion: lower scalar objective cost `fitness`.
    Parsimonious tie-breaker (e.g., identical accuracy when alpha=1.0): fewer features,
    then higher F1-score.
    """
    if cand_fitness < curr_fitness - tol:
        return True
    if abs(cand_fitness - curr_fitness) <= tol:
        if cand_num_features < curr_num_features:
            return True
        if cand_num_features == curr_num_features and cand_f1 > curr_f1 + tol:
            return True
    return False


def _generate_neighbor(
    idx: int,
    positions: np.ndarray,
    masks: np.ndarray,
    rng: np.random.Generator,
    low: float,
    high: float,
    binarization: str,
    modification_rate: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Produce a candidate neighbor solution for food source `idx` using the ABC update rule:

        v_ij = x_ij + phi * (x_ij - x_kj),   phi ~ U(-1, 1),   k != idx

    Uses the Karaboga & Akay (2011) modification rate `MR` (guaranteeing at least one
    randomly selected dimension `j` is always modified; setting `modification_rate=0.0`
    reduces strictly to single-dimension Karaboga 2005 ABC). Only the perturbed
    dimension(s) are re-binarized via the Sigmoid transfer function S(v_ij), preserving
    unmodified bits of `masks[idx]` for true local neighborhood exploitation.

    Returns the clipped continuous candidate vector and its valid binary feature mask.
    """
    num_sources, n_dims = positions.shape

    # Pick partner food source k != idx uniformly at random.
    k = int(rng.integers(0, num_sources - 1))
    if k >= idx:
        k += 1

    # Select dimension(s) to perturb via modification rate MR, always ensuring >= 1 dim j.
    if modification_rate > 0.0:
        dims = np.flatnonzero(rng.random(n_dims) < modification_rate)
    else:
        dims = np.empty(0, dtype=np.int64)
    if dims.size == 0:
        dims = np.array([int(rng.integers(0, n_dims))], dtype=np.int64)

    phi = rng.uniform(-1.0, 1.0, size=dims.size)

    candidate_pos = positions[idx].copy()
    candidate_pos[dims] = np.clip(
        positions[idx, dims] + phi * (positions[idx, dims] - positions[k, dims]),
        low,
        high,
    )

    # Map perturbed coordinate(s) to binary {0, 1} through Sigmoid S(v_ij).
    candidate_mask = masks[idx].copy()
    probs_dims = sigmoid(candidate_pos[dims])
    mode = binarization.strip().lower()
    if mode == "stochastic":
        candidate_mask[dims] = (rng.random(dims.size) < probs_dims).astype(np.int8)
    elif mode == "threshold":
        candidate_mask[dims] = (probs_dims >= 0.5).astype(np.int8)
    else:
        raise ValueError(
            f"Unknown binarization method '{binarization}'. Choose 'stochastic' or 'threshold'."
        )

    candidate_mask = enforce_min_features(candidate_mask, rng=rng)
    return candidate_pos, candidate_mask


# ---------------------------------------------------------------------------
# Main Binary ABC Optimizer
# ---------------------------------------------------------------------------


def run_abc(
    evaluator: FeatureSelectionEvaluator,
    population_size: int = 30,
    max_iter: int = 50,
    limit: int = 10,
    alpha: Optional[float] = None,
    seed: int = 42,
    binarization: str = "stochastic",
    bounds: Tuple[float, float] = (-4.0, 4.0),
    modification_rate: float = 0.15,
    progress_callback: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """
    Run Binary Artificial Bee Colony (BABC) for single- or multi-objective feature selection.

    Parameters
    ----------
    evaluator : FeatureSelectionEvaluator
        Shared evaluation core encapsulating the dataset split, classifier, and mask cache.
    population_size : int, default=30
        Total colony size (Employed bees + Onlooker bees). The number of food sources is
        set to `num_food_sources = population_size // 2` so total evaluations per iteration
        match PSO/ACO/FA fairly. Must be >= 4.
    max_iter : int, default=50
        Number of ABC foraging iterations (Employed -> Onlooker -> Scout cycles).
    limit : int, default=10
        Abandonment threshold: if a food source fails to improve for `limit` consecutive
        trials, a Scout Bee abandons it and reinitializes it randomly.
    alpha : float or None, optional
        Multi-objective trade-off weight in [0, 1]. If None, uses `evaluator.alpha`.
        - `alpha = 1.0`: Single-objective baseline (minimize classification error rate).
        - `alpha < 1.0`: Multi-objective trade-off (accuracy vs. feature subset ratio).
    seed : int, default=42
        Random seed for deterministic NumPy RNG reproducibility.
    binarization : {"stochastic", "threshold"}, default="stochastic"
        Sigmoid binarization rule mapping continuous positions in [-4, 4] to {0, 1}.
    bounds : Tuple[float, float], default=(-4.0, 4.0)
        Lower and upper bounds for continuous food source positions.
    modification_rate : float, default=0.15
        Karaboga & Akay (2011) modification rate `MR` in [0, 1] controlling how many
        dimensions are perturbed per neighbor step (at least 1 random dimension `j`
        is always modified; `0.0` = strictly 1 dimension per step).
    progress_callback : Callable, optional
        Optional hook invoked at the end of each iteration with
        `(iteration_1_based, max_iter, best_fitness, best_accuracy, best_num_features)`.

    Returns
    -------
    Dict[str, Any]
        Standardized result dictionary compatible with the shared group pipeline:
          - `best_mask`: List[int] (30-bit binary vector)
          - `selected_features`: List[str]
          - `num_features`: int
          - `best_fitness`: float
          - `accuracy`: float
          - `f1_score`: float
          - `precision`: float
          - `recall`: float
          - `convergence_curve`: List[float] (best fitness per iteration)
          - `runtime_sec`: float
          - `evaluated_solutions`: List[Dict[str, Any]] (unique evaluated subsets for Pareto plotting)
          - Additional diagnostics: `algorithm`, `alpha`, `seed`, `scout_resets`, `params`, `cache_stats`
    """
    if population_size < 4:
        raise ValueError(
            f"population_size must be >= 4 (so num_food_sources >= 2), got {population_size}."
        )
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}.")
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}.")
    if not (0.0 <= modification_rate <= 1.0):
        raise ValueError(
            f"modification_rate must be in [0.0, 1.0], got {modification_rate}."
        )

    low, high = float(bounds[0]), float(bounds[1])
    if low >= high:
        raise ValueError(f"Invalid bounds {bounds}: lower bound must be < upper bound.")

    eff_alpha = evaluator.alpha if alpha is None else float(alpha)
    if not (0.0 <= eff_alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {eff_alpha}.")

    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_features = evaluator.n_features

    # Fair evaluation budget: half of the colony are Employed bees (one per food source)
    # and half are Onlooker bees, giving ~population_size evaluations per iteration.
    num_food_sources = population_size // 2

    # Record every unique evaluated binary subset during the run for Pareto front analysis.
    evaluated_map: Dict[bytes, Dict[str, Any]] = {}

    def _eval_and_record(mask: np.ndarray) -> Dict[str, Any]:
        res = evaluator.evaluate(mask, alpha=eff_alpha, rng=rng)
        mask_arr: np.ndarray = res["mask"]
        mask_key = mask_arr.tobytes()
        if mask_key not in evaluated_map:
            evaluated_map[mask_key] = {
                "mask": mask_arr.tolist(),
                "num_features": int(res["num_features"]),
                "accuracy": float(res["accuracy"]),
                "f1_score": float(res["f1_score"]),
                "precision": float(res["precision"]),
                "recall": float(res["recall"]),
                "fitness": float(res["fitness"]),
                "alpha": float(eff_alpha),
            }
        return res

    # -----------------------------------------------------------------------
    # Initialization: Random continuous food sources in [-4, 4]^D
    # -----------------------------------------------------------------------
    positions = rng.uniform(low, high, size=(num_food_sources, n_features))
    masks = np.zeros((num_food_sources, n_features), dtype=np.int8)
    costs = np.zeros(num_food_sources, dtype=np.float64)
    metrics_list: List[Dict[str, Any]] = []
    trials = np.zeros(num_food_sources, dtype=np.int64)

    for i in range(num_food_sources):
        masks[i] = binarize_position(positions[i], rng=rng, method=binarization)
        eval_res = _eval_and_record(masks[i])
        masks[i] = eval_res["mask"]
        costs[i] = float(eval_res["fitness"])
        metrics_list.append(eval_res)

    # Track global best food source found across all iterations.
    best_idx = 0
    for i in range(1, num_food_sources):
        if _is_better_solution(
            cand_fitness=costs[i],
            cand_num_features=int(metrics_list[i]["num_features"]),
            cand_f1=float(metrics_list[i]["f1_score"]),
            curr_fitness=costs[best_idx],
            curr_num_features=int(metrics_list[best_idx]["num_features"]),
            curr_f1=float(metrics_list[best_idx]["f1_score"]),
        ):
            best_idx = i

    global_best: Dict[str, Any] = {
        "mask": masks[best_idx].copy(),
        "fitness": float(costs[best_idx]),
        "accuracy": float(metrics_list[best_idx]["accuracy"]),
        "f1_score": float(metrics_list[best_idx]["f1_score"]),
        "precision": float(metrics_list[best_idx]["precision"]),
        "recall": float(metrics_list[best_idx]["recall"]),
        "num_features": int(metrics_list[best_idx]["num_features"]),
    }

    def _maybe_update_global_best(eval_res: Dict[str, Any]) -> None:
        if _is_better_solution(
            cand_fitness=float(eval_res["fitness"]),
            cand_num_features=int(eval_res["num_features"]),
            cand_f1=float(eval_res["f1_score"]),
            curr_fitness=float(global_best["fitness"]),
            curr_num_features=int(global_best["num_features"]),
            curr_f1=float(global_best["f1_score"]),
        ):
            global_best["mask"] = eval_res["mask"].copy()
            global_best["fitness"] = float(eval_res["fitness"])
            global_best["accuracy"] = float(eval_res["accuracy"])
            global_best["f1_score"] = float(eval_res["f1_score"])
            global_best["precision"] = float(eval_res["precision"])
            global_best["recall"] = float(eval_res["recall"])
            global_best["num_features"] = int(eval_res["num_features"])

    convergence_curve: List[float] = []
    scout_resets: int = 0

    # -----------------------------------------------------------------------
    # Main ABC Foraging Loop
    # -----------------------------------------------------------------------
    for iteration in range(max_iter):
        # ===================================================================
        # Phase 1: Employed Bee Phase
        # Each employed bee searches the neighborhood of its assigned source.
        # ===================================================================
        for i in range(num_food_sources):
            cand_pos, cand_mask = _generate_neighbor(
                idx=i,
                positions=positions,
                masks=masks,
                rng=rng,
                low=low,
                high=high,
                binarization=binarization,
                modification_rate=modification_rate,
            )
            cand_eval = _eval_and_record(cand_mask)
            cand_cost = float(cand_eval["fitness"])

            # Greedy selection between current food source i and candidate neighbor.
            if _is_better_solution(
                cand_fitness=cand_cost,
                cand_num_features=int(cand_eval["num_features"]),
                cand_f1=float(cand_eval["f1_score"]),
                curr_fitness=float(costs[i]),
                curr_num_features=int(metrics_list[i]["num_features"]),
                curr_f1=float(metrics_list[i]["f1_score"]),
            ):
                positions[i] = cand_pos
                masks[i] = cand_eval["mask"]
                costs[i] = cand_cost
                metrics_list[i] = cand_eval
                trials[i] = 0
                _maybe_update_global_best(cand_eval)
            else:
                trials[i] += 1

        # ===================================================================
        # Phase 2: Onlooker Bee Phase
        # Convert minimization costs to nectar quality and perform roulette-
        # wheel probabilistic selection so richer sources attract more bees.
        # ===================================================================
        nectar_quality = cost_to_nectar_quality(costs)
        total_nectar = float(np.sum(nectar_quality))
        if total_nectar > 0.0 and np.isfinite(total_nectar):
            selection_probs = nectar_quality / total_nectar
        else:
            selection_probs = np.full(num_food_sources, 1.0 / num_food_sources)

        for _ in range(num_food_sources):
            selected_i = int(rng.choice(num_food_sources, p=selection_probs))
            cand_pos, cand_mask = _generate_neighbor(
                idx=selected_i,
                positions=positions,
                masks=masks,
                rng=rng,
                low=low,
                high=high,
                binarization=binarization,
                modification_rate=modification_rate,
            )
            cand_eval = _eval_and_record(cand_mask)
            cand_cost = float(cand_eval["fitness"])

            # Greedy selection and trial counter update for the selected source.
            if _is_better_solution(
                cand_fitness=cand_cost,
                cand_num_features=int(cand_eval["num_features"]),
                cand_f1=float(cand_eval["f1_score"]),
                curr_fitness=float(costs[selected_i]),
                curr_num_features=int(metrics_list[selected_i]["num_features"]),
                curr_f1=float(metrics_list[selected_i]["f1_score"]),
            ):
                positions[selected_i] = cand_pos
                masks[selected_i] = cand_eval["mask"]
                costs[selected_i] = cand_cost
                metrics_list[selected_i] = cand_eval
                trials[selected_i] = 0
                _maybe_update_global_best(cand_eval)
            else:
                trials[selected_i] += 1

        # ===================================================================
        # Phase 3: Scout Bee Phase
        # Abandon any exhausted food source with `trial >= limit` and explore
        # a fresh random position in [-4, 4]^D to escape local optima.
        # ===================================================================
        abandoned_indices = np.flatnonzero(trials >= limit)
        for idx in abandoned_indices:
            positions[idx] = rng.uniform(low, high, size=n_features)
            new_mask = binarize_position(positions[idx], rng=rng, method=binarization)
            new_eval = _eval_and_record(new_mask)
            masks[idx] = new_eval["mask"]
            costs[idx] = float(new_eval["fitness"])
            metrics_list[idx] = new_eval
            trials[idx] = 0
            scout_resets += 1
            _maybe_update_global_best(new_eval)

        # Record global best fitness at the end of this iteration.
        convergence_curve.append(float(global_best["fitness"]))

        if progress_callback is not None:
            progress_callback(
                iteration + 1,
                max_iter,
                float(global_best["fitness"]),
                float(global_best["accuracy"]),
                int(global_best["num_features"]),
            )

    runtime_sec = time.perf_counter() - start_time
    best_mask_list = global_best["mask"].astype(int).tolist()
    selected_features = evaluator.mask_to_feature_names(best_mask_list)

    return {
        "algorithm": "ABC",
        "best_mask": best_mask_list,
        "selected_features": selected_features,
        "num_features": int(global_best["num_features"]),
        "best_fitness": float(global_best["fitness"]),
        "accuracy": float(global_best["accuracy"]),
        "f1_score": float(global_best["f1_score"]),
        "precision": float(global_best["precision"]),
        "recall": float(global_best["recall"]),
        "convergence_curve": convergence_curve,
        "runtime_sec": float(runtime_sec),
        "evaluated_solutions": list(evaluated_map.values()),
        "alpha": float(eff_alpha),
        "seed": int(seed),
        "scout_resets": int(scout_resets),
        "params": {
            "population_size": int(population_size),
            "num_food_sources": int(num_food_sources),
            "max_iter": int(max_iter),
            "limit": int(limit),
            "binarization": binarization,
            "bounds": [low, high],
            "modification_rate": float(modification_rate),
            "classifier": evaluator.classifier_name,
        },
        "cache_stats": evaluator.cache_stats(),
    }


if __name__ == "__main__":
    # Quick standalone smoke test when executed directly (requires phishing.csv).
    from core import load_phishing_dataset

    data = load_phishing_dataset(sample_size=2000)
    ev = FeatureSelectionEvaluator(data=data, classifier_name="decision_tree", alpha=0.90)
    baseline = ev.evaluate_all_features(alpha=0.90)
    result = run_abc(ev, population_size=20, max_iter=20, limit=8, alpha=0.90, seed=42)
    print(
        f"All {baseline['num_features']} features -> "
        f"Acc: {baseline['accuracy']:.4f}, F1: {baseline['f1_score']:.4f}"
    )
    print(
        f"Binary ABC ({result['num_features']}/{data.n_features} features) -> "
        f"Acc: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}, "
        f"Fitness: {result['best_fitness']:.4f}, Runtime: {result['runtime_sec']:.2f}s"
    )

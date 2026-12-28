"""
Experiment runner for the Artificial Bee Colony (ABC) individual module
in JIE42903 Evolutionary Computing:
"Multi-Objective Swarm Intelligence Feature Selection for Lightweight Phishing Website Detection."

Runs two complete experimental suites on the UCI Phishing Websites Dataset:
  1. Baseline Comparison:
       All 30 Features (No FS) vs. Single-Objective Binary ABC (alpha = 1.0)
       across 5 independent runs (seeds 42-46), reporting Mean +/- Std for
       Accuracy, F1-score, Precision, Recall, Selected Features, and Runtime.
  2. Extended Multi-Objective Analysis:
       Binary ABC across alpha in [1.0, 0.99, 0.90, 0.80, 0.70] (5 seeds each,
       reusing the alpha=1.0 baseline runs), extracting the non-dominated
       Pareto front (Accuracy vs. Number of Selected Features) and computing
       per-feature selection consistency across all runs.

Outputs generated:
  - results/abc_baseline.csv
  - results/abc_multiobjective.csv
  - results/abc_summary.json  (shared schema ready to merge with PSO / ACO / FA)
  - figures/abc_convergence_curve.png
  - figures/abc_pareto_front.png
  - figures/abc_feature_frequency.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import (
    DEFAULT_ALPHAS,
    DEFAULT_DATASET_PATH,
    DEFAULT_SEEDS,
    FeatureSelectionEvaluator,
    discover_algorithm_plugins,
    extract_pareto_front,
    load_phishing_dataset,
    save_csv,
    save_json,
    validate_algorithm_result,
)

_PROJECT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Plotting Utilities (300 DPI Publication-Quality Figures)
# ---------------------------------------------------------------------------


def _apply_clean_style(ax: plt.Axes) -> None:
    """Apply clean, publication-ready styling to a Matplotlib Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_convergence_curve(
    convergence_matrix: np.ndarray,
    all_features_error: float,
    output_path: Path,
    classifier_name: str,
    seeds: Sequence[int],
    algo_code: str = "ABC",
) -> Path:
    """Plot Figure (a): Mean +/- Std convergence curve across baseline runs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_runs, n_iters = convergence_matrix.shape
    iters = np.arange(1, n_iters + 1)
    mean_curve = convergence_matrix.mean(axis=0)
    std_curve = convergence_matrix.std(axis=0, ddof=1) if n_runs > 1 else np.zeros(n_iters)

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
    _apply_clean_style(ax)

    # Individual seed trajectories (subtle background lines)
    for r_idx in range(n_runs):
        label = "Individual runs (seeds)" if r_idx == 0 else None
        ax.plot(
            iters,
            convergence_matrix[r_idx],
            color="#93C5FD",
            alpha=0.55,
            linewidth=1.0,
            label=label,
        )

    # Mean +/- 1 Std shaded band
    ax.fill_between(
        iters,
        np.clip(mean_curve - std_curve, 0.0, 1.0),
        np.clip(mean_curve + std_curve, 0.0, 1.0),
        color="#2563EB",
        alpha=0.20,
        label="Mean ± 1 Std band",
    )
    ax.plot(
        iters,
        mean_curve,
        color="#1D4ED8",
        linewidth=2.4,
        label=f"{algo_code} Mean Best Fitness ({n_runs} runs)",
    )

    # Reference line for All 30 Features classification error rate
    ax.axhline(
        all_features_error,
        color="#DC2626",
        linestyle="--",
        linewidth=1.6,
        label=f"All 30 Features Error Rate ({all_features_error:.4f})",
    )

    final_mean = float(mean_curve[-1])
    final_std = float(std_curve[-1])
    ax.annotate(
        f"Final: {final_mean:.4f} ± {final_std:.4f}",
        xy=(iters[-1], final_mean),
        xytext=(-135, 22),
        textcoords="offset points",
        fontsize=9.5,
        fontweight="bold",
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec="#3B82F6", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.2),
    )

    ax.set_title(
        f"Binary {algo_code} Convergence Curve — Baseline Single-Objective (α = 1.0)\n"
        f"Classifier: {classifier_name} | Seeds: {list(seeds)}",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Iteration", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Best Fitness  f(x) = 1 - Accuracy", fontsize=10.5, fontweight="bold")
    ax.set_xlim(1, n_iters)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_pareto_front(
    all_evaluated_solutions: Sequence[Dict[str, Any]],
    pareto_front: Sequence[Dict[str, Any]],
    mo_summary_rows: Sequence[Dict[str, Any]],
    all_features_baseline: Dict[str, Any],
    total_features: int,
    output_path: Path,
    algo_code: str = "ABC",
) -> Path:
    """Plot Figure (b): Multi-objective trade-off scatter & non-dominated Pareto front."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=300)
    _apply_clean_style(ax)

    # 1. Plot explored search space (all unique evaluated subsets)
    if all_evaluated_solutions:
        eval_x = [int(s["num_features"]) for s in all_evaluated_solutions]
        eval_y = [float(s["accuracy"]) * 100.0 for s in all_evaluated_solutions]
        ax.scatter(
            eval_x,
            eval_y,
            c="#CBD5E1",
            alpha=0.45,
            s=18,
            edgecolors="none",
            label=f"Explored subsets ({len(all_evaluated_solutions):,} unique)",
            zorder=1,
        )

    # 2. Plot mean outcome for each alpha weight
    alpha_colors = ["#0EA5E9", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899"]
    for idx, row in enumerate(mo_summary_rows):
        color = alpha_colors[idx % len(alpha_colors)]
        mx = float(row["num_features_mean"])
        my = float(row["accuracy_mean"]) * 100.0
        ax.scatter(
            [mx],
            [my],
            color=color,
            marker="D",
            s=65,
            edgecolors="#111827",
            linewidths=0.9,
            zorder=4,
            label=f"Mean α={row['alpha']:.2f} ({mx:.1f} feat, {my:.2f}%)",
        )

    # 3. Plot non-dominated Pareto front
    if pareto_front:
        pf_x = [int(s["num_features"]) for s in pareto_front]
        pf_y = [float(s["accuracy"]) * 100.0 for s in pareto_front]
        ax.plot(
            pf_x,
            pf_y,
            color="#DC2626",
            linewidth=2.3,
            linestyle="-",
            zorder=5,
            label=f"Pareto-Optimal Front ({len(pareto_front)} solutions)",
        )
        ax.scatter(
            pf_x,
            pf_y,
            color="#DC2626",
            edgecolors="white",
            linewidths=1.2,
            s=62,
            zorder=6,
        )

    # 4. Reference All-30-Features baseline
    base_acc_pct = float(all_features_baseline["accuracy"]) * 100.0
    ax.axhline(
        base_acc_pct,
        color="#334155",
        linestyle=":",
        linewidth=1.5,
        zorder=2,
        label=f"All {total_features} Features Baseline ({base_acc_pct:.2f}%)",
    )
    ax.scatter(
        [total_features],
        [base_acc_pct],
        color="#0F172A",
        marker="*",
        s=150,
        zorder=7,
    )

    ax.set_title(
        f"Multi-Objective Binary {algo_code}: Accuracy vs. Selected Features (Pareto Front)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel(
        f"Number of Selected Features (out of {total_features})  ← More Lightweight",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_ylabel("Classification Accuracy (%)  → Higher Detection", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, total_features + 1.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_feature_frequency(
    feature_freq_records: Sequence[Dict[str, Any]],
    total_runs: int,
    output_path: Path,
    algo_code: str = "ABC",
) -> Path:
    """Plot Figure (c): Horizontal bar chart of phishing feature selection frequency."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Sort ascending so highest-frequency feature sits at the top of barh.
    ordered = sorted(feature_freq_records, key=lambda r: (r["frequency"], r["feature"]))
    names = [r["feature"] for r in ordered]
    pcts = [float(r["frequency"]) * 100.0 for r in ordered]

    colors = []
    for p in pcts:
        if p >= 75.0:
            colors.append("#0F766E")  # High consistency (core phishing indicator)
        elif p >= 40.0:
            colors.append("#D97706")  # Moderate consistency
        else:
            colors.append("#94A3B8")  # Low consistency / redundant

    fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=300)
    _apply_clean_style(ax)

    bars = ax.barh(names, pcts, color=colors, edgecolor="white", linewidth=0.6, height=0.76)

    ax.axvline(50.0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.65)
    ax.axvline(75.0, color="#0F766E", linestyle="--", linewidth=1.0, alpha=0.65)

    for bar, pct in zip(bars, pcts):
        ax.text(
            min(pct + 1.2, 108.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.0f}%",
            va="center",
            ha="left",
            fontsize=8.2,
            color="#1E293B",
            fontweight="bold" if pct >= 75.0 else "normal",
        )

    # Custom color legend
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#0F766E", label="Core features (≥ 75%)"),
        Patch(facecolor="#D97706", label="Moderate features (40% – 74%)"),
        Patch(facecolor="#94A3B8", label="Low-selection features (< 40%)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.94, fontsize=9)

    ax.set_title(
        f"Phishing Feature Selection Frequency Across Binary {algo_code} Runs (N = {total_runs} runs)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Selection Frequency (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("UCI Phishing Feature", fontsize=10.5, fontweight="bold")
    ax.set_xlim(0, 114)
    ax.tick_params(axis="y", labelsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Experiment Orchestration
# ---------------------------------------------------------------------------


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(arr.mean())
    std_val = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return mean_val, std_val


def run_all_experiments(
    algo: str = "abc",
    data_path: str = DEFAULT_DATASET_PATH,
    classifier_name: str = "decision_tree",
    population_size: int = 30,
    max_iter: int = 50,
    limit: int = 10,
    sample_size: Optional[int] = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    binarization: str = "stochastic",
    results_dir: Path = Path("results"),
    figures_dir: Path = Path("figures"),
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute the baseline + multi-objective benchmark suite for ABC (or PSO/ACO/FA)."""
    plugins = discover_algorithm_plugins(_PROJECT_DIR)
    algo_code = algo.strip().upper()
    if algo_code not in plugins:
        raise ValueError(f"Unknown algorithm '{algo}'. Choose from: {list(plugins.keys())}.")
    plugin = plugins[algo_code]
    if not plugin.is_implemented or plugin.runner is None:
        raise RuntimeError(
            f"Algorithm '{algo_code}' ({plugin.filename}) is not implemented yet. "
            f"Implement `{plugin.function_name}(...)` in `{plugin.filename}` and set `IS_IMPLEMENTED = True`."
        )

    algo_slug = algo_code.lower()
    runner_fn = plugin.runner
    extra_kwargs: Dict[str, Any] = (
        {"limit": limit, "binarization": binarization} if algo_code == "ABC" else {}
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Ensure alpha=1.0 is present for the baseline comparison.
    ordered_alphas: List[float] = [float(a) for a in alphas]
    if not any(abs(a - 1.0) < 1e-9 for a in ordered_alphas):
        ordered_alphas.insert(0, 1.0)

    if verbose:
        print("=" * 78)
        print(f"JIE42903 Evolutionary Computing — {plugin.full_name} ({algo_code}) Benchmark")
        print("=" * 78)

    data = load_phishing_dataset(filepath=data_path, sample_size=sample_size)
    if verbose:
        print(
            f"Loaded '{data_path}': {data.sample_size_used:,} / {data.total_rows_original:,} rows "
            f"| Train: {data.n_train:,} | Test: {data.n_test:,} | Features: {data.n_features}"
        )
        budget_note = (
            f" (Food Sources: {population_size // 2}) | Limit: {limit}" if algo_code == "ABC" else ""
        )
        print(
            f"Algorithm: {algo_code} | Classifier: {classifier_name} | Pop: {population_size}"
            f"{budget_note} | Iter: {max_iter}"
        )
        print(f"Seeds: {list(seeds)} | Alphas: {ordered_alphas}")
        print("-" * 78)

    # -----------------------------------------------------------------------
    # 1. All-Features (No FS) Baseline Benchmark
    # -----------------------------------------------------------------------
    base_eval = FeatureSelectionEvaluator(
        data=data,
        classifier_name=classifier_name,
        alpha=1.0,
    )
    all_feat_res = base_eval.evaluate_all_features(alpha=1.0)
    if verbose:
        print(
            f"[All {data.n_features} Features (No FS)] "
            f"Acc: {all_feat_res['accuracy']:.4f} | F1: {all_feat_res['f1_score']:.4f} | "
            f"Prec: {all_feat_res['precision']:.4f} | Rec: {all_feat_res['recall']:.4f} | "
            f"Time: {all_feat_res['runtime_sec']:.4f}s"
        )
        print("-" * 78)

    # -----------------------------------------------------------------------
    # 2. Baseline Single-Objective Run (alpha = 1.0) across 5 seeds (42-46)
    # -----------------------------------------------------------------------
    if verbose:
        print(f"Running Experiment 1: Baseline {algo_code} (alpha = 1.0)...")

    baseline_runs: List[Dict[str, Any]] = []
    baseline_csv_rows: List[Dict[str, Any]] = [
        {
            "method": "All_Features_No_FS",
            "seed": "N/A",
            "alpha": 1.0,
            "accuracy": all_feat_res["accuracy"],
            "f1_score": all_feat_res["f1_score"],
            "precision": all_feat_res["precision"],
            "recall": all_feat_res["recall"],
            "num_features": all_feat_res["num_features"],
            "feature_reduction_pct": 0.0,
            "best_fitness": all_feat_res["best_fitness"],
            "runtime_sec": all_feat_res["runtime_sec"],
            "scout_resets": 0,
            "cache_hit_rate": 0.0,
            "selected_features": ";".join(all_feat_res["selected_features"]),
        }
    ]

    for seed in seeds:
        # Fresh evaluator per run for honest, independent runtime measurements.
        run_eval = FeatureSelectionEvaluator(
            data=data,
            classifier_name=classifier_name,
            alpha=1.0,
        )
        raw_res = runner_fn(
            evaluator=run_eval,
            population_size=population_size,
            max_iter=max_iter,
            alpha=1.0,
            seed=int(seed),
            **extra_kwargs,
        )
        res = validate_algorithm_result(raw_res, expected_n_features=data.n_features)
        res.setdefault("seed", int(seed))
        res.setdefault("alpha", 1.0)
        res.setdefault("scout_resets", 0)
        res.setdefault("cache_stats", run_eval.cache_stats())
        baseline_runs.append(res)

        reduction_pct = (1.0 - res["num_features"] / data.n_features) * 100.0
        baseline_csv_rows.append(
            {
                "method": f"{algo_code}_Baseline",
                "seed": int(seed),
                "alpha": 1.0,
                "accuracy": res["accuracy"],
                "f1_score": res["f1_score"],
                "precision": res["precision"],
                "recall": res["recall"],
                "num_features": res["num_features"],
                "feature_reduction_pct": reduction_pct,
                "best_fitness": res["best_fitness"],
                "runtime_sec": res["runtime_sec"],
                "scout_resets": res.get("scout_resets", 0),
                "cache_hit_rate": res["cache_stats"]["hit_rate"],
                "selected_features": ";".join(res["selected_features"]),
            }
        )
        if verbose:
            print(
                f"  Seed {seed}: Acc={res['accuracy']:.4f} | F1={res['f1_score']:.4f} | "
                f"Feat={res['num_features']:2d}/{data.n_features} ({reduction_pct:4.1f}% red.) | "
                f"Fit={res['best_fitness']:.4f} | Time={res['runtime_sec']:.2f}s | "
                f"CacheHit={res['cache_stats']['hit_rate']*100:.1f}%"
            )

    # Aggregate Baseline Mean +/- Std
    acc_m, acc_s = _mean_std([r["accuracy"] for r in baseline_runs])
    f1_m, f1_s = _mean_std([r["f1_score"] for r in baseline_runs])
    prec_m, prec_s = _mean_std([r["precision"] for r in baseline_runs])
    rec_m, rec_s = _mean_std([r["recall"] for r in baseline_runs])
    nf_m, nf_s = _mean_std([r["num_features"] for r in baseline_runs])
    fit_m, fit_s = _mean_std([r["best_fitness"] for r in baseline_runs])
    rt_m, rt_s = _mean_std([r["runtime_sec"] for r in baseline_runs])
    red_m, red_s = _mean_std([(1.0 - r["num_features"] / data.n_features) * 100.0 for r in baseline_runs])

    conv_matrix = np.array([r["convergence_curve"] for r in baseline_runs], dtype=np.float64)
    mean_conv = conv_matrix.mean(axis=0).tolist()
    std_conv = (
        conv_matrix.std(axis=0, ddof=1).tolist()
        if len(baseline_runs) > 1
        else [0.0] * conv_matrix.shape[1]
    )

    best_baseline_run = min(
        baseline_runs,
        key=lambda r: (r["best_fitness"], r["num_features"], -r["f1_score"]),
    )

    baseline_summary: Dict[str, Any] = {
        "accuracy_mean": acc_m,
        "accuracy_std": acc_s,
        "f1_score_mean": f1_m,
        "f1_score_std": f1_s,
        "precision_mean": prec_m,
        "precision_std": prec_s,
        "recall_mean": rec_m,
        "recall_std": rec_s,
        "num_features_mean": nf_m,
        "num_features_std": nf_s,
        "feature_reduction_pct_mean": red_m,
        "feature_reduction_pct_std": red_s,
        "best_fitness_mean": fit_m,
        "best_fitness_std": fit_s,
        "runtime_sec_mean": rt_m,
        "runtime_sec_std": rt_s,
        "mean_convergence_curve": mean_conv,
        "std_convergence_curve": std_conv,
        "best_run": {
            "seed": best_baseline_run["seed"],
            "accuracy": best_baseline_run["accuracy"],
            "f1_score": best_baseline_run["f1_score"],
            "num_features": best_baseline_run["num_features"],
            "best_fitness": best_baseline_run["best_fitness"],
            "selected_features": best_baseline_run["selected_features"],
            "best_mask": best_baseline_run["best_mask"],
        },
    }

    # Append Mean +/- Std summary row to baseline CSV for convenient reporting.
    baseline_csv_rows.append(
        {
            "method": f"{algo_code}_Baseline_Mean",
            "seed": "Mean",
            "alpha": 1.0,
            "accuracy": acc_m,
            "f1_score": f1_m,
            "precision": prec_m,
            "recall": rec_m,
            "num_features": nf_m,
            "feature_reduction_pct": red_m,
            "best_fitness": fit_m,
            "runtime_sec": rt_m,
            "scout_resets": float(np.mean([r.get("scout_resets", 0) for r in baseline_runs])),
            "cache_hit_rate": float(np.mean([r["cache_stats"]["hit_rate"] for r in baseline_runs])),
            "selected_features": "",
        }
    )
    baseline_csv_rows.append(
        {
            "method": f"{algo_code}_Baseline_Std",
            "seed": "Std",
            "alpha": 1.0,
            "accuracy": acc_s,
            "f1_score": f1_s,
            "precision": prec_s,
            "recall": rec_s,
            "num_features": nf_s,
            "feature_reduction_pct": red_s,
            "best_fitness": fit_s,
            "runtime_sec": rt_s,
            "scout_resets": float(np.std([r.get("scout_resets", 0) for r in baseline_runs], ddof=1))
            if len(baseline_runs) > 1
            else 0.0,
            "cache_hit_rate": float(
                np.std([r["cache_stats"]["hit_rate"] for r in baseline_runs], ddof=1)
            )
            if len(baseline_runs) > 1
            else 0.0,
            "selected_features": "",
        }
    )

    if verbose:
        print("\nBaseline Comparison Summary (Mean ± Std over 5 runs):")
        print(
            f"  All 30 Features  -> Acc: {all_feat_res['accuracy']:.4f} | "
            f"F1: {all_feat_res['f1_score']:.4f} | Feat: {all_feat_res['num_features']:5.1f} | "
            f"Time: {all_feat_res['runtime_sec']:.4f}s"
        )
        print(
            f"  {algo_code} (alpha=1.0)  -> Acc: {acc_m:.4f} ± {acc_s:.4f} | "
            f"F1: {f1_m:.4f} ± {f1_s:.4f} | Feat: {nf_m:4.1f} ± {nf_s:.1f} ({red_m:.1f}% red.) | "
            f"Time: {rt_m:.2f} ± {rt_s:.2f}s"
        )
        print("-" * 78)

    # -----------------------------------------------------------------------
    # 3. Extended Multi-Objective Analysis across alpha weights
    # -----------------------------------------------------------------------
    if verbose:
        print(f"Running Experiment 2: Extended Multi-Objective {algo_code} Analysis...")

    mo_all_runs: List[Dict[str, Any]] = []
    mo_csv_rows: List[Dict[str, Any]] = []
    mo_summary_list: List[Dict[str, Any]] = []
    pooled_solutions_map: Dict[tuple[int, ...], Dict[str, Any]] = {}

    def _pool_solutions(eval_list: Sequence[Dict[str, Any]]) -> None:
        for sol in eval_list:
            key = tuple(int(b) for b in sol["mask"])
            if key not in pooled_solutions_map:
                pooled_solutions_map[key] = {
                    "mask": list(key),
                    "num_features": int(sol["num_features"]),
                    "accuracy": float(sol["accuracy"]),
                    "f1_score": float(sol["f1_score"]),
                    "precision": float(sol["precision"]),
                    "recall": float(sol["recall"]),
                    "alpha": float(sol.get("alpha", 1.0)),
                }

    for alpha in ordered_alphas:
        if abs(alpha - 1.0) < 1e-9:
            alpha_runs = baseline_runs
            if verbose:
                print(f"  alpha = {alpha:.2f}: reusing {len(alpha_runs)} baseline runs.")
        else:
            alpha_runs = []
            for seed in seeds:
                run_eval = FeatureSelectionEvaluator(
                    data=data,
                    classifier_name=classifier_name,
                    alpha=alpha,
                )
                raw_res = runner_fn(
                    evaluator=run_eval,
                    population_size=population_size,
                    max_iter=max_iter,
                    alpha=alpha,
                    seed=int(seed),
                    **extra_kwargs,
                )
                res = validate_algorithm_result(raw_res, expected_n_features=data.n_features)
                res.setdefault("seed", int(seed))
                res.setdefault("alpha", float(alpha))
                res.setdefault("scout_resets", 0)
                res.setdefault("cache_stats", run_eval.cache_stats())
                alpha_runs.append(res)

        for res in alpha_runs:
            mo_all_runs.append(res)
            _pool_solutions(res["evaluated_solutions"])
            red_pct = (1.0 - res["num_features"] / data.n_features) * 100.0
            mo_csv_rows.append(
                {
                    "algorithm": algo_code,
                    "alpha": float(alpha),
                    "seed": int(res["seed"]),
                    "accuracy": res["accuracy"],
                    "f1_score": res["f1_score"],
                    "precision": res["precision"],
                    "recall": res["recall"],
                    "num_features": res["num_features"],
                    "feature_reduction_pct": red_pct,
                    "best_fitness": res["best_fitness"],
                    "runtime_sec": res["runtime_sec"],
                    "scout_resets": res.get("scout_resets", 0),
                    "selected_features": ";".join(res["selected_features"]),
                }
            )

        a_acc_m, a_acc_s = _mean_std([r["accuracy"] for r in alpha_runs])
        a_f1_m, a_f1_s = _mean_std([r["f1_score"] for r in alpha_runs])
        a_prec_m, a_prec_s = _mean_std([r["precision"] for r in alpha_runs])
        a_rec_m, a_rec_s = _mean_std([r["recall"] for r in alpha_runs])
        a_nf_m, a_nf_s = _mean_std([r["num_features"] for r in alpha_runs])
        a_red_m, a_red_s = _mean_std(
            [(1.0 - r["num_features"] / data.n_features) * 100.0 for r in alpha_runs]
        )
        a_fit_m, a_fit_s = _mean_std([r["best_fitness"] for r in alpha_runs])
        a_rt_m, a_rt_s = _mean_std([r["runtime_sec"] for r in alpha_runs])

        mo_summary_list.append(
            {
                "alpha": float(alpha),
                "accuracy_mean": a_acc_m,
                "accuracy_std": a_acc_s,
                "f1_score_mean": a_f1_m,
                "f1_score_std": a_f1_s,
                "precision_mean": a_prec_m,
                "precision_std": a_prec_s,
                "recall_mean": a_rec_m,
                "recall_std": a_rec_s,
                "num_features_mean": a_nf_m,
                "num_features_std": a_nf_s,
                "feature_reduction_pct_mean": a_red_m,
                "feature_reduction_pct_std": a_red_s,
                "best_fitness_mean": a_fit_m,
                "best_fitness_std": a_fit_s,
                "runtime_sec_mean": a_rt_m,
                "runtime_sec_std": a_rt_s,
            }
        )

        if verbose:
            print(
                f"  alpha={alpha:.2f} -> Acc: {a_acc_m:.4f} ± {a_acc_s:.4f} | "
                f"F1: {a_f1_m:.4f} ± {a_f1_s:.4f} | "
                f"Feat: {a_nf_m:4.1f} ± {a_nf_s:.1f} ({a_red_m:4.1f}% red.) | "
                f"Fit: {a_fit_m:.4f} | Time: {a_rt_m:.2f}s"
            )

    # -----------------------------------------------------------------------
    # 4. Extract Non-Dominated Pareto Front (Maximize Accuracy, Minimize #Feat)
    # -----------------------------------------------------------------------
    all_unique_solutions = list(pooled_solutions_map.values())
    pareto_raw = extract_pareto_front(all_unique_solutions, deduplicate_objectives=True)
    pareto_front: List[Dict[str, Any]] = []
    for sol in pareto_raw:
        mask_list = [int(b) for b in sol["mask"]]
        pareto_front.append(
            {
                "num_features": int(sol["num_features"]),
                "feature_reduction_pct": (1.0 - int(sol["num_features"]) / data.n_features) * 100.0,
                "accuracy": float(sol["accuracy"]),
                "f1_score": float(sol["f1_score"]),
                "precision": float(sol["precision"]),
                "recall": float(sol["recall"]),
                "selected_features": base_eval.mask_to_feature_names(mask_list),
                "mask": mask_list,
            }
        )

    if verbose:
        print("-" * 78)
        print(
            f"Extracted Pareto-Optimal Front: {len(pareto_front)} non-dominated solutions "
            f"(out of {len(all_unique_solutions):,} unique subsets evaluated):"
        )
        for pt in pareto_front:
            print(
                f"  {pt['num_features']:2d} features ({pt['feature_reduction_pct']:4.1f}% red.) -> "
                f"Acc: {pt['accuracy']:.4f} | F1: {pt['f1_score']:.4f}"
            )

    # -----------------------------------------------------------------------
    # 5. Feature Selection Consistency Analysis
    # -----------------------------------------------------------------------
    total_mo_runs = len(mo_all_runs)
    n_base_runs = len(baseline_runs)
    mo_only_runs = [r for r in mo_all_runs if abs(float(r["alpha"]) - 1.0) >= 1e-9]
    n_mo_only = len(mo_only_runs)

    overall_counts = np.sum([r["best_mask"] for r in mo_all_runs], axis=0)
    base_counts = np.sum([r["best_mask"] for r in baseline_runs], axis=0)
    mo_only_counts = (
        np.sum([r["best_mask"] for r in mo_only_runs], axis=0)
        if n_mo_only > 0
        else np.zeros(data.n_features, dtype=int)
    )

    feature_freq_records: List[Dict[str, Any]] = []
    for idx, fname in enumerate(data.feature_names):
        cnt = int(overall_counts[idx])
        freq = cnt / total_mo_runs if total_mo_runs > 0 else 0.0
        base_freq = int(base_counts[idx]) / n_base_runs if n_base_runs > 0 else 0.0
        mo_freq = int(mo_only_counts[idx]) / n_mo_only if n_mo_only > 0 else 0.0
        feature_freq_records.append(
            {
                "feature": fname,
                "count": cnt,
                "total_runs": total_mo_runs,
                "frequency": float(freq),
                "baseline_frequency": float(base_freq),
                "multiobjective_frequency": float(mo_freq),
            }
        )
    feature_freq_records.sort(key=lambda r: (-r["frequency"], r["feature"]))

    if verbose:
        print("-" * 78)
        print(f"Top 10 Most Consistently Selected Phishing Features (across all {algo_code} runs):")
        for rank, rec in enumerate(feature_freq_records[:10], start=1):
            print(
                f"  {rank:2d}. {rec['feature']:<30s} "
                f"{rec['frequency']*100:5.1f}% ({rec['count']:2d}/{rec['total_runs']}) "
                f"[Baseline: {rec['baseline_frequency']*100:5.1f}%, MO: {rec['multiobjective_frequency']*100:5.1f}%]"
            )

    # -----------------------------------------------------------------------
    # 6. Persist Results (CSV & Standardized Summary JSON)
    # -----------------------------------------------------------------------
    baseline_csv_path = save_csv(baseline_csv_rows, results_dir / f"{algo_slug}_baseline.csv")
    mo_csv_path = save_csv(mo_csv_rows, results_dir / f"{algo_slug}_multiobjective.csv")

    summary_payload: Dict[str, Any] = {
        "algorithm": algo_code,
        "full_name": f"{plugin.full_name} (Binary {algo_code})",
        "config": {
            "dataset_path": str(data_path),
            "classifier": classifier_name,
            "population_size": int(population_size),
            "num_food_sources": int(population_size // 2) if algo_code == "ABC" else None,
            "max_iter": int(max_iter),
            "limit": int(limit) if algo_code == "ABC" else None,
            "binarization": binarization if algo_code == "ABC" else None,
            "sample_size": sample_size,
            "rows_used": data.sample_size_used,
            "total_rows_original": data.total_rows_original,
            "n_train": data.n_train,
            "n_test": data.n_test,
            "total_features": data.n_features,
            "seeds": [int(s) for s in seeds],
            "alphas": [float(a) for a in ordered_alphas],
        },
        "all_features_baseline": all_feat_res,
        "baseline_summary": baseline_summary,
        "multiobjective_summary": mo_summary_list,
        "pareto_front": pareto_front,
        "total_unique_subsets_evaluated": len(all_unique_solutions),
        "feature_selection_frequency": feature_freq_records,
    }
    summary_json_path = save_json(summary_payload, results_dir / f"{algo_slug}_summary.json")

    # -----------------------------------------------------------------------
    # 7. Generate High-Resolution Figures (300 DPI)
    # -----------------------------------------------------------------------
    fig_conv = plot_convergence_curve(
        convergence_matrix=conv_matrix,
        all_features_error=1.0 - float(all_feat_res["accuracy"]),
        output_path=figures_dir / f"{algo_slug}_convergence_curve.png",
        classifier_name=classifier_name,
        seeds=seeds,
        algo_code=algo_code,
    )
    fig_pareto = plot_pareto_front(
        all_evaluated_solutions=all_unique_solutions,
        pareto_front=pareto_front,
        mo_summary_rows=mo_summary_list,
        all_features_baseline=all_feat_res,
        total_features=data.n_features,
        output_path=figures_dir / f"{algo_slug}_pareto_front.png",
        algo_code=algo_code,
    )
    fig_freq = plot_feature_frequency(
        feature_freq_records=feature_freq_records,
        total_runs=total_mo_runs,
        output_path=figures_dir / f"{algo_slug}_feature_frequency.png",
        algo_code=algo_code,
    )

    if verbose:
        print("=" * 78)
        print("Saved outputs:")
        print(f"  - {baseline_csv_path}")
        print(f"  - {mo_csv_path}")
        print(f"  - {summary_json_path}")
        print(f"  - {fig_conv}")
        print(f"  - {fig_pareto}")
        print(f"  - {fig_freq}")
        print("=" * 78)

    return summary_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Swarm Intelligence Baseline & Multi-Objective Feature Selection Experiments (ABC / PSO / ACO / FA)."
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="abc",
        choices=["abc", "pso", "aco", "fa", "all"],
        help="Algorithm to benchmark (default: abc; teammates pass pso, aco, fa, or all).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=DEFAULT_DATASET_PATH,
        help="Path to local phishing.csv dataset (default: phishing.csv).",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default="decision_tree",
        choices=["decision_tree", "knn"],
        help="Deterministic base classifier inside fitness evaluator (default: decision_tree).",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=30,
        help="Total colony size (num_food_sources = population_size // 2, default: 30).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=50,
        help="Number of ABC iterations per run (default: 50).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Scout abandonment limit (default: 10).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional stratified subsample size (omit for full 11,055-row Lab Report run).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help="Independent random seeds (default: 42 43 44 45 46).",
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=DEFAULT_ALPHAS,
        help="Multi-objective alpha trade-off weights (default: 1.0 0.99 0.90 0.80 0.70).",
    )
    parser.add_argument(
        "--binarization",
        type=str,
        default="stochastic",
        choices=["stochastic", "threshold"],
        help="Sigmoid binarization mode (default: stochastic).",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory to write CSV/JSON outputs (default: results).",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default="figures",
        help="Directory to write PNG figures (default: figures).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.algo == "all":
        plugins = discover_algorithm_plugins(_PROJECT_DIR)
        targets = [c.lower() for c, p in plugins.items() if p.is_implemented]
        if not targets:
            raise RuntimeError("No implemented algorithms found.")
    else:
        targets = [args.algo]

    for target_algo in targets:
        run_all_experiments(
            algo=target_algo,
            data_path=args.data,
            classifier_name=args.classifier,
            population_size=args.population_size,
            max_iter=args.max_iter,
            limit=args.limit,
            sample_size=args.sample_size,
            seeds=args.seeds,
            alphas=args.alphas,
            binarization=args.binarization,
            results_dir=Path(args.results_dir),
            figures_dir=Path(args.figures_dir),
            verbose=True,
        )

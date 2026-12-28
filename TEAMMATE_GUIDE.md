# JIE42903 Group Integration Guide (ABC · PSO · ACO · FA)

This project is pre-wired so all four teammates plug into the **exact same dataset split, classifier, objective function, and Streamlit dashboard** with **zero edits to `app.py`**.

## 1. File Ownership

| Algorithm | File to Edit | Function Name | Offline Summary JSON | Status |
| :--- | :--- | :--- | :--- | :--- |
| **ABC** (Artificial Bee Colony) | `abc.py` | `run_abc(...)` | `results/abc_summary.json` | Completed |
| **PSO** (Particle Swarm Opt.) | `pso.py` | `run_pso(...)` | `results/pso_summary.json` | Template ready |
| **ACO** (Ant Colony Opt.) | `aco.py` | `run_aco(...)` | `results/aco_summary.json` | Template ready |
| **FA** (Firefly Algorithm) | `fa.py` | `run_fa(...)` | `results/fa_summary.json` | Template ready |

Shared files (do **not** modify split seed or objective formula so comparisons stay fair):
- `core.py` — Data loader (`phishing.csv`, stratified 80/20 split with `random_state=42`), cached `FeatureSelectionEvaluator`, `extract_pareto_front`, and plugin discovery.
- `app.py` — 4-algorithm Streamlit dashboard (automatically detects your file once activated).

---

## 2. How to Plug Your Algorithm Into Streamlit (3 Steps)

1. Open your assigned template file (`pso.py`, `aco.py`, or `fa.py`).
2. Implement your function (`run_pso`, `run_aco`, or `run_fa`) using the shared `evaluator`:
   ```python
   # Inside your loop:
   eval_res = evaluator.evaluate(mask, alpha=eff_alpha, rng=rng)
   cost = eval_res["fitness"]          # minimization objective
   accuracy = eval_res["accuracy"]     # cached automatically on duplicate masks
   ```
   Call `progress_callback(iteration + 1, max_iter, best_fitness, best_accuracy, best_num_features)` at the end of each iteration if `progress_callback is not None`.
3. Flip the flag at the top of your file:
   ```python
   IS_IMPLEMENTED: bool = True
   ```
4. Refresh Streamlit (`R`) — your algorithm automatically unlocks in:
   - The **Sidebar** (with your algorithm-specific sliders already wired!)
   - **Tab 2: Live Swarm Studio**
   - **Tab 3: Pareto & Multi-Objective** (Live Sweep)
   - **Tab 4: Swarm Comparison** (Live Head-to-Head Run)

---

## 3. Required Return Dictionary Contract

Your function must return a dictionary containing these exact keys (checked automatically by `core.validate_algorithm_result`):

```python
{
    "algorithm": "PSO",                      # "PSO", "ACO", or "FA"
    "best_mask": [0, 1, ...],                # List[int] of length 30 (at least one 1)
    "selected_features": [...],              # evaluator.mask_to_feature_names(best_mask)
    "num_features": 12,                      # int
    "best_fitness": 0.0412,                  # float (lower is better)
    "accuracy": 0.9688,                      # float in [0, 1]
    "f1_score": 0.9710,                      # float in [0, 1]
    "precision": 0.9690,                     # float in [0, 1]
    "recall": 0.9730,                        # float in [0, 1]
    "convergence_curve": [0.08, 0.06, ...],  # List[float], length == max_iter
    "runtime_sec": 3.45,                     # float
    "evaluated_solutions": [                 # List[Dict] of unique evaluated subsets for Pareto front
        {
            "mask": [0, 1, ...],
            "num_features": 12,
            "accuracy": 0.9688,
            "f1_score": 0.9710,
            "precision": 0.9690,
            "recall": 0.9730,
            "fitness": 0.0412,
            "alpha": 0.90,
        }
    ],
    "alpha": 0.90,
    "seed": 42,
    "cache_stats": evaluator.cache_stats(),
}
```

---

## 4. Generating Your Offline 5-Seed Summary JSON & Figures (1 Command)

Once `IS_IMPLEMENTED = True` in your file, you do **not** need to write your own experiment runner. Just pass `--algo` to the shared benchmark script:

```bash
python run_abc_experiments.py --algo pso   # for PSO
python run_abc_experiments.py --algo aco   # for ACO
python run_abc_experiments.py --algo fa    # for Firefly Algorithm
```

This automatically evaluates your algorithm on the full 11,055-row `phishing.csv` across `seeds = [42, 43, 44, 45, 46]` and `alphas = [1.0, 0.99, 0.90, 0.80, 0.70]`, saving:
- `results/<algo>_baseline.csv`
- `results/<algo>_multiobjective.csv`
- `results/<algo>_summary.json`
- `figures/<algo>_convergence_curve.png`, `figures/<algo>_pareto_front.png`, and `figures/<algo>_feature_frequency.png`

Commit your `.py` file and `results/<algo>_summary.json` to GitHub — **Tab 3** and **Tab 4** in `app.py` automatically load and overlay your convergence curves, Pareto fronts, and comparison tables alongside ABC.

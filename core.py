"""
Shared evaluation core for JIE42903 Evolutionary Computing group project:
"Multi-Objective Swarm Intelligence Feature Selection for Lightweight Phishing Website Detection."

This module provides a standardized, deterministic pipeline shared across all
four swarm intelligence algorithms (PSO, ACO, ABC, and Firefly Algorithm):
  - UCI Phishing Websites dataset loading, validation, and stratified splitting
  - Configurable deterministic base classifiers (DecisionTree or KNN)
  - 30-bit binary mask validation (non-empty feature subset constraint)
  - Single-objective and multi-objective fitness evaluation with mask caching
  - All-features baseline benchmarking
  - Exact non-dominated Pareto front extraction (maximize Accuracy, minimize #Features)
  - Standardized JSON/CSV result persistence and teammate summary discovery
"""

from __future__ import annotations

import importlib.util
import json
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Project-wide Constants
# ---------------------------------------------------------------------------

DEFAULT_DATASET_PATH: str = "phishing.csv"
DEFAULT_RANDOM_STATE: int = 42
DEFAULT_TEST_SIZE: float = 0.20
DEFAULT_ALPHAS: List[float] = [1.0, 0.99, 0.90, 0.80, 0.70]
DEFAULT_SEEDS: List[int] = [42, 43, 44, 45, 46]

SUPPORTED_CLASSIFIERS: Dict[str, str] = {
    "decision_tree": "Decision Tree (CART, random_state=42)",
    "knn": "K-Nearest Neighbors (k=5)",
}

# Canonical 30 feature names from the UCI Phishing Websites Dataset (ID 327)
UCI_PHISHING_FEATURE_NAMES: List[str] = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report",
]

DOWNLOAD_INSTRUCTIONS: str = """
Dataset file '{filepath}' was not found.

How to obtain the UCI Phishing Websites Dataset (11,055 rows, 30 features + Result):
  Option 1 — Download directly via Python (`ucimlrepo`):
      pip install ucimlrepo
      python -c "from ucimlrepo import fetch_ucirepo; import pandas as pd; ds = fetch_ucirepo(id=327); df = pd.concat([ds.data.features, ds.data.targets], axis=1); df.to_csv('phishing.csv', index=False)"

  Option 2 — Manual download from UCI ML Repository:
      1. Visit https://archive.ics.uci.edu/dataset/327/phishing+websites
      2. Download and convert the ARFF dataset (or download the CSV mirror from Kaggle:
         "Phishing Websites Dataset" with 11,055 rows and 30 features + Result column).
      3. Save the CSV file as 'phishing.csv' in the project root directory.
""".strip()


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSplit:
    """Container for the stratified train/test split of the phishing dataset."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    target_name: str
    total_rows_original: int
    sample_size_used: int
    class_distribution: Dict[int, int]

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def n_train(self) -> int:
        return int(self.X_train.shape[0])

    @property
    def n_test(self) -> int:
        return int(self.X_test.shape[0])


# ---------------------------------------------------------------------------
# Dataset Loading & Splitting
# ---------------------------------------------------------------------------


def _parse_phishing_dataframe(
    df: pd.DataFrame,
    sample_size: Optional[int] = None,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> DatasetSplit:
    """Validate, clean, optionally subsample, and stratify-split a phishing DataFrame."""
    if df.empty or df.shape[1] < 2:
        raise ValueError(
            f"Invalid dataset shape {df.shape}. Expected at least 2 columns (features + target)."
        )

    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    # Automatically treat the last column as the binary target.
    target_name = df.columns[-1]
    feature_df = df.iloc[:, :-1]
    target_series = df.iloc[:, -1]

    # Handle Kaggle CSV variants that include a leading row-index column (e.g., 'index' or 'id').
    if feature_df.shape[1] == 31:
        first_col_norm = feature_df.columns[0].strip().lower()
        if first_col_norm in {"index", "id", "unnamed: 0"}:
            feature_df = feature_df.iloc[:, 1:]

    # Ensure numeric data with no missing entries.
    if feature_df.isna().any().any() or target_series.isna().any():
        raise ValueError(
            "Dataset contains missing (NaN) values. Please clean the CSV before running."
        )

    X = feature_df.to_numpy(dtype=np.int16)
    y_raw = target_series.to_numpy()

    unique_targets = set(np.unique(y_raw).tolist())
    if unique_targets == {-1, 1}:
        # Standard UCI encoding: -1 -> 0, 1 -> 1
        y = np.where(y_raw == -1, 0, 1).astype(np.int8)
    elif unique_targets == {0, 1}:
        y = y_raw.astype(np.int8)
    else:
        raise ValueError(
            f"Unexpected target labels in column '{target_name}': {sorted(unique_targets)}. "
            "Expected binary values {-1, 1} (UCI standard) or {0, 1}."
        )

    total_rows_original = int(len(y))

    # Optional stratified subsampling for rapid Streamlit demos.
    if sample_size is not None:
        if sample_size < 20:
            raise ValueError(f"sample_size must be >= 20 (got {sample_size}).")
        if sample_size < total_rows_original:
            X, _, y, _ = train_test_split(
                X,
                y,
                train_size=sample_size,
                stratify=y,
                random_state=random_state,
            )

    # Stratified 80/20 train/test split with fixed random_state=42.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    unique_vals, counts = np.unique(y, return_counts=True)
    class_distribution = {int(k): int(v) for k, v in zip(unique_vals, counts)}

    return DatasetSplit(
        X_train=np.ascontiguousarray(X_train),
        X_test=np.ascontiguousarray(X_test),
        y_train=np.ascontiguousarray(y_train),
        y_test=np.ascontiguousarray(y_test),
        feature_names=list(feature_df.columns),
        target_name=target_name,
        total_rows_original=total_rows_original,
        sample_size_used=int(len(y)),
        class_distribution=class_distribution,
    )


def load_phishing_dataset(
    filepath: Union[str, Path] = DEFAULT_DATASET_PATH,
    sample_size: Optional[int] = None,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> DatasetSplit:
    """
    Load the UCI Phishing Websites dataset from a local CSV file.

    Parameters
    ----------
    filepath : str or Path
        Path to `phishing.csv`.
    sample_size : int or None, optional
        If provided and smaller than the full dataset (11,055 rows), performs
        stratified subsampling (e.g., `sample_size=2000` for fast Streamlit demos,
        `sample_size=None` for full Lab Report experiments).
    test_size : float, default=0.20
        Fraction of samples reserved for testing (stratified 80/20 split).
    random_state : int, default=42
        Random seed ensuring reproducible splits across all group algorithms.

    Returns
    -------
    DatasetSplit
        Stratified train/test arrays and dataset metadata.
    """
    csv_path = Path(filepath)
    if not csv_path.is_file():
        raise FileNotFoundError(DOWNLOAD_INSTRUCTIONS.format(filepath=csv_path))

    df = pd.read_csv(csv_path)
    return _parse_phishing_dataframe(
        df=df,
        sample_size=sample_size,
        test_size=test_size,
        random_state=random_state,
    )


def load_phishing_from_dataframe(
    df: pd.DataFrame,
    sample_size: Optional[int] = None,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> DatasetSplit:
    """Build a DatasetSplit from an already-loaded DataFrame (e.g., Streamlit upload)."""
    return _parse_phishing_dataframe(
        df=df,
        sample_size=sample_size,
        test_size=test_size,
        random_state=random_state,
    )


# ---------------------------------------------------------------------------
# Classifier Factory, Constraints & Objective Functions
# ---------------------------------------------------------------------------


def build_classifier(
    classifier_name: str = "decision_tree",
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Union[DecisionTreeClassifier, KNeighborsClassifier]:
    """Instantiate a fast, deterministic base classifier for wrapper evaluation."""
    key = classifier_name.strip().lower()
    if key in {"decision_tree", "dt", "decisiontree", "decisiontreeclassifier"}:
        return DecisionTreeClassifier(random_state=random_state)
    if key in {"knn", "kneighbors", "kneighborsclassifier"}:
        return KNeighborsClassifier(n_neighbors=5)
    raise ValueError(
        f"Unsupported classifier '{classifier_name}'. "
        f"Choose from: {list(SUPPORTED_CLASSIFIERS.keys())}."
    )


def enforce_min_features(
    mask: Union[np.ndarray, Sequence[int]],
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Enforce the binary feature-selection constraint: at least 1 feature must be selected.

    If `mask` is all zeros, flips 1 randomly chosen bit to 1.
    """
    binary_mask = (np.asarray(mask) > 0).astype(np.int8).ravel()
    if binary_mask.size == 0:
        raise ValueError("Feature mask cannot be empty.")
    if int(binary_mask.sum()) == 0:
        generator = rng if rng is not None else np.random.default_rng()
        flip_idx = int(generator.integers(0, binary_mask.size))
        binary_mask[flip_idx] = 1
    return binary_mask


def compute_objective(
    accuracy: float,
    num_selected: int,
    total_features: int,
    alpha: float = 1.0,
) -> float:
    """
    Compute the unified minimization objective for single- and multi-objective FS.

    - Baseline single-objective (`alpha = 1.0`):
        f_base(x) = 1 - Accuracy(x)
    - Extended multi-objective (`0 <= alpha <= 1`):
        f_ext(x) = alpha * (1 - Accuracy(x)) + (1 - alpha) * (num_selected / total_features)
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
    if total_features <= 0:
        raise ValueError(f"total_features must be > 0, got {total_features}.")

    error_rate = 1.0 - float(accuracy)
    feature_ratio = float(num_selected) / float(total_features)
    return float(alpha * error_rate + (1.0 - alpha) * feature_ratio)


def _compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute binary accuracy, precision, recall, and F1-score quickly via NumPy."""
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
    }


# ---------------------------------------------------------------------------
# Cached Fitness Evaluator
# ---------------------------------------------------------------------------


class FeatureSelectionEvaluator:
    """
    Shared fitness evaluator with O(1) duplicate-mask caching.

    All four swarm algorithms (PSO, ACO, ABC, FA) should evaluate candidate
    binary feature masks through this class to guarantee identical splits,
    classifier settings, objective formulas, and fair runtime benchmarking.
    """

    def __init__(
        self,
        data: DatasetSplit,
        classifier_name: str = "decision_tree",
        alpha: float = 1.0,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")

        # Validate classifier name eagerly.
        build_classifier(classifier_name, random_state=random_state)

        self.data = data
        self.classifier_name = classifier_name.strip().lower()
        self.alpha = float(alpha)
        self.random_state = int(random_state)
        self.n_features = data.n_features
        self.feature_names = list(data.feature_names)

        # Cache stores deterministic classifier metrics keyed by binary mask bytes.
        self._metric_cache: Dict[bytes, Dict[str, float]] = {}
        self.total_evaluations: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def clone(self, alpha: Optional[float] = None, share_cache: bool = False) -> "FeatureSelectionEvaluator":
        """Create a new evaluator (optionally with a new alpha and fresh cache)."""
        new_eval = FeatureSelectionEvaluator(
            data=self.data,
            classifier_name=self.classifier_name,
            alpha=self.alpha if alpha is None else float(alpha),
            random_state=self.random_state,
        )
        if share_cache:
            new_eval._metric_cache = self._metric_cache
        return new_eval

    def reset_cache(self) -> None:
        """Clear cached mask evaluations and reset evaluation counters."""
        self._metric_cache.clear()
        self.total_evaluations = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def mask_to_feature_names(self, mask: Union[np.ndarray, Sequence[int]]) -> List[str]:
        """Convert a binary feature mask to the list of selected feature names."""
        arr = np.asarray(mask, dtype=np.int8).ravel()
        return [name for name, bit in zip(self.feature_names, arr) if bit == 1]

    def evaluate(
        self,
        mask: Union[np.ndarray, Sequence[int]],
        alpha: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a 30-bit binary feature mask and return metrics + scalar fitness.

        Duplicate binary masks are served directly from cache without re-fitting
        the base classifier.
        """
        valid_mask = enforce_min_features(mask, rng=rng)
        if valid_mask.size != self.n_features:
            raise ValueError(
                f"Expected mask of length {self.n_features}, got {valid_mask.size}."
            )

        eff_alpha = self.alpha if alpha is None else float(alpha)
        mask_key = valid_mask.tobytes()
        self.total_evaluations += 1

        cached = self._metric_cache.get(mask_key)
        if cached is not None:
            self.cache_hits += 1
            metrics = cached
        else:
            self.cache_misses += 1
            col_indices = np.flatnonzero(valid_mask)
            clf = build_classifier(self.classifier_name, random_state=self.random_state)
            clf.fit(self.data.X_train[:, col_indices], self.data.y_train)
            y_pred = clf.predict(self.data.X_test[:, col_indices])
            metrics = _compute_binary_metrics(self.data.y_test, y_pred)
            metrics["num_features"] = int(col_indices.size)
            self._metric_cache[mask_key] = metrics

        num_features = int(metrics["num_features"])
        fitness = compute_objective(
            accuracy=metrics["accuracy"],
            num_selected=num_features,
            total_features=self.n_features,
            alpha=eff_alpha,
        )

        return {
            "mask": valid_mask,
            "num_features": num_features,
            "fitness": fitness,
            "accuracy": metrics["accuracy"],
            "f1_score": metrics["f1_score"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "alpha": eff_alpha,
        }

    def evaluate_all_features(self, alpha: Optional[float] = None) -> Dict[str, Any]:
        """Benchmark the No-Feature-Selection baseline using all 30 features."""
        eff_alpha = self.alpha if alpha is None else float(alpha)
        all_ones = np.ones(self.n_features, dtype=np.int8)

        start = time.perf_counter()
        clf = build_classifier(self.classifier_name, random_state=self.random_state)
        clf.fit(self.data.X_train, self.data.y_train)
        y_pred = clf.predict(self.data.X_test)
        runtime_sec = time.perf_counter() - start

        # Verify against scikit-learn metrics for the official baseline benchmark.
        accuracy = float(accuracy_score(self.data.y_test, y_pred))
        f1 = float(f1_score(self.data.y_test, y_pred, zero_division=0))
        precision = float(precision_score(self.data.y_test, y_pred, zero_division=0))
        recall = float(recall_score(self.data.y_test, y_pred, zero_division=0))
        fitness = compute_objective(
            accuracy=accuracy,
            num_selected=self.n_features,
            total_features=self.n_features,
            alpha=eff_alpha,
        )

        return {
            "algorithm": "All Features (No FS)",
            "best_mask": all_ones.tolist(),
            "selected_features": list(self.feature_names),
            "num_features": self.n_features,
            "best_fitness": fitness,
            "accuracy": accuracy,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "runtime_sec": float(runtime_sec),
            "alpha": eff_alpha,
        }

    def cache_stats(self) -> Dict[str, Any]:
        """Return cache utilization statistics for computational efficiency reporting."""
        hit_rate = (
            self.cache_hits / self.total_evaluations
            if self.total_evaluations > 0
            else 0.0
        )
        return {
            "total_evaluations": self.total_evaluations,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "unique_masks_cached": len(self._metric_cache),
            "hit_rate": float(hit_rate),
        }


# ---------------------------------------------------------------------------
# Pareto Front Extractor
# ---------------------------------------------------------------------------


def extract_pareto_front(
    solutions: Sequence[Dict[str, Any]],
    deduplicate_objectives: bool = True,
) -> List[Dict[str, Any]]:
    """
    Extract non-dominated Pareto-optimal solutions for lightweight phishing detection.

    Bi-objective formulation:
      - Objective 1: Maximize `accuracy`
      - Objective 2: Minimize `num_features`

    Solution A dominates Solution B iff:
      A.accuracy >= B.accuracy AND A.num_features <= B.num_features
      with at least one strict inequality.

    Parameters
    ----------
    solutions : Sequence[Dict[str, Any]]
        Evaluated solution dictionaries containing at least `accuracy` and `num_features`.
    deduplicate_objectives : bool, default=True
        If True, keeps a single highest-F1 representative when multiple distinct
        feature masks tie on identical `(num_features, accuracy)`.

    Returns
    -------
    List[Dict[str, Any]]
        Pareto-optimal solutions sorted by `num_features` ascending (and strictly
        increasing `accuracy`).
    """
    valid_solutions: List[Dict[str, Any]] = [
        dict(sol)
        for sol in solutions
        if "accuracy" in sol and "num_features" in sol
    ]
    if not valid_solutions:
        return []

    # Sort by num_features ASC, accuracy DESC, f1_score DESC.
    valid_solutions.sort(
        key=lambda s: (
            int(s["num_features"]),
            -float(s["accuracy"]),
            -float(s.get("f1_score", 0.0)),
        )
    )

    pareto_front: List[Dict[str, Any]] = []
    best_acc_so_far: float = -1.0
    eps = 1e-12

    idx = 0
    n = len(valid_solutions)
    while idx < n:
        curr_k = int(valid_solutions[idx]["num_features"])
        # Gather all solutions sharing this feature count `curr_k`.
        group_end = idx + 1
        while group_end < n and int(valid_solutions[group_end]["num_features"]) == curr_k:
            group_end += 1

        group = valid_solutions[idx:group_end]
        max_acc_for_k = float(group[0]["accuracy"])

        # Only non-dominated if strictly better accuracy than every smaller subset size.
        if max_acc_for_k > best_acc_so_far + eps:
            best_acc_so_far = max_acc_for_k
            if deduplicate_objectives:
                pareto_front.append(group[0])
            else:
                seen_masks = set()
                for cand in group:
                    if float(cand["accuracy"]) >= max_acc_for_k - eps:
                        mask_key = tuple(cand["mask"]) if "mask" in cand else id(cand)
                        if mask_key not in seen_masks:
                            seen_masks.add(mask_key)
                            pareto_front.append(cand)

        idx = group_end

    return pareto_front


# ---------------------------------------------------------------------------
# Local Module Loader (avoids Python stdlib `abc` shadowing)
# ---------------------------------------------------------------------------


def load_local_module(filepath: Union[str, Path], alias: str) -> ModuleType:
    """
    Dynamically load a local Python file under a custom module alias.

    Important for `abc.py`: Python's standard library already reserves the name
    `abc` (Abstract Base Classes) in `sys.modules` during interpreter startup.
    Loading `./abc.py` via `importlib.util.spec_from_file_location` avoids
    colliding with stdlib `abc` while keeping the required filename `abc.py`.
    """
    module_path = Path(filepath).resolve()
    if not module_path.is_file():
        raise FileNotFoundError(f"Local module file not found: {module_path}")

    spec = importlib.util.spec_from_file_location(alias, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {module_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_abc_module(project_dir: Optional[Union[str, Path]] = None) -> ModuleType:
    """Safely load the project's `abc.py` module without colliding with stdlib `abc`."""
    base_dir = Path(project_dir) if project_dir is not None else Path(__file__).resolve().parent
    return load_local_module(base_dir / "abc.py", alias="babc_algorithm")


# ---------------------------------------------------------------------------
# 4-Algorithm Group Plugin Registry & Result Validator (ABC / PSO / ACO / FA)
# ---------------------------------------------------------------------------

REQUIRED_RESULT_KEYS: Tuple[str, ...] = (
    "best_mask",
    "selected_features",
    "num_features",
    "best_fitness",
    "accuracy",
    "f1_score",
    "precision",
    "recall",
    "convergence_curve",
    "runtime_sec",
    "evaluated_solutions",
)


@dataclass
class AlgorithmPlugin:
    """Metadata and callable entry point for a group member's swarm algorithm."""

    code: str
    full_name: str
    filename: str
    function_name: str
    summary_file: str
    mechanism_summary: str
    accent_color: str
    is_implemented: bool = False
    runner: Optional[Any] = None
    load_error: Optional[str] = None


ALGORITHM_SPECS: List[Dict[str, str]] = [
    {
        "code": "ABC",
        "full_name": "Artificial Bee Colony",
        "filename": "abc.py",
        "function_name": "run_abc",
        "alias": "babc_algorithm",
        "summary_file": "abc_summary.json",
        "mechanism_summary": "Employed, Onlooker (roulette-wheel nectar quality), and Scout abandonment phases with Sigmoid binarization.",
        "accent_color": "#2563EB",
    },
    {
        "code": "PSO",
        "full_name": "Particle Swarm Optimization",
        "filename": "pso.py",
        "function_name": "run_pso",
        "alias": "bpso_algorithm",
        "summary_file": "pso_summary.json",
        "mechanism_summary": "Velocity-driven particle flight guided by personal best (pBest) and global best (gBest) with Sigmoid transfer.",
        "accent_color": "#0D9488",
    },
    {
        "code": "ACO",
        "full_name": "Ant Colony Optimization",
        "filename": "aco.py",
        "function_name": "run_aco",
        "alias": "baco_algorithm",
        "summary_file": "aco_summary.json",
        "mechanism_summary": "Probabilistic subset construction using pheromone trails, heuristic desirability, and evaporation updates.",
        "accent_color": "#7C3AED",
    },
    {
        "code": "FA",
        "full_name": "Firefly Algorithm",
        "filename": "fa.py",
        "function_name": "run_fa",
        "alias": "bfa_algorithm",
        "summary_file": "fa_summary.json",
        "mechanism_summary": "Brightness-proportional pairwise attraction with light absorption decay and stochastic movement.",
        "accent_color": "#D97706",
    },
]


def discover_algorithm_plugins(
    project_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, AlgorithmPlugin]:
    """
    Discover all four group algorithm modules (`abc.py`, `pso.py`, `aco.py`, `fa.py`).

    Teammates only need to implement their function (`run_pso`, `run_aco`, or `run_fa`)
    and set `IS_IMPLEMENTED = True` in their file; the Streamlit dashboard detects and
    activates it automatically without modifying `app.py`.
    """
    base_dir = Path(project_dir) if project_dir is not None else Path(__file__).resolve().parent
    plugins: Dict[str, AlgorithmPlugin] = {}

    for spec in ALGORITHM_SPECS:
        code = spec["code"]
        plugin = AlgorithmPlugin(
            code=code,
            full_name=spec["full_name"],
            filename=spec["filename"],
            function_name=spec["function_name"],
            summary_file=spec["summary_file"],
            mechanism_summary=spec["mechanism_summary"],
            accent_color=spec["accent_color"],
        )
        file_path = base_dir / spec["filename"]
        if file_path.is_file():
            try:
                mod = load_local_module(file_path, alias=spec["alias"])
                runner = getattr(mod, spec["function_name"], None)
                implemented_flag = bool(getattr(mod, "IS_IMPLEMENTED", False))
                if callable(runner) and implemented_flag:
                    plugin.runner = runner
                    plugin.is_implemented = True
                elif callable(runner):
                    plugin.runner = runner
                    plugin.is_implemented = False
                else:
                    plugin.load_error = (
                        f"Missing callable `{spec['function_name']}(...)` in `{spec['filename']}`."
                    )
            except Exception as exc:
                plugin.load_error = f"Error loading `{spec['filename']}`: {exc}"
        else:
            plugin.load_error = f"File `{spec['filename']}` not found."

        plugins[code] = plugin

    return plugins


def validate_algorithm_result(
    result: Dict[str, Any],
    expected_n_features: int = 30,
) -> Dict[str, Any]:
    """
    Validate and normalize the standardized dictionary returned by any swarm runner.

    Raises a clear ValueError if a teammate's implementation omits required fields
    so integration issues are caught immediately in the UI.
    """
    if not isinstance(result, dict):
        raise ValueError(f"Algorithm runner must return a dict, got {type(result).__name__}.")

    missing = [k for k in REQUIRED_RESULT_KEYS if k not in result]
    if missing:
        raise ValueError(
            f"Algorithm result is missing required keys: {missing}. "
            f"Expected keys: {list(REQUIRED_RESULT_KEYS)}."
        )

    mask = [int(b) for b in result["best_mask"]]
    if len(mask) != expected_n_features:
        raise ValueError(
            f"Expected `best_mask` of length {expected_n_features}, got {len(mask)}."
        )
    if sum(mask) < 1:
        raise ValueError("`best_mask` violates constraint: at least 1 feature must be selected.")

    normalized = dict(result)
    normalized["best_mask"] = mask
    normalized["num_features"] = int(normalized["num_features"])
    normalized["best_fitness"] = float(normalized["best_fitness"])
    normalized["accuracy"] = float(normalized["accuracy"])
    normalized["f1_score"] = float(normalized["f1_score"])
    normalized["precision"] = float(normalized["precision"])
    normalized["recall"] = float(normalized["recall"])
    normalized["runtime_sec"] = float(normalized["runtime_sec"])
    normalized["convergence_curve"] = [float(v) for v in normalized["convergence_curve"]]
    return normalized


# ---------------------------------------------------------------------------
# JSON / CSV Persistence & Teammate Integration
# ---------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and Paths to native JSON-serializable types."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def save_json(data: Any, filepath: Union[str, Path]) -> Path:
    """Save a dictionary or list to formatted UTF-8 JSON (creating parent folders)."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=_json_default)
    return out_path


def load_json(filepath: Union[str, Path]) -> Any:
    """Load a UTF-8 JSON file."""
    with Path(filepath).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_csv(
    records: Union[pd.DataFrame, Sequence[Dict[str, Any]]],
    filepath: Union[str, Path],
) -> Path:
    """Save a DataFrame or list of dictionaries to CSV (creating parent folders)."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    df.to_csv(out_path, index=False)
    return out_path


def load_algorithm_summaries(results_dir: Union[str, Path] = "results") -> List[Dict[str, Any]]:
    """
    Discover and load all teammate algorithm summary files (`results/*_summary.json`).

    Teammates implementing PSO, ACO, or Firefly Algorithm can save their summary
    to `results/pso_summary.json`, `results/aco_summary.json`, or
    `results/fa_summary.json` using the shared schema, and the Streamlit dashboard
    will automatically include them in the Algorithm Comparison tab.
    """
    res_path = Path(results_dir)
    if not res_path.is_dir():
        return []

    summaries: List[Dict[str, Any]] = []
    for json_file in sorted(res_path.glob("*_summary.json")):
        try:
            payload = load_json(json_file)
            if isinstance(payload, dict) and "algorithm" in payload:
                payload["_source_file"] = json_file.name
                summaries.append(payload)
        except (OSError, json.JSONDecodeError):
            continue
    return summaries


def build_teammate_schema_example() -> Dict[str, Any]:
    """Return a minimal reference schema for teammates exporting `results/<algo>_summary.json`."""
    return {
        "algorithm": "PSO",
        "full_name": "Binary Particle Swarm Optimization",
        "config": {
            "classifier": "decision_tree",
            "population_size": 30,
            "max_iter": 50,
            "sample_size": None,
            "seeds": [42, 43, 44, 45, 46],
            "alphas": [1.0, 0.99, 0.90, 0.80, 0.70],
            "total_features": 30,
        },
        "all_features_baseline": {
            "accuracy": 0.96,
            "f1_score": 0.96,
            "precision": 0.96,
            "recall": 0.96,
            "num_features": 30,
            "runtime_sec": 0.05,
        },
        "baseline_summary": {
            "accuracy_mean": 0.965,
            "accuracy_std": 0.002,
            "f1_score_mean": 0.968,
            "f1_score_std": 0.002,
            "precision_mean": 0.967,
            "precision_std": 0.003,
            "recall_mean": 0.969,
            "recall_std": 0.002,
            "num_features_mean": 14.2,
            "num_features_std": 1.5,
            "best_fitness_mean": 0.035,
            "best_fitness_std": 0.002,
            "runtime_sec_mean": 5.4,
            "runtime_sec_std": 0.3,
            "mean_convergence_curve": [0.05, 0.04, 0.035],
            "std_convergence_curve": [0.004, 0.003, 0.002],
        },
        "multiobjective_summary": [
            {
                "alpha": 0.90,
                "accuracy_mean": 0.958,
                "accuracy_std": 0.003,
                "f1_score_mean": 0.961,
                "f1_score_std": 0.003,
                "num_features_mean": 8.4,
                "num_features_std": 0.9,
                "feature_reduction_pct_mean": 72.0,
                "best_fitness_mean": 0.065,
                "best_fitness_std": 0.002,
                "runtime_sec_mean": 5.1,
                "runtime_sec_std": 0.2,
            }
        ],
        "pareto_front": [
            {
                "num_features": 5,
                "accuracy": 0.941,
                "f1_score": 0.946,
                "precision": 0.940,
                "recall": 0.952,
                "selected_features": ["SSLfinal_State", "URL_of_Anchor"],
            }
        ],
    }

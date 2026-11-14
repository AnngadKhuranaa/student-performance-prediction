"""Stage 5: Random Forest baseline and hyperparameter tuning (training split only).

Pipeline: preprocessor -> SelectKBest(mutual information) -> RandomForestClassifier.
All three steps live inside the pipeline, so during cross-validation each fold
fits scaling, encoding and feature selection on its own training rows only.

Run from the project root:
    python -m src.random_forest
"""

import json
from functools import partial

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src import config
from src.data import load_split
from src.feature_selection import CV_RESULTS_PATH as STAGE4_RESULTS_PATH
from src.feature_selection import RF_SEEDS
from src.preprocessing import build_preprocessor

USE_PERIOD_GRADES = False  # Scenario A
SCORING = "f1_macro"

BASELINE_PARAMS = {
    "select__k": 25,
    "model__n_estimators": 300,
    "model__max_depth": None,
    "model__min_samples_leaf": 1,
}
PARAM_GRID = {
    "select__k": [25, "all"],
    "model__n_estimators": [300, 500],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_leaf": [1, 3, 5],
}

CV_RESULTS_PATH = config.METRICS_DIR / "random_forest_cv_results.csv"
BEST_PARAMS_PATH = config.METRICS_DIR / "random_forest_best_params.json"
SUMMARY_PATH = config.METRICS_DIR / "random_forest_summary.json"


def mutual_info_scores(X, y, n_numeric):
    """Score function for SelectKBest: mutual information with a discrete mask.

    The preprocessor puts the scaled numeric columns first and the one-hot columns
    after them. The mask is built from X.shape[1] on every call, so it stays
    correct even if a fold produces a different number of one-hot columns.
    """
    if not 0 <= n_numeric <= X.shape[1]:
        raise ValueError(f"n_numeric={n_numeric} does not fit X with {X.shape[1]} columns.")
    discrete = np.zeros(X.shape[1], dtype=bool)
    discrete[n_numeric:] = True  # one-hot columns are discrete
    return mutual_info_classif(X, y, discrete_features=discrete, random_state=config.RANDOM_STATE)


def build_rf_pipeline(use_period_grades=USE_PERIOD_GRADES, seed=config.RANDOM_STATE):
    """Unfitted pipeline: preprocessor -> MI feature selection -> Random Forest."""
    numeric_features, _ = config.feature_columns(use_period_grades)
    score_func = partial(mutual_info_scores, n_numeric=len(numeric_features))
    return Pipeline([
        ("pre", build_preprocessor(use_period_grades)),
        ("select", SelectKBest(score_func=score_func, k="all")),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1)),
    ])


def make_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)


def cv_macro_f1(X, y, params, seed=config.RANDOM_STATE):
    """Fold macro-F1 scores of one configuration with the standard 5-fold CV."""
    pipeline = build_rf_pipeline(seed=seed).set_params(**params)
    return cross_validate(pipeline, X, y, cv=make_cv(), scoring=SCORING, n_jobs=-1)["test_score"]


def run_grid_search(X, y):
    search = GridSearchCV(build_rf_pipeline(), PARAM_GRID, scoring=SCORING, cv=make_cv(),
                          n_jobs=-1, return_train_score=True, error_score="raise")
    return search.fit(X, y)


def stage4_consistency_check(X, y):
    """Re-run Stage 4's k=25 and k='all' configurations through this pipeline.

    Stage 4 averaged each fold over RF_SEEDS; GridSearchCV uses only seed 42.
    Both versions are reported so the comparison is like-for-like.
    """
    if not STAGE4_RESULTS_PATH.exists():
        raise FileNotFoundError(f"{STAGE4_RESULTS_PATH} not found. Run `python -m src.feature_selection` first.")
    stage4 = pd.read_csv(STAGE4_RESULTS_PATH).set_index("k")

    rows = {}
    for k in (25, "all"):
        params = {**BASELINE_PARAMS, "select__k": k}
        seed42 = cv_macro_f1(X, y, params)
        seed_avg = np.mean([cv_macro_f1(X, y, params, seed=s) for s in RF_SEEDS], axis=0)
        rows[str(k)] = {
            "stage4_mean_5_seed_avg": float(stage4.loc[str(k), "mean_macro_f1"]),
            "pipeline_mean_5_seed_avg": float(seed_avg.mean()),
            "pipeline_mean_seed_42_only": float(seed42.mean()),
            "abs_diff_5_seed_avg": float(abs(seed_avg.mean() - stage4.loc[str(k), "mean_macro_f1"])),
        }
    return rows


def summarise(baseline_scores, search, consistency):
    best = search.best_index_
    cv = search.cv_results_
    best_mean, best_std = float(cv["mean_test_score"][best]), float(cv["std_test_score"][best])
    return {
        "scenario": config.scenario_name(USE_PERIOD_GRADES),
        "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42), training split only",
        "scoring": "macro-F1",
        "test_set_used": False,
        "baseline": {
            "params": BASELINE_PARAMS,
            "mean_cv_macro_f1": float(baseline_scores.mean()),
            "std_cv_macro_f1": float(baseline_scores.std()),
            "fold_scores": [float(s) for s in baseline_scores],
        },
        "best": {
            "params": search.best_params_,
            "mean_cv_macro_f1": best_mean,
            "std_cv_macro_f1": best_std,
            "mean_train_macro_f1": float(cv["mean_train_score"][best]),
        },
        "improvement_best_minus_baseline": best_mean - float(baseline_scores.mean()),
        "n_candidates": len(cv["params"]),
        "stage4_consistency_check": consistency,
    }


def results_table(search):
    """Full cv_results_ as a DataFrame, sorted by mean validation macro-F1 (descending)."""
    results = pd.DataFrame(search.cv_results_).drop(columns="params")
    return results.sort_values(["mean_test_score", "rank_test_score"], ascending=[False, True])


def main():
    X_train, _, y_train, _ = load_split(USE_PERIOD_GRADES)  # test split discarded unused
    print(f"Scenario {config.scenario_name(USE_PERIOD_GRADES)} training split: {X_train.shape}")

    baseline_scores = cv_macro_f1(X_train, y_train, BASELINE_PARAMS)
    print(f"Baseline {BASELINE_PARAMS}\n  macro-F1 = {baseline_scores.mean():.4f} ± {baseline_scores.std():.4f}")

    n_candidates = int(np.prod([len(v) for v in PARAM_GRID.values()]))
    print(f"Grid search: {n_candidates} candidates x 5 folds = {n_candidates * 5} fits ...")
    search = run_grid_search(X_train, y_train)

    consistency = stage4_consistency_check(X_train, y_train)
    summary = summarise(baseline_scores, search, consistency)

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    results_table(search).to_csv(CV_RESULTS_PATH, index=False)
    BEST_PARAMS_PATH.write_text(json.dumps({
        "best_params": search.best_params_,
        "best_mean_cv_macro_f1": summary["best"]["mean_cv_macro_f1"],
        "best_std_cv_macro_f1": summary["best"]["std_cv_macro_f1"],
    }, indent=2))
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    top = results_table(search).head(8)
    print("\nTop 8 candidates (mean ± std validation macro-F1, mean train macro-F1):")
    for _, row in top.iterrows():
        print(f"  k={row['param_select__k']!s:<4} n_est={row['param_model__n_estimators']:<4} "
              f"depth={row['param_model__max_depth']!s:<5} leaf={row['param_model__min_samples_leaf']}  "
              f"{row['mean_test_score']:.4f} ± {row['std_test_score']:.4f}  (train {row['mean_train_score']:.3f})")
    print(f"\nBest params: {search.best_params_}")
    print(f"Best CV macro-F1: {summary['best']['mean_cv_macro_f1']:.4f} ± {summary['best']['std_cv_macro_f1']:.4f}")
    print(f"Improvement over baseline: {summary['improvement_best_minus_baseline']:+.4f}")
    print("\nStage 4 consistency check:")
    for k, row in consistency.items():
        print(f"  k={k}: Stage 4 {row['stage4_mean_5_seed_avg']:.4f} | pipeline 5-seed avg "
              f"{row['pipeline_mean_5_seed_avg']:.4f} | pipeline seed 42 {row['pipeline_mean_seed_42_only']:.4f}")
    for path in (CV_RESULTS_PATH, BEST_PARAMS_PATH, SUMMARY_PATH):
        print("Saved:", path.relative_to(config.PROJECT_ROOT))


if __name__ == "__main__":
    main()

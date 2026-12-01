"""Stages 4 and 5: mutual-information feature selection, then the Random Forest
baseline and hyperparameter tuning. Uses the Scenario A TRAINING split only.

Run from the project root:
    python -m src.random_forest

IMPORTANT: the saved model models/random_forest.joblib stores a reference to
`src.random_forest.mutual_info_scores`. Do not rename this file or that function,
otherwise the saved model can no longer be loaded.
"""

import json
from functools import partial

import matplotlib

matplotlib.use("Agg")  # write figures to files, no window needed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src import config
from src.data import build_preprocessor, load_split

N_FOLDS = 5
N_NUMERIC = len(config.NUMERIC_FEATURES)  # 13: the scaled numeric columns come first in the preprocessor output

# Stage 4 settings
K_GRID = [10, 15, 20, 25, 30, 35, "all"]
# A Random Forest's score changes slightly with its random seed (about 0.01-0.02 macro-F1
# here), which is as large as the differences between k values. Each fold score is
# therefore averaged over five seeds so the choice of k is not down to luck.
RF_SEEDS = [42, 43, 44, 45, 46]

# Stage 5 settings
BASELINE_PARAMS = {"select__k": 25, "model__n_estimators": 300, "model__max_depth": None, "model__min_samples_leaf": 1}
PARAM_GRID = {
    "select__k": [25, "all"],
    "model__n_estimators": [300, 500],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_leaf": [1, 3, 5],
}

FS_RESULTS_PATH = config.METRICS_DIR / "feature_selection_cv_results.csv"
FS_FREQUENCY_PATH = config.METRICS_DIR / "feature_selection_raw_frequency.csv"
FS_PLOT_PATH = config.FIGURES_DIR / "09_feature_selection_macro_f1_vs_k.png"
RF_CV_RESULTS_PATH = config.METRICS_DIR / "random_forest_cv_results.csv"
RF_BEST_PARAMS_PATH = config.METRICS_DIR / "random_forest_best_params.json"
RF_SUMMARY_PATH = config.METRICS_DIR / "random_forest_summary.json"


def make_cv():
    """The 5 stratified folds used by every cross-validation in the project (RF and DNN)."""
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def mutual_info_scores(X, y, n_numeric):
    """Mutual information between each preprocessed column and the class.

    The first n_numeric columns are scaled numbers (continuous); the rest are
    one-hot 0/1 columns, so they are marked as discrete.
    """
    discrete = np.zeros(X.shape[1], dtype=bool)
    discrete[n_numeric:] = True
    return mutual_info_classif(X, y, discrete_features=discrete, random_state=config.RANDOM_STATE)


# ---------------------------------------------------------------------------
# Stage 4: how many features should we keep?
# ---------------------------------------------------------------------------
def k_to_int(k, n_features):
    return n_features if k == "all" else k


def raw_feature_of_each_column(preprocessor):
    """Name of the original column that each of the 43 preprocessed columns came from."""
    owners = list(config.NUMERIC_FEATURES)
    encoder = preprocessor.named_transformers_["cat"]
    for column, categories in zip(config.CATEGORICAL_FEATURES, encoder.categories_):
        n_columns = 1 if len(categories) == 2 else len(categories)  # drop="if_binary"
        owners += [column] * n_columns
    return np.array(owners)


def feature_selection_cv(X_train, y_train):
    """In every fold: fit the preprocessor and rank features by MI on the fold's training
    rows only, then score a baseline Random Forest on the top-k features."""
    fold_scores = {k: [] for k in K_GRID}
    selected_columns = {k: [] for k in K_GRID}

    for fold, (train_idx, val_idx) in enumerate(make_cv().split(X_train, y_train), start=1):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        preprocessor = build_preprocessor()
        X_tr_t = preprocessor.fit_transform(X_tr)  # fitted on this fold's training rows only
        X_val_t = preprocessor.transform(X_val)
        n_features = X_tr_t.shape[1]

        mi = mutual_info_scores(X_tr_t, y_tr, N_NUMERIC)
        ranking = np.argsort(-mi, kind="stable")  # highest MI first

        for k in K_GRID:
            # Keep the original column order so k="all" equals a plain preprocessor + RF.
            top = np.sort(ranking[:k_to_int(k, n_features)])
            seed_scores = []
            for seed in RF_SEEDS:
                model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
                model.fit(X_tr_t[:, top], y_tr)
                seed_scores.append(f1_score(y_val, model.predict(X_val_t[:, top]), average="macro"))
            fold_scores[k].append(np.mean(seed_scores))
            selected_columns[k].append(top)
        print(f"  fold {fold}: " + "  ".join(f"k={k}: {fold_scores[k][-1]:.3f}" for k in K_GRID))

    return fold_scores, selected_columns, n_features, raw_feature_of_each_column(preprocessor)


def choose_best_k(results):
    """One-standard-error rule: the SMALLEST k whose mean macro-F1 is within one standard
    error of the best mean. A simpler model is preferred when scores are practically equal."""
    best = results.loc[results["mean_macro_f1"].idxmax()]
    threshold = best["mean_macro_f1"] - best["std_macro_f1"] / np.sqrt(N_FOLDS)
    candidates = results[results["mean_macro_f1"] >= threshold]
    chosen = candidates.sort_values("n_features").iloc[0]
    return chosen, best, threshold


def selection_frequency(selected_columns, raw_owner, chosen_key):
    """Share of folds in which each raw feature had at least one encoded column selected, per k.

    A one-hot feature such as Mjob counts as selected if ANY of its columns was selected.
    """
    rows = []
    for raw in config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES:
        row = {"raw_feature": raw,
               "feature_type": "numeric" if raw in config.NUMERIC_FEATURES else "categorical",
               "n_encoded_columns": int((raw_owner == raw).sum())}
        for k, per_fold in selected_columns.items():
            n_selected = [int((raw_owner[cols] == raw).sum()) for cols in per_fold]
            row[f"freq_k_{k}"] = np.mean([n > 0 for n in n_selected])
            if k == chosen_key:
                row["chosen_k_mean_encoded_columns_selected"] = np.mean(n_selected)
        rows.append(row)

    freq_columns = [f"freq_k_{k}" for k in K_GRID]
    table = pd.DataFrame(rows).sort_values(freq_columns + ["raw_feature"],
                                           ascending=[False] * len(freq_columns) + [True])
    return table.reset_index(drop=True)


def plot_feature_selection(results, chosen, threshold):
    """Mean macro-F1 vs number of features, with +/- 1 std error bars."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(results["n_features"], results["mean_macro_f1"], yerr=results["std_macro_f1"],
                color="#2a78d6", marker="o", markersize=8, linewidth=2, capsize=5,
                label="Mean macro-F1 ± 1 std across 5 folds (each fold averaged over 5 RF seeds)")
    ax.axhline(threshold, color="#52514e", linestyle=":", linewidth=1.2,
               label=f"One-standard-error threshold ({threshold:.3f})")
    ax.scatter([chosen["n_features"]], [chosen["mean_macro_f1"]], s=220, facecolors="none",
               edgecolors="#e34948", linewidths=2, zorder=3, label=f"Chosen k = {chosen['k']}")
    tick_labels = [f"all\n({n})" if k == "all" else k for k, n in zip(results["k"], results["n_features"])]
    ax.set_xticks(results["n_features"], tick_labels)
    ax.set_xlabel("Number of selected features k (ranked by mutual information)")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Feature selection: Random Forest macro-F1 vs k\n"
                 "(Scenario A, 5-fold stratified CV on the training split)", fontweight="bold")
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FS_PLOT_PATH, dpi=150)
    plt.close(fig)


def run_feature_selection(X_train, y_train):
    print(f"\n=== Stage 4: feature selection ({N_FOLDS}-fold CV, k grid = {K_GRID}, RF seeds = {RF_SEEDS}) ===")
    fold_scores, selected_columns, n_features, raw_owner = feature_selection_cv(X_train, y_train)

    rows = []
    for k, scores in fold_scores.items():
        row = {"k": str(k), "n_features": k_to_int(k, n_features),
               "mean_macro_f1": np.mean(scores), "std_macro_f1": np.std(scores)}
        for i, score in enumerate(scores, start=1):
            row[f"fold_{i}"] = score
        rows.append(row)
    results = pd.DataFrame(rows)

    chosen, best, threshold = choose_best_k(results)
    chosen_key = K_GRID[[str(k) for k in K_GRID].index(chosen["k"])]  # the table stores k as text
    frequency = selection_frequency(selected_columns, raw_owner, chosen_key)

    results.round(4).to_csv(FS_RESULTS_PATH, index=False)
    frequency.round(3).to_csv(FS_FREQUENCY_PATH, index=False)
    plot_feature_selection(results, chosen, threshold)

    print("\nCV results (macro-F1):")
    print(results[["k", "n_features", "mean_macro_f1", "std_macro_f1"]].round(4).to_string(index=False))
    print(f"Highest mean: k={best['k']} ({best['mean_macro_f1']:.4f}); one-SE threshold {threshold:.4f}; "
          f"chosen k: {chosen['k']} ({chosen['mean_macro_f1']:.4f})")


# ---------------------------------------------------------------------------
# Stage 5: Random Forest pipeline and grid search
# ---------------------------------------------------------------------------
def build_rf_pipeline(use_period_grades=False, seed=config.RANDOM_STATE):
    """Unfitted pipeline: preprocessor -> SelectKBest(mutual information) -> Random Forest.

    Because all three steps are inside one pipeline, cross-validation refits scaling,
    encoding and feature selection on each fold's training rows only (no leakage).
    partial() fixes the n_numeric argument of mutual_info_scores (13, or 15 with G1/G2).
    """
    numeric, _ = config.feature_columns(use_period_grades)
    score_func = partial(mutual_info_scores, n_numeric=len(numeric))
    return Pipeline([
        ("pre", build_preprocessor(use_period_grades)),
        ("select", SelectKBest(score_func=score_func, k="all")),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1)),
    ])


def cv_macro_f1(X, y, params, seed=config.RANDOM_STATE):
    """Macro-F1 of one configuration on each of the 5 folds."""
    pipeline = build_rf_pipeline(seed=seed).set_params(**params)
    return cross_validate(pipeline, X, y, cv=make_cv(), scoring="f1_macro", n_jobs=-1)["test_score"]


def stage4_consistency_check(X, y):
    """Re-run Stage 4's k=25 and k='all' through the pipeline (5-seed average and seed 42 only)."""
    stage4 = pd.read_csv(FS_RESULTS_PATH).set_index("k")
    rows = {}
    for k in (25, "all"):
        params = dict(BASELINE_PARAMS)
        params["select__k"] = k
        seed42 = cv_macro_f1(X, y, params)
        seed_avg = np.mean([cv_macro_f1(X, y, params, seed=s) for s in RF_SEEDS], axis=0)
        stage4_mean = float(stage4.loc[str(k), "mean_macro_f1"])
        rows[str(k)] = {
            "stage4_mean_5_seed_avg": stage4_mean,
            "pipeline_mean_5_seed_avg": float(seed_avg.mean()),
            "pipeline_mean_seed_42_only": float(seed42.mean()),
            "abs_diff_5_seed_avg": float(abs(seed_avg.mean() - stage4_mean)),
        }
    return rows


def run_random_forest_tuning(X_train, y_train):
    print("\n=== Stage 5: Random Forest baseline and grid search ===")
    baseline_scores = cv_macro_f1(X_train, y_train, BASELINE_PARAMS)
    print(f"Baseline {BASELINE_PARAMS}: macro-F1 {baseline_scores.mean():.4f} ± {baseline_scores.std():.4f}")

    print("Grid search: 36 candidates x 5 folds = 180 fits ...")
    search = GridSearchCV(build_rf_pipeline(), PARAM_GRID, scoring="f1_macro", cv=make_cv(),
                          n_jobs=-1, return_train_score=True, error_score="raise")
    search.fit(X_train, y_train)
    consistency = stage4_consistency_check(X_train, y_train)

    cv = search.cv_results_
    best = search.best_index_
    best_mean, best_std = float(cv["mean_test_score"][best]), float(cv["std_test_score"][best])
    summary = {
        "scenario": "A",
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

    results = pd.DataFrame(cv).drop(columns="params")
    results = results.sort_values(["mean_test_score", "rank_test_score"], ascending=[False, True])
    results.to_csv(RF_CV_RESULTS_PATH, index=False)
    RF_BEST_PARAMS_PATH.write_text(json.dumps({"best_params": search.best_params_,
                                               "best_mean_cv_macro_f1": best_mean,
                                               "best_std_cv_macro_f1": best_std}, indent=2))
    RF_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print("Top 8 candidates (mean ± std validation macro-F1, mean train macro-F1):")
    for _, row in results.head(8).iterrows():
        print(f"  k={row['param_select__k']!s:<4} n_est={row['param_model__n_estimators']:<4} "
              f"depth={row['param_model__max_depth']!s:<5} leaf={row['param_model__min_samples_leaf']}  "
              f"{row['mean_test_score']:.4f} ± {row['std_test_score']:.4f}  (train {row['mean_train_score']:.3f})")
    print(f"Best params: {search.best_params_} -> {best_mean:.4f} ± {best_std:.4f}")


def main():
    X_train, _, y_train, _ = load_split()  # the test split is not used
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    run_feature_selection(X_train, y_train)
    run_random_forest_tuning(X_train, y_train)
    for path in (FS_RESULTS_PATH, FS_FREQUENCY_PATH, FS_PLOT_PATH, RF_CV_RESULTS_PATH, RF_BEST_PARAMS_PATH,
                 RF_SUMMARY_PATH):
        print("Saved:", path.relative_to(config.PROJECT_ROOT))


if __name__ == "__main__":
    main()

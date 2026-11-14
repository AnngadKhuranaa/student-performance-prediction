"""Stage 4: evaluate mutual-information (MI) feature selection with cross-validation.

Uses the Scenario A TRAINING split only. In every CV fold:
  1. fit a fresh preprocessor on the fold's training rows only,
  2. rank the transformed features by MI computed on the fold's training rows only,
  3. for each k, train a baseline Random Forest on the top-k features,
  4. score macro-F1 on the fold's validation rows (averaged over RF_SEEDS).

Run from the project root:
    python -m src.feature_selection
"""

import matplotlib

matplotlib.use("Agg")  # write figures to files, no window needed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from src import config
from src.data import load_split
from src.preprocessing import build_preprocessor

K_GRID = [10, 15, 20, 25, 30, 35, "all"]
N_SPLITS = 5
# A Random Forest's score changes slightly with its random seed (by about 0.01-0.02
# macro-F1 here), which is as large as the differences between k values. Each fold
# score is therefore averaged over a few seeds so the choice of k is not down to luck.
RF_SEEDS = [config.RANDOM_STATE + i for i in range(5)]  # 42..46
CATEGORICAL_TRANSFORMER = "cat"  # name used in build_preprocessor()

CV_RESULTS_PATH = config.METRICS_DIR / "feature_selection_cv_results.csv"
RAW_FREQUENCY_PATH = config.METRICS_DIR / "feature_selection_raw_frequency.csv"
PLOT_PATH = config.FIGURES_DIR / "09_feature_selection_macro_f1_vs_k.png"


def build_baseline_rf(seed=config.RANDOM_STATE):
    """Fixed baseline Random Forest (not tuned in this stage)."""
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def discrete_feature_mask(preprocessor):
    """Boolean mask over the transformed columns: True for one-hot (discrete) columns.

    Uses the fitted ColumnTransformer's output_indices_, so it stays correct
    if the transformers or their order ever change.
    """
    if CATEGORICAL_TRANSFORMER not in preprocessor.output_indices_:
        raise ValueError(f"Preprocessor has no transformer named '{CATEGORICAL_TRANSFORMER}'. "
                         f"Found: {list(preprocessor.output_indices_)}")
    n_features = len(preprocessor.get_feature_names_out())
    mask = np.zeros(n_features, dtype=bool)
    mask[preprocessor.output_indices_[CATEGORICAL_TRANSFORMER]] = True
    return mask


def raw_feature_of_each_column(preprocessor):
    """Map each transformed column to the raw input column it came from.

    One-hot columns are mapped using the encoder's categories_ and drop_idx_
    (no string splitting of feature names).
    """
    owners = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder":
            continue
        out_slice = preprocessor.output_indices_[name]
        if isinstance(transformer, OneHotEncoder):
            drop_idx = transformer.drop_idx_ if transformer.drop_idx_ is not None else [None] * len(columns)
            for column, categories, dropped in zip(columns, transformer.categories_, drop_idx):
                n_out = len(categories) - (0 if dropped is None else 1)
                owners.extend([column] * n_out)
        else:  # one output column per input column (StandardScaler)
            owners.extend(columns)
        if len(owners) != out_slice.stop:
            raise ValueError(f"Column mapping mismatch for transformer '{name}': "
                             f"mapped {len(owners)} columns, expected {out_slice.stop}.")
    return np.array(owners)


def k_to_int(k, n_features):
    """Convert a K_GRID entry to a number of features."""
    if k == "all":
        return n_features
    if not isinstance(k, int) or not 1 <= k <= n_features:
        raise ValueError(f"Invalid k={k!r}; must be 'all' or an int in 1..{n_features}.")
    return k


def run_cv(X_train, y_train):
    """Run the CV loop. Returns (fold_scores, selected_columns, feature_names, raw_owner).

    fold_scores[k] -> list of macro-F1 per fold
    selected_columns[k] -> list (per fold) of selected transformed-column indices
    """
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    fold_scores = {k: [] for k in K_GRID}
    selected_columns = {k: [] for k in K_GRID}
    feature_names = raw_owner = None

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        preprocessor = build_preprocessor(use_period_grades=False)
        X_tr_t = preprocessor.fit_transform(X_tr)   # fitted on this fold's training rows only
        X_val_t = preprocessor.transform(X_val)

        if feature_names is None:
            feature_names = preprocessor.get_feature_names_out()
            raw_owner = raw_feature_of_each_column(preprocessor)
        elif not np.array_equal(feature_names, preprocessor.get_feature_names_out()):
            raise ValueError(f"Fold {fold} produced different transformed columns than fold 1.")

        mi = mutual_info_classif(X_tr_t, y_tr, discrete_features=discrete_feature_mask(preprocessor),
                                 random_state=config.RANDOM_STATE)
        ranking = np.argsort(-mi, kind="stable")  # highest MI first

        for k in K_GRID:
            # Keep the original column order so k="all" equals a plain preprocessor + RF pipeline.
            top = np.sort(ranking[:k_to_int(k, len(feature_names))])
            seed_scores = []
            for seed in RF_SEEDS:
                model = build_baseline_rf(seed).fit(X_tr_t[:, top], y_tr)
                seed_scores.append(f1_score(y_val, model.predict(X_val_t[:, top]), average="macro"))
            fold_scores[k].append(np.mean(seed_scores))
            selected_columns[k].append(top)
        print(f"  fold {fold}: " + "  ".join(f"k={k}: {fold_scores[k][-1]:.3f}" for k in K_GRID))

    return fold_scores, selected_columns, feature_names, raw_owner


def summarise_scores(fold_scores, n_features):
    """One row per k: mean, std and per-fold macro-F1."""
    rows = []
    for k, scores in fold_scores.items():
        row = {"k": str(k), "n_features": k_to_int(k, n_features),
               "mean_macro_f1": np.mean(scores), "std_macro_f1": np.std(scores)}
        row.update({f"fold_{i}": s for i, s in enumerate(scores, start=1)})
        rows.append(row)
    return pd.DataFrame(rows)


def choose_best_k(results):
    """Pick the best k with the one-standard-error rule.

    Threshold = best mean - (std of the best k / sqrt(n_folds)).
    The SMALLEST k whose mean macro-F1 reaches the threshold is chosen, because
    a simpler model is preferred when scores are practically the same.
    """
    best = results.loc[results["mean_macro_f1"].idxmax()]
    threshold = best["mean_macro_f1"] - best["std_macro_f1"] / np.sqrt(N_SPLITS)
    candidates = results[results["mean_macro_f1"] >= threshold]
    chosen = candidates.sort_values("n_features").iloc[0]
    return chosen, best, threshold


def raw_selection_frequency(selected_columns, raw_owner, chosen_key):
    """Share of folds in which each raw feature had >= 1 encoded column selected, per k.

    A one-hot feature such as Mjob counts as selected in a fold if ANY of its
    encoded columns was selected. The chosen k's columns are included, and every
    other k is reported too, so the table still ranks features when k = "all".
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
    return (pd.DataFrame(rows)
            .sort_values(freq_columns + ["raw_feature"], ascending=[False] * len(freq_columns) + [True])
            .reset_index(drop=True))


def plot_results(results, chosen, threshold):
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
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)


def main():
    X_train, _, y_train, _ = load_split(use_period_grades=False)  # test split is discarded unused
    print(f"Scenario A training split: {X_train.shape[0]} rows x {X_train.shape[1]} raw features")
    print(f"{N_SPLITS}-fold stratified CV, k grid = {K_GRID}, RF seeds = {RF_SEEDS}")

    fold_scores, selected, feature_names, raw_owner = run_cv(X_train, y_train)
    results = summarise_scores(fold_scores, len(feature_names))
    chosen, best, threshold = choose_best_k(results)
    chosen_key = next(k for k in K_GRID if str(k) == chosen["k"])  # results store k as text
    frequency = raw_selection_frequency(selected, raw_owner, chosen_key)

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(CV_RESULTS_PATH, index=False)
    frequency.round(3).to_csv(RAW_FREQUENCY_PATH, index=False)
    plot_results(results, chosen, threshold)

    print("\nCV results (macro-F1):")
    print(results[["k", "n_features", "mean_macro_f1", "std_macro_f1"]].round(4).to_string(index=False))
    print(f"\nHighest mean: k={best['k']} ({best['mean_macro_f1']:.4f} ± {best['std_macro_f1']:.4f})")
    print(f"One-standard-error threshold: {threshold:.4f}")
    print(f"Chosen k: {chosen['k']} ({chosen['mean_macro_f1']:.4f} ± {chosen['std_macro_f1']:.4f})")
    print(f"\nRaw-feature selection frequency across folds (chosen k={chosen['k']}):")
    print(frequency.drop(columns="chosen_k_mean_encoded_columns_selected").round(2).to_string(index=False))
    for path in (CV_RESULTS_PATH, RAW_FREQUENCY_PATH, PLOT_PATH):
        print("Saved:", path.relative_to(config.PROJECT_ROOT))


if __name__ == "__main__":
    main()

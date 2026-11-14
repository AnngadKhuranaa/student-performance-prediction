"""Stage 7: DNN hyperparameter tuning with 5-fold stratified cross-validation.

Uses the Scenario A TRAINING split only and the SAME outer folds as the Random
Forest (random_forest.make_cv). For every configuration and outer fold:

  outer-train (~415 rows) --stratified 80/20--> inner-train (~332) + early-stop (~83)
  1. fit a fresh preprocessor on inner-train only
  2. transform early-stop and outer-validation rows with it
  3. class weights from inner-train labels only
  4. train a fresh DNN (early stopping watches the early-stop rows)
  5. score the outer-validation fold (used for nothing else)

Run from the project root:
    python -m src.dnn_tuning
"""

import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.data import load_split
from src.dnn import (BATCH_SIZE, CLASS_LABELS, EARLY_STOPPING_PATIENCE, MAX_EPOCHS, VALIDATION_SIZE,
                     balanced_class_weights, build_dnn, evaluate, train)
from src.preprocessing import build_preprocessor
from src.random_forest import SUMMARY_PATH as RF_SUMMARY_PATH
from src.random_forest import make_cv

USE_PERIOD_GRADES = False  # Scenario A
N_FOLDS = 5

BASELINE = {"hidden_units": (64, 32), "dropout": 0.3, "learning_rate": 1e-3, "l2": 1e-4}
# A deliberate subset (not the full 3x2x2x2 grid): every layer size is tried with
# light and strong regularisation, and the slower learning rate with each size.
CANDIDATES = [
    {"hidden_units": (64, 32), "dropout": 0.2, "learning_rate": 1e-3, "l2": 1e-4},
    {"hidden_units": (64, 32), "dropout": 0.4, "learning_rate": 1e-3, "l2": 1e-4},
    {"hidden_units": (64, 32), "dropout": 0.4, "learning_rate": 5e-4, "l2": 1e-3},
    {"hidden_units": (32, 16), "dropout": 0.2, "learning_rate": 1e-3, "l2": 1e-4},
    {"hidden_units": (32, 16), "dropout": 0.4, "learning_rate": 5e-4, "l2": 1e-3},
    {"hidden_units": (128, 64), "dropout": 0.2, "learning_rate": 5e-4, "l2": 1e-4},
    {"hidden_units": (128, 64), "dropout": 0.4, "learning_rate": 1e-3, "l2": 1e-3},
    {"hidden_units": (128, 64), "dropout": 0.4, "learning_rate": 5e-4, "l2": 1e-4},
]
CONFIGS = [("baseline", BASELINE)] + [(f"candidate_{i}", c) for i, c in enumerate(CANDIDATES, start=1)]

CV_RESULTS_PATH = config.METRICS_DIR / "dnn_cv_results.csv"
BEST_PARAMS_PATH = config.METRICS_DIR / "dnn_best_params.json"
SUMMARY_PATH = config.METRICS_DIR / "dnn_tuning_summary.json"


def fold_seed(fold):
    """Deterministic seed per outer fold (same for every configuration)."""
    return config.RANDOM_STATE + fold


def prepare_fold(X_outer_tr, y_outer_tr, X_outer_val, fold):
    """Inner split + preprocessing for one outer fold. The outer-validation rows are only transformed."""
    X_in, X_es, y_in, y_es = train_test_split(
        X_outer_tr, y_outer_tr, test_size=VALIDATION_SIZE, stratify=y_outer_tr, random_state=fold_seed(fold))
    for name, part in (("inner-train", y_in), ("early-stopping", y_es)):
        if set(part.unique()) != set(CLASS_LABELS):
            raise ValueError(f"Fold {fold}: not all classes present in the {name} partition.")

    preprocessor = build_preprocessor(USE_PERIOD_GRADES)
    X_in_t = preprocessor.fit_transform(X_in)  # fitted on inner-train rows only
    X_es_t = preprocessor.transform(X_es)
    X_val_t = preprocessor.transform(X_outer_val)
    arrays = [a.astype("float32") for a in (X_in_t, X_es_t, X_val_t)]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Fold {fold}: preprocessed data contains NaN/inf.")
    return arrays, y_in, y_es, balanced_class_weights(y_in)


def make_folds(X, y):
    """Prepare every outer fold once; all configurations reuse exactly these arrays."""
    folds = []
    for fold, (tr_idx, val_idx) in enumerate(make_cv().split(X, y), start=1):
        (X_in, X_es, X_val), y_in, y_es, weights = prepare_fold(
            X.iloc[tr_idx], y.iloc[tr_idx], X.iloc[val_idx], fold)
        folds.append({"fold": fold, "X_in": X_in, "y_in": y_in, "X_es": X_es, "y_es": y_es,
                      "X_val": X_val, "y_val": y.iloc[val_idx], "class_weight": weights})
    return folds


def run_fold(params, fold_data):
    """Train a fresh DNN on one fold and score it on the outer-validation rows."""
    keras.backend.clear_session()               # no state carried over from previous models
    keras.utils.set_random_seed(fold_seed(fold_data["fold"]))
    model = build_dnn(fold_data["X_in"].shape[1], n_classes=len(CLASS_LABELS), **params)
    history = train(model, fold_data["X_in"], fold_data["y_in"], fold_data["X_es"], fold_data["y_es"],
                    fold_data["class_weight"])
    scores = evaluate(model, fold_data["X_val"], fold_data["y_val"])
    scores["best_epoch"] = int(history.loc[history["val_loss"].idxmin(), "epoch"])
    scores["epochs_completed"] = int(len(history))
    scores["n_parameters"] = int(model.count_params())
    return scores


def summarise_config(name, params, fold_scores, elapsed):
    """One results row: means, standard deviations and per-fold values."""
    f1 = np.array([s["macro_f1"] for s in fold_scores])
    low = np.array([s["per_class"]["Low"]["recall"] for s in fold_scores])
    row = {"config": name, "hidden_units": "-".join(map(str, params["hidden_units"])),
           "dropout": params["dropout"], "learning_rate": params["learning_rate"], "l2": params["l2"],
           "n_parameters": fold_scores[0]["n_parameters"], "status": "complete",
           "mean_macro_f1": f1.mean(), "std_macro_f1": f1.std(),
           "mean_accuracy": np.mean([s["accuracy"] for s in fold_scores]),
           "mean_low_recall": low.mean(), "std_low_recall": low.std()}
    for cls in (config.CLASS_NAMES[c] for c in CLASS_LABELS):
        for metric in ("precision", "recall", "f1"):
            row[f"mean_{cls.lower()}_{metric}"] = np.mean([s["per_class"][cls][metric] for s in fold_scores])
    row.update({f"macro_f1_fold_{i}": v for i, v in enumerate(f1, start=1)})
    row.update({f"low_recall_fold_{i}": v for i, v in enumerate(low, start=1)})
    row["mean_best_epoch"] = np.mean([s["best_epoch"] for s in fold_scores])
    row["mean_epochs_completed"] = np.mean([s["epochs_completed"] for s in fold_scores])
    row["elapsed_seconds"] = elapsed
    numeric = [v for v in row.values() if isinstance(v, (float, np.floating))]
    if not np.isfinite(numeric).all():
        raise ValueError(f"{name}: non-finite metric in results.")
    return row


def run_search(folds):
    """Evaluate every configuration on every fold. Failures are recorded, never dropped."""
    rows = []
    for name, params in CONFIGS:
        start = time.perf_counter()
        fold_scores = []
        try:
            for fold_data in folds:
                s = run_fold(params, fold_data)
                fold_scores.append(s)
                print(f"  {name:<12} fold {fold_data['fold']}: macro-F1 {s['macro_f1']:.4f}  "
                      f"Low recall {s['per_class']['Low']['recall']:.3f}  best epoch {s['best_epoch']}")
            rows.append(summarise_config(name, params, fold_scores, time.perf_counter() - start))
            print(f"{name} {params}: macro-F1 {rows[-1]['mean_macro_f1']:.4f} ± {rows[-1]['std_macro_f1']:.4f} "
                  f"({rows[-1]['elapsed_seconds']:.0f} s)")
        except Exception as error:
            print(f"FAILED {name} {params} after {len(fold_scores)} folds: {error}")
            rows.append({"config": name, "hidden_units": "-".join(map(str, params["hidden_units"])),
                         "dropout": params["dropout"], "learning_rate": params["learning_rate"],
                         "l2": params["l2"], "status": f"failed after {len(fold_scores)} folds: {error}"})
    return pd.DataFrame(rows)


def one_standard_error(results):
    """Configurations whose mean macro-F1 is within one standard error of the best."""
    best = results.iloc[0]
    threshold = best["mean_macro_f1"] - best["std_macro_f1"] / np.sqrt(N_FOLDS)
    return threshold, results.loc[results["mean_macro_f1"] >= threshold, "config"].tolist()


def params_of(row):
    return {"hidden_units": [int(u) for u in row["hidden_units"].split("-")], "dropout": float(row["dropout"]),
            "learning_rate": float(row["learning_rate"]), "l2": float(row["l2"])}


def fold_results(row):
    return [{"fold": i, "macro_f1": float(row[f"macro_f1_fold_{i}"]),
             "low_recall": float(row[f"low_recall_fold_{i}"])} for i in range(1, N_FOLDS + 1)]


def headline(row):
    return {"params": params_of(row), "mean_cv_macro_f1": float(row["mean_macro_f1"]),
            "std_cv_macro_f1": float(row["std_macro_f1"]), "mean_accuracy": float(row["mean_accuracy"]),
            "mean_low_recall": float(row["mean_low_recall"]), "std_low_recall": float(row["std_low_recall"]),
            "mean_best_epoch": float(row["mean_best_epoch"]), "folds": fold_results(row)}


def main():
    X_train, _, y_train, _ = load_split(USE_PERIOD_GRADES)  # test split discarded unused
    start = time.perf_counter()
    folds = make_folds(X_train, y_train)
    print(f"{len(CONFIGS)} configurations x {N_FOLDS} folds = {len(CONFIGS) * N_FOLDS} DNN fits")
    print("Fold sizes (inner-train / early-stop / outer-validation):",
          [(len(f["y_in"]), len(f["y_es"]), len(f["y_val"])) for f in folds])

    results = run_search(folds)
    total_seconds = time.perf_counter() - start
    complete = results[results["status"] == "complete"].sort_values("mean_macro_f1", ascending=False)
    failed = results[results["status"] != "complete"]
    if complete.empty:
        raise RuntimeError("All configurations failed; nothing to report.")

    best, baseline = complete.iloc[0], results.set_index("config").loc["baseline"]
    threshold, within_1se = one_standard_error(complete)
    rf = json.loads(RF_SUMMARY_PATH.read_text()) if RF_SUMMARY_PATH.exists() else None

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([complete, failed]).to_csv(CV_RESULTS_PATH, index=False)
    BEST_PARAMS_PATH.write_text(json.dumps({"config": best["config"], **headline(best)}, indent=2))
    summary = {
        "scenario": config.scenario_name(USE_PERIOD_GRADES),
        "test_set_used": False,
        "cv": {"outer": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42), same folds as the RF",
               "inner_early_stopping_split": f"stratified {VALIDATION_SIZE:.0%} of each outer-train fold, "
                                             f"random_state = {config.RANDOM_STATE} + fold",
               "keras_seed": f"{config.RANDOM_STATE} + fold, set before every model"},
        "training": {"max_epochs": MAX_EPOCHS, "batch_size": BATCH_SIZE,
                     "early_stopping_patience": EARLY_STOPPING_PATIENCE, "restore_best_weights": True,
                     "class_weight": "balanced, from inner-train labels"},
        "configurations": [{"config": n, **{k: list(v) if isinstance(v, tuple) else v for k, v in p.items()}}
                           for n, p in CONFIGS],
        "search_complete": failed.empty,
        "failed_configurations": failed["config"].tolist(),
        "baseline_reference": headline(baseline) if baseline["status"] == "complete" else None,
        "best": {"config": best["config"], **headline(best)},
        "best_minus_baseline_macro_f1": float(best["mean_macro_f1"] - baseline["mean_macro_f1"]),
        "one_standard_error": {"threshold": float(threshold), "configs_within": within_1se},
        "random_forest_reference": None if rf is None else {
            "note": "Separate CV experiment (same outer folds, but the RF trains on the full outer-train "
                    "fold and has no early-stopping holdout). Not a perfectly controlled comparison.",
            "best_params": rf["best"]["params"],
            "mean_cv_macro_f1": rf["best"]["mean_cv_macro_f1"],
            "std_cv_macro_f1": rf["best"]["std_cv_macro_f1"],
            "dnn_best_minus_rf_best": float(best["mean_macro_f1"] - rf["best"]["mean_cv_macro_f1"]),
        },
        "total_runtime_seconds": total_seconds,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print(f"\nResults (sorted by mean macro-F1), total {total_seconds:.0f} s:")
    print(complete[["config", "hidden_units", "dropout", "learning_rate", "l2", "mean_macro_f1", "std_macro_f1",
                    "mean_accuracy", "mean_low_recall", "std_low_recall", "mean_best_epoch"]]
          .round(4).to_string(index=False))
    if not failed.empty:
        print("\nFAILED configurations (search incomplete):\n", failed[["config", "status"]].to_string(index=False))
    print(f"\nBest: {best['config']} {params_of(best)} -> {best['mean_macro_f1']:.4f} ± {best['std_macro_f1']:.4f}")
    print(f"Baseline: {baseline['mean_macro_f1']:.4f} ± {baseline['std_macro_f1']:.4f} | "
          f"difference {summary['best_minus_baseline_macro_f1']:+.4f}")
    print(f"One-standard-error threshold {threshold:.4f}: {within_1se}")
    if rf:
        print(f"RF best CV (separate experiment): {rf['best']['mean_cv_macro_f1']:.4f}")
    for path in (CV_RESULTS_PATH, BEST_PARAMS_PATH, SUMMARY_PATH):
        print("Saved:", path.relative_to(config.PROJECT_ROOT))


if __name__ == "__main__":
    main()

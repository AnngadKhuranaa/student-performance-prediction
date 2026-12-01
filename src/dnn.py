"""Stages 6 and 7: the Deep Neural Network baseline, then hyperparameter tuning
with 5-fold cross-validation. Uses the Scenario A TRAINING split only.

Stage 6 (baseline): the training split is divided once into 80% inner-train and
20% validation. The preprocessor is fitted on the inner-train rows only.

Stage 7 (tuning): the SAME 5 outer folds as the Random Forest. In every outer fold:
  outer-train (~415 rows) --stratified 80/20--> inner-train (~332) + early-stop (~83)
  1. fit a fresh preprocessor and the class weights on inner-train only
  2. train a fresh DNN (early stopping watches the early-stop rows)
  3. score the outer-validation fold (used for nothing else)

Run from the project root:
    python -m src.dnn
"""

import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info messages

import keras
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src import config
from src.data import build_preprocessor, load_split
from src.random_forest import N_FOLDS, RF_SUMMARY_PATH, make_cv

CLASS_LABELS = config.CLASS_LABELS  # [0, 1, 2] = Low, Medium, High

# Training settings shared by every DNN
VALIDATION_SIZE = 0.2
MAX_EPOCHS = 200
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 20

# Stage 6 baseline architecture, and the Stage 7 candidates. The candidates are a
# deliberate subset of the full 3x2x2x2 grid: every layer size is tried with light and
# strong regularisation, and the slower learning rate with each size.
BASELINE = {"hidden_units": (64, 32), "dropout": 0.3, "learning_rate": 1e-3, "l2": 1e-4}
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

LEARNING_CURVES_PATH = config.FIGURES_DIR / "10_dnn_learning_curves.png"
BASELINE_METRICS_PATH = config.METRICS_DIR / "dnn_baseline_metrics.json"
HISTORY_PATH = config.METRICS_DIR / "dnn_training_history.csv"
DNN_CV_RESULTS_PATH = config.METRICS_DIR / "dnn_cv_results.csv"
DNN_BEST_PARAMS_PATH = config.METRICS_DIR / "dnn_best_params.json"
DNN_TUNING_SUMMARY_PATH = config.METRICS_DIR / "dnn_tuning_summary.json"


# ---------------------------------------------------------------------------
# Building blocks used by Stages 6, 7 and 8
# ---------------------------------------------------------------------------
def build_dnn(input_dim, n_classes=3, hidden_units=(64, 32), dropout=0.3, l2=1e-4, learning_rate=1e-3):
    """Feed-forward network: [Dense(ReLU, L2 penalty) -> Dropout] per hidden layer -> Dense(softmax).

    - ReLU hidden layers learn non-linear patterns.
    - Dropout and L2 weight penalties reduce overfitting on a small dataset.
    - Softmax turns the outputs into probabilities for Low / Medium / High.
    """
    model = keras.Sequential(name="dnn_baseline")
    model.add(keras.Input(shape=(int(input_dim),)))
    for units in hidden_units:
        model.add(keras.layers.Dense(units, activation="relu", kernel_regularizer=keras.regularizers.l2(l2)))
        model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(n_classes, activation="softmax"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def balanced_class_weights(y):
    """Class weights n_samples / (n_classes * n_class_samples): mistakes on the rare Low class cost more."""
    weights = compute_class_weight("balanced", classes=np.array(CLASS_LABELS), y=np.asarray(y))
    return {int(c): float(w) for c, w in zip(CLASS_LABELS, weights)}


def train_with_early_stopping(model, X_tr, y_tr, X_val, y_val, class_weight):
    """Train until the validation loss stops improving; keep the best epoch's weights.

    Returns the training history as a DataFrame (one row per epoch).
    """
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
                                      restore_best_weights=True),
        keras.callbacks.TerminateOnNaN(),
    ]
    history = model.fit(X_tr, np.asarray(y_tr), validation_data=(X_val, np.asarray(y_val)),
                        epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, class_weight=class_weight,
                        callbacks=callbacks, verbose=0)
    history = pd.DataFrame(history.history)
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    return history


def evaluate(model, X, y):
    """Accuracy, macro-F1, per-class scores and confusion matrix of a trained DNN."""
    y_pred = model.predict(X, verbose=0).argmax(axis=1)
    report = classification_report(y, y_pred, labels=CLASS_LABELS, output_dict=True, zero_division=0)
    per_class = {}
    for c in CLASS_LABELS:
        per_class[config.CLASS_NAMES[c]] = {"precision": report[str(c)]["precision"],
                                            "recall": report[str(c)]["recall"],
                                            "f1": report[str(c)]["f1-score"],
                                            "support": int(report[str(c)]["support"])}
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": [config.CLASS_NAMES[c] for c in CLASS_LABELS],
            "rows_true_cols_pred": confusion_matrix(y, y_pred, labels=CLASS_LABELS).tolist(),
        },
    }


# ---------------------------------------------------------------------------
# Stage 6: baseline DNN on a single inner validation split
# ---------------------------------------------------------------------------
def plot_learning_curves(history, best_epoch):
    """Loss and accuracy per epoch for the training and validation parts."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, metric, title in [(axes[0], "loss", "Loss (cross-entropy + L2 penalty)"),
                              (axes[1], "accuracy", "Accuracy")]:
        ax.plot(history["epoch"], history[metric], color="#2a78d6", linewidth=2, label="Training")
        ax.plot(history["epoch"], history[f"val_{metric}"], color="#eb6834", linewidth=2, label="Validation")
        ax.axvline(best_epoch, color="#52514e", linestyle="--", linewidth=1.2,
                   label=f"Best epoch ({best_epoch}, lowest validation loss)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.capitalize())
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle("DNN baseline learning curves (Scenario A, inner 80/20 split of the training data)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(LEARNING_CURVES_PATH, dpi=150)
    plt.close(fig)


def run_baseline(X_train, y_train):
    print("\n=== Stage 6: DNN baseline ===")
    keras.utils.set_random_seed(config.RANDOM_STATE)

    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=VALIDATION_SIZE, stratify=y_train,
                                                random_state=config.RANDOM_STATE)
    preprocessor = build_preprocessor()
    X_tr_t = preprocessor.fit_transform(X_tr).astype("float32")  # fitted on inner-train rows only
    X_val_t = preprocessor.transform(X_val).astype("float32")
    class_weight = balanced_class_weights(y_tr)
    print(f"Input features: {X_tr_t.shape[1]} | inner training: {len(y_tr)} | validation: {len(y_val)}")
    print("Class weights:", {config.CLASS_NAMES[c]: round(w, 3) for c, w in class_weight.items()})

    model = build_dnn(X_tr_t.shape[1], **BASELINE)
    history = train_with_early_stopping(model, X_tr_t, y_tr, X_val_t, y_val, class_weight)
    best_row = history.loc[history["val_loss"].idxmin()]
    best_epoch = int(best_row["epoch"])
    stopped_early = len(history) < MAX_EPOCHS
    results = evaluate(model, X_val_t, y_val)
    print(f"Epochs completed: {len(history)} | best epoch: {best_epoch} | "
          f"validation accuracy {results['accuracy']:.4f} | macro-F1 {results['macro_f1']:.4f}")

    metrics = {
        "scenario": "A",
        "test_set_used": False,
        "evaluated_on": "inner validation partition (20% of the training split)",
        "random_seed": config.RANDOM_STATE,
        "architecture": {
            "input_dim": int(X_tr_t.shape[1]),
            "hidden_units": list(BASELINE["hidden_units"]),
            "hidden_activation": "relu",
            "dropout": BASELINE["dropout"],
            "l2": BASELINE["l2"],
            "output": f"Dense({len(CLASS_LABELS)}, softmax)",
            "n_parameters": int(model.count_params()),
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": BASELINE["learning_rate"],
            "loss": "sparse_categorical_crossentropy",
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping": {"monitor": "val_loss", "patience": EARLY_STOPPING_PATIENCE,
                               "restore_best_weights": True},
            "epochs_completed": int(len(history)),
            "early_stopping_triggered": bool(stopped_early),
            "best_epoch": best_epoch,
            "best_val_loss": float(best_row["val_loss"]),
            "best_val_accuracy": float(best_row["val_accuracy"]),
        },
        "n_inner_train": int(len(y_tr)),
        "n_validation": int(len(y_val)),
        "class_weights": {config.CLASS_NAMES[c]: w for c, w in class_weight.items()},
        "validation": results,
    }
    BASELINE_METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    history.to_csv(HISTORY_PATH, index=False)
    plot_learning_curves(history, best_epoch)


# ---------------------------------------------------------------------------
# Stage 7: tuning with 5-fold cross-validation
# ---------------------------------------------------------------------------
def prepare_folds(X, y):
    """Split and preprocess every outer fold once; all configurations reuse these arrays."""
    folds = []
    for fold, (tr_idx, val_idx) in enumerate(make_cv().split(X, y), start=1):
        X_outer_tr, y_outer_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_in, X_es, y_in, y_es = train_test_split(X_outer_tr, y_outer_tr, test_size=VALIDATION_SIZE,
                                                  stratify=y_outer_tr, random_state=config.RANDOM_STATE + fold)
        preprocessor = build_preprocessor()
        folds.append({
            "fold": fold,
            "X_in": preprocessor.fit_transform(X_in).astype("float32"),  # fitted on inner-train only
            "y_in": y_in,
            "X_es": preprocessor.transform(X_es).astype("float32"),
            "y_es": y_es,
            "X_val": preprocessor.transform(X.iloc[val_idx]).astype("float32"),
            "y_val": y.iloc[val_idx],
            "class_weight": balanced_class_weights(y_in),
        })
    return folds


def run_fold(params, fold_data):
    """Train a fresh DNN on one fold and score it on the outer-validation rows."""
    keras.backend.clear_session()  # no state carried over from previous models
    keras.utils.set_random_seed(config.RANDOM_STATE + fold_data["fold"])
    model = build_dnn(fold_data["X_in"].shape[1], **params)
    history = train_with_early_stopping(model, fold_data["X_in"], fold_data["y_in"],
                                        fold_data["X_es"], fold_data["y_es"], fold_data["class_weight"])
    scores = evaluate(model, fold_data["X_val"], fold_data["y_val"])
    scores["best_epoch"] = int(history.loc[history["val_loss"].idxmin(), "epoch"])
    scores["epochs_completed"] = int(len(history))
    scores["n_parameters"] = int(model.count_params())
    return scores


def results_row(name, params, fold_scores, elapsed):
    """One row of the results table: means, standard deviations and per-fold values."""
    f1 = np.array([s["macro_f1"] for s in fold_scores])
    low = np.array([s["per_class"]["Low"]["recall"] for s in fold_scores])
    row = {"config": name, "hidden_units": "-".join(str(u) for u in params["hidden_units"]),
           "dropout": params["dropout"], "learning_rate": params["learning_rate"], "l2": params["l2"],
           "n_parameters": fold_scores[0]["n_parameters"], "status": "complete",
           "mean_macro_f1": f1.mean(), "std_macro_f1": f1.std(),
           "mean_accuracy": np.mean([s["accuracy"] for s in fold_scores]),
           "mean_low_recall": low.mean(), "std_low_recall": low.std()}
    for cls in ("Low", "Medium", "High"):
        for metric in ("precision", "recall", "f1"):
            row[f"mean_{cls.lower()}_{metric}"] = np.mean([s["per_class"][cls][metric] for s in fold_scores])
    for i, value in enumerate(f1, start=1):
        row[f"macro_f1_fold_{i}"] = value
    for i, value in enumerate(low, start=1):
        row[f"low_recall_fold_{i}"] = value
    row["mean_best_epoch"] = np.mean([s["best_epoch"] for s in fold_scores])
    row["mean_epochs_completed"] = np.mean([s["epochs_completed"] for s in fold_scores])
    row["elapsed_seconds"] = elapsed
    return row


def headline(row):
    """Short JSON summary of one configuration's results-table row."""
    return {
        "params": {"hidden_units": [int(u) for u in row["hidden_units"].split("-")],
                   "dropout": float(row["dropout"]), "learning_rate": float(row["learning_rate"]),
                   "l2": float(row["l2"])},
        "mean_cv_macro_f1": float(row["mean_macro_f1"]),
        "std_cv_macro_f1": float(row["std_macro_f1"]),
        "mean_accuracy": float(row["mean_accuracy"]),
        "mean_low_recall": float(row["mean_low_recall"]),
        "std_low_recall": float(row["std_low_recall"]),
        "mean_best_epoch": float(row["mean_best_epoch"]),
        "folds": [{"fold": i, "macro_f1": float(row[f"macro_f1_fold_{i}"]),
                   "low_recall": float(row[f"low_recall_fold_{i}"])} for i in range(1, N_FOLDS + 1)],
    }


def run_tuning(X_train, y_train):
    print(f"\n=== Stage 7: DNN tuning ({len(CONFIGS)} configurations x {N_FOLDS} folds) ===")
    start = time.perf_counter()
    folds = prepare_folds(X_train, y_train)

    rows = []
    for name, params in CONFIGS:
        config_start = time.perf_counter()
        fold_scores = [run_fold(params, fold_data) for fold_data in folds]
        rows.append(results_row(name, params, fold_scores, time.perf_counter() - config_start))
        print(f"  {name:<12} {params}: macro-F1 {rows[-1]['mean_macro_f1']:.4f} ± {rows[-1]['std_macro_f1']:.4f}")
    total_seconds = time.perf_counter() - start

    results = pd.DataFrame(rows).sort_values("mean_macro_f1", ascending=False)
    best = results.iloc[0]
    baseline = results.set_index("config").loc["baseline"]
    # One-standard-error rule: configurations whose mean is within one standard error of the best
    threshold = best["mean_macro_f1"] - best["std_macro_f1"] / np.sqrt(N_FOLDS)
    within_1se = results.loc[results["mean_macro_f1"] >= threshold, "config"].tolist()
    rf = json.loads(RF_SUMMARY_PATH.read_text())

    configurations = []
    for name, params in CONFIGS:
        entry = {"config": name}
        entry.update(params)
        entry["hidden_units"] = list(params["hidden_units"])
        configurations.append(entry)

    summary = {
        "scenario": "A",
        "test_set_used": False,
        "cv": {"outer": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42), same folds as the RF",
               "inner_early_stopping_split": f"stratified {VALIDATION_SIZE:.0%} of each outer-train fold, "
                                             f"random_state = {config.RANDOM_STATE} + fold",
               "keras_seed": f"{config.RANDOM_STATE} + fold, set before every model"},
        "training": {"max_epochs": MAX_EPOCHS, "batch_size": BATCH_SIZE,
                     "early_stopping_patience": EARLY_STOPPING_PATIENCE, "restore_best_weights": True,
                     "class_weight": "balanced, from inner-train labels"},
        "configurations": configurations,
        "search_complete": True,
        "failed_configurations": [],
        "baseline_reference": headline(baseline),
        "best": {"config": best["config"], **headline(best)},
        "best_minus_baseline_macro_f1": float(best["mean_macro_f1"] - baseline["mean_macro_f1"]),
        "one_standard_error": {"threshold": float(threshold), "configs_within": within_1se},
        "random_forest_reference": {
            "note": "Separate CV experiment (same outer folds, but the RF trains on the full outer-train "
                    "fold and has no early-stopping holdout). Not a perfectly controlled comparison.",
            "best_params": rf["best"]["params"],
            "mean_cv_macro_f1": rf["best"]["mean_cv_macro_f1"],
            "std_cv_macro_f1": rf["best"]["std_cv_macro_f1"],
            "dnn_best_minus_rf_best": float(best["mean_macro_f1"] - rf["best"]["mean_cv_macro_f1"]),
        },
        "total_runtime_seconds": total_seconds,
    }

    results.to_csv(DNN_CV_RESULTS_PATH, index=False)
    DNN_BEST_PARAMS_PATH.write_text(json.dumps({"config": best["config"], **headline(best)}, indent=2))
    DNN_TUNING_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    print(f"Best: {best['config']} -> {best['mean_macro_f1']:.4f} ± {best['std_macro_f1']:.4f} | "
          f"baseline {baseline['mean_macro_f1']:.4f} | within one standard error: {within_1se}")


def main():
    X_train, _, y_train, _ = load_split()  # the test split is not used
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    run_baseline(X_train, y_train)
    run_tuning(X_train, y_train)
    for path in (BASELINE_METRICS_PATH, HISTORY_PATH, LEARNING_CURVES_PATH, DNN_CV_RESULTS_PATH,
                 DNN_BEST_PARAMS_PATH, DNN_TUNING_SUMMARY_PATH):
        print("Saved:", path.relative_to(config.PROJECT_ROOT))


if __name__ == "__main__":
    main()

"""Stage 8: final training on the full training split, ONE evaluation on the test split,
and the Scenario B (with G1/G2) ablation.

Hyperparameters were fixed before this stage (Stages 5 and 7). Nothing here is tuned,
and the test split is used only after all four models have been trained.

Run from the project root:
    python -m src.train_evaluate
"""

import json
import os
from datetime import date

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import keras
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src import config
from src.data import _split, load_raw, load_split
from src.dnn import CLASS_LABELS, balanced_class_weights, build_dnn
from src.dnn_tuning import CV_RESULTS_PATH as DNN_CV_RESULTS_PATH
from src.preprocessing import build_preprocessor
from src.random_forest import CV_RESULTS_PATH as RF_CV_RESULTS_PATH
from src.random_forest import build_rf_pipeline

CLASS_NAMES = [config.CLASS_NAMES[c] for c in CLASS_LABELS]  # ["Low", "Medium", "High"]

# Final hyperparameters (decided before looking at the test set)
RF_PARAMS = {"select__k": "all", "model__n_estimators": 500, "model__max_depth": None,
             "model__min_samples_leaf": 3, "model__class_weight": "balanced"}
DNN_PARAMS = {"hidden_units": (128, 64), "dropout": 0.4, "learning_rate": 1e-3, "l2": 1e-3}
DNN_EPOCHS = 23        # mean best epoch in Stage 7 CV (23.2); no early stopping in final training
DNN_BATCH_SIZE = 32

EXPECTED = {False: {"raw": 30, "encoded": 43}, True: {"raw": 32, "encoded": 45}}
N_TRAIN, N_TEST = 519, 130

# Production artefacts (Scenario A only)
RF_MODEL_PATH = config.MODELS_DIR / "random_forest.joblib"
DNN_MODEL_PATH = config.MODELS_DIR / "dnn.keras"
DNN_PREPROCESSOR_PATH = config.MODELS_DIR / "dnn_preprocessor.joblib"
METADATA_PATH = config.MODELS_DIR / "model_metadata.json"

COMPARISON_PATH = config.METRICS_DIR / "test_comparison.csv"
REPORTS_PATH = config.METRICS_DIR / "test_classification_reports.json"
CONFUSION_PATH = config.METRICS_DIR / "test_confusion_matrices.json"
SUMMARY_PATH = config.METRICS_DIR / "final_training_summary.json"
RF_CM_FIGURE = config.FIGURES_DIR / "11_rf_test_confusion_matrix.png"
DNN_CM_FIGURE = config.FIGURES_DIR / "12_dnn_test_confusion_matrix.png"
ABLATION_FIGURE = config.FIGURES_DIR / "13_scenario_b_ablation.png"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_scenario(use_period_grades):
    """Scenario A from the saved split files; Scenario B rebuilt in memory with the same
    stratified split call (same target, test size and seed), then checked against A."""
    if use_period_grades:
        X_train, X_test, y_train, y_test = _split(load_raw(), use_period_grades=True)
        X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
        y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)
    else:
        X_train, X_test, y_train, y_test = load_split(use_period_grades=False)

    numeric, categorical = config.feature_columns(use_period_grades)
    expected_cols = numeric + categorical
    n_raw = EXPECTED[use_period_grades]["raw"]
    if X_train.shape != (N_TRAIN, n_raw) or X_test.shape != (N_TEST, n_raw):
        raise ValueError(f"Scenario {config.scenario_name(use_period_grades)}: unexpected shapes "
                         f"{X_train.shape}, {X_test.shape}.")
    if list(X_train.columns) != expected_cols or list(X_test.columns) != expected_cols:
        raise ValueError("Unexpected feature columns.")
    if config.TARGET_SOURCE_COLUMN in expected_cols or config.TARGET_COLUMN in expected_cols:
        raise ValueError("Target information found among the input features.")
    has_period = set(config.PERIOD_GRADE_COLUMNS) <= set(expected_cols)
    if has_period != use_period_grades:
        raise ValueError("G1/G2 presence does not match the scenario.")
    return X_train, X_test, y_train, y_test


def check_same_split(scenario_a, scenario_b):
    """Scenario B must contain exactly the same students, in the same order, as Scenario A."""
    for part, a_X, b_X, a_y, b_y in [("train", scenario_a[0], scenario_b[0], scenario_a[2], scenario_b[2]),
                                     ("test", scenario_a[1], scenario_b[1], scenario_a[3], scenario_b[3])]:
        same_features = b_X[a_X.columns].astype(str).equals(a_X.astype(str))
        same_labels = np.array_equal(a_y.to_numpy(), b_y.to_numpy())
        if not (same_features and same_labels):
            raise ValueError(f"Scenario B {part} rows differ from Scenario A.")


# ---------------------------------------------------------------------------
# Training (test data is never passed to these functions)
# ---------------------------------------------------------------------------
def train_random_forest(X_train, y_train, use_period_grades):
    """Fit the full RF pipeline (preprocessing + selection + forest) on all training rows."""
    pipeline = build_rf_pipeline(use_period_grades, seed=config.RANDOM_STATE).set_params(**RF_PARAMS)
    pipeline.fit(X_train, y_train)
    n_encoded = len(pipeline["pre"].get_feature_names_out())
    if n_encoded != EXPECTED[use_period_grades]["encoded"]:
        raise ValueError(f"RF pipeline produced {n_encoded} encoded features.")
    return pipeline


def train_final_dnn(X_train, y_train, use_period_grades):
    """Fit a preprocessor on all training rows, then train the DNN for a fixed number of epochs."""
    preprocessor = build_preprocessor(use_period_grades)
    X_train_t = preprocessor.fit_transform(X_train).astype("float32")
    if X_train_t.shape != (N_TRAIN, EXPECTED[use_period_grades]["encoded"]) or not np.isfinite(X_train_t).all():
        raise ValueError(f"Unexpected DNN training matrix: {X_train_t.shape}.")

    keras.backend.clear_session()
    keras.utils.set_random_seed(config.RANDOM_STATE)
    class_weight = balanced_class_weights(y_train)
    model = build_dnn(X_train_t.shape[1], n_classes=len(CLASS_LABELS), **DNN_PARAMS)
    try:
        history = model.fit(X_train_t, np.asarray(y_train), epochs=DNN_EPOCHS, batch_size=DNN_BATCH_SIZE,
                            class_weight=class_weight, callbacks=[keras.callbacks.TerminateOnNaN()], verbose=0)
    except Exception as error:
        raise RuntimeError(f"Final DNN training failed: {error}") from error
    losses = history.history["loss"]
    if len(losses) != DNN_EPOCHS or not np.isfinite(losses).all():
        raise RuntimeError(f"DNN trained for {len(losses)} epochs or produced a non-finite loss.")
    return model, preprocessor, class_weight, history.history


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def predict_dnn(model, preprocessor, X):
    probabilities = model.predict(preprocessor.transform(X).astype("float32"), verbose=0)
    if probabilities.shape != (len(X), len(CLASS_LABELS)) or not np.isfinite(probabilities).all():
        raise ValueError(f"Unexpected DNN output shape {probabilities.shape}.")
    return probabilities.argmax(axis=1)


def check_predictions(y_pred, n):
    if y_pred.shape != (n,) or not set(np.unique(y_pred)) <= set(CLASS_LABELS):
        raise ValueError("Predictions have the wrong shape or contain invalid labels.")


def test_metrics(y_true, y_pred):
    report = classification_report(y_true, y_pred, labels=CLASS_LABELS, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=CLASS_LABELS, average="weighted", zero_division=0)),
        "report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASS_LABELS).tolist(),
    }


def comparison_row(scenario, model_name, metrics, cv_reference):
    row = {"scenario": scenario, "model": model_name, "accuracy": metrics["accuracy"],
           "macro_f1": metrics["macro_f1"], "weighted_f1": metrics["weighted_f1"]}
    for name in CLASS_NAMES:
        for key, label in (("precision", "precision"), ("recall", "recall"), ("f1-score", "f1")):
            row[f"{name.lower()}_{label}"] = metrics["report"][name][key]
    row["cv_macro_f1_reference"] = cv_reference
    return row


def cv_references():
    """Mean CV macro-F1 of the chosen configurations from Stages 5 and 7 (training split only)."""
    rf = pd.read_csv(RF_CV_RESULTS_PATH)
    rf_row = rf[(rf["param_select__k"].astype(str) == "all") & (rf["param_model__n_estimators"] == 500)
                & rf["param_model__max_depth"].isna() & (rf["param_model__min_samples_leaf"] == 3)]
    dnn_row = pd.read_csv(DNN_CV_RESULTS_PATH).set_index("config").loc["candidate_7"]
    if len(rf_row) != 1:
        raise ValueError("Chosen RF configuration not found in the Stage 5 CV results.")
    return {
        "random_forest": {"source": "Stage 5 GridSearchCV row (seed 42)",
                          "mean_cv_macro_f1": float(rf_row["mean_test_score"].iloc[0]),
                          "std_cv_macro_f1": float(rf_row["std_test_score"].iloc[0])},
        "dnn": {"source": "Stage 7 candidate_7 (5-fold CV with early stopping)",
                "mean_cv_macro_f1": float(dnn_row["mean_macro_f1"]),
                "std_cv_macro_f1": float(dnn_row["std_macro_f1"]),
                "mean_cv_low_recall": float(dnn_row["mean_low_recall"]),
                "mean_best_epoch": float(dnn_row["mean_best_epoch"])},
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_confusion_matrix(cm, title, path):
    cm = np.array(cm)
    row_share = cm / cm.sum(axis=1, keepdims=True)
    labels = np.array([[f"{cm[i, j]}\n({row_share[i, j]:.0%})" for j in range(3)] for i in range(3)])
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(row_share, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1, cbar_kws={"label": "Share of true class"},
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, linewidths=1, linecolor="white",
                annot_kws={"size": 12}, ax=ax)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ablation(comparison, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    colors = {"A": "#2a78d6", "B": "#eb6834"}
    labels = {"A": "Scenario A (no G1/G2)", "B": "Scenario B (with G1/G2)"}
    x = np.arange(2)
    for ax, metric, title in [(axes[0], "macro_f1", "Test macro-F1"), (axes[1], "low_recall", "Test Low-class recall")]:
        for offset, scenario in [(-0.18, "A"), (0.18, "B")]:
            values = [comparison.set_index(["scenario", "model"]).loc[(scenario, m), metric]
                      for m in ("Random Forest", "DNN")]
            bars = ax.bar(x + offset, values, width=0.34, color=colors[scenario], label=labels[scenario])
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=10)
        ax.set_xticks(x, ["Random Forest", "DNN"])
        ax.set_ylim(0, 1.08)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Score on the 130-row held-out test set")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Ablation: effect of adding previous-period grades G1/G2", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def save_production_models(rf_pipeline, dnn_model, dnn_preprocessor, class_weight):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_pipeline, RF_MODEL_PATH)
    dnn_model.save(DNN_MODEL_PATH)
    joblib.dump(dnn_preprocessor, DNN_PREPROCESSOR_PATH)
    numeric, categorical = config.feature_columns(False)
    metadata = {
        "project": "Student Academic Performance Prediction Using Deep Neural Networks",
        "scenario": "A",
        "scenario_description": "Early-warning model: G1 and G2 are NOT inputs.",
        "warning": "Scenario B (with G1/G2) was an ablation experiment only. The production app must not "
                   "ask for or use G1/G2, and no Scenario B model is saved.",
        "target_column": config.TARGET_COLUMN,
        "target_source": config.TARGET_SOURCE_COLUMN,
        "class_mapping": {str(c): {"name": config.CLASS_NAMES[c], "g3_range": list(config.GRADE_CATEGORIES[c][1])}
                          for c in CLASS_LABELS},
        "features": {"numeric": numeric, "categorical": categorical, "n_raw_features": len(numeric + categorical),
                     "n_encoded_features": int(len(dnn_preprocessor.get_feature_names_out()))},
        "n_training_rows": N_TRAIN,
        "random_seed": config.RANDOM_STATE,
        "final_training_date": date.today().isoformat(),
        "files": {
            "random_forest": {"path": "models/random_forest.joblib",
                              "usage": "Complete pipeline: call predict / predict_proba on RAW feature DataFrames."},
            "dnn": {"path": "models/dnn.keras",
                    "usage": "Expects inputs transformed by models/dnn_preprocessor.joblib (float32)."},
            "dnn_preprocessor": {"path": "models/dnn_preprocessor.joblib",
                                 "usage": "ColumnTransformer for the DNN only; not interchangeable with the RF pipeline."},
        },
        "random_forest": {"params": {k: v for k, v in RF_PARAMS.items()}, "random_state": config.RANDOM_STATE},
        "dnn": {"architecture": {**{k: list(v) if isinstance(v, tuple) else v for k, v in DNN_PARAMS.items()},
                                 "activation": "relu", "output": "softmax", "n_classes": len(CLASS_LABELS)},
                "training": {"epochs": DNN_EPOCHS, "batch_size": DNN_BATCH_SIZE, "optimizer": "Adam",
                             "loss": "sparse_categorical_crossentropy", "early_stopping": False,
                             "class_weight": {config.CLASS_NAMES[c]: w for c, w in class_weight.items()}}},
        "versions": {"python_sklearn": sklearn.__version__, "tensorflow": tf.__version__, "keras": keras.__version__},
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))


# ---------------------------------------------------------------------------
def main():
    # 1. Data
    scenario_a = load_scenario(use_period_grades=False)
    scenario_b = load_scenario(use_period_grades=True)
    check_same_split(scenario_a, scenario_b)
    print(f"Scenario A: train {scenario_a[0].shape}, test {scenario_a[1].shape}; "
          f"Scenario B: train {scenario_b[0].shape}, test {scenario_b[1].shape} (same rows verified)")

    # 2. Train all four models on training data only
    models = {}
    for scenario, use_pg, (X_train, _, y_train, _) in [("A", False, scenario_a), ("B", True, scenario_b)]:
        rf = train_random_forest(X_train, y_train, use_pg)
        dnn, dnn_pre, class_weight, history = train_final_dnn(X_train, y_train, use_pg)
        models[scenario] = {"rf": rf, "dnn": dnn, "dnn_pre": dnn_pre, "class_weight": class_weight, "history": history}
        print(f"Scenario {scenario}: RF and DNN trained ({DNN_EPOCHS} epochs, final training loss "
              f"{history['loss'][-1]:.4f})")

    # 3. Single evaluation on the held-out test split (after all training is finished)
    references = cv_references()
    results, rows = {}, []
    for scenario, (_, X_test, _, y_test) in [("A", scenario_a), ("B", scenario_b)]:
        m = models[scenario]
        predictions = {"Random Forest": m["rf"].predict(X_test),
                       "DNN": predict_dnn(m["dnn"], m["dnn_pre"], X_test)}
        for model_name, y_pred in predictions.items():
            check_predictions(y_pred, N_TEST)
            key = f"scenario_{scenario.lower()}_{'random_forest' if model_name == 'Random Forest' else 'dnn'}"
            results[key] = test_metrics(y_test, y_pred)
            ref = references["random_forest" if model_name == "Random Forest" else "dnn"]["mean_cv_macro_f1"]
            rows.append(comparison_row(scenario, model_name, results[key], ref if scenario == "A" else np.nan))
    comparison = pd.DataFrame(rows)

    # 4. Save production models (Scenario A only), metrics and figures
    save_production_models(models["A"]["rf"], models["A"]["dnn"], models["A"]["dnn_pre"], models["A"]["class_weight"])
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_PATH, index=False)
    REPORTS_PATH.write_text(json.dumps({k: v["report"] for k, v in results.items()}, indent=2))
    CONFUSION_PATH.write_text(json.dumps({"labels": CLASS_NAMES, "rows": "true class", "columns": "predicted class",
                                          **{k: v["confusion_matrix"] for k, v in results.items()}}, indent=2))
    summary = {
        "test_set_used_for_training": False,
        "test_set_used_for_tuning": False,
        "test_set_evaluations": "single evaluation after all models were trained",
        "n_train": N_TRAIN, "n_test": N_TEST,
        "scenario_b_same_rows_as_a": True,
        "random_forest_params": RF_PARAMS,
        "dnn_params": {**{k: list(v) if isinstance(v, tuple) else v for k, v in DNN_PARAMS.items()},
                       "epochs": DNN_EPOCHS, "batch_size": DNN_BATCH_SIZE, "early_stopping": False,
                       "class_weight": "balanced, from all 519 training labels"},
        "random_seed": config.RANDOM_STATE,
        "dnn_final_training_loss": {s: [float(v) for v in models[s]["history"]["loss"]] for s in ("A", "B")},
        "cv_references_scenario_a": references,
        "test_results": {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"], "weighted_f1": v["weighted_f1"],
                             "low_recall": v["report"]["Low"]["recall"], "confusion_matrix": v["confusion_matrix"]}
                         for k, v in results.items()},
        "saved_models": [str(p.relative_to(config.PROJECT_ROOT)) for p in
                         (RF_MODEL_PATH, DNN_MODEL_PATH, DNN_PREPROCESSOR_PATH, METADATA_PATH)],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    comparison["low_recall"] = comparison["low_recall"].astype(float)
    plot_confusion_matrix(results["scenario_a_random_forest"]["confusion_matrix"],
                          "Random Forest: held-out test set (Scenario A, n = 130)", RF_CM_FIGURE)
    plot_confusion_matrix(results["scenario_a_dnn"]["confusion_matrix"],
                          "DNN: held-out test set (Scenario A, n = 130)", DNN_CM_FIGURE)
    plot_ablation(comparison, ABLATION_FIGURE)

    print("\nTest results (130 held-out rows):")
    print(comparison[["scenario", "model", "accuracy", "macro_f1", "weighted_f1", "low_precision", "low_recall",
                      "cv_macro_f1_reference"]].round(4).to_string(index=False))
    for key, value in results.items():
        print(f"  {key} confusion matrix (rows true L/M/H): {value['confusion_matrix']}")
    for path in (RF_MODEL_PATH, DNN_MODEL_PATH, DNN_PREPROCESSOR_PATH, METADATA_PATH, COMPARISON_PATH, REPORTS_PATH,
                 CONFUSION_PATH, SUMMARY_PATH, RF_CM_FIGURE, DNN_CM_FIGURE, ABLATION_FIGURE):
        print("Saved:", path.relative_to(config.PROJECT_ROOT))


if __name__ == "__main__":
    main()

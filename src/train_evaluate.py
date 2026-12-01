"""Stage 8: train the final models on the full training split, evaluate them ONCE
on the held-out test split, and run the Scenario B (with G1/G2) ablation.

The hyperparameters were fixed in Stages 5 and 7, before the test set was used.
Nothing here is tuned. Both scenarios' models are saved: Scenario A to models/,
Scenario B to models/scenario_b/. config.USE_PERIOD_GRADES picks which one the app loads.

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
from src.data import build_preprocessor, load_raw, load_split, split_data
from src.dnn import DNN_CV_RESULTS_PATH, balanced_class_weights, build_dnn
from src.random_forest import RF_CV_RESULTS_PATH, build_rf_pipeline

CLASS_LABELS = config.CLASS_LABELS
CLASS_NAMES = ["Low", "Medium", "High"]

# Final hyperparameters (chosen with cross-validation before looking at the test set)
RF_PARAMS = {"select__k": "all", "model__n_estimators": 500, "model__max_depth": None,
             "model__min_samples_leaf": 3, "model__class_weight": "balanced"}
DNN_PARAMS = {"hidden_units": (128, 64), "dropout": 0.4, "learning_rate": 1e-3, "l2": 1e-3}
DNN_EPOCHS = 23  # mean best epoch in Stage 7 CV (23.2); no early stopping in final training
DNN_BATCH_SIZE = 32
N_TRAIN, N_TEST = 519, 130

COMPARISON_PATH = config.METRICS_DIR / "test_comparison.csv"
REPORTS_PATH = config.METRICS_DIR / "test_classification_reports.json"
CONFUSION_PATH = config.METRICS_DIR / "test_confusion_matrices.json"
SUMMARY_PATH = config.METRICS_DIR / "final_training_summary.json"
RF_CM_FIGURE = config.FIGURES_DIR / "11_rf_test_confusion_matrix.png"
DNN_CM_FIGURE = config.FIGURES_DIR / "12_dnn_test_confusion_matrix.png"
ABLATION_FIGURE = config.FIGURES_DIR / "13_scenario_b_ablation.png"


def load_scenario_b():
    """Scenario B is rebuilt with the same split call (same target, test size and seed) and
    then checked: it must contain exactly the same students, in the same order, as Scenario A."""
    X_train_a, X_test_a, y_train_a, y_test_a = load_split()
    X_train, X_test, y_train, y_test = split_data(load_raw(), use_period_grades=True)
    X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    y_train, y_test = y_train.reset_index(drop=True), y_test.reset_index(drop=True)

    same_train = X_train[X_train_a.columns].astype(str).equals(X_train_a.astype(str)) and y_train.equals(y_train_a)
    same_test = X_test[X_test_a.columns].astype(str).equals(X_test_a.astype(str)) and y_test.equals(y_test_a)
    if not (same_train and same_test):
        raise ValueError("Scenario B rows differ from Scenario A.")
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Training (the test data is never passed to these functions)
# ---------------------------------------------------------------------------
def train_random_forest(X_train, y_train, use_period_grades):
    """Fit the complete RF pipeline (preprocessing + selection + forest) on all training rows."""
    pipeline = build_rf_pipeline(use_period_grades, seed=config.RANDOM_STATE).set_params(**RF_PARAMS)
    return pipeline.fit(X_train, y_train)


def train_final_dnn(X_train, y_train, use_period_grades):
    """Fit a preprocessor on all training rows, then train the DNN for a fixed 23 epochs."""
    preprocessor = build_preprocessor(use_period_grades)
    X_train_t = preprocessor.fit_transform(X_train).astype("float32")

    keras.backend.clear_session()
    keras.utils.set_random_seed(config.RANDOM_STATE)
    class_weight = balanced_class_weights(y_train)
    model = build_dnn(X_train_t.shape[1], **DNN_PARAMS)
    history = model.fit(X_train_t, np.asarray(y_train), epochs=DNN_EPOCHS, batch_size=DNN_BATCH_SIZE,
                        class_weight=class_weight, callbacks=[keras.callbacks.TerminateOnNaN()], verbose=0)
    return model, preprocessor, class_weight, history.history["loss"]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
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
        row[f"{name.lower()}_precision"] = metrics["report"][name]["precision"]
        row[f"{name.lower()}_recall"] = metrics["report"][name]["recall"]
        row[f"{name.lower()}_f1"] = metrics["report"][name]["f1-score"]
    row["cv_macro_f1_reference"] = cv_reference
    return row


def cv_references():
    """Mean CV macro-F1 of the chosen configurations from Stages 5 and 7 (training split only)."""
    rf = pd.read_csv(RF_CV_RESULTS_PATH)
    rf_row = rf[(rf["param_select__k"].astype(str) == "all") & (rf["param_model__n_estimators"] == 500)
                & rf["param_model__max_depth"].isna() & (rf["param_model__min_samples_leaf"] == 3)].iloc[0]
    dnn_row = pd.read_csv(DNN_CV_RESULTS_PATH).set_index("config").loc["candidate_7"]
    return {
        "random_forest": {"source": "Stage 5 GridSearchCV row (seed 42)",
                          "mean_cv_macro_f1": float(rf_row["mean_test_score"]),
                          "std_cv_macro_f1": float(rf_row["std_test_score"])},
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
    sns.heatmap(row_share, annot=labels, fmt="", cmap="Blues", vmin=0, vmax=1,
                cbar_kws={"label": "Share of true class"}, xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=1, linecolor="white", annot_kws={"size": 12}, ax=ax)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ablation(comparison, path):
    table = comparison.set_index(["scenario", "model"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    colors = {"A": "#2a78d6", "B": "#eb6834"}
    labels = {"A": "Scenario A (no G1/G2)", "B": "Scenario B (with G1/G2)"}
    x = np.arange(2)
    for ax, metric, title in [(axes[0], "macro_f1", "Test macro-F1"), (axes[1], "low_recall", "Test Low-class recall")]:
        for offset, scenario in [(-0.18, "A"), (0.18, "B")]:
            values = [table.loc[(scenario, "Random Forest"), metric], table.loc[(scenario, "DNN"), metric]]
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
# Saving the models of one scenario (A -> models/, B -> models/scenario_b/)
# ---------------------------------------------------------------------------
SCENARIO_DESCRIPTIONS = {
    "A": "Early-warning model: G1 and G2 are NOT inputs.",
    "B": "Model with previous-period grades: G1 and G2 ARE inputs (G3 never is).",
}


def save_production_models(scenario, rf_pipeline, dnn_model, dnn_preprocessor, class_weight):
    paths = config.model_paths(scenario)
    paths["rf"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_pipeline, paths["rf"])
    dnn_model.save(paths["dnn"])
    joblib.dump(dnn_preprocessor, paths["dnn_preprocessor"])

    numeric, categorical = config.feature_columns(use_period_grades=(scenario == "B"))
    class_mapping = {}
    for c in CLASS_LABELS:
        name, g3_range = config.GRADE_CATEGORIES[c]
        class_mapping[str(c)] = {"name": name, "g3_range": list(g3_range)}
    metadata = {
        "project": "Student Academic Performance Prediction Using Deep Neural Networks",
        "scenario": scenario,
        "scenario_description": SCENARIO_DESCRIPTIONS[scenario],
        "target_column": config.TARGET_COLUMN,
        "target_source": config.TARGET_SOURCE_COLUMN,
        "class_mapping": class_mapping,
        "features": {"numeric": numeric, "categorical": categorical, "n_raw_features": len(numeric + categorical),
                     "n_encoded_features": int(len(dnn_preprocessor.get_feature_names_out()))},
        "n_training_rows": N_TRAIN,
        "random_seed": config.RANDOM_STATE,
        "final_training_date": date.today().isoformat(),
        "files": {
            "random_forest": {"path": relative(paths["rf"]),
                              "usage": "Complete pipeline: call predict / predict_proba on RAW feature DataFrames."},
            "dnn": {"path": relative(paths["dnn"]),
                    "usage": f"Expects inputs transformed by {relative(paths['dnn_preprocessor'])} (float32)."},
            "dnn_preprocessor": {"path": relative(paths["dnn_preprocessor"]),
                                 "usage": "ColumnTransformer for the DNN only; not interchangeable with the RF pipeline."},
        },
        "random_forest": {"params": RF_PARAMS, "random_state": config.RANDOM_STATE},
        "dnn": {"architecture": {"hidden_units": list(DNN_PARAMS["hidden_units"]), "dropout": DNN_PARAMS["dropout"],
                                 "learning_rate": DNN_PARAMS["learning_rate"], "l2": DNN_PARAMS["l2"],
                                 "activation": "relu", "output": "softmax", "n_classes": len(CLASS_LABELS)},
                "training": {"epochs": DNN_EPOCHS, "batch_size": DNN_BATCH_SIZE, "optimizer": "Adam",
                             "loss": "sparse_categorical_crossentropy", "early_stopping": False,
                             "class_weight": {config.CLASS_NAMES[c]: w for c, w in class_weight.items()}}},
        "versions": {"python_sklearn": sklearn.__version__, "tensorflow": tf.__version__, "keras": keras.__version__},
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2))


def relative(path):
    return str(path.relative_to(config.PROJECT_ROOT))


def main():
    # 1. Data: Scenario A from the saved split, Scenario B with the same students plus G1/G2
    scenarios = {"A": load_split(), "B": load_scenario_b()}
    print(f"Scenario A: train {scenarios['A'][0].shape}, test {scenarios['A'][1].shape}; "
          f"Scenario B: train {scenarios['B'][0].shape}, test {scenarios['B'][1].shape} (same rows verified)")

    # 2. Train all four models on training data only
    models = {}
    for scenario, use_period_grades in (("A", False), ("B", True)):
        X_train, _, y_train, _ = scenarios[scenario]
        rf = train_random_forest(X_train, y_train, use_period_grades)
        dnn, dnn_pre, class_weight, losses = train_final_dnn(X_train, y_train, use_period_grades)
        models[scenario] = {"rf": rf, "dnn": dnn, "dnn_pre": dnn_pre, "class_weight": class_weight, "losses": losses}
        print(f"Scenario {scenario}: RF and DNN trained ({DNN_EPOCHS} epochs, final training loss {losses[-1]:.4f})")

    # 3. Single evaluation on the held-out test split (after all training is finished)
    references = cv_references()
    results, rows = {}, []
    for scenario in ("A", "B"):
        _, X_test, _, y_test = scenarios[scenario]
        m = models[scenario]
        dnn_probabilities = m["dnn"].predict(m["dnn_pre"].transform(X_test).astype("float32"), verbose=0)
        predictions = {"random_forest": ("Random Forest", m["rf"].predict(X_test)),
                       "dnn": ("DNN", dnn_probabilities.argmax(axis=1))}
        for key, (model_name, y_pred) in predictions.items():
            result_key = f"scenario_{scenario.lower()}_{key}"
            results[result_key] = test_metrics(y_test, y_pred)
            cv_reference = references[key]["mean_cv_macro_f1"] if scenario == "A" else np.nan
            rows.append(comparison_row(scenario, model_name, results[result_key], cv_reference))
    comparison = pd.DataFrame(rows)

    # 4. Save the models of both scenarios, metrics and figures
    for scenario in ("A", "B"):
        m = models[scenario]
        save_production_models(scenario, m["rf"], m["dnn"], m["dnn_pre"], m["class_weight"])
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_PATH, index=False)
    REPORTS_PATH.write_text(json.dumps({k: v["report"] for k, v in results.items()}, indent=2))
    confusion = {"labels": CLASS_NAMES, "rows": "true class", "columns": "predicted class"}
    for key, value in results.items():
        confusion[key] = value["confusion_matrix"]
    CONFUSION_PATH.write_text(json.dumps(confusion, indent=2))

    test_results = {}
    for key, value in results.items():
        test_results[key] = {"accuracy": value["accuracy"], "macro_f1": value["macro_f1"],
                             "weighted_f1": value["weighted_f1"], "low_recall": value["report"]["Low"]["recall"],
                             "confusion_matrix": value["confusion_matrix"]}
    summary = {
        "test_set_used_for_training": False,
        "test_set_used_for_tuning": False,
        "test_set_evaluations": "single evaluation after all models were trained",
        "n_train": N_TRAIN, "n_test": N_TEST,
        "scenario_b_same_rows_as_a": True,
        "random_forest_params": RF_PARAMS,
        "dnn_params": {"hidden_units": list(DNN_PARAMS["hidden_units"]), "dropout": DNN_PARAMS["dropout"],
                       "learning_rate": DNN_PARAMS["learning_rate"], "l2": DNN_PARAMS["l2"],
                       "epochs": DNN_EPOCHS, "batch_size": DNN_BATCH_SIZE, "early_stopping": False,
                       "class_weight": "balanced, from all 519 training labels"},
        "random_seed": config.RANDOM_STATE,
        "dnn_final_training_loss": {s: [float(v) for v in models[s]["losses"]] for s in ("A", "B")},
        "cv_references_scenario_a": references,
        "test_results": test_results,
        "saved_models": {s: [relative(p) for p in config.model_paths(s).values()] for s in ("A", "B")},
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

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


if __name__ == "__main__":
    main()

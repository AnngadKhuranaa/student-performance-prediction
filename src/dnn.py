"""Stage 6: first DNN baseline (no tuning).

Uses the Scenario A TRAINING split only. It is divided once into an inner
training part (80%) and a validation part (20%). The preprocessor is fitted on
the inner training part only. The held-out test split is not used.

Run from the project root:
    python -m src.dnn
"""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow C++ info messages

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
from src.data import load_split
from src.preprocessing import build_preprocessor

USE_PERIOD_GRADES = False  # Scenario A
CLASS_LABELS = sorted(config.CLASS_NAMES)  # [0, 1, 2]

# Architecture (baseline, not tuned)
HIDDEN_UNITS = (64, 32)
DROPOUT = 0.3
L2 = 1e-4
LEARNING_RATE = 1e-3

# Training
VALIDATION_SIZE = 0.2
MAX_EPOCHS = 200
BATCH_SIZE = 32
EARLY_STOPPING_PATIENCE = 20

LEARNING_CURVES_PATH = config.FIGURES_DIR / "10_dnn_learning_curves.png"
METRICS_PATH = config.METRICS_DIR / "dnn_baseline_metrics.json"
HISTORY_PATH = config.METRICS_DIR / "dnn_training_history.csv"


def build_dnn(input_dim, n_classes=3, hidden_units=HIDDEN_UNITS, dropout=DROPOUT, l2=L2,
              learning_rate=LEARNING_RATE):
    """Feed-forward network: [Dense(ReLU, L2) -> Dropout] per hidden layer -> Dense(softmax)."""
    if not isinstance(input_dim, (int, np.integer)) or input_dim < 1:
        raise ValueError(f"input_dim must be a positive integer, got {input_dim!r}.")
    if n_classes < 2 or not hidden_units or not 0 <= dropout < 1:
        raise ValueError("Need n_classes >= 2, at least one hidden layer and 0 <= dropout < 1.")

    model = keras.Sequential(name="dnn_baseline")
    model.add(keras.Input(shape=(int(input_dim),)))
    for units in hidden_units:
        model.add(keras.layers.Dense(units, activation="relu",
                                     kernel_regularizer=keras.regularizers.l2(l2)))
        model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(n_classes, activation="softmax"))

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def inner_split(X, y):
    """Stratified 80/20 split of the training data into inner-train and validation parts."""
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=VALIDATION_SIZE, stratify=y, random_state=config.RANDOM_STATE)
    for name, part in (("inner training", y_tr), ("validation", y_val)):
        missing = set(CLASS_LABELS) - set(part.unique())
        if missing:
            raise ValueError(f"Classes {sorted(missing)} missing from the {name} partition.")
    return X_tr, X_val, y_tr, y_val


def preprocess(X_tr, X_val):
    """Fit the preprocessor on the inner-training rows only; transform both parts."""
    preprocessor = build_preprocessor(USE_PERIOD_GRADES)
    X_tr_t = preprocessor.fit_transform(X_tr)
    X_val_t = preprocessor.transform(X_val)
    if X_tr_t.shape[1] != X_val_t.shape[1]:
        raise ValueError(f"Feature mismatch: train {X_tr_t.shape}, validation {X_val_t.shape}.")
    if not (np.isfinite(X_tr_t).all() and np.isfinite(X_val_t).all()):
        raise ValueError("Preprocessed data contains NaN or infinite values.")
    return X_tr_t.astype("float32"), X_val_t.astype("float32")


def balanced_class_weights(y):
    """'Balanced' weights n_samples / (n_classes * n_class_samples), as a {class: weight} dict."""
    weights = compute_class_weight("balanced", classes=np.array(CLASS_LABELS), y=np.asarray(y))
    return {int(c): float(w) for c, w in zip(CLASS_LABELS, weights)}


def train(model, X_tr, y_tr, X_val, y_val, class_weight):
    """Train with early stopping on validation loss; return the history as a DataFrame."""
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=EARLY_STOPPING_PATIENCE,
                                      restore_best_weights=True),
        keras.callbacks.TerminateOnNaN(),
    ]
    try:
        history = model.fit(X_tr, np.asarray(y_tr), validation_data=(X_val, np.asarray(y_val)),
                            epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, class_weight=class_weight,
                            callbacks=callbacks, verbose=0)
    except Exception as error:  # TensorFlow raises many error types; re-raise with context
        raise RuntimeError(f"DNN training failed: {error}") from error

    history = pd.DataFrame(history.history)
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    if not np.isfinite(history[["loss", "val_loss"]].to_numpy()).all():
        raise RuntimeError("Training produced a NaN/infinite loss (stopped by TerminateOnNaN).")
    return history


def evaluate(model, X_val, y_val):
    """Validation metrics for the restored (best-epoch) model."""
    probabilities = model.predict(X_val, verbose=0)
    if probabilities.shape != (len(y_val), len(CLASS_LABELS)) or not np.isfinite(probabilities).all():
        raise ValueError(f"Unexpected prediction output: shape {probabilities.shape}.")
    y_pred = probabilities.argmax(axis=1)

    report = classification_report(y_val, y_pred, labels=CLASS_LABELS, output_dict=True, zero_division=0)
    per_class = {config.CLASS_NAMES[c]: {"precision": report[str(c)]["precision"],
                                         "recall": report[str(c)]["recall"],
                                         "f1": report[str(c)]["f1-score"],
                                         "support": int(report[str(c)]["support"])}
                 for c in CLASS_LABELS}
    return {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "macro_f1": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": [config.CLASS_NAMES[c] for c in CLASS_LABELS],
            "rows_true_cols_pred": confusion_matrix(y_val, y_pred, labels=CLASS_LABELS).tolist(),
        },
    }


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


def main():
    keras.utils.set_random_seed(config.RANDOM_STATE)

    X_train, _, y_train, _ = load_split(USE_PERIOD_GRADES)  # test split discarded unused
    X_tr, X_val, y_tr, y_val = inner_split(X_train, y_train)
    X_tr_t, X_val_t = preprocess(X_tr, X_val)
    class_weight = balanced_class_weights(y_tr)

    print(f"Input features: {X_tr_t.shape[1]} | inner training: {len(y_tr)} | validation: {len(y_val)}")
    print("Class counts (inner train / validation):",
          {config.CLASS_NAMES[c]: (int((y_tr == c).sum()), int((y_val == c).sum())) for c in CLASS_LABELS})
    print("Class weights:", {config.CLASS_NAMES[c]: round(w, 3) for c, w in class_weight.items()})

    model = build_dnn(X_tr_t.shape[1], n_classes=len(CLASS_LABELS))
    history = train(model, X_tr_t, y_tr, X_val_t, y_val, class_weight)

    best_row = history.loc[history["val_loss"].idxmin()]
    best_epoch = int(best_row["epoch"])
    stopped_early = len(history) < MAX_EPOCHS
    print(f"Epochs completed: {len(history)} (early stopping {'triggered' if stopped_early else 'not triggered'})")
    print(f"Best epoch: {best_epoch} | val_loss {best_row['val_loss']:.4f} | val_accuracy {best_row['val_accuracy']:.4f}")

    results = evaluate(model, X_val_t, y_val)
    print(f"\nValidation accuracy: {results['accuracy']:.4f} | macro-F1: {results['macro_f1']:.4f}")
    for name, m in results["per_class"].items():
        print(f"  {name:<7} precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
              f"f1 {m['f1']:.3f}  support {m['support']}")
    print("Confusion matrix (rows = true, cols = predicted, order Low/Medium/High):")
    for row in results["confusion_matrix"]["rows_true_cols_pred"]:
        print("  ", row)

    metrics = {
        "scenario": config.scenario_name(USE_PERIOD_GRADES),
        "test_set_used": False,
        "evaluated_on": "inner validation partition (20% of the training split)",
        "random_seed": config.RANDOM_STATE,
        "architecture": {
            "input_dim": int(X_tr_t.shape[1]),
            "hidden_units": list(HIDDEN_UNITS),
            "hidden_activation": "relu",
            "dropout": DROPOUT,
            "l2": L2,
            "output": f"Dense({len(CLASS_LABELS)}, softmax)",
            "n_parameters": int(model.count_params()),
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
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

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    history.to_csv(HISTORY_PATH, index=False)
    plot_learning_curves(history, best_epoch)
    for path in (METRICS_PATH, HISTORY_PATH, LEARNING_CURVES_PATH):
        print("Saved:", path.relative_to(config.PROJECT_ROOT))


if __name__ == "__main__":
    main()

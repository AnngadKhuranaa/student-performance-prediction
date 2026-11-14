"""Stage 9: load the saved Scenario A models and predict one student's performance class.

Used by the Streamlit app (app/streamlit_app.py), but has no Streamlit code itself.
Nothing here fits or changes a model or preprocessor.

Example (from the project root):
    from src.predict import load_artifacts, predict_student
    artifacts = load_artifacts()
    predict_student(student_dict, model="rf", artifacts=artifacts)
"""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd

from src import config

RF_MODEL_PATH = config.MODELS_DIR / "random_forest.joblib"
DNN_MODEL_PATH = config.MODELS_DIR / "dnn.keras"
DNN_PREPROCESSOR_PATH = config.MODELS_DIR / "dnn_preprocessor.joblib"
METADATA_PATH = config.MODELS_DIR / "model_metadata.json"
TEST_SUMMARY_PATH = config.METRICS_DIR / "final_training_summary.json"

MODELS = {"rf": "Random Forest", "dnn": "Deep Neural Network"}
FORBIDDEN_FEATURES = set(config.GRADE_COLUMNS)  # G1, G2, G3: never model inputs in Scenario A


class ArtifactError(RuntimeError):
    """A saved model file is missing, cannot be loaded, or does not match the project."""


def _check_files_exist():
    missing = [p for p in (RF_MODEL_PATH, DNN_MODEL_PATH, DNN_PREPROCESSOR_PATH, METADATA_PATH) if not p.exists()]
    if missing:
        names = ", ".join(str(p.relative_to(config.PROJECT_ROOT)) for p in missing)
        raise ArtifactError(f"Missing model file(s): {names}. Run `python -m src.train_evaluate` first.")


def _input_options(dnn_preprocessor, feature_order):
    """Allowed values for every input feature.

    - Categorical: the categories the saved encoder was fitted on (training data).
    - Numeric: min/max/median of the TRAINING split only, so the form never asks the
      models to extrapolate beyond values they have seen.
    """
    encoder = dnn_preprocessor.named_transformers_["cat"]
    options = {col: {"type": "categorical", "choices": [str(v) for v in cats],
                     "default": None}
               for col, cats in zip(encoder.feature_names_in_, encoder.categories_)}

    train = pd.read_csv(config.split_paths(use_period_grades=False)[0])
    for col in feature_order:
        if col in options:
            options[col]["default"] = str(train[col].mode()[0])
        else:
            options[col] = {"type": "numeric", "min": int(train[col].min()), "max": int(train[col].max()),
                            "default": int(train[col].median())}
    return options


def load_artifacts():
    """Load and cross-check the RF pipeline, DNN, DNN preprocessor and metadata.

    Returns a dict. Raises ArtifactError with a clear message on any problem.
    """
    _check_files_exist()
    try:
        import keras  # imported here so `import src.predict` stays fast

        metadata = json.loads(METADATA_PATH.read_text())
        rf_pipeline = joblib.load(RF_MODEL_PATH)
        dnn_model = keras.models.load_model(DNN_MODEL_PATH)
        dnn_preprocessor = joblib.load(DNN_PREPROCESSOR_PATH)
    except Exception as error:
        raise ArtifactError(f"Could not load the saved models: {error}") from error

    if metadata.get("scenario") != "A":
        raise ArtifactError("The saved models are not Scenario A models.")
    feature_order = metadata["features"]["numeric"] + metadata["features"]["categorical"]
    if feature_order != sum(config.feature_columns(use_period_grades=False), []):
        raise ArtifactError("Metadata feature list does not match the project configuration.")
    if FORBIDDEN_FEATURES & set(feature_order):
        raise ArtifactError("G1/G2/G3 must never be model inputs.")
    for name, fitted in (("Random Forest", rf_pipeline), ("DNN preprocessor", dnn_preprocessor)):
        if list(fitted.feature_names_in_) != feature_order:
            raise ArtifactError(f"{name} expects different input features than the metadata lists.")

    class_ids = sorted(int(c) for c in metadata["class_mapping"])
    if list(rf_pipeline.classes_) != class_ids or dnn_model.output_shape[-1] != len(class_ids):
        raise ArtifactError("Model class order does not match the metadata (expected Low, Medium, High).")

    test_summary = json.loads(TEST_SUMMARY_PATH.read_text()) if TEST_SUMMARY_PATH.exists() else None
    return {
        "rf": rf_pipeline,
        "dnn": dnn_model,
        "dnn_preprocessor": dnn_preprocessor,
        "metadata": metadata,
        "feature_order": feature_order,
        "class_names": [metadata["class_mapping"][str(c)]["name"] for c in class_ids],
        "options": _input_options(dnn_preprocessor, feature_order),
        "test_summary": test_summary,
    }


def _to_dataframe(features_dict, artifacts):
    """Validate one student's raw inputs and return them as a one-row DataFrame in model order."""
    if not isinstance(features_dict, dict):
        raise TypeError("features_dict must be a dict of {feature name: value}.")
    expected = artifacts["feature_order"]
    given = set(features_dict)
    forbidden = sorted(given & FORBIDDEN_FEATURES)
    if forbidden:
        raise ValueError(f"{forbidden} are not accepted: the app predicts without any period grades (Scenario A).")
    missing, unexpected = sorted(set(expected) - given), sorted(given - set(expected))
    if missing or unexpected:
        raise ValueError(f"Invalid features. Missing: {missing or 'none'}; unexpected: {unexpected or 'none'}.")

    row = {}
    for col in expected:
        value, spec = features_dict[col], artifacts["options"][col]
        if spec["type"] == "categorical":
            if str(value) not in spec["choices"]:
                raise ValueError(f"'{col}' must be one of {spec['choices']}, got {value!r}.")
            row[col] = str(value)
        else:
            if isinstance(value, bool) or not float(value).is_integer():
                raise ValueError(f"'{col}' must be a whole number, got {value!r}.")
            if not spec["min"] <= int(value) <= spec["max"]:
                raise ValueError(f"'{col}' must be between {spec['min']} and {spec['max']}, got {value!r}.")
            row[col] = int(value)
    return pd.DataFrame([row], columns=expected)


def predict_student(features_dict, model="rf", artifacts=None):
    """Predict one student's class with the saved Random Forest ("rf") or DNN ("dnn").

    Returns {"model", "class_id", "label", "probabilities": {"Low": p, "Medium": p, "High": p}}.
    Probabilities are the model's estimated class probabilities (not calibrated certainty).
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}, got {model!r}.")
    artifacts = artifacts or load_artifacts()
    X = _to_dataframe(features_dict, artifacts)

    if model == "rf":
        probabilities = artifacts["rf"].predict_proba(X)[0]            # full pipeline on raw features
    else:
        X_encoded = artifacts["dnn_preprocessor"].transform(X).astype("float32")
        probabilities = artifacts["dnn"].predict(X_encoded, verbose=0)[0]

    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(artifacts["class_names"]),) or not np.isfinite(probabilities).all():
        raise RuntimeError(f"Unexpected probability output from {MODELS[model]}: {probabilities}.")
    class_id = int(probabilities.argmax())
    return {
        "model": MODELS[model],
        "class_id": class_id,
        "label": artifacts["class_names"][class_id],
        "probabilities": dict(zip(artifacts["class_names"], probabilities.tolist())),
    }

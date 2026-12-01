"""Stage 9: Student Academic Performance Predictor (Streamlit app).

Launch from the project root:
    .venv/bin/streamlit run app.py

Loads the saved models of the scenario chosen by config.USE_PERIOD_GRADES (src/config.py):
  False -> Scenario A (no G1/G2 inputs), True -> Scenario B (G1/G2 are inputs).
G3 is never an input. Shows the prediction of both the Random Forest and the DNN.
Nothing here trains or changes a model.
"""

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info messages

import joblib
import keras
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.data import load_raw, split_data

MODELS = {"rf": "Random Forest", "dnn": "Deep Neural Network"}
USE_PERIOD_GRADES = config.USE_PERIOD_GRADES
SCENARIO = config.SCENARIO
EXPECTED_NUMERIC, EXPECTED_CATEGORICAL = config.feature_columns(USE_PERIOD_GRADES)
# G3 is never an input; G1/G2 are forbidden only in Scenario A.
FORBIDDEN_FEATURES = set(config.GRADE_COLUMNS) - set(EXPECTED_NUMERIC)
TEST_SUMMARY_PATH = config.METRICS_DIR / "final_training_summary.json"


# ---------------------------------------------------------------------------
# Loading the saved models
# ---------------------------------------------------------------------------
def input_options(dnn_preprocessor, feature_order):
    """Allowed values for every input feature.

    - Categorical: the categories the saved encoder was fitted on (training data).
    - Numeric: min/max/median of the TRAINING split only, so the form never asks the
      models to extrapolate beyond values they have seen.
    """
    options = {}
    encoder = dnn_preprocessor.named_transformers_["cat"]
    for column, categories in zip(encoder.feature_names_in_, encoder.categories_):
        options[column] = {"type": "categorical", "choices": [str(v) for v in categories], "default": None}

    train = split_data(load_raw(), use_period_grades=USE_PERIOD_GRADES)[0]  # training rows only
    for column in feature_order:
        if column in options:
            options[column]["default"] = str(train[column].mode()[0])
        else:
            options[column] = {"type": "numeric", "min": int(train[column].min()), "max": int(train[column].max()),
                               "default": int(train[column].median())}
    return options


def load_artifacts():
    """Load the RF pipeline, DNN, DNN preprocessor and metadata, and check they fit together."""
    for path in (config.RF_MODEL_PATH, config.DNN_MODEL_PATH, config.DNN_PREPROCESSOR_PATH, config.METADATA_PATH):
        if not path.exists():
            raise RuntimeError(f"Missing model file: {path.relative_to(config.PROJECT_ROOT)}. "
                               f"Run `python -m src.train_evaluate` first (it saves Scenario A and B models).")

    metadata = json.loads(config.METADATA_PATH.read_text())
    rf_pipeline = joblib.load(config.RF_MODEL_PATH)
    dnn_model = keras.models.load_model(config.DNN_MODEL_PATH)
    dnn_preprocessor = joblib.load(config.DNN_PREPROCESSOR_PATH)

    # Safety checks: the chosen scenario, its inputs in the right order, classes Low/Medium/High.
    feature_order = metadata["features"]["numeric"] + metadata["features"]["categorical"]
    if metadata["scenario"] != SCENARIO or feature_order != EXPECTED_NUMERIC + EXPECTED_CATEGORICAL:
        raise RuntimeError(f"The saved models are not the expected Scenario {SCENARIO} models.")
    if FORBIDDEN_FEATURES & set(feature_order):
        raise RuntimeError(f"{sorted(FORBIDDEN_FEATURES)} must not be model inputs in Scenario {SCENARIO}.")
    if list(rf_pipeline.feature_names_in_) != feature_order or list(dnn_preprocessor.feature_names_in_) != feature_order:
        raise RuntimeError("A saved model expects different input features than the metadata lists.")
    class_ids = sorted(int(c) for c in metadata["class_mapping"])
    if list(rf_pipeline.classes_) != class_ids or dnn_model.output_shape[-1] != len(class_ids):
        raise RuntimeError("Model class order does not match the metadata (expected Low, Medium, High).")

    test_summary = json.loads(TEST_SUMMARY_PATH.read_text()) if TEST_SUMMARY_PATH.exists() else None
    return {
        "rf": rf_pipeline,
        "dnn": dnn_model,
        "dnn_preprocessor": dnn_preprocessor,
        "metadata": metadata,
        "feature_order": feature_order,
        "class_names": [metadata["class_mapping"][str(c)]["name"] for c in class_ids],
        "options": input_options(dnn_preprocessor, feature_order),
        "test_summary": test_summary,
    }


# ---------------------------------------------------------------------------
# Predicting one student
# ---------------------------------------------------------------------------
def to_dataframe(features, artifacts):
    """Check one student's inputs (30 in Scenario A, 32 in B) and return a one-row DataFrame in model order."""
    expected = artifacts["feature_order"]
    given = set(features)
    forbidden = sorted(given & FORBIDDEN_FEATURES)
    if forbidden:
        raise ValueError(f"{forbidden} are not accepted as inputs in Scenario {SCENARIO}.")
    missing, unexpected = sorted(set(expected) - given), sorted(given - set(expected))
    if missing or unexpected:
        raise ValueError(f"Invalid features. Missing: {missing or 'none'}; unexpected: {unexpected or 'none'}.")

    row = {}
    for column in expected:
        value, spec = features[column], artifacts["options"][column]
        if spec["type"] == "categorical":
            if str(value) not in spec["choices"]:
                raise ValueError(f"'{column}' must be one of {spec['choices']}, got {value!r}.")
            row[column] = str(value)
        else:
            if isinstance(value, bool) or not float(value).is_integer():
                raise ValueError(f"'{column}' must be a whole number, got {value!r}.")
            if not spec["min"] <= int(value) <= spec["max"]:
                raise ValueError(f"'{column}' must be between {spec['min']} and {spec['max']}, got {value!r}.")
            row[column] = int(value)
    return pd.DataFrame([row], columns=expected)


def predict_student(features, model, artifacts):
    """Predict one student's class with the Random Forest ("rf") or the DNN ("dnn").

    Returns {"model", "class_id", "label", "probabilities": {"Low": p, "Medium": p, "High": p}}.
    The probabilities are model estimates, not calibrated certainty.
    """
    X = to_dataframe(features, artifacts)
    if model == "rf":
        probabilities = artifacts["rf"].predict_proba(X)[0]  # the pipeline preprocesses the raw inputs itself
    else:
        X_encoded = artifacts["dnn_preprocessor"].transform(X).astype("float32")
        probabilities = artifacts["dnn"].predict(X_encoded, verbose=0)[0]

    probabilities = np.asarray(probabilities, dtype=float)
    class_id = int(probabilities.argmax())
    return {
        "model": MODELS[model],
        "class_id": class_id,
        "label": artifacts["class_names"][class_id],
        "probabilities": dict(zip(artifacts["class_names"], probabilities.tolist())),
    }


# ---------------------------------------------------------------------------
# Display text (labels and value descriptions from data/raw/student.txt).
# Allowed values, ranges and defaults come from the saved models, not from here.
# ---------------------------------------------------------------------------
SECTIONS = {
    "School and personal background": ["school", "sex", "age", "address", "reason", "traveltime",
                                       "nursery", "higher", "romantic", "health"],
    "Family background": ["famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "guardian", "famrel",
                          "internet"],
    "Study habits and support": ["studytime", "failures", "absences", "schoolsup", "famsup", "paid",
                                 "activities"],
    "Free time and lifestyle": ["freetime", "goout", "Dalc", "Walc"],
}
if USE_PERIOD_GRADES:
    SECTIONS["Previous grades (0-20 scale)"] = list(config.PERIOD_GRADE_COLUMNS)

LABELS = {
    "school": "School", "sex": "Sex", "age": "Age (years)", "address": "Home address",
    "reason": "Reason for choosing this school", "traveltime": "Home-to-school travel time",
    "nursery": "Attended nursery school", "higher": "Wants to take higher education",
    "romantic": "In a romantic relationship", "health": "Current health status",
    "famsize": "Family size", "Pstatus": "Parents' cohabitation status", "Medu": "Mother's education",
    "Fedu": "Father's education", "Mjob": "Mother's job", "Fjob": "Father's job", "guardian": "Guardian",
    "famrel": "Quality of family relationships", "internet": "Internet access at home",
    "studytime": "Weekly study time", "failures": "Number of past class failures",
    "absences": "Number of school absences", "schoolsup": "Extra educational support from school",
    "famsup": "Family educational support", "paid": "Extra paid classes (Portuguese)",
    "activities": "Extra-curricular activities", "freetime": "Free time after school",
    "goout": "Going out with friends", "Dalc": "Workday alcohol consumption",
    "Walc": "Weekend alcohol consumption",
    "G1": "First-period grade (G1)", "G2": "Second-period grade (G2)",
}

EDUCATION = {0: "None", 1: "Primary (4th grade)", 2: "5th to 9th grade", 3: "Secondary", 4: "Higher education"}
LOW_HIGH = {1: "1 - very low", 2: "2 - low", 3: "3 - medium", 4: "4 - high", 5: "5 - very high"}
BAD_GOOD = {1: "1 - very bad", 2: "2 - bad", 3: "3 - average", 4: "4 - good", 5: "5 - very good"}
JOBS = {"at_home": "At home", "health": "Health care", "other": "Other", "services": "Civil services",
        "teacher": "Teacher"}
YES_NO = {"yes": "Yes", "no": "No"}
VALUE_LABELS = {
    "school": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"},
    "sex": {"F": "Female", "M": "Male"},
    "address": {"U": "Urban", "R": "Rural"},
    "reason": {"course": "Course preference", "home": "Close to home", "reputation": "School reputation",
               "other": "Other"},
    "famsize": {"LE3": "3 or fewer members", "GT3": "More than 3 members"},
    "Pstatus": {"T": "Living together", "A": "Living apart"},
    "guardian": {"mother": "Mother", "father": "Father", "other": "Other"},
    "Mjob": JOBS, "Fjob": JOBS, "Medu": EDUCATION, "Fedu": EDUCATION,
    "traveltime": {1: "Less than 15 min", 2: "15 to 30 min", 3: "30 min to 1 hour", 4: "More than 1 hour"},
    "studytime": {1: "Less than 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "More than 10 hours"},
    "failures": {0: "0", 1: "1", 2: "2", 3: "3 or more"},
    "famrel": {1: "1 - very bad", 2: "2 - bad", 3: "3 - average", 4: "4 - good", 5: "5 - excellent"},
    "health": BAD_GOOD, "freetime": LOW_HIGH, "goout": LOW_HIGH, "Dalc": LOW_HIGH, "Walc": LOW_HIGH,
    "nursery": YES_NO, "higher": YES_NO, "romantic": YES_NO, "internet": YES_NO,
    "schoolsup": YES_NO, "famsup": YES_NO, "paid": YES_NO, "activities": YES_NO,
}
FREE_NUMBER_INPUTS = {"age", "absences", "G1", "G2"}  # typed number inputs; every other field is a dropdown

CATEGORY_TEXT = {
    "Low": "G3 0-9: at risk of failing the course",
    "Medium": "G3 10-13: passing, average performance",
    "High": "G3 14-20: good to excellent performance",
}
CATEGORY_BOX = {"Low": st.error, "Medium": st.warning, "High": st.success}


# ---------------------------------------------------------------------------
# User interface
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the saved models...")
def get_artifacts():
    """Load the models once and reuse them for every prediction."""
    return load_artifacts()


def input_widget(column, feature, spec):
    """One form control. Choices and limits come from the saved models / training data."""
    label = LABELS[feature]
    names = VALUE_LABELS.get(feature, {})
    if feature in FREE_NUMBER_INPUTS:
        return column.number_input(label, min_value=spec["min"], max_value=spec["max"], value=spec["default"],
                                   step=1, help=f"Allowed range: {spec['min']} to {spec['max']} "
                                                f"(values seen in the training data).")
    if spec["type"] == "categorical":
        choices = spec["choices"]
    else:
        choices = list(range(spec["min"], spec["max"] + 1))
    return column.selectbox(label, choices, index=choices.index(spec["default"]),
                            format_func=lambda value: names.get(value, str(value)))


def performance_note(artifacts):
    summary = artifacts["test_summary"]
    if not summary:
        return "Held-out test results are not available (run `python -m src.train_evaluate`)."
    rf = summary["test_results"][f"scenario_{SCENARIO.lower()}_random_forest"]
    dnn = summary["test_results"][f"scenario_{SCENARIO.lower()}_dnn"]
    return (f"Scenario {SCENARIO}: on {summary['n_test']} held-out students, the Random Forest reached accuracy "
            f"**{rf['accuracy']:.0%}** (DNN **{dnn['accuracy']:.0%}**), macro-F1 "
            f"**{rf['macro_f1']:.2f}** and the DNN **{dnn['macro_f1']:.2f}**. The models correctly "
            f"identified **{rf['low_recall']:.0%}** (RF) and **{dnn['low_recall']:.0%}** (DNN) of the "
            f"students who actually ended in the Low category.")


SCENARIO_LIMITATION = {
    "A": "- Early-warning setting: no previous grades (G1, G2) are used, which limits accuracy.\n",
    "B": "- Uses previous grades (G1, G2): more accurate, but only available later in the school year.\n",
}
SCENARIO_INTRO = {
    "A": "This is an **early-warning** tool: it does not need any grades from the current school year.",
    "B": "This version also uses the student's **first- and second-period grades (G1, G2)**, so it is more "
         "accurate but can only be used once those grades exist.",
}


def sidebar(artifacts):
    with st.sidebar:
        st.header("About")
        st.caption(f"Active: **Scenario {SCENARIO}** ({'with' if USE_PERIOD_GRADES else 'without'} G1/G2). "
                   "Switch with `USE_PERIOD_GRADES` in `src/config.py`.")
        st.write("A college Deep Neural Networks project using the UCI Student Performance dataset "
                 "(Portuguese course, 649 students). Two models trained on 519 students are compared: "
                 "a Random Forest and a Deep Neural Network.")
        st.subheader("Performance categories")
        st.caption("Project-defined categories based on the final grade G3 (0-20 scale).")
        for name, text in CATEGORY_TEXT.items():
            st.markdown(f"**{name}**: {text}")
        st.subheader("Limitations")
        st.markdown(performance_note(artifacts))
        st.markdown("- Predictions are estimates learned from historical data from two Portuguese schools.\n"
                    "- Probabilities are model estimates, not calibrated certainty.\n"
                    + SCENARIO_LIMITATION[SCENARIO] +
                    "- Use as a prompt for a conversation, not a decision.")


def show_result(column, result):
    with column:
        st.subheader(result["model"])
        CATEGORY_BOX[result["label"]](f"**Predicted category: {result['label']}**  \n{CATEGORY_TEXT[result['label']]}")
        st.caption("Model-estimated class probabilities")
        for name, probability in result["probabilities"].items():
            st.progress(probability, text=f"{name}: {probability:.1%}")


def main():
    st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")
    st.title("Student Academic Performance Predictor")
    st.write("Enter a student's background, study habits and lifestyle to estimate their final performance "
             "category (**Low**, **Medium** or **High**). " + SCENARIO_INTRO[SCENARIO])

    try:
        artifacts = get_artifacts()
    except Exception as error:
        st.error(f"The prediction models could not be loaded. {error}")
        st.stop()

    sidebar(artifacts)
    st.info("Predictions support teachers and advisers in deciding where to offer help early. They are estimates "
            "with modest accuracy and must not replace professional judgement.", icon="ℹ️")

    with st.form("student_form"):
        values = {}
        for section, features in SECTIONS.items():
            st.subheader(section)
            columns = st.columns(3)
            for i, feature in enumerate(features):
                values[feature] = input_widget(columns[i % 3], feature, artifacts["options"][feature])
        submitted = st.form_submit_button("Predict performance", type="primary", use_container_width=True)

    if not submitted:
        return
    try:
        results = [predict_student(values, "rf", artifacts), predict_student(values, "dnn", artifacts)]
    except ValueError as error:
        st.error(f"Please check the inputs: {error}")
        return

    st.header("Prediction results")
    for column, result in zip(st.columns(2), results):
        show_result(column, result)
    if results[0]["label"] != results[1]["label"]:
        st.warning("The two models disagree for this student. Treat the prediction as uncertain.")
    st.caption(performance_note(artifacts).replace("**", "") + " These results come from a small dataset and "
               "a single 130-student test set, so they are uncertain.")


# `streamlit run app.py` runs this file as "__main__". The check also lets tests import
# load_artifacts / predict_student without starting the interface.
if __name__ == "__main__":
    main()

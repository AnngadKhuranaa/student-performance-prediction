"""Student Academic Performance Predictor (Streamlit UI).

Launch from the project root:
    .venv/bin/streamlit run app/streamlit_app.py

Uses only the saved Scenario A models (no G1/G2/G3 inputs). All prediction logic
lives in src/predict.py; this file only builds the interface.
"""

import sys
from pathlib import Path

# Make the project root importable (Streamlit only adds app/ to the path).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.predict import MODELS, ArtifactError, load_artifacts, predict_student

# ---------------------------------------------------------------------------
# Display text (labels and value descriptions from data/raw/student.txt).
# Allowed values, ranges and defaults come from src/predict.py, not from here.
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
    **{col: YES_NO for col in ("nursery", "higher", "romantic", "internet", "schoolsup", "famsup", "paid",
                               "activities")},
}
FREE_NUMBER_INPUTS = {"age", "absences"}  # counts: typed number inputs; everything else is a dropdown

CATEGORY_TEXT = {
    "Low": "G3 0-9: at risk of failing the course",
    "Medium": "G3 10-13: passing, average performance",
    "High": "G3 14-20: good to excellent performance",
}
CATEGORY_BOX = {"Low": st.error, "Medium": st.warning, "High": st.success}


@st.cache_resource(show_spinner="Loading the saved models...")
def get_artifacts():
    return load_artifacts()


def input_widget(column, feature, spec):
    """One form control. Choices and limits come from the saved models / training data."""
    label = LABELS.get(feature, feature)
    names = VALUE_LABELS.get(feature, {})
    if spec["type"] == "numeric" and feature in FREE_NUMBER_INPUTS:
        return column.number_input(label, min_value=spec["min"], max_value=spec["max"], value=spec["default"],
                                   step=1, help=f"Allowed range: {spec['min']} to {spec['max']} "
                                                f"(values seen in the training data).")
    choices = spec["choices"] if spec["type"] == "categorical" else list(range(spec["min"], spec["max"] + 1))
    return column.selectbox(label, choices, index=choices.index(spec["default"]),
                            format_func=lambda v: names.get(v, str(v)))


def performance_note(artifacts):
    summary = artifacts["test_summary"]
    if not summary:
        return "Held-out test results are not available (run `python -m src.train_evaluate`)."
    rf = summary["test_results"]["scenario_a_random_forest"]
    dnn = summary["test_results"]["scenario_a_dnn"]
    return (f"On {summary['n_test']} held-out students, the Random Forest reached macro-F1 "
            f"**{rf['macro_f1']:.2f}** and the DNN **{dnn['macro_f1']:.2f}**. Both models correctly "
            f"identified only **{rf['low_recall']:.0%}** (RF) and **{dnn['low_recall']:.0%}** (DNN) of the "
            f"students who actually ended in the Low category.")


def sidebar(artifacts):
    with st.sidebar:
        st.header("About")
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
                    "- Early-warning setting: no previous grades (G1, G2) are used, which limits accuracy.\n"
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
             "category (**Low**, **Medium** or **High**). This is an **early-warning** tool: it does not need "
             "any grades from the current school year.")

    try:
        artifacts = get_artifacts()
    except ArtifactError as error:
        st.error(f"The prediction models could not be loaded. {error}")
        st.stop()

    form_features = [f for fields in SECTIONS.values() for f in fields]
    if sorted(form_features) != sorted(artifacts["feature_order"]):
        st.error("The form fields do not match the model's input features. Please check SECTIONS.")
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
        results = [predict_student(values, model=key, artifacts=artifacts) for key in MODELS]
    except (ValueError, TypeError) as error:
        st.error(f"Please check the inputs: {error}")
        return
    except RuntimeError as error:
        st.error(f"Prediction failed: {error}")
        return

    st.header("Prediction results")
    for column, result in zip(st.columns(2), results):
        show_result(column, result)
    if results[0]["label"] != results[1]["label"]:
        st.warning("The two models disagree for this student. Treat the prediction as uncertain.")
    st.caption(performance_note(artifacts).replace("**", "") + " These results come from a small dataset and "
               "a single 130-student test set, so they are uncertain.")


main()

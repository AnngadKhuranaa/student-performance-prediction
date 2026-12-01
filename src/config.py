"""Project settings: paths, random seed, grade categories and feature lists.

Every other file imports these values instead of hard-coding them.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (relative to the project root, so the project works on any machine)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student-por.csv"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DATA_DIR / "train_scenario_a.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test_scenario_a.csv"

# ---------------------------------------------------------------------------
# SCENARIO SWITCH: the one setting to change to switch the app between scenarios
#   False -> Scenario A: early-warning model, G1/G2 are NOT inputs (30 features)
#   True  -> Scenario B: G1/G2 ARE inputs (32 features), higher accuracy
# python -m src.train_evaluate always trains and saves BOTH scenarios;
# this flag picks which saved models the app (app.py) loads and which inputs it asks for.
# ---------------------------------------------------------------------------
USE_PERIOD_GRADES = True
SCENARIO = "B" if USE_PERIOD_GRADES else "A"

MODELS_DIR = PROJECT_ROOT / "models"
SCENARIO_MODEL_DIRS = {"A": MODELS_DIR, "B": MODELS_DIR / "scenario_b"}


def model_paths(scenario):
    """Saved-model file paths for one scenario ("A" or "B")."""
    folder = SCENARIO_MODEL_DIRS[scenario]
    return {
        "rf": folder / "random_forest.joblib",
        "dnn": folder / "dnn.keras",
        "dnn_preprocessor": folder / "dnn_preprocessor.joblib",
        "metadata": folder / "model_metadata.json",
    }


# Paths of the ACTIVE scenario (chosen by USE_PERIOD_GRADES above)
_ACTIVE_PATHS = model_paths(SCENARIO)
RF_MODEL_PATH = _ACTIVE_PATHS["rf"]
DNN_MODEL_PATH = _ACTIVE_PATHS["dnn"]
DNN_PREPROCESSOR_PATH = _ACTIVE_PATHS["dnn_preprocessor"]
METADATA_PATH = _ACTIVE_PATHS["metadata"]

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

# ---------------------------------------------------------------------------
# Reproducibility and splitting
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Expected raw dataset shape (UCI Student Performance, Portuguese course)
EXPECTED_N_ROWS = 649
EXPECTED_N_COLUMNS = 33

# Grades use the Portuguese 0-20 scale.
GRADE_MIN = 0
GRADE_MAX = 20

# ---------------------------------------------------------------------------
# Target: project-defined performance categories derived from G3.
# These three categories were defined for THIS project (10 is the Portuguese
# pass mark); they are not part of the original dataset.
# Each range is inclusive: (lowest G3, highest G3).
# ---------------------------------------------------------------------------
TARGET_SOURCE_COLUMN = "G3"
TARGET_COLUMN = "performance_class"

GRADE_CATEGORIES = {
    0: ("Low", (0, 9)),
    1: ("Medium", (10, 13)),
    2: ("High", (14, 20)),
}
CLASS_NAMES = {0: "Low", 1: "Medium", 2: "High"}
CLASS_LABELS = [0, 1, 2]

# ---------------------------------------------------------------------------
# Feature columns
# ---------------------------------------------------------------------------
# Integer-valued attributes (counts, ages and ordinal 1-5 / 0-4 scales).
NUMERIC_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

# Text-valued attributes (binary yes/no or labels, and nominal categories).
CATEGORICAL_FEATURES = [
    "school", "sex", "address", "famsize", "Pstatus",
    "Mjob", "Fjob", "reason", "guardian",
    "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]

# First- and second-period grades: inputs ONLY in Scenario B.
PERIOD_GRADE_COLUMNS = ["G1", "G2"]
GRADE_COLUMNS = PERIOD_GRADE_COLUMNS + [TARGET_SOURCE_COLUMN]

EXPECTED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + GRADE_COLUMNS


# Scenario A (use_period_grades=False): early-warning model, G1/G2 excluded.
# Scenario B (use_period_grades=True):  G1/G2 included.
# Tuning (src/random_forest.py, src/dnn.py) uses Scenario A; both scenarios reuse those hyperparameters.
def feature_columns(use_period_grades=False):
    """Return (numeric_features, categorical_features) for the chosen scenario."""
    if use_period_grades:
        return NUMERIC_FEATURES + PERIOD_GRADE_COLUMNS, list(CATEGORICAL_FEATURES)
    return list(NUMERIC_FEATURES), list(CATEGORICAL_FEATURES)

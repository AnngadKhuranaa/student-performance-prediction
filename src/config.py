"""Central project configuration: paths, constants, grade categories and feature columns.

All other modules import values from here instead of hard-coding them.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths (all relative to the project root, so the project works on any machine)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"

RAW_DATA_PATH = RAW_DATA_DIR / "student-por.csv"
RAW_DATA_SEPARATOR = ";"

# --------------------------------------------------------------------------
# Reproducibility and splitting
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

# --------------------------------------------------------------------------
# Expected raw dataset shape (UCI Student Performance, Portuguese course)
# --------------------------------------------------------------------------
EXPECTED_N_ROWS = 649
EXPECTED_N_COLUMNS = 33

# Grades in the dataset use the Portuguese 0-20 scale.
GRADE_MIN = 0
GRADE_MAX = 20

# --------------------------------------------------------------------------
# Target: project-defined performance categories derived from G3.
# NOTE: these three categories were defined for THIS project (10 is the
# Portuguese pass mark). They are not part of the original dataset.
# Each range is inclusive: (lowest G3, highest G3).
# --------------------------------------------------------------------------
TARGET_SOURCE_COLUMN = "G3"
TARGET_COLUMN = "performance_class"

GRADE_CATEGORIES = {
    0: ("Low", (0, 9)),
    1: ("Medium", (10, 13)),
    2: ("High", (14, 20)),
}
# Convenience mapping used for printing, reports and the Streamlit app.
CLASS_NAMES = {label: name for label, (name, _) in GRADE_CATEGORIES.items()}

# --------------------------------------------------------------------------
# Feature columns
# --------------------------------------------------------------------------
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

# First- and second-period grades. Only used as inputs in Scenario B.
PERIOD_GRADE_COLUMNS = ["G1", "G2"]
GRADE_COLUMNS = PERIOD_GRADE_COLUMNS + [TARGET_SOURCE_COLUMN]

EXPECTED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + GRADE_COLUMNS

# Scenario A (False): early-warning model, G1/G2 excluded. Main model + app.
# Scenario B (True):  ablation experiment, G1/G2 included.
USE_PERIOD_GRADES = False


def scenario_name(use_period_grades=USE_PERIOD_GRADES):
    """Return 'A' (no period grades) or 'B' (with G1/G2)."""
    return "B" if use_period_grades else "A"


def feature_columns(use_period_grades=USE_PERIOD_GRADES):
    """Return (numeric_features, categorical_features) for the chosen scenario."""
    numeric = NUMERIC_FEATURES + (PERIOD_GRADE_COLUMNS if use_period_grades else [])
    return numeric, list(CATEGORICAL_FEATURES)


def split_paths(use_period_grades=USE_PERIOD_GRADES):
    """Return (train_path, test_path) for the chosen scenario's processed split."""
    suffix = scenario_name(use_period_grades).lower()
    return (
        PROCESSED_DATA_DIR / f"train_scenario_{suffix}.csv",
        PROCESSED_DATA_DIR / f"test_scenario_{suffix}.csv",
    )

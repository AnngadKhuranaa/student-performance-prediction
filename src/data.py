"""Stages 1 and 3: load and validate the raw data, create the target, make the
train/test split, and build the shared preprocessor.

Run from the project root (creates data/processed/):
    python -m src.data
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


# ---------------------------------------------------------------------------
# Stage 1: loading, target and train/test split
# ---------------------------------------------------------------------------
def load_raw(path=config.RAW_DATA_PATH):
    """Load the Portuguese student dataset and check that it is the expected file."""
    df = pd.read_csv(path, sep=";")

    if df.shape != (config.EXPECTED_N_ROWS, config.EXPECTED_N_COLUMNS):
        raise ValueError(f"Unexpected shape {df.shape}. Check the file and the separator.")
    if set(df.columns) != set(config.EXPECTED_COLUMNS):
        raise ValueError("The columns do not match the expected dataset columns.")
    if df.isna().any().any() or df.duplicated().any():
        raise ValueError("The dataset contains missing values or duplicate rows.")
    for col in config.NUMERIC_FEATURES + config.GRADE_COLUMNS:
        if not pd.api.types.is_integer_dtype(df[col]):
            raise ValueError(f"Column '{col}' should contain whole numbers.")
    for col in config.GRADE_COLUMNS:
        if not df[col].between(config.GRADE_MIN, config.GRADE_MAX).all():
            raise ValueError(f"Column '{col}' has grades outside 0-20.")
    return df


def make_target(g3):
    """Map final grades G3 to the project classes: Low=0 (0-9), Medium=1 (10-13), High=2 (14-20)."""
    target = pd.Series(-1, index=g3.index, name=config.TARGET_COLUMN)
    for label, (_, (low, high)) in config.GRADE_CATEGORIES.items():
        target[g3.between(low, high)] = label
    if (target == -1).any():
        raise ValueError("Some G3 values are not covered by any category.")
    return target


def split_data(df, use_period_grades=False):
    """Select the input columns for the scenario and make the stratified 80/20 split.

    G3 is never an input; G1/G2 are inputs only in Scenario B.
    Returns X_train, X_test, y_train, y_test.
    """
    numeric, categorical = config.feature_columns(use_period_grades)
    X = df[numeric + categorical]
    y = make_target(df[config.TARGET_SOURCE_COLUMN])
    return train_test_split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y)


def load_split():
    """Load the saved Scenario A split. Returns X_train, X_test, y_train, y_test."""
    numeric, categorical = config.feature_columns(use_period_grades=False)
    features = numeric + categorical
    train = pd.read_csv(config.TRAIN_PATH)
    test = pd.read_csv(config.TEST_PATH)
    return train[features], test[features], train[config.TARGET_COLUMN], test[config.TARGET_COLUMN]


def print_distribution(name, y):
    """Print the count and percentage of each class."""
    print(f"  {name} ({len(y)} rows):")
    for label, count in y.value_counts().sort_index().items():
        print(f"    {label} {config.CLASS_NAMES[label]:<7} {count:>4}  ({count / len(y):6.1%})")


# ---------------------------------------------------------------------------
# Stage 3: shared preprocessing for the Random Forest and the DNN
# ---------------------------------------------------------------------------
def build_preprocessor(use_period_grades=False):
    """Return an UNFITTED ColumnTransformer. It must only ever be fitted on training data.

    - Numeric columns (plus G1/G2 in Scenario B) -> StandardScaler
    - Categorical columns -> OneHotEncoder
        * drop="if_binary": a yes/no column becomes ONE 0/1 column;
          columns with 3+ levels keep one column per level.
        * handle_unknown="ignore": an unseen category becomes all zeros.
    - Output: a dense NumPy array (Keras needs dense input).
      Scenario A: 13 numeric + 30 one-hot = 43 columns.
    """
    numeric, categorical = config.feature_columns(use_period_grades)
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False), categorical),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def main():
    raw = load_raw()
    print(f"Loaded {config.RAW_DATA_PATH.name}: {raw.shape[0]} rows x {raw.shape[1]} columns (validation passed)")

    X_train, X_test, y_train, y_test = split_data(raw, use_period_grades=False)
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([X_train, y_train], axis=1).to_csv(config.TRAIN_PATH, index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(config.TEST_PATH, index=False)

    print(f"Scenario A: {X_train.shape[1]} input features")
    print(f"  Train: {X_train.shape} -> {config.TRAIN_PATH.relative_to(config.PROJECT_ROOT)}")
    print(f"  Test:  {X_test.shape} -> {config.TEST_PATH.relative_to(config.PROJECT_ROOT)}")
    print("Class distribution:")
    print_distribution("Full", pd.concat([y_train, y_test]))
    print_distribution("Train", y_train)
    print_distribution("Test", y_test)


if __name__ == "__main__":
    main()

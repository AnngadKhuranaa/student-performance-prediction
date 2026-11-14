"""Stage 1: load and validate the raw data, create the target, and make the train/test split.

Run from the project root:
    python -m src.data

No scalers, encoders or feature selectors are fitted here.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_raw(path=config.RAW_DATA_PATH):
    """Load the Portuguese student dataset and validate its structure.

    Raises FileNotFoundError or ValueError with a clear message if anything is wrong.
    """
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}")

    df = pd.read_csv(path, sep=config.RAW_DATA_SEPARATOR)

    # 1. Shape
    expected_shape = (config.EXPECTED_N_ROWS, config.EXPECTED_N_COLUMNS)
    if df.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}, got {df.shape}. "
                         "Check the file and the separator.")

    # 2. Columns
    missing_cols = set(config.EXPECTED_COLUMNS) - set(df.columns)
    extra_cols = set(df.columns) - set(config.EXPECTED_COLUMNS)
    if missing_cols or extra_cols:
        raise ValueError(f"Column mismatch. Missing: {sorted(missing_cols)}; "
                         f"unexpected: {sorted(extra_cols)}")

    # 3. Missing values and duplicates
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        per_column = df.isna().sum()
        raise ValueError(f"Found {n_missing} missing values:\n{per_column[per_column > 0]}")

    n_duplicates = int(df.duplicated().sum())
    if n_duplicates:
        raise ValueError(f"Found {n_duplicates} duplicate rows.")

    # 4. Numeric columns must really be numeric (grades are quoted in the raw file)
    for col in config.NUMERIC_FEATURES + config.GRADE_COLUMNS:
        if not pd.api.types.is_integer_dtype(df[col]):
            raise ValueError(f"Column '{col}' should be integer but has dtype {df[col].dtype}.")

    # 5. Grades must be within the 0-20 scale
    for col in config.GRADE_COLUMNS:
        out_of_range = ~df[col].between(config.GRADE_MIN, config.GRADE_MAX)
        if out_of_range.any():
            bad = sorted(int(v) for v in df.loc[out_of_range, col].unique())
            raise ValueError(f"Column '{col}' has values outside "
                             f"{config.GRADE_MIN}-{config.GRADE_MAX}: {bad}")

    return df


def make_target(g3):
    """Map G3 grades to the project-defined classes: Low=0, Medium=1, High=2.

    Raises ValueError if any grade is not an integer or does not fall into exactly one category.
    """
    if not pd.api.types.is_integer_dtype(g3):
        raise ValueError(f"G3 must be integer-valued, got dtype {g3.dtype}.")

    target = pd.Series(-1, index=g3.index, name=config.TARGET_COLUMN)
    for label, (_, (low, high)) in config.GRADE_CATEGORIES.items():
        in_range = g3.between(low, high)
        if (target[in_range] != -1).any():
            raise ValueError(f"Grade categories overlap at label {label}; check GRADE_CATEGORIES.")
        target[in_range] = label

    unassigned = target == -1
    if unassigned.any():
        bad = sorted(int(v) for v in g3[unassigned].unique())
        raise ValueError(f"G3 values not covered by any category: {bad}")

    return target


def _split(df, use_period_grades=config.USE_PERIOD_GRADES):
    """Build X and y for the chosen scenario and do the stratified train/test split."""
    numeric, categorical = config.feature_columns(use_period_grades)
    X = df[numeric + categorical]  # G3 is never selected; G1/G2 only in Scenario B
    y = make_target(df[config.TARGET_SOURCE_COLUMN])

    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )


def _print_distribution(name, y):
    """Print the count and percentage of each class."""
    counts = y.value_counts().sort_index()
    print(f"  {name} ({len(y)} rows):")
    for label, count in counts.items():
        print(f"    {label} {config.CLASS_NAMES[label]:<7} {count:>4}  ({count / len(y):6.1%})")


def split_and_save(df, use_period_grades=config.USE_PERIOD_GRADES):
    """Split into train/test for the chosen scenario and save both as CSV files.

    Each saved file contains the input features followed by the target column.
    Returns X_train, X_test, y_train, y_test.
    """
    X_train, X_test, y_train, y_test = _split(df, use_period_grades)

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_path, test_path = config.split_paths(use_period_grades)
    pd.concat([X_train, y_train], axis=1).to_csv(train_path, index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(test_path, index=False)

    print(f"Scenario {config.scenario_name(use_period_grades)} "
          f"(use_period_grades={use_period_grades})")
    print(f"  Features: {X_train.shape[1]} columns")
    print(f"  Train: X {X_train.shape}, y {y_train.shape} -> {train_path.relative_to(config.PROJECT_ROOT)}")
    print(f"  Test:  X {X_test.shape}, y {y_test.shape} -> {test_path.relative_to(config.PROJECT_ROOT)}")
    print("Class distribution:")
    _print_distribution("Full", pd.concat([y_train, y_test]))
    _print_distribution("Train", y_train)
    _print_distribution("Test", y_test)

    return X_train, X_test, y_train, y_test


def load_split(use_period_grades=config.USE_PERIOD_GRADES):
    """Load the saved train/test split for the chosen scenario.

    Returns X_train, X_test, y_train, y_test.
    """
    numeric, categorical = config.feature_columns(use_period_grades)
    expected_features = numeric + categorical

    splits = []
    for path in config.split_paths(use_period_grades):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `python -m src.data` first.")
        df = pd.read_csv(path)
        if list(df.columns) != expected_features + [config.TARGET_COLUMN]:
            raise ValueError(f"Unexpected columns in {path.name}; regenerate it with "
                             "`python -m src.data`.")
        splits.append((df[expected_features], df[config.TARGET_COLUMN]))

    (X_train, y_train), (X_test, y_test) = splits
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    raw = load_raw()
    print(f"Loaded {config.RAW_DATA_PATH.name}: {raw.shape[0]} rows x {raw.shape[1]} columns "
          "(validation passed)")
    split_and_save(raw)

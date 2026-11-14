"""Stage 3: shared preprocessing for the Random Forest and the DNN.

build_preprocessor() returns an UNFITTED ColumnTransformer. It must be fitted on
training data only: inside each cross-validation fold during tuning, and once on
the full training split for the final models.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def build_preprocessor(use_period_grades=config.USE_PERIOD_GRADES):
    """Return an unfitted ColumnTransformer for the chosen scenario.

    - Numeric columns (incl. G1/G2 in Scenario B) -> StandardScaler
    - Categorical columns -> OneHotEncoder
        * drop="if_binary": a yes/no column becomes ONE 0/1 column;
          columns with 3+ levels keep one column per level.
        * handle_unknown="ignore": a category not seen during fitting becomes
          all zeros instead of raising an error.
    - Any other column (e.g. the target, G3) is dropped.
    - Output is a dense NumPy array, which Keras needs.
    """
    numeric_features, categorical_features = config.feature_columns(use_period_grades)

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
             categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.0,  # always return a dense array
    )

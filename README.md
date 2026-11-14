# Student Academic Performance Prediction Using Deep Neural Networks

A college Deep Neural Networks project. It predicts a student's final academic
performance **category** from demographic, academic, social and behavioural
information. A Deep Neural Network (TensorFlow/Keras) is compared with a
Random Forest baseline, and a Streamlit app serves predictions.

> **Status:** Stages 0–5 (setup, data split, EDA, preprocessing, feature selection, Random Forest tuning) are complete. **The held-out test set has not been used yet.** Later stages are not implemented yet.

---

## Problem formulation

- **Task:** multi-class classification.
- **Target:** derived from `G3`, the final grade on a 0–20 scale.
- **Categories (project-defined):** these three categories were defined for this
  project. They loosely follow the Portuguese grading scale, where 10 is the
  pass mark. They are **not** part of the original dataset or an official
  standard.

| Category | G3 range | Interpretation |
|----------|----------|----------------|
| Low      | 0–9      | Fail / at risk |
| Medium   | 10–13    | Pass / average |
| High     | 14–20    | Good / excellent |

### Experimental scenarios

| Scenario | Input features | Purpose |
|----------|----------------|---------|
| **A (main)** | All attributes **except** `G1`, `G2` (and `G3`) | Early-warning prediction before any period grades exist. Used for the Streamlit app. |
| **B (ablation)** | Scenario A + `G1`, `G2` | Shows how much the period grades add. Report only. |

---

## Dataset

- **Source:** UCI Machine Learning Repository, *Student Performance* (dataset id 320)
  <https://archive.ics.uci.edu/dataset/320/student+performance>
- **File used:** `data/raw/student-por.csv` (Portuguese language course)
- **Data dictionary:** `data/raw/student.txt` (attribute descriptions from the UCI archive)
- **Format:** semicolon-separated (`;`), 649 rows × 33 columns, no missing values
- **SHA-256 (`student-por.csv`):** `a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f`
- **Licence:** CC BY 4.0 (as listed on the UCI page)
- **Citation:** P. Cortez and A. Silva. *Using Data Mining to Predict Secondary
  School Student Performance.* Proceedings of the 5th FUture BUsiness TEChnology
  Conference (FUBUTEC 2008), pp. 5–12, Porto, Portugal, 2008.

---

## Tech stack

Python 3.11 · pandas · NumPy · Matplotlib · Seaborn · scikit-learn ·
TensorFlow/Keras · Streamlit · Jupyter. See `requirements.txt` for pinned versions.

---

## Setup

```bash
# from the project root
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Check the install:

```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

---

## Running the pipeline

```bash
source .venv/bin/activate

# Stage 1: validate raw data, create target, stratified 80/20 split
python -m src.data
```

Stage 1 writes `data/processed/train_scenario_a.csv` (519 rows) and
`data/processed/test_scenario_a.csv` (130 rows). Each file holds the 30 Scenario A
input features followed by the integer target column `performance_class`
(0 = Low, 1 = Medium, 2 = High). Raw `G3` is not saved. To create Scenario B files,
set `USE_PERIOD_GRADES = True` in `src/config.py` (or call
`split_and_save(df, use_period_grades=True)`). Both scenarios use the same rows,
because the split depends only on the target and the random seed.

Class distribution after the split (stratified):

| Class | Full (649) | Train (519) | Test (130) |
|-------|-----------|-------------|------------|
| 0 Low    | 100 (15.4%) | 80 (15.4%)  | 20 (15.4%) |
| 1 Medium | 355 (54.7%) | 284 (54.7%) | 71 (54.6%) |
| 2 High   | 194 (29.9%) | 155 (29.9%) | 39 (30.0%) |

---

## Exploratory Data Analysis (Stage 2)

Notebook: `notebooks/eda.ipynb` (run with the `.venv` kernel; executes top to bottom).
Descriptive analysis uses the full dataset. Every observation that may inform modelling
uses the **training split only**. The test split is not analysed.

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb   # or open it in VS Code / Jupyter
```

Figures are saved to `reports/figures/` (`01_g3_distribution.png` … `08_correlation_heatmap.png`).

Key findings:

- **Imbalanced target:** Low 15.4%, Medium 54.7%, High 29.9%. Always predicting "Medium"
  gives 54.7% accuracy but only 0.236 macro-F1, so macro-F1 and Low recall are the main metrics.
- **15 students with G3 = 0** all have 0 absences and 14 are from school MS. They look like
  dropouts or students who missed the exam. They are kept as Low.
- **Strongest single signals (training split):** past `failures` (Spearman −0.40), wanting
  higher education (`higher = no` → 52% Low, 0% High), `school`, parents' education and jobs,
  and `studytime`. All associations are moderate, so Scenario A is expected to be hard.
- **Redundant pairs:** `Medu`–`Fedu` (0.65) and `Dalc`–`Walc` (0.63). No severe multicollinearity.
- **G1/G2 correlate 0.83/0.92 with G3:** this is why Scenario B is an ablation, not the main model.

---

## Preprocessing (Stage 3)

`src/preprocessing.py` → `build_preprocessor(use_period_grades)` returns an **unfitted**
scikit-learn `ColumnTransformer`. Both the Random Forest and the DNN use it:

| Columns | Transformer | Output |
|---|---|---|
| 13 numeric (+ G1, G2 in Scenario B) | `StandardScaler` | 13 (15) scaled columns |
| 17 categorical | `OneHotEncoder(handle_unknown="ignore", drop="if_binary")` | 30 columns: 13 binary features → 1 column each; `Mjob` 5, `Fjob` 5, `reason` 4, `guardian` 3 |
| anything else (e.g. target) | dropped | none |

Output is a dense float array: **43 features in Scenario A** (519 × 43 train, 130 × 43 test)
and **45 in Scenario B**. The preprocessor is fitted on training data only: inside each CV
fold during tuning, and once on the full training split for the final models. It is not
saved until the final training stage.

---

## Feature selection (Stage 4)

```bash
python -m src.feature_selection     # about 30 s; Scenario A training split only
```

**Method:**

- Data and folds: the Scenario A training split (519 rows) with
  `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. The **test split is not used**.
- In each fold:
  1. A fresh `build_preprocessor()` is fitted on the fold's training rows only, and the
     validation rows are transformed with it.
  2. Mutual information is computed on the fold's training rows with
     `mutual_info_classif(X, y, discrete_features=mask, random_state=42)`. The Boolean
     `mask` marks the one-hot columns as discrete; it is built from the fitted
     transformer's `output_indices_["cat"]`. Scaled numeric columns are treated as continuous.
  3. For each k in `[10, 15, 20, 25, 30, 35, "all"]`, the top-k columns are kept and a baseline
     `RandomForestClassifier(n_estimators=300, class_weight="balanced")` is trained. The model
     is scored with macro-F1 on the validation rows.
- Every k uses the same folds.
- A Random Forest's score changes with its random seed by about 0.01–0.02, which is as large as
  the gaps between k values. So each fold score is **averaged over 5 RF seeds (42–46)**.
- Choice of k uses the **one-standard-error rule**: pick the smallest k whose mean macro-F1 is at
  least (best mean − std of the best k / √5).

**Results** (`reports/metrics/feature_selection_cv_results.csv`,
`reports/figures/09_feature_selection_macro_f1_vs_k.png`):

| k | 10 | 15 | 20 | **25** | 30 | 35 | all (43) |
|---|---|---|---|---|---|---|---|
| Mean macro-F1 | 0.485 | 0.500 | 0.550 | **0.557** | 0.568 | 0.556 | 0.575 |
| Std (5 folds) | 0.027 | 0.060 | 0.042 | 0.039 | 0.032 | 0.036 | 0.050 |

- All 43 features give the highest mean (0.575). The one-standard-error threshold is 0.553.
- **k = 25 is the smallest k that reaches it, so k = 25 is chosen.**
- The differences between k = 20 and k = all (at most 0.025) are smaller than the fold-to-fold
  standard deviation (about 0.04). Removing features gives no clear gain; keeping about 25 of
  the 43 columns costs little.
- Very small k (10–15) clearly hurts performance.

**Raw-feature selection frequency** (`reports/metrics/feature_selection_raw_frequency.csv`):

- One-hot columns are mapped back to their raw feature using the encoder's `categories_` and
  `drop_idx_`. A raw feature counts as selected in a fold if any of its columns was selected.
- At k = 25:
  - Selected in **all 5 folds:** `Medu`, `failures`, `higher`, `school`, `Mjob`, `health`,
    `schoolsup`, `internet`, `reason`, `Fjob`, `sex`, `address`, `guardian`.
  - Selected in **no fold:** `famsup`, `Pstatus`, `famsize`.
- Selection frequency is an **interpretation aid only**. It shows which features have the
  strongest one-feature-at-a-time statistical association with the target in this sample. It is
  not proof of importance to the model, and not evidence of causation.
- Mutual-information estimates for the ordinal numeric features are somewhat noisy, because
  their many tied values affect the estimator.

---

## Random Forest baseline and tuning (Stage 5)

```bash
python -m src.random_forest     # about 15 s; Scenario A training split only
```

**Pipeline** (`src/random_forest.py`, `build_rf_pipeline()`):

```
pre    -> build_preprocessor()                               (scale numeric, one-hot categorical)
select -> SelectKBest(mutual information, k)                 (discrete mask for one-hot columns)
model  -> RandomForestClassifier(class_weight="balanced", random_state=42)
```

- **Why everything sits inside one pipeline:** `GridSearchCV` refits the whole pipeline in every
  fold. Scaling statistics, one-hot categories and the mutual-information ranking are therefore
  learned only from that fold's training rows. The validation rows never influence them, so the
  CV scores are not inflated by leakage.
- **Mutual-information score function:** `mutual_info_scores(X, y, n_numeric)`, configured with
  `functools.partial`.
  - It builds the discrete mask from `X.shape[1]` on every call: the first `n_numeric` columns are
    continuous and the rest (one-hot) are discrete. So it stays valid if a fold produces a
    different number of one-hot columns.
  - `n_numeric` comes from `config.feature_columns()`: 13 in Scenario A, 15 in Scenario B
    (with G1/G2).
- **CV setup:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training
  split only, scored by macro-F1.

**Hyperparameter grid** (36 candidates × 5 folds = 180 fits):

| Parameter | Values |
|---|---|
| `select__k` | 25, "all" |
| `model__n_estimators` | 300, 500 |
| `model__max_depth` | None, 10, 20 |
| `model__min_samples_leaf` | 1, 3, 5 |

**Results** (`reports/metrics/random_forest_cv_results.csv`, `random_forest_best_params.json`,
`random_forest_summary.json`):

| Configuration | CV macro-F1 (mean ± std) | Train macro-F1 |
|---|---|---|
| Baseline: k = 25, 300 trees, max_depth = None, min_samples_leaf = 1 | 0.5698 ± 0.0397 | 1.000 |
| **Best (GridSearchCV): k = "all", 500 trees, max_depth = 10, min_samples_leaf = 1** | **0.5983 ± 0.0561** | 0.984 |
| Difference (best − baseline) | +0.0285 | |

- All of the top 8 candidates use **all 43 features**. Keeping every feature helps more than any
  tree setting.
- The training scores (0.88–1.00) are far above the CV scores (about 0.59), so the forests
  overfit. Raising `min_samples_leaf` to 3 lowers the training score to about 0.90 at a similar
  CV score.
- **Caution about the "best" score.** The search uses one RF seed (42). A one-off check re-ran
  the top configurations with 5 seeds (42–46):
  - The grid winner averaged **0.583**. Its seed-42 score of 0.598 was its luckiest run.
  - `k = "all", 500 trees, depth None/20, min_samples_leaf = 3` averaged **0.585**.
  - The top configurations are statistically tied at about 0.58. The robust gain over the
    baseline (about +0.026) comes from using all features.
- `max_depth = None` and `max_depth = 20` give identical results when `min_samples_leaf ≥ 3`,
  because those trees never grow deeper than 20 levels.

**Consistency with Stage 4:** this pipeline reproduces Stage 4's 5-seed-averaged scores exactly
(k = 25: 0.5570, k = "all": 0.5753). The seed-42-only values differ (0.5698 and 0.5738) only
because of Random Forest seed variation.

**The held-out test set (130 rows) has not been used.** It is reserved for the final evaluation
in Stage 8.

---

## Project structure

```
student-performance-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                 # original UCI files (never edited)
│   │   ├── student-por.csv
│   │   └── student.txt
│   └── processed/           # train_scenario_a.csv / test_scenario_a.csv (Stage 1)
├── notebooks/
│   └── eda.ipynb            # Exploratory Data Analysis (Stage 2)
├── src/                     # pipeline code (Stages 1–9)
├── models/                  # saved preprocessor and models
├── reports/
│   ├── figures/             # EDA plots, learning curves, confusion matrices
│   └── metrics/             # CV results, test metrics, model comparison
└── app/                     # Streamlit app (Stage 9)
```

---

## Leakage-prevention principles

1. The stratified train/test split is made first, with a fixed seed, and saved to disk.
2. Preprocessing (scaling and encoding) is fitted on training data only. During
   cross-validation it is refitted inside every fold.
3. **Feature selection (mutual information) runs inside each CV fold.** The
   number of selected features is a tuned hyperparameter. Features are never
   chosen from the whole training split before CV performance is measured.
4. Hyperparameter tuning uses CV on the training split only. DNN early stopping
   uses a validation slice of the training fold.
5. The test set is used once, for the final evaluation.

---

## Roadmap

| Stage | Content | Status |
|-------|---------|--------|
| 0 | Project setup, environment, dataset | ✅ Done |
| 1 | Config, data loading, target creation, train/test split | ✅ Done |
| 2 | Exploratory Data Analysis (notebook) | ✅ Done |
| 3 | Shared preprocessing | ✅ Done |
| 4 | Feature selection (mutual information, inside CV) | ✅ Done |
| 5 | Random Forest baseline + tuning | ✅ Done |
| 6 | DNN architecture + first training | ⏳ |
| 7 | DNN hyperparameter tuning | ⏳ |
| 8 | Final training, test evaluation, model comparison, Scenario B | ⏳ |
| 9 | Streamlit application | ⏳ |
| 10 | README results and final clean-up | ⏳ |

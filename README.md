# Student Academic Performance Prediction Using Deep Neural Networks

A college Deep Neural Networks project. It predicts whether a secondary-school student will end the
year with **Low**, **Medium** or **High** performance, using only demographic, family, social and
study-habit information. A Deep Neural Network (TensorFlow/Keras) is compared with a Random Forest,
and both are served through a Streamlit web app intended as an **early-warning** tool.

### Results at a glance

| Model (Scenario A, no period grades) | Cross-validation macro-F1 (training split) | **Held-out test macro-F1** | **Held-out test Low recall** |
|---|---|---|---|
| Random Forest | 0.587 ± 0.029 | **0.462** | **0.35** (7 of 20) |
| Deep Neural Network | 0.548 ± 0.036 | **0.414** | **0.35** (7 of 20) |
| *Always predict "Medium" (reference)* | 0.236 (training split) | 0.235 | 0.00 |

Both models clearly beat the trivial reference, but performance is **modest**. When the
previous-period grades are allowed (Scenario B), macro-F1 rises to 0.79 / 0.73, but that is no longer
an early-warning setting.

---

## 1. Dataset

- **Source:** UCI Machine Learning Repository, *Student Performance* (dataset id 320),
  <https://archive.ics.uci.edu/dataset/320/student+performance>. Licence CC BY 4.0.
- **File used:** `data/raw/student-por.csv` (Portuguese language course): 649 students from two
  Portuguese schools, 33 columns, no missing values or duplicates.
  SHA-256 `a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f`.
- **Columns:** 13 numeric attributes (age, parents' education, study time, past failures, absences,
  1–5 lifestyle scales, ...), 17 categorical attributes (school, sex, address, parents' jobs, yes/no
  questions such as "wants higher education", ...), and the three period grades G1, G2, G3.
  Descriptions are in `data/raw/student.txt`.
- **Citation:** P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student
  Performance.* FUBUTEC 2008, pp. 5–12, Porto, Portugal.

## 2. Problem formulation

**Task:** three-class classification of the final grade `G3` (0–20 scale):

| Class | G3 range | Meaning |
|---|---|---|
| 0 Low | 0–9 | Fails the course / at risk |
| 1 Medium | 10–13 | Passes, average performance |
| 2 High | 14–20 | Good to excellent performance |

These categories were **defined for this project** (10 is the Portuguese pass mark); they are not
part of the original dataset.

| Scenario | Inputs | Role |
|---|---|---|
| **A: early warning (main)** | the 30 attributes, **excluding G1 and G2** | Predicts before any grades of the year exist. Used by the final models and the app. |
| **B: ablation** | Scenario A + **G1, G2** | Shows how much the period grades add. Report only; no saved models. |

`G3` is never an input. Because the classes are imbalanced (Low 15%, Medium 55%, High 30%),
the main metric is **macro-F1**, and **Low-class recall** (catching at-risk students) is the key
secondary metric.

## 3. How to run

**Setup** (Python 3.11; exact package versions are pinned in `requirements.txt`):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Run the app** (the trained models are already in `models/`):

```bash
.venv/bin/streamlit run app.py
```

Then open the URL printed in the terminal (normally <http://localhost:8501>).

**Reproduce every result** (about 2 minutes on a laptop CPU, from the project root, in this order):

```bash
python -m src.data                 # Stages 1+3: validate data, create target, 80/20 split
jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb   # Stage 2: EDA, figures 01-08
python -m src.random_forest        # Stages 4+5: feature selection, Random Forest tuning
python -m src.dnn                  # Stages 6+7: DNN baseline, DNN tuning
python -m src.train_evaluate       # Stage 8: final models, one test evaluation, Scenario B; saves models/
```

All randomness is seeded (`random_state = 42`). Re-running these steps reproduces every output file
and the saved models exactly; only timing columns and the training date change.

## 4. Project structure

```
student-performance-prediction/
├── app.py                  # Stage 9: Streamlit app (loads the saved models, predicts one student)
├── src/
│   ├── config.py           # paths, seed, grade categories, feature lists
│   ├── data.py             # Stages 1+3: load/validate data, target, train/test split, preprocessor
│   ├── random_forest.py    # Stages 4+5: mutual-information feature selection, RF pipeline + grid search
│   ├── dnn.py              # Stages 6+7: DNN architecture, baseline, 5-fold CV tuning
│   └── train_evaluate.py   # Stage 8: final training, single test evaluation, Scenario B ablation
├── notebooks/eda.ipynb     # Stage 2: exploratory data analysis
├── data/
│   ├── raw/                # original UCI files (never edited)
│   └── processed/          # train_scenario_a.csv (519 rows), test_scenario_a.csv (130 rows)
├── models/                 # final Scenario A models (Scenario B in models/scenario_b/;
│   │                       #   switch with USE_PERIOD_GRADES in src/config.py)
│   ├── random_forest.joblib    # complete RF pipeline (preprocessing + selection + forest)
│   ├── dnn.keras               # trained DNN
│   ├── dnn_preprocessor.joblib # preprocessor for the DNN
│   └── model_metadata.json     # classes, features, settings, seed, versions
│   └── scenario_b/             # same four files for Scenario B (with G1/G2)
└── reports/
    ├── figures/            # 01-08 EDA, 09 feature selection, 10 DNN learning curves,
    │                       # 11-12 test confusion matrices, 13 Scenario A vs B
    └── metrics/            # CV results, tuning results, test metrics (CSV / JSON)
```

> `models/random_forest.joblib` stores a reference to the function
> `src.random_forest.mutual_info_scores`, so that file and function must keep their names for the
> saved model to load.

## 5. Methodology

### 5.1 Train/test split and leakage prevention (`src/data.py`)

- One stratified 80/20 split is made first and saved: **519 training rows, 130 test rows**, with the
  same class proportions in both (Low 15.4%, Medium 54.7%, High 29.9%).
- **Everything that learns from data is fitted on training data only**: scaling, encoding, feature
  selection, class weights, early stopping and hyperparameter choice. During cross-validation all of
  these are refitted inside every fold.
- All cross-validation uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`; the Random
  Forest and the DNN are evaluated on the same folds.
- **The test set was used exactly once**, after all settings were fixed and all models trained.

### 5.2 Exploratory data analysis (`notebooks/eda.ipynb`)

- Always predicting "Medium" gives 54.7% accuracy but only 0.236 macro-F1, which is why accuracy is
  not the main metric.
- 15 students have G3 = 0 (all with 0 absences, 14 from school MS), which suggests dropout. They are
  kept as Low.
- Strongest single signals: past `failures` (Spearman −0.40), wanting higher education
  (`higher = no`: 52% Low, 0% High), `school`, parents' education and jobs, `studytime`. All are
  moderate, so Scenario A was expected to be difficult.
- G1 and G2 correlate 0.83 and 0.92 with G3, which is why they are kept out of Scenario A.

### 5.3 Preprocessing (`build_preprocessor` in `src/data.py`)

A scikit-learn `ColumnTransformer` shared by both models:

| Columns | Transformer | Output |
|---|---|---|
| 13 numeric (+ G1, G2 in Scenario B) | `StandardScaler` (mean 0, standard deviation 1) | 13 (15) columns |
| 17 categorical | `OneHotEncoder(drop="if_binary", handle_unknown="ignore")` | 30 columns: one per yes/no feature, one per level for `Mjob` (5), `Fjob` (5), `reason` (4), `guardian` (3) |

Result: **43 numeric input features in Scenario A** (45 in Scenario B).

### 5.4 Feature selection (`src/random_forest.py`, Stage 4)

- Inside each CV fold, the 43 features are ranked by **mutual information** with the class (how much
  knowing a feature reduces uncertainty about the class), computed on the fold's training rows only.
- For k in {10, 15, 20, 25, 30, 35, all = 43}, a baseline Random Forest (300 trees) is trained on the
  top-k features and scored by macro-F1. Each fold score is averaged over 5 Random Forest seeds,
  because seed-to-seed noise (about 0.01–0.02) is as large as the gaps between k values.

| k | 10 | 15 | 20 | 25 | 30 | 35 | all (43) |
|---|---|---|---|---|---|---|---|
| Mean CV macro-F1 | 0.485 | 0.500 | 0.550 | 0.557 | 0.568 | 0.556 | **0.575** |

- All 43 features gave the best mean; the one-standard-error rule (smallest k within noise of the
  best) picked k = 25. Both k = 25 and k = all were then tuned with the Random Forest, where
  **k = all won**, so the final models use all 43 features.
- At k = 25 these features were selected in every fold: `failures`, `Medu`, `higher`, `school`,
  `Mjob`, `Fjob`, `health`, `schoolsup`, `internet`, `reason`, `sex`, `address`, `guardian`.

### 5.5 Random Forest (`src/random_forest.py`, Stage 5)

A Random Forest trains many decision trees, each on a random sample of rows and features, and
combines them: the class probabilities are the average of the trees' predictions.

**Pipeline:** `preprocessor → SelectKBest(mutual information, k) → RandomForestClassifier(class_weight="balanced")`.
Because all steps are in one pipeline, `GridSearchCV` refits them inside every fold (no leakage).

**Grid:** `k` ∈ {25, all}, `n_estimators` ∈ {300, 500}, `max_depth` ∈ {None, 10, 20},
`min_samples_leaf` ∈ {1, 3, 5}: 36 combinations, 180 fits.

| Configuration | CV macro-F1 |
|---|---|
| Baseline (k = 25, 300 trees, depth None, leaf 1) | 0.570 ± 0.040 |
| Grid winner (k = all, 500 trees, depth 10, leaf 1) | 0.598 ± 0.056 |
| **Chosen (k = all, 500 trees, depth None, leaf 3)** | **0.587 ± 0.029** |

The grid winner was not chosen: re-run with 5 seeds it averaged 0.583 (0.598 was a lucky seed),
while the chosen configuration averaged 0.585, varied less between folds, overfitted less (training
macro-F1 0.90 vs 0.98) and had higher CV Low recall (0.725 vs 0.600).

### 5.6 Deep Neural Network (`src/dnn.py`, Stages 6–7)

**Final architecture:**

```
Input(43) → Dense(128, ReLU, L2) → Dropout(0.4) → Dense(64, ReLU, L2) → Dropout(0.4) → Dense(3, softmax)
Adam (learning rate 0.001), sparse categorical cross-entropy, L2 = 0.001, batch size 32
```

- **ReLU** hidden layers learn non-linear patterns; **softmax** turns the 3 outputs into
  probabilities.
- **Dropout** and **L2** weight penalties limit overfitting on a small dataset.
- **Balanced class weights** (Low 2.16, Medium 0.61, High 1.12, from training labels only) make
  mistakes on rare Low students cost more.

**Baseline (Stage 6):** Dense(64) → Dense(32), dropout 0.3, L2 = 0.0001, early stopping (patience 20)
on one 80/20 split of the training data. Validation macro-F1 0.509 (best epoch 20).

**Tuning (Stage 7):** the baseline plus 8 chosen combinations of layer size (32-16 / 64-32 /
128-64), dropout (0.2 / 0.4), learning rate (0.001 / 0.0005) and L2 (0.0001 / 0.001), each scored on
the same 5 folds as the Random Forest. Inside each fold, the 415 training rows are split into 332
rows for training and 83 rows for early stopping; the 104 validation rows are only used for scoring.

| Configuration | CV macro-F1 | CV Low recall |
|---|---|---|
| **candidate_7: 128-64, dropout 0.4, lr 0.001, L2 0.001** | **0.548 ± 0.036** | 0.650 |
| Baseline on the same folds | 0.533 ± 0.070 | 0.700 |

Six of the nine configurations are within one standard error of the best, so tuning made only a small
difference.

### 5.7 Final training and comparison (`src/train_evaluate.py`, Stage 8)

- Both final models are trained on **all 519 training rows**. The DNN trains for a **fixed 23 epochs**
  (the mean best epoch found by early stopping in Stage 7), so no rows are held back.
- Both models are then evaluated **once** on the same 130 test students with the same metrics.
- Scenario B models are trained with identical settings for the ablation, then discarded.

## 6. Results (130-student held-out test set)

### 6.1 Scenario A (early warning)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Low precision | **Low recall** |
|---|---|---|---|---|---|
| Random Forest | 0.500 | **0.462** | 0.506 | 0.292 | **0.350** |
| DNN | 0.438 | **0.414** | 0.440 | 0.269 | **0.350** |

Confusion matrices (rows = true class, columns = predicted; order Low / Medium / High; figures 11–12):

- Random Forest: `[[7, 6, 7], [15, 35, 21], [2, 14, 23]]`
- DNN: `[[7, 7, 6], [17, 27, 27], [2, 14, 23]]`

**How to read these results:**

- **Test scores are lower than the CV estimates** (RF 0.587 → 0.462, DNN 0.548 → 0.414). The test
  set appears harder: its Low students have past failures less often (35% vs 53% in training), and
  3 of the 7 Low students the RF predicted as High have G3 = 0 (likely dropouts).
- **The uncertainty is large.** A bootstrap of the test predictions gave 95% intervals of 0.37–0.55
  (RF) and 0.32–0.50 (DNN) for macro-F1.
- The Random Forest scored higher than the DNN in CV and on the test set, but **this single test set
  cannot show that the difference is significant**. On small tabular datasets like this one, it is
  common for a DNN not to beat a tree ensemble.

### 6.2 Scenario B ablation (with G1/G2)

| Model | Accuracy | Macro-F1 | Low recall |
|---|---|---|---|
| Random Forest | 0.808 | 0.789 | 0.750 |
| DNN | 0.762 | 0.732 | 0.650 |

Adding G1 and G2 raises macro-F1 by about 0.32 (figure 13). Scenario B answers an easier, later
question, so the app uses Scenario A.

## 7. Streamlit application (`app.py`)

- You enter one student's 30 attributes in four sections (background, family, study habits,
  lifestyle). Dropdowns offer exactly the categories the models were trained on, and numbers are
  limited to the training ranges. **There are no G1, G2 or G3 fields.**
- The app shows the predicted category of **both** models side by side, with all three class
  probabilities, and warns when the two models disagree (a sign of an uncertain case).
- `load_artifacts()` loads the four model files and checks they are the Scenario A models with the
  expected inputs and class order. `predict_student()` rejects G1/G2/G3, missing or unexpected
  inputs, and invalid values, then returns the class and probabilities. Nothing is retrained.
- The probabilities are model estimates, **not calibrated certainty**.

## 8. Limitations

- **Small data:** 649 students and a 130-student test set with only 20 Low students, so every test
  metric is uncertain and a different split could change the ranking of the models.
- **Weak early signals:** without G1/G2 the strongest single association is |ρ| = 0.40. Students who
  drop out (G3 = 0) are practically unpredictable from these inputs.
- **Misses most at-risk students:** Low recall is only 0.35 on the test set. A prediction should prompt
  a conversation, never a decision about a student on its own.
- **Narrow population:** two Portuguese schools and one subject.
- **Project-defined categories:** the 0–9 / 10–13 / 14–20 boundaries are our own choice.
- **Fixed DNN training length:** 23 epochs came from folds with fewer rows (332 instead of 519).
- **Fairness:** inputs such as sex, address and family background can carry social bias; the models
  have not been audited for fairness.

**Possible improvements:** repeated or nested cross-validation, probability calibration and a tuned
Low-class threshold, feature-importance explanations, more data (e.g. the Mathematics course), and a
fairness analysis.

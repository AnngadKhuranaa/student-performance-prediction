# Student Academic Performance Prediction Using Deep Neural Networks

A college Deep Neural Networks project. It predicts whether a secondary-school student will end the
year with **Low**, **Medium** or **High** performance, using only demographic, family, social and
study-habit information. A Deep Neural Network (TensorFlow/Keras) is compared with a Random Forest,
and both are served through a Streamlit web app intended as an **early-warning** tool.

**Status:** complete. Final models are trained, evaluated once on a held-out test set, and served by
the app.

### Results at a glance

| Model (Scenario A, no period grades) | Cross-validation macro-F1 (training split) | **Held-out test macro-F1** | **Held-out test Low recall** |
|---|---|---|---|
| Random Forest | 0.587 ± 0.029 | **0.462** | **0.35** (7 of 20) |
| Deep Neural Network | 0.548 ± 0.036 | **0.414** | **0.35** (7 of 20) |
| *Always predict "Medium" (reference)* | 0.236 (training split) | 0.235 | 0.00 |

Both models clearly beat the trivial reference, but predictive performance is **modest**. The
held-out test scores are lower than the cross-validation estimates, and with only 130 test students
they are uncertain (see [Results](#7-results) and [Limitations](#9-limitations-and-future-improvements)).
When previous-period grades are allowed (Scenario B), macro-F1 rises to 0.79 / 0.73, but that is no
longer an early-warning setting.

---

## Contents

1. [Objectives](#1-objectives)
2. [Dataset](#2-dataset)
3. [Problem formulation](#3-problem-formulation)
4. [Quick start](#4-quick-start)
5. [Project structure](#5-project-structure)
6. [Methodology](#6-methodology)
7. [Results](#7-results)
8. [Streamlit application](#8-streamlit-application)
9. [Limitations and future improvements](#9-limitations-and-future-improvements)
10. [Development stages](#10-development-stages)

---

## 1. Objectives

- Build a leakage-safe pipeline for preprocessing, exploratory data analysis (EDA), feature
  selection, model training, hyperparameter tuning and evaluation.
- Design and tune a DNN for a small tabular dataset, and compare it with a traditional machine
  learning model (Random Forest).
- Measure honestly how well students can be classified **before** any grades of the current year
  are known.
- Provide a simple web app that predicts a student's performance category.

## 2. Dataset

- **Source:** UCI Machine Learning Repository, *Student Performance* (dataset id 320),
  <https://archive.ics.uci.edu/dataset/320/student+performance>.
- **File used:** `data/raw/student-por.csv` (Portuguese language course).
  - 649 students, 33 columns, semicolon-separated.
  - No missing values or duplicate rows.
  - SHA-256: `a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f`
- **Data dictionary:** `data/raw/student.txt` (attribute descriptions from the UCI archive).
- **Licence:** CC BY 4.0 (as listed on the UCI page).
- **Citation:** P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student
  Performance.* Proceedings of the 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008),
  pp. 5–12, Porto, Portugal, 2008.

The data come from two Portuguese secondary schools: Gabriel Pereira (GP) and Mousinho da Silveira
(MS).

## 3. Problem formulation

**Task:** three-class classification. The target `performance_class` is derived from the final
grade `G3` (0–20 scale).

| Class | G3 range | Meaning |
|---|---|---|
| 0 Low | 0–9 | Fails the course / at risk |
| 1 Medium | 10–13 | Passes, average performance |
| 2 High | 14–20 | Good to excellent performance |

These categories were **defined for this project**, loosely following the Portuguese pass mark of
10. They are not part of the original dataset or an official standard.

**Two scenarios:**

| Scenario | Inputs | Role |
|---|---|---|
| **A: early warning (main)** | 30 attributes: 13 numeric + 17 categorical, **excluding G1 and G2** | Predicts before any period grades exist. Used by the final models and the app. |
| **B: ablation** | Scenario A + **G1, G2** (first- and second-period grades) | Shows how much the period grades add. A later-in-the-year predictor; report only, no saved models. |

`G3` (the target's source) is never an input in either scenario.

## 4. Quick start

**Requirements:** Python 3.11 (tested with 3.11.15 on macOS, Apple Silicon, CPU only). The exact
package versions are pinned in `requirements.txt`.

```bash
# from the project root
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -c "import tensorflow as tf; print(tf.__version__)"   # check the install
```

**Run the app** (the trained models are already in `models/`):

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

**Reproduce every result** (about 2 minutes on a laptop CPU; run from the project root, in this
order):

```bash
source .venv/bin/activate
python -m src.data                 # 1. validate data, create target, stratified 80/20 split
jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb   # 2. EDA + figures 01-08
python -m src.feature_selection    # 4. mutual-information feature selection (CV)
python -m src.random_forest        # 5. Random Forest baseline + GridSearchCV
python -m src.dnn                  # 6. DNN baseline (single inner validation split)
python -m src.dnn_tuning           # 7. DNN tuning (5-fold CV)
python -m src.train_evaluate       # 8. final models, one test evaluation, Scenario B, saves models/
```

Stage 3 (`src/preprocessing.py`) is a library module used by the later stages, so it has no command
of its own.

All randomness is seeded (`random_state = 42`). Re-running all seven steps in a clean copy of this
project, with the same environment, reproduced every output file. The only differences were
timing columns, and the training date in `models/model_metadata.json`. The saved models were
reproduced exactly as well.

> **VS Code users:** select `.venv/bin/python` as the interpreter and the `.venv` kernel for the
> notebook.

## 5. Project structure

```
student-performance-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── app/
│   └── streamlit_app.py        # Streamlit user interface
├── data/
│   ├── raw/                    # original UCI files (never edited)
│   │   ├── student-por.csv
│   │   └── student.txt
│   └── processed/              # train_scenario_a.csv (519 rows), test_scenario_a.csv (130 rows)
├── models/                     # final Scenario A models
│   ├── random_forest.joblib    # complete RF pipeline (preprocessing + selection + forest)
│   ├── dnn.keras               # trained DNN
│   ├── dnn_preprocessor.joblib # preprocessor for the DNN only
│   └── model_metadata.json     # classes, features, settings, seed, versions
├── notebooks/
│   └── eda.ipynb               # exploratory data analysis
├── reports/
│   ├── figures/                # 01-08 EDA, 09 feature selection, 10 DNN learning curves,
│   │                           # 11-12 test confusion matrices, 13 Scenario A vs B ablation
│   └── metrics/                # CV results, tuning results, test metrics (CSV / JSON)
└── src/
    ├── config.py               # paths, seed, categories, feature lists
    ├── data.py                 # loading, validation, target, train/test split
    ├── preprocessing.py        # shared ColumnTransformer
    ├── feature_selection.py    # Stage 4
    ├── random_forest.py        # Stage 5
    ├── dnn.py                  # Stage 6 (build_dnn and training helpers)
    ├── dnn_tuning.py           # Stage 7
    ├── train_evaluate.py       # Stage 8
    └── predict.py              # loading saved models + single-student prediction (used by the app)
```

## 6. Methodology

### 6.1 Train/test split and leakage prevention

- One stratified 80/20 split is made first (`random_state = 42`) and saved to disk: **519 training
  rows and 130 test rows**. The class proportions are the same in both parts:

  | Class | Full (649) | Train (519) | Test (130) |
  |---|---|---|---|
  | Low | 100 (15.4%) | 80 (15.4%) | 20 (15.4%) |
  | Medium | 355 (54.7%) | 284 (54.7%) | 71 (54.6%) |
  | High | 194 (29.9%) | 155 (29.9%) | 39 (30.0%) |

- Scenario B uses exactly the same students. It is rebuilt in memory with the same split call, and
  the code checks it against the saved Scenario A split.
- **Everything that learns from data is fitted on training data only.** That covers scaling,
  encoding, feature selection, class weights, early stopping and hyperparameter choice. During
  cross-validation, all of these are refitted inside every fold.
- **The test set was used exactly once**, after the final settings had been fixed and all models
  trained. Nothing was changed afterwards.
- All cross-validation uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the
  training split. The Random Forest and the DNN are evaluated on the same folds.

### 6.2 Exploratory data analysis (`notebooks/eda.ipynb`)

The full dataset is used only for description. Every observation that informs modelling uses the
training split, and the test split is not analysed.

- **Class imbalance:** Low 15.4%, Medium 54.7%, High 29.9%. Always predicting "Medium" gives 54.7%
  accuracy but only 0.236 macro-F1, so **macro-F1** is the main metric, and **Low-class recall**
  (catching at-risk students) is the key secondary metric.
- **15 students have G3 = 0.** All of them have 0 absences, and 14 are from school MS. They look
  like dropouts or students who missed the final exam. They are kept as Low.
- **Strongest single signals:**
  - past `failures` (Spearman −0.40)
  - wanting higher education (`higher = no`: 52% Low, 0% High)
  - `school`
  - parents' education and jobs
  - `studytime`
  
  Every association is moderate, so Scenario A was expected to be difficult.
- **Redundant pairs:** `Medu`–`Fedu` (0.65) and `Dalc`–`Walc` (0.63). There is no severe
  multicollinearity.
- **G1 and G2 correlate 0.83 and 0.92 with G3**, which is why they are kept out of the
  early-warning scenario.

### 6.3 Preprocessing (`src/preprocessing.py`)

`build_preprocessor()` returns an unfitted scikit-learn `ColumnTransformer`, shared by both models:

| Columns | Transformer | Output |
|---|---|---|
| 13 numeric (+ G1, G2 in Scenario B) | `StandardScaler` | 13 (15) columns |
| 17 categorical | `OneHotEncoder(handle_unknown="ignore", drop="if_binary")` | 30 columns: one per binary feature, one per level for `Mjob` (5), `Fjob` (5), `reason` (4), `guardian` (3) |

The output is a dense array with **43 features in Scenario A** (45 in Scenario B).

### 6.4 Feature selection (`src/feature_selection.py`)

- **Ranking:** inside each CV fold, the transformed features are ranked by **mutual information**,
  computed on that fold's training rows only. The one-hot columns are marked as discrete and the
  scaled numeric columns as continuous.
- **Evaluation:** for each k in {10, 15, 20, 25, 30, 35, all = 43}, a baseline Random Forest
  (300 trees, balanced class weights) is scored by macro-F1. Each fold score is averaged over 5
  Random Forest seeds, because seed-to-seed noise (about 0.01–0.02) is as large as the gaps
  between k values.

| k | 10 | 15 | 20 | 25 | 30 | 35 | all (43) |
|---|---|---|---|---|---|---|---|
| Mean CV macro-F1 | 0.485 | 0.500 | 0.550 | 0.557 | 0.568 | 0.556 | **0.575** |
| Std (5 folds) | 0.027 | 0.060 | 0.042 | 0.039 | 0.032 | 0.036 | 0.050 |

- All 43 features gave the highest mean. The one-standard-error rule picked **k = 25** as the
  simplest choice within noise.
- Very small k (10–15) clearly hurt performance.
- Both k = 25 and k = all were then tuned together with the Random Forest (§6.5). There, **k = all
  won consistently**, so the final models use all 43 features.
- Selection frequency per feature (`reports/metrics/feature_selection_raw_frequency.csv`) is an
  interpretation aid only, not proof of importance or causation. At k = 25 these features were
  selected in every fold: `failures`, `Medu`, `higher`, `school`, `Mjob`, `Fjob`, `health`,
  `schoolsup`, `internet`, `reason`, `sex`, `address`, `guardian`.

### 6.5 Random Forest (`src/random_forest.py`)

**Pipeline:** `preprocessor → SelectKBest(mutual information, k) → RandomForestClassifier(class_weight="balanced")`.

Because preprocessing and feature selection are pipeline steps, `GridSearchCV` refits them inside
every fold, so the CV scores are not inflated by leakage.

**Grid:** 36 combinations, 180 fits.

| Parameter | Values |
|---|---|
| `k` | 25, all |
| `n_estimators` | 300, 500 |
| `max_depth` | None, 10, 20 |
| `min_samples_leaf` | 1, 3, 5 |

| Configuration | CV macro-F1 (seed 42) |
|---|---|
| Baseline (k = 25, 300 trees, depth None, leaf 1) | 0.570 ± 0.040 |
| Grid winner (k = all, 500 trees, depth 10, leaf 1) | 0.598 ± 0.056 |
| **Chosen (k = all, 500 trees, depth None, leaf 3)** | **0.587 ± 0.029** |

**Why not the grid winner?** A one-off check re-ran the top configurations with 5 Random Forest
seeds (not saved to a file):

- The grid winner averaged 0.583; its 0.598 was its luckiest seed.
- The chosen configuration averaged 0.585, varied less between folds and overfitted less (training
  macro-F1 0.90 vs 0.98).
- It also caught more Low students in CV: Low recall 0.725 vs 0.600, a one-off check on the same
  folds.

### 6.6 Deep Neural Network (`src/dnn.py`, `src/dnn_tuning.py`)

**Architecture (final):**

```
Input(43) → Dense(128, ReLU, L2) → Dropout(0.4) → Dense(64, ReLU, L2) → Dropout(0.4) → Dense(3, softmax)
Adam (learning rate 0.001), sparse categorical cross-entropy, L2 = 0.001, batch size 32
```

- **ReLU** hidden layers learn non-linear patterns.
- **Dropout** and **L2** weight penalties limit overfitting on a small dataset.
- **Softmax** turns the three outputs into class probabilities.
- **Adam** adapts the step size for each weight.
- **Class imbalance:** balanced class weights, computed from the training labels only (Low 2.16,
  Medium 0.61, High 1.12), make mistakes on rare Low students cost more.

**Baseline (Stage 6):**

- Network: Dense(64) → Dense(32), dropout 0.3, L2 = 0.0001, early stopping with patience 20.
- Data: one stratified 80/20 split *of the training data* (415 training rows, 104 validation rows).
  The preprocessor was fitted on the 415 rows only.
- Validation macro-F1 0.509 (best epoch 20).
- A single 104-row split is noisy, so it is not comparable with 5-fold CV scores.

**Tuning (Stage 7):**

- **Configurations:** 9 in total, the baseline plus 8 deliberate combinations of layer size
  (32-16 / 64-32 / 128-64), dropout (0.2 / 0.4), learning rate (0.001 / 0.0005) and L2
  (0.0001 / 0.001).
- **Evaluation:** each configuration is scored on the same 5 outer folds as the Random Forest.
- **Inside each outer fold:**
  - The 415 outer-training rows are split into 332 training rows and 83 early-stopping rows.
  - The preprocessor and the class weights are fitted on the 332 rows only.
  - The 104 outer-validation rows are used only for scoring.

| Configuration | CV macro-F1 | CV Low recall |
|---|---|---|
| **candidate_7: 128-64, dropout 0.4, lr 0.001, L2 0.001** | **0.548 ± 0.036** | 0.650 |
| Stage 6 baseline on the same folds | 0.533 ± 0.070 | 0.700 |

- Six of the nine configurations, baseline included, are within one standard error of the best.
- A one-off re-run with 3 more seeds (not saved) put candidate_7 and the baseline at about 0.55
  each, so tuning made little difference. All results are in `reports/metrics/dnn_cv_results.csv`.

### 6.7 Final training (`src/train_evaluate.py`)

Both final models are trained on **all 519 training rows**:

- **Random Forest:** the complete pipeline is fitted in one step.
- **DNN:**
  - Its preprocessor and class weights are fitted on the 519 rows.
  - It trains for a **fixed 23 epochs, without early stopping**. 23 is the mean best epoch found by
    early stopping in the Stage 7 folds (23.2). Fixing it lets every training row be used, and the
    test set plays no part in choosing it.

Only the Scenario A models are saved. Scenario B models are trained with identical settings for the
ablation and then discarded.

## 7. Results

All scores in this section come from the **130-student held-out test set**, evaluated once. They
are stored in `reports/metrics/test_comparison.csv`, `test_classification_reports.json`,
`test_confusion_matrices.json` and `final_training_summary.json`.

### 7.1 Scenario A (early warning)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Low precision | **Low recall** |
|---|---|---|---|---|---|
| Random Forest | 0.500 | **0.462** | 0.506 | 0.292 | **0.350** |
| DNN | 0.438 | **0.414** | 0.440 | 0.269 | **0.350** |

Per-class F1 (Low / Medium / High): RF 0.32 / 0.56 / 0.51; DNN 0.30 / 0.45 / 0.48.

**Confusion matrices** (rows = true class, columns = predicted; order Low / Medium / High;
figures `reports/figures/11_rf_test_confusion_matrix.png` and `12_dnn_test_confusion_matrix.png`):

- Random Forest: `[[7, 6, 7], [15, 35, 21], [2, 14, 23]]`
- DNN: `[[7, 7, 6], [17, 27, 27], [2, 14, 23]]`

**How to read these results:**

- **The test scores are lower than the cross-validation estimates** (RF 0.587 → 0.462, DNN 0.548 →
  0.414). The test set appears harder than an average CV fold (one-off diagnostics, not saved):
  - Its 20 Low students have past failures less often (35% vs 53% of Low students in training),
    and they answered "no" to wanting higher education less often (20% vs 36%).
  - The Random Forest predicted 7 of them as High, and the DNN 6. Of the RF's 7, 3 have G3 = 0,
    which suggests dropout, something these inputs cannot foresee.
- **The uncertainty is large.** A one-off bootstrap of the test predictions gave 95% intervals of
  0.37–0.55 (RF) and 0.32–0.50 (DNN) for macro-F1, and 0.15–0.56 (RF) and 0.14–0.57 (DNN) for
  Low recall.
- The Random Forest scored higher than the DNN both in CV and on the test set. **This single test
  set cannot show that the difference is significant.**
- On this small tabular dataset, the DNN did not outperform the traditional model, a common
  outcome for data of this size.

### 7.2 Scenario B ablation (with G1/G2, same students and settings)

| Model | Accuracy | Macro-F1 | Low recall |
|---|---|---|---|
| Random Forest | 0.808 | 0.789 | 0.750 |
| DNN | 0.762 | 0.732 | 0.650 |

Adding the two period grades raises macro-F1 by about 0.32. Once G1 and G2 are known, the final
grade is largely determined. Scenario B therefore answers an easier, later question, not the
early-warning one. Figure: `reports/figures/13_scenario_b_ablation.png`.

**Why the app uses Scenario A:** its purpose is to flag students who may need support before any
grades of the year exist. Only Scenario A works with that information.

## 8. Streamlit application

**What it does:** you enter one student's information, and the app shows the predicted performance
category from **both** saved Scenario A models side by side.

**Launch** (from the project root, with the environment from [Quick start](#4-quick-start)):

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

Then open the URL printed in the terminal (normally <http://localhost:8501>). If `models/` is empty,
run `python -m src.train_evaluate` first.

**Inputs:** 30 fields in four sections: school and personal background, family background, study
habits and support, free time and lifestyle.

- Dropdowns offer exactly the categories the models were trained on.
- Numbers are limited to the ranges seen in training (e.g. absences 0–32).
- **No G1, G2 or G3 fields.** No grades from the current year are needed.

**Outputs:** for each model, the predicted category (Low / Medium / High) in a coloured box, plus
the model-estimated probability of each class.

- **Probabilities:** they show how the model splits its belief across the three classes, and they
  always sum to 100%. They are **not calibrated certainty**: a 70% "High" does not mean a 70%
  chance of a high grade.
- **Why the two models can disagree:** they learn in different ways. The Random Forest combines
  500 decision trees; the DNN learns a smooth function of all inputs at once. They also reached
  only modest accuracy, so borderline students often get different answers. The app points out
  disagreements, which signal an uncertain case.
- **Support, not replacement:** the models miss most at-risk students (Low recall 0.35 on the test
  set) and know nothing beyond the 30 inputs. A prediction should prompt a closer look or a
  conversation, never a decision about a student on its own. These limitations are also shown in
  the app.

**Code:**

- `src/predict.py`:
  - `load_artifacts()` loads and cross-checks the four model files: Scenario A only, feature order,
    no G1/G2/G3 inputs, class order Low/Medium/High.
  - `predict_student(features, model="rf" | "dnn")` validates one student's inputs and returns the
    predicted class and its probabilities. It never refits anything.
- `app/streamlit_app.py` contains only the interface, and caches the loaded models with
  `st.cache_resource`.

## 9. Limitations and future improvements

**Limitations:**

- **Small data:** 649 students, a 130-student test set with only 20 Low students. Every test metric
  has wide uncertainty, and a different random split could change the ranking of the two models.
- **Weak early signals:** without G1/G2, the strongest single association with the target is
  |ρ| = 0.40. Students who drop out (G3 = 0) are practically unpredictable from these inputs.
- **Narrow population:** two Portuguese schools and one subject. The results may not transfer to
  other schools, countries or years.
- **Project-defined categories:** the 0–9 / 10–13 / 14–20 boundaries are our own choice.
- **Fixed DNN training length:** 23 epochs comes from CV folds with fewer rows (332). The best value
  for 519 rows may differ slightly.
- **Fairness:** inputs such as sex, address and family background can carry social bias. The
  models have not been audited for fairness.

**Possible improvements** (not implemented):

- Repeated or nested cross-validation for more stable model comparisons.
- Probability calibration, and a tuned decision threshold for the Low class to raise recall.
- Model explanations: global feature importance (e.g. permutation importance) and per-student
  explanations in the app.
- More data, e.g. the Mathematics course file or more schools and years.
- A fairness analysis across sex, school and address groups.

## 10. Development stages

| Stage | Content | Main files |
|---|---|---|
| 0 | Environment, dataset download and verification | `requirements.txt`, `data/raw/` |
| 1 | Configuration, data validation, target, stratified split | `src/config.py`, `src/data.py` |
| 2 | Exploratory data analysis | `notebooks/eda.ipynb`, figures 01–08 |
| 3 | Shared preprocessing | `src/preprocessing.py` |
| 4 | Mutual-information feature selection (inside CV) | `src/feature_selection.py`, figure 09 |
| 5 | Random Forest baseline and tuning | `src/random_forest.py` |
| 6 | DNN architecture and baseline | `src/dnn.py`, figure 10 |
| 7 | DNN tuning (5-fold CV) | `src/dnn_tuning.py` |
| 8 | Final training, single test evaluation, Scenario B ablation | `src/train_evaluate.py`, `models/`, figures 11–13 |
| 9 | Streamlit application | `src/predict.py`, `app/streamlit_app.py` |
| 10 | Final audit and documentation | this README |

All stages are complete.

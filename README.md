# Student Academic Performance Prediction Using Deep Neural Networks

A college Deep Neural Networks project. It predicts a student's final academic
performance **category** from demographic, academic, social and behavioural
information. A Deep Neural Network (TensorFlow/Keras) is compared with a
Random Forest baseline, and a Streamlit app serves predictions.

> **Status:** Stages 0–2 (setup, data split, EDA) are complete. Later stages are not implemented yet.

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
| 3 | Shared preprocessing | ⏳ |
| 4 | Feature selection (mutual information, inside CV) | ⏳ |
| 5 | Random Forest baseline + tuning | ⏳ |
| 6 | DNN architecture + first training | ⏳ |
| 7 | DNN hyperparameter tuning | ⏳ |
| 8 | Final training, test evaluation, model comparison, Scenario B | ⏳ |
| 9 | Streamlit application | ⏳ |
| 10 | README results and final clean-up | ⏳ |

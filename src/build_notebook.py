"""Generate the anonymous, executable tutorial notebook."""

from pathlib import Path

import nbformat as nbf


PROJECT_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = PROJECT_DIR / "notebooks" / "nonhome_discharge_tutorial.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md("""
# Predicting Non-Home Discharge Using Early Hospital Data

## A reproducible healthcare machine-learning tutorial

This tutorial compares **logistic regression** with **histogram-based gradient
boosting** to predict whether an adult hospitalization ends in discharge home
or discharge to post-acute institutional care. Only information available in
the first 24 hours is used.

> Educational use only. This retrospective model is not a clinical decision
> tool and has not been externally validated.
"""),
    md("""
## Learning objectives

After completing this tutorial, a learner should be able to:

1. Convert a clinical question into a time-anchored prediction task.
2. Construct a MIMIC-IV cohort without outcome leakage.
3. Split longitudinal healthcare data at the patient level.
4. Compare an interpretable linear baseline with nonlinear gradient boosting.
5. Evaluate discrimination, precision-recall performance, calibration, and a
   decision threshold.
6. use SHAP and subgroup metrics cautiously rather than treating them as causal
   explanations or proof of fairness.
"""),
    md("""
## 1. Clinical question

Post-acute placements can require early coordination among clinicians, case
managers, patients, families, and receiving facilities. The prediction question
is:

**At 24 hours after admission, can available demographic, admission, and
laboratory information identify patients likely to need post-acute
institutional care rather than discharge home?**

The intended use is educational exploration of early discharge-planning risk,
not automated placement decisions.
"""),
    md("""
## 2. Data source and privacy

The analysis uses credentialed **MIMIC-IV v3.1** data. Required tables are:

- `hosp/admissions.csv.gz`
- `hosp/patients.csv.gz`
- `hosp/labevents.csv.gz`
- `hosp/d_labitems.csv.gz`

MIMIC files are never included in the repository. Run this tutorial only in an
authorized environment, do not publish patient-level rows, and follow the
PhysioNet data use agreement.
"""),
    code("""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures"

print("Aggregate tutorial outputs found:", TABLE_DIR.exists() and FIGURE_DIR.exists())
"""),
    md("""
## 3. Define the target before selecting predictors

Outcome 0, **Home**:

- `HOME`
- `HOME HEALTH CARE`

Outcome 1, **Non-home post-acute care**:

- `SKILLED NURSING FACILITY`
- `REHAB`
- `CHRONIC/LONG TERM ACUTE CARE`

Deaths, hospice, transfers, discharge against advice, ambiguous facilities, and
missing destinations are excluded because they represent different clinical
processes. This narrow mapping improves label interpretability.
"""),
    code("""
# Core target logic used in src/build_cohort.py
HOME = {"HOME", "HOME HEALTH CARE"}
NONHOME = {
    "SKILLED NURSING FACILITY",
    "REHAB",
    "CHRONIC/LONG TERM ACUTE CARE",
}

def map_outcome(discharge_location):
    if discharge_location in HOME:
        return 0
    if discharge_location in NONHOME:
        return 1
    return None  # Excluded from this binary task
"""),
    md("""
## 4. Time zero, observation window, and leakage

- **Time zero:** hospital admission (`admittime`).
- **Observation window:** admission through 24 hours.
- **Prediction time:** 24 hours after admission.
- **Outcome:** final discharge destination.

The cohort requires at least 24 hours of hospitalization so every included
encounter has the same observation opportunity. `dischtime` is used only for
this eligibility rule. It is never a predictor.

Do not use final diagnoses, total length of stay, downstream procedures,
post-window medication, future transfers, or discharge-planning fields. They
would allow the model to learn information unavailable at prediction time.
"""),
    code("""
# Rebuild the local cohort after placing authorized files in data/raw.
# The script performs the SQL joins, restricts labs to the first 24 hours,
# and writes ignored patient-level Parquet files to data/derived.
#
# Run from the project root:
#   .venv/bin/python src/build_cohort.py

required_scripts = ["build_cohort.py", "run_eda.py", "train_models.py", "explain_models.py"]
for script in required_scripts:
    print(script, "OK" if (PROJECT_DIR / "src" / script).exists() else "MISSING")
"""),
    md("""
## 5. Candidate predictors

Admission-time variables include age, recorded gender, recorded race,
admission type, admission location, insurance, and marital status. Eleven
common blood tests contribute first, minimum, and maximum values during the
24-hour window.

Age is capped at 90 because MIMIC shifts ages for very old patients during
de-identification. Race is a recorded social/administrative category, not a
biological variable. Its use requires explicit bias analysis.
"""),
    code("""
LABS = [
    "bicarbonate", "calcium", "chloride", "creatinine", "glucose",
    "hemoglobin", "platelets", "potassium", "sodium", "bun", "wbc",
]
NUMERIC_FEATURES = ["age"] + [
    f"{lab}_{summary}" for lab in LABS for summary in ("first", "min", "max")
]
CATEGORICAL_FEATURES = [
    "gender", "race", "admission_type", "admission_location",
    "insurance", "marital_status",
]
print(len(NUMERIC_FEATURES), "numeric and", len(CATEGORICAL_FEATURES), "categorical predictors")
"""),
    md("""
## 6. Cohort and missingness

Missing laboratory values are not automatically errors: a test may not have
been clinically indicated. Median imputation is fitted on training data only,
and missing indicators preserve whether a value was observed. No test-set
statistics are used in preprocessing.
"""),
    code("""
cohort_summary = pd.read_csv(TABLE_DIR / "cohort_summary.csv")
missingness = pd.read_csv(TABLE_DIR / "missingness_summary.csv")
display(cohort_summary.round(2))
display(missingness.head(12).round(2))
display(Image(filename=FIGURE_DIR / "feature_missingness.png"))
"""),
    md("""
## 7. Patient-level data splitting

Randomly splitting hospitalizations would leak patient-specific information
when one person has multiple admissions. `StratifiedGroupKFold` assigns all
encounters for a `subject_id` to a single partition while keeping outcome
prevalence similar.

- Training: 60%
- Validation: 20%
- Test: 20%

The validation set selects the classification threshold. The test set is used
once after the workflow is frozen.
"""),
    code("""
split_summary = pd.read_csv(TABLE_DIR / "split_summary.csv")
display(split_summary.round(3))
display(Image(filename=FIGURE_DIR / "outcome_distribution.png"))
"""),
    md("""
## 8. Logistic regression baseline

The baseline pipeline uses training-set median imputation with missing
indicators, robust scaling for numeric variables, and one-hot encoding for
categorical variables. Logistic regression provides a familiar reference and
directional coefficients, but coefficients should not be interpreted as causal
effects.
"""),
    code("""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

numeric = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("scaler", RobustScaler()),
])
categorical = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=100)),
])
logistic_pipeline = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])),
    ("classifier", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=42)),
])
print(logistic_pipeline)
"""),
    md("""
## 9. Histogram-based gradient boosting

Gradient boosting sequentially adds shallow trees that correct earlier errors.
Histogram binning makes training efficient for this large cohort. The model can
represent nonlinear age effects and interactions that logistic regression
cannot capture without manual feature engineering.

The fixed configuration uses early stopping rather than an extensive tuning
search. This keeps the tutorial reproducible and limits validation overfitting.
"""),
    code("""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder

boosting_model = HistGradientBoostingClassifier(
    learning_rate=0.08,
    max_iter=250,
    max_leaf_nodes=31,
    min_samples_leaf=40,
    l2_regularization=1.0,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=42,
)
print(boosting_model)
"""),
    md("""
## 10. Evaluation metrics and threshold

ROC-AUC measures ranking across all thresholds. PR-AUC is important because
only about one fifth of encounters have the positive outcome. Brier score
assesses probability error, while calibration plots compare predicted and
observed risk.

The classification threshold maximizes F1 on the validation set. This is a
teaching choice, not a universally correct clinical threshold. A deployed
workflow would choose a threshold from explicit resource and harm tradeoffs.
"""),
    code("""
metrics = pd.read_csv(TABLE_DIR / "model_metrics.csv")
display(metrics.round(3))
display(Image(filename=FIGURE_DIR / "model_performance.png"))
"""),
    md("""
## 11. Interpretation with coefficients and SHAP

Global SHAP importance summarizes average model dependence, not causality.
SHAP values can be influenced by correlated predictors and the encoding of
categorical features. Here, age dominates the model, followed by admission and
social/administrative variables, then laboratory summaries.

That pattern is clinically plausible for post-acute placement, but it also
shows that the model may reproduce existing social and healthcare-system
patterns.
"""),
    code("""
shap_importance = pd.read_csv(TABLE_DIR / "shap_importance.csv")
display(shap_importance.head(15).round(3))
display(Image(filename=FIGURE_DIR / "shap_beeswarm.png"))
"""),
    md("""
## 12. Subgroup analysis

Performance is reported descriptively by age, recorded gender, and broad
recorded race categories. These comparisons do not establish fairness. Group
sizes, outcome prevalence, measurement processes, and a single global threshold
all affect sensitivity and specificity.

The large age differences below are particularly important: one threshold
produces low sensitivity in younger adults and low specificity in the oldest
group. This model should not be deployed without prospective validation and a
careful threshold policy.
"""),
    code("""
subgroups = pd.read_csv(TABLE_DIR / "subgroup_metrics.csv")
display(subgroups.round(3))
display(Image(filename=FIGURE_DIR / "subgroup_performance.png"))
"""),
    md("""
## 13. Conclusions

- Early hospital data carried useful signal for non-home discharge.
- Gradient boosting modestly improved discrimination and probability error over
  logistic regression.
- Calibration was visually close to ideal in this internal test set.
- Age and social/administrative variables dominated model behavior.
- Fixed-threshold subgroup performance varied substantially, especially by age.

The model is best understood as a reproducible teaching example about temporal
cohort design, leakage prevention, calibration, interpretation, and bias.
"""),
    md("""
## 14. Limitations

1. Single-center retrospective data may not generalize to other hospitals.
2. Discharge destination reflects clinical needs, family support, insurance,
   bed availability, local practice, and structural inequities.
3. Requiring a 24-hour stay excludes shorter encounters and creates a landmark
   cohort rather than an admission-time cohort.
4. Missingness is informative and may differ across hospitals.
5. No external or prospective validation was performed.
6. SHAP and coefficients describe model associations, not causal effects.
7. The outcome mapping excludes several clinically important destinations.
"""),
    md("""
## 15. Reproduction checklist

1. Obtain credentialed MIMIC-IV v3.1 access.
2. Place the four required `.csv.gz` files in `data/raw/`.
3. Create the environment from `requirements.txt`.
4. Run `src/build_cohort.py`.
5. Run `src/run_eda.py`.
6. Run `src/train_models.py`.
7. Run `src/explain_models.py`.
8. Execute this notebook from top to bottom.

All random seeds are fixed. Patient-level files, raw data, split assignments,
and saved models are ignored by version control.
"""),
    md("""
## References

- Johnson AEW et al. MIMIC-IV, a freely accessible electronic health record
  dataset. *Scientific Data*. 2023;10:1. doi:10.1038/s41597-022-01899-x.
- Lundberg SM, Lee SI. A unified approach to interpreting model predictions.
  *Advances in Neural Information Processing Systems*. 2017.
- scikit-learn documentation: model evaluation, preprocessing, grouped cross
  validation, and histogram-based gradient boosting.

## AI assistance disclosure

OpenAI Codex (GPT-5) was used to assist with code drafting, debugging,
organization, and language editing. All analyses were executed locally in the credentialed
environment, outputs were reviewed, and no patient-level MIMIC data were sent to
a public AI service. The submitter remains responsible for the final work.
"""),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
)
NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
nbf.write(notebook, NOTEBOOK_PATH)
print(NOTEBOOK_PATH)

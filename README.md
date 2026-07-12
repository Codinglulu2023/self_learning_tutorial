# Predicting Non-Home Discharge Using Early Hospital Data

This project is an anonymous, educational self-learning tutorial comparing
logistic regression and histogram-based gradient boosting for predicting discharge to post-acute care
using information available during the first 24 hours of a hospitalization.

## Data access

The tutorial uses credentialed MIMIC-IV data. MIMIC data and patient-level
derived files are not included and must never be committed to a public
repository. Users must obtain their own authorized access and follow the
PhysioNet data use agreement.

## Planned prediction task

- Outcome 0: discharge to HOME or HOME HEALTH CARE
- Outcome 1: discharge to SKILLED NURSING FACILITY, REHAB, or
  CHRONIC/LONG TERM ACUTE CARE
- Prediction time: 24 hours after hospital admission
- Models: logistic regression and histogram-based gradient boosting
- Explainability: SHAP

## Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the analysis

Place `admissions.csv.gz`, `patients.csv.gz`, `labevents.csv.gz`, and
`d_labitems.csv.gz` in `data/raw/`, then run:

```bash
.venv/bin/python src/build_cohort.py
MPLCONFIGDIR=.cache/matplotlib .venv/bin/python src/run_eda.py
MPLCONFIGDIR=.cache/matplotlib .venv/bin/python src/train_models.py
MPLCONFIGDIR=.cache/matplotlib .venv/bin/python src/explain_models.py
.venv/bin/python src/build_notebook.py
```

The final notebook is in `notebooks/`, the anonymous code PDF is in
`output/pdf/`, and the PowerPoint with speaker notes is in `slides/`.

## Before submission

- Replace the anonymous-code-link placeholder in the title-slide speaker notes.
- Do not upload `data/`, `models/`, raw MIMIC files, or patient-level outputs.
- Confirm the notebook, PDF, presentation, and repository contain no name,
  student ID, local username, or identifying repository history.
- Cite AI assistance according to the course policy.

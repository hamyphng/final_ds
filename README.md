# Early dropout warning and advising prioritisation (UCI Student Dropout)

Decision support for an academic advising office: at the end of semester 1, with capacity for only **K advising sessions** in semester 2, which students should be invited first?

The project predicts P(dropout) from information available **at the end of semester 1** (admission, financial and semester-1 results; no semester-2 columns), turns it into a ranked list (`P × units enrolled in semester 1`) with a suggested type of support, compares it with simple rules, and serves it in a Streamlit dashboard.

Full plan: [plan_en.md](plan_en.md).

## Project at a glance

| | |
|---|---|
| Data | UCI *Predict Students' Dropout and Academic Success* (id 697), CC BY 4.0, one CSV |
| Size | 4,424 students; 3,630 after dropping `Enrolled` (dropout rate 39.1%) |
| Target | `dropout = 1` if `Target == "Dropout"`, 0 if `"Graduate"` |
| Prediction time | End of semester 1 (scenarios: admission only / + semester 1 / + semester 2) |
| Split | Stratified 60/20/20 (2,178 / 726 / 726), test run once |
| Models | Dummy, Logistic Regression, Decision Tree, Random Forest |
| Decision metrics | Precision@K, Lift@K, Units@K vs 3 rule-based baselines |

## Repository structure

```
data/raw/          data.csv from UCI (not committed)
data/processed/    clean.csv (not committed)
notebooks/         dropout_dss.ipynb (all steps and all functions, one section per step)
models/ results/ figures/
app/               Streamlit dashboard
```

## Setup (Windows)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name dropout-dss --display-name "Python (dropout-dss)"
```

Put `data.csv` from the UCI zip into `data/raw/`.

## Run

```powershell
jupyter lab                         # run notebooks/dropout_dss.ipynb top to bottom, kernel "Python (dropout-dss)"
streamlit run app/streamlit_app.py  # dashboard (after running the notebook)
```

## Results

All numbers are on the held-out test set (726 students, run once) unless marked CV.

| | |
|---|---|
| Model | Random Forest (CV ROC-AUC 0.935; Logistic Regression 0.934, tied) |
| Test ROC-AUC / PR-AUC | 0.947 / 0.941 |
| Threshold (recall ≥ 80% on validation) | 0.46 → test recall 86.6%, precision 84.5% |
| Without `Debtor` / `Tuition fees up to date` | CV ROC-AUC 0.922 (−0.013) |
| Warning time (CV ROC-AUC) | admission 0.769 · semester 1 **0.935** · semester 2 0.947 |

**Advising list at K = 100** (14% of test students):

| Ranking | Precision@K | Dropouts reached | Units@K |
|---|---|---|---|
| Model, P × units (the decision) | 93% | 93 | **651** |
| Model, P only | **100%** | **100** | 570 |
| B2 most failed units first | 98% | 98 | 609 |
| B3 debtors first | 78% | 78 | 468 |
| B1 random | 43% | 43 | 268 |

Key findings:
- Semester-1 results carry almost all the signal; waiting for semester 2 adds only 0.012 ROC-AUC.
- A simple rule (most failed semester-1 units first) is nearly as good as the model for K ≤ 150; the model pulls ahead for larger K and supplies the risk score the decision matrix needs.
- Ranking by P × units trades 7 dropouts reached for 81 more units at K = 100, and drops every student with fewer than 6 units from the list.

## Assumptions and limitations

- Units enrolled in semester 1 stand for the tuition and progress lost if a student drops out.
- K (advisors × sessions per advisor) is an assumption and a slider on the dashboard.
- It is not known when `Debtor` and `Tuition fees up to date` were recorded; a version without them is reported for comparison.
- `Enrolled` students are dropped because their outcome is unknown.
- No year of enrolment, so the split is random, not by time.
- No record of advising sessions: we measure whether the list **targets the right students**, not how many it would keep.
- Gender, nationality, international status and marital status are not model features.

## Reference

Realinho, V., Machado, J., Baptista, L. & Martins, M. V. (2022). Predicting Student Dropout and Academic Success. *Data* 7(11), 146.

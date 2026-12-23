# Predicting poor semester-2 results and prioritising academic support (UCI Student Dropout)

Decision support for an academic advising office: at the end of semester 1, with capacity for only **K one-to-one support sessions** in semester 2, which students should be invited first, based on their risk of **poor semester-2 performance**?

The project predicts P(poor semester-2 performance) from information available **at the end of semester 1** (admission, financial and semester-1 results; semester-2 columns only build the target). It turns that into a ranked list (`P × units enrolled in semester 1`), split between a *recovery* and a *prevention* pool, with a suggested type of support. The list is compared with simple rules and served in a Streamlit dashboard.

Full plan: [plan_en.md](plan_en.md).

## Project at a glance

| | |
|---|---|
| Data | UCI *Predict Students' Dropout and Academic Success* (id 697), CC BY 4.0, one CSV |
| Size | 4,424 students; **4,244** after removing 180 with no semester-2 units (Enrolled kept) |
| Target | `low_perf_2 = 1` if the student passes **< 50%** of semester-2 units enrolled: 1,034 students (24.4%) |
| Prediction time | End of semester 1 (scenario: at admission) |
| Split | Stratified 60/20/20 (2,546 / 849 / 849), test run once |
| Model | Logistic Regression, 7 variables (`pass_rate_1`, semester-1 grade and units enrolled, financial issue, scholarship, age, admission grade) |
| Baselines | Dummy; lowest semester-1 pass rate (B4); most failed semester-1 units (B2); financial issue first (B3); random (B1) |
| Decision metrics | Precision@K, Lift@K, Failed units@K, always with K as a share of students |

## Repository structure

```
data/raw/          data.csv from UCI (not committed)
data/processed/    clean.csv (not committed)
notebooks/         student_support_dss.ipynb (all steps and all functions, one section per step)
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
jupyter lab                         # run notebooks/student_support_dss.ipynb top to bottom, kernel "Python (dropout-dss)"
streamlit run app/streamlit_app.py  # dashboard (after running the notebook)
```

## Results

Test-set numbers come from the held-out 849 students (run once); CV numbers are 5-fold CV on the training set.

| | |
|---|---|
| CV ROC-AUC / PR-AUC | Logistic, 7 variables **0.953 / 0.903** · all variables 0.956 / 0.909 · rule "lowest semester-1 pass rate" 0.942 / 0.878 · admission only 0.776 |
| Without `Debtor` / `Tuition fees up to date` | all variables 0.954 (−0.002) |
| Test ROC-AUC / PR-AUC / Brier | 0.939 / 0.882 / 0.073 |
| Threshold (recall ≥ 80% on validation) | 0.46 → test recall **73%** (151 of 207), precision 85%, specificity 96% |
| Harder group (passed ≥ 50% of semester-1 units, test) | ROC-AUC model **0.831** vs rule 0.757 |
| Cut-off 80% instead of 50% (CV) | Logistic 0.912 vs rule 0.894 |

**Support list at K = 100** (12% of test students):

| List | Precision | Poor performers reached | Failed units | From the prevention pool (poor) |
|---|---|---|---|---|
| P × units, pools 70/30 (the decision) | 81% | 81 | 504 | 30 (12) |
| P × units, single ranking | 98% | 98 | 565 | 1 (0) |
| B4 lowest semester-1 pass rate | 98% | 98 | 542 | 0 (0) |
| B2 most failed units | 93% | 93 | 550 | 3 (0) |
| B3 financial issue first | 72% | 72 | 438 | 39 (16) |
| B1 random | 21% | 21 | 176 | 80 (3) |

Key findings:
- Semester-1 results carry almost all the signal: 98% of students who passed no semester-1 unit were poor in semester 2, against 4% of those who passed 80% or more.
- Across all students the model is only slightly better than the rule "lowest semester-1 pass rate first". It helps most among students who passed ≥ 50% of semester-1 units, where it also gives a probability and reasons for each student.
- A single ranking fills K almost entirely with students who already failed heavily. Reserving 30% of K for the prevention pool reaches 12 poor performers the rules miss, at the cost of overall precision (98% → 81%). The split is a slider on the dashboard.
- Recall on the test set (73%) is below the 80% reached on validation; expect to miss about 1 in 4 poor performers at the locked threshold.
- 85% of poor performers eventually dropped out, but 35% of dropouts were not poor in semester 2: the target overlaps with dropout but is not the same.

## Assumptions and limitations

- Poor performance = passing < 50% of semester-2 units: an operational definition, tested against an 80% cut-off.
- The 180 students with 0 semester-2 units (all in course 171, every curricular-unit column 0) are assumed to be unrecorded, not poor performers.
- 221 poor performers took no semester-2 assessments and may already have left; they stay in the target.
- Semester-1 units enrolled stand in for semester-2 workload (82% enrolled in the same number of units; r = 0.92).
- K (advisors × sessions per advisor) and the recovery/prevention split are assumptions and sliders on the dashboard.
- It is not known when `Debtor` and `Tuition fees up to date` were recorded; a version without them is reported for comparison.
- No year of enrolment, so the split is random, not by time. Data from one institution only.
- No record of advising sessions: we measure whether the list **targets the right students**, not whether support improves their results.
- Gender, nationality, international status and marital status are not model features.

## Reference

Realinho, V., Machado, J., Baptista, L. & Martins, M. V. (2022). Predicting Student Dropout and Academic Success. *Data* 7(11), 146.

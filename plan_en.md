# Project plan: Predicting semester-2 results and prioritising academic support (UCI 697, one file)

**Project title:**
Student Performance Prediction for Academic Support: Identifying Students at Risk of Poor Semester-2 Results from Admission and Semester-1 Data

**Management question:** At the end of semester 1, the advising office has only K one-to-one support sessions for semester 2. Which students should be invited first, based on their risk of **poor semester-2 performance**?

**Decision-maker:** head of the academic advising office.

**Why the problem is semi-structured:** the model only estimates who is at risk. The manager still has to choose the type of support, the number of sessions, and how to divide them between students who are already failing and students who show early signs of trouble.

> Parts marked **[ADVANCED – optional]** are not needed for the basic version.
> **Data** figures in this plan were counted on the real file (4,424 rows). **Model** figures marked *trial* come from trial runs on the training set (CV) and the validation set. The final numbers, including the single test-set run, are in `notebooks/student_support_dss.ipynb` and the README.
> **Scope:** this is a retrospective early-warning study on **historical data from one institution**. The model applies only to students **enrolled in at least one semester-2 unit**, and it has not been validated at other institutions.
> This version replaces the dropout version on `main` (notebook, dashboard, README). The slides and script still have to be updated.

---

## 0. Changes from the dropout version

| Part | Dropout version (current) | New version | Effort |
|---|---|---|---|
| Target | Dropout vs Graduate | `low_perf_2 = 1` if the student passes **less than 50%** of semester-2 units | Small |
| Students | 3,630 (794 Enrolled removed) | **4,244** (Enrolled kept, 180 students with no semester-2 units removed) | Small |
| Positive class | 39.1% | **24.4%** (1,034 students) | |
| Features | All admission + financial + semester-1 columns | **7 variables** from those groups; full set for comparison | Small |
| Semester-2 columns | Used in the "add semester 2" scenario | **Only used to build the target**, never as features | Drop that scenario |
| Original `Target` column | The target | Never a feature, descriptive use only | Small |
| Models | Dummy, LR, Decision Tree, Random Forest | **Logistic Regression only** (no tree or forest) | Less code |
| CV and split | 5-fold, 60/20/20 | Keep the code, choose a new threshold | Re-run |
| Baselines, top-K, matrix | B1/B2/B3, P × units | Same idea, new metrics | Medium |
| Dashboard, slides, script | 4 pages, 15 slides | Same structure, new text, figures and numbers | Medium |

---

## 1. Preprocessing and EDA

**Prediction time = end of semester 1.** Use only admission, financial and semester-1 information.

**Tasks**
1. Load the file and clean the column names (keep the existing code). There are no duplicate rows and no missing values.
2. **Remove the 180 students with 0 units enrolled in semester 2**, because a pass rate cannot be computed for them.
   - All 180 belong to `Course = 171` (Animation and Multimedia Design, 215 students in total). **All 12 of their curricular-unit columns are 0** in both semesters, yet 75 of them (42%) graduated. This most likely means the data was not recorded, not that they performed poorly. The dataset documentation does not explain it, so state it as an assumption.
   - Describe this group in one line of the report: 77 dropped out, 75 graduated, 28 still enrolled.
   - Do not label them as poor performers.
3. Build the target:

```python
E2 = "Curricular units 2nd sem (enrolled)"
A2 = "Curricular units 2nd sem (approved)"
PASS_CUT = 0.5

df = raw[raw[E2] > 0].copy()
df["pass_rate_2"] = df[A2] / df[E2]
df["low_perf_2"] = (df["pass_rate_2"] < PASS_CUT).astype(int)
```

4. Rebuild the existing semester-1 columns: `pass_rate_1` (used in the model), `failed_units_1` (for baseline B2 and the ablation), `no_eval_1` (for segmentation).
5. **Prevent leakage:** remove every `2nd sem` column, `pass_rate_2` and `Target` from the feature list, and add an `assert` that checks this.

**Why 50%?** It is an **operational definition** chosen for this project, not a universal standard. The reason: failing more than half of the enrolled units is a clear difficulty that justifies a one-to-one session. Students at exactly 50% (135) are **not** counted as poor performers. Step 7 tests an 80% cut-off.

**Why not predict the semester-2 average grade?** 690 students have a grade of 0 because they passed no units, while everyone else has 10 or more. The distribution splits in two, which does not suit linear regression.

**Composition of the poor-performance group (include as a table)**

| Group | Students | Note |
|---|---|---|
| Took assessments but passed less than 50% of units | 813 | Needs academic support |
| Took no assessments in semester 2 | 221 | 93% had already passed no units in semester 1; 220 eventually dropped out. Check whether they are still studying |

**Suggested charts**
- Distribution of `pass_rate_2`, with a line at 50%.
- **Key chart:** poor semester-2 performance by semester-1 results:

| Semester-1 pass rate | Students | Poor in semester 2 |
|---|---|---|
| 0% | 538 | **98%** |
| Above 0 to below 50% | 310 | 75% |
| 50% to below 80% | 635 | 26% |
| 80% or more | 2,761 | 4% |

- Poor-performance rate by tuition status (not up to date 62%, up to date 19%), debt (45% vs 22%), scholarship (7% vs 30%), and course.

---

## 2. Feature engineering

The main model uses only **7 variables**, all numeric or 0/1, so no one-hot encoding is needed:

| Variable | Group |
|---|---|
| `pass_rate_1` | Semester 1 |
| Semester-1 average grade | Semester 1 |
| Semester-1 units enrolled | Semester 1 |
| `financial_issue` (debtor, or tuition not up to date) | Financial |
| `Scholarship holder` | Financial |
| `Age at enrollment` | Admission |
| `Admission grade` | Admission |

`failed_units_1` and semester-1 units passed are left out because they largely repeat `pass_rate_1` and make the coefficients hard to read. Scale with `StandardScaler` inside the `Pipeline`. Gender, nationality, marital status and international status are not used.

**Full version for comparison:** all admission, financial and semester-1 columns, with one-hot encoding and rare codes grouped (existing code).

---

## 3. Segmentation

Keep the 6 academic × financial groups, recalculated for the new target. Cells show the poor-performance rate:

| Semester-1 results | No financial issue | Financial issue |
|---|---|---|
| Good (≥ 80%) | 3% (n = 2,478) | 11% (n = 283) |
| Medium (40% to below 80%) | 26% (n = 560) | 48% (n = 189) |
| Weak (< 40% or no assessments) | 92% (n = 458) | 96% (n = 276) |

Key point: a financial issue makes a large difference in the **medium** group, while risk in the weak group is already very high. The suggested support types (academic / financial / both) stay the same.

Two different cut points are used on purpose: the academic groups (and so the support type) keep the 40% / 80% cuts of the dropout version, while the recovery / prevention pools (Step 6) and the "harder group" (Step 5) use 50%, the same cut as the target.

---

## 4. Model: Logistic Regression

- Stratified 60/20/20 split on the new target, `random_state = 42`: **2,546 / 849 / 849**.
- 5-fold CV on the training set. Tune one parameter only: regularisation strength.
- Main metric: ROC-AUC, reported with **PR-AUC** because only 24% of students are in the positive class.
- **Required baselines**, evaluated on the same folds and the same test set:
  - **Dummy:** predicts the class rate; this is the floor.
  - **Simple rule:** rank by lowest `pass_rate_1`, no model needed. This is the most important baseline.
  - For top-K selection, compare with B1 to B4 in Step 5.

**Trial results (CV on the training set)**

| | ROC-AUC | PR-AUC |
|---|---|---|
| Baseline: Dummy | 0.500 | 0.244 |
| Baseline: "lowest semester-1 pass rate" rule | 0.942 | 0.877 |
| **Logistic, 7 variables (main)** | **0.953** | **0.899** |
| Logistic, all variables | 0.955 | 0.908 |
| Logistic, all variables without `Debtor` and `Tuition fees up to date` | 0.953 | 0.904 |
| Logistic, admission information only (including scholarship) | 0.774 | 0.518 |

**Ablation: are 7 variables enough?** (CV repeated 10 times)

| Variables | ROC-AUC, all students | ROC-AUC, students who passed ≥ 50% of semester-1 units |
|---|---|---|
| `pass_rate_1` only | 0.940 | 0.811 |
| 3 semester-1 academic variables | 0.946 | 0.837 |
| 3 academic variables + financial issue, scholarship | 0.953 | 0.858 |
| **7 variables (main)** | **0.953** | **0.856** |
| 7 variables + `failed_units_1` | 0.953 | 0.858 |
| 7 variables + units without evaluations | 0.952 | 0.856 |
| 7 variables + semester-1 units passed | 0.953 | 0.858 |

The "`pass_rate_1` only" row ranks students the same way as the simple rule. The small difference (0.940 vs 0.942) comes from how the folds are pooled.

This table answers the question: **does information beyond semester-1 results improve prediction?** Yes, but only a little. The 7-variable set beats the 3 academic variables by 0.006 (95% CI: 0.002 to 0.010), and by 0.020 among students who passed at least 50% of semester-1 units (0.005 to 0.037). Most of the gain comes from financial issue and scholarship.

Three takeaways:
- The 7-variable model is only 0.002 below the full model, so choose the 7-variable model.
- Dropping the tree models costs almost nothing: Random Forest reached 0.956 in a trial run.
- The model beats the simple rule by only a small margin. Say so openly and show where the model helps (Step 5).

**Interpretation:** trial coefficients (standardised variables). A negative sign means lower risk.

| Variable | Coefficient |
|---|---|
| `pass_rate_1` | −1.91 |
| Semester-1 average grade | −0.50 |
| Scholarship holder | −0.39 |
| Semester-1 units enrolled | −0.36 |
| Financial issue | +0.34 |
| Age at enrollment | +0.20 |
| Admission grade | −0.16 |

In the report, convert these to odds ratios, `exp(coefficient)`. For example, a one-standard-deviation increase in `pass_rate_1` multiplies the odds of poor performance by about 0.15. These are associations, not causal effects.

**[OPTIONAL] Linear Regression** predicting `pass_rate_2` directly from the same 7 variables. Trial run: R² 0.74, mean absolute error (MAE) 0.12, or about 12 percentage points. Used for ranking, it reaches a ROC-AUC of 0.951, close to logistic. Logistic is still the better main model because it gives probabilities directly for the decision step, while about 6% of the linear predictions fall outside the 0 to 1 range.

---

## 5. Evaluation

**Model metrics:** ROC-AUC, PR-AUC, recall, precision, specificity, F1, confusion matrix, number of students flagged.

**Threshold:** the highest value that still reaches recall ≥ 80% on validation. Lock it, then run the test set **once**. The 80% figure is an **operational requirement we set ourselves**: we accept missing about 1 in 5 poor performers. Trial run: threshold about 0.46, 186 of 849 students flagged, recall 80%, precision 89%, specificity 97%, F1 0.84.

**Calibration (required)**, because the probabilities feed directly into the decision:
- Plot a calibration curve and compute the Brier score.
- Trial run: Brier score **0.060** on validation, against 0.184 when predicting the overall rate for everyone. In CV on the training set, the probabilities match actual outcomes fairly well and are only somewhat low between 0.6 and 0.8 (predicted 69%, actual 80%). No extra calibration step is needed.

**Decision metrics**
- **Precision@K**, **Lift@K**, and **Failed units@K** (total semester-2 units actually failed by the students in the top K).
- Baselines at the same K:
  - B1 Random.
  - B2 Most failed semester-1 units first.
  - B3 Students with a financial issue first.
  - **B4 Lowest semester-1 pass rate first**, the strongest rule.

**Always report K with its percentage.** The data covers students who enrolled over 11 academic years (2008/09 to 2018/19), about 400 per year on average. K = 100 per semester is therefore about 25% of one intake. Trial precision on validation:

| Share invited | K out of 849 | Logistic (ranked by P) | B4 | B2 |
|---|---|---|---|---|
| 2.4% | 20 | 100% | 100% | 100% |
| 12% | 100 | 100% | 100% | 97% |
| 23% (close to a real intake) | 195 | 86% | 86% | 84% |

Across all students, the model and the simple rule are **almost equal**. This is why the harder group must be reported separately.

**Students who passed at least 50% of semester-1 units** (3,396 students, of whom 272 performed poorly in semester 2). Trial precision from CV on the 2,043 such students in the training set:

| K | Logistic (ranked by P) | B4 | B2 |
|---|---|---|---|
| 60 (3%) | 52% | 52% | 30% |
| 102 (5%) | 47% | 42% | 35% |
| 240 (12%) | 35% | 32% | 29% |

The base rate in this group is 8%. ROC-AUC is 0.856, against 0.818 for B4. State this plainly in the report: the model beats the best rule by **a small margin**, mainly in this group and when K is large enough. Its other benefit is that it gives a probability and reasons for each student.

---

## 6. Decision

```
priority_score = P(poor semester-2 performance) × units_enrolled_1st_sem
```

This is a **workload-weighted priority score**. Do **not** call it the "expected number of failed units", because P is the probability of poor performance, not the probability of failing each unit.

After removing the 180 students, nobody has 0 semester-1 units, so the old floor of 1 unit (`max(units, 1)`) and the dashboard's separate list of 0-unit students are no longer needed.

- Semester-1 units are used because the decision is made at the end of semester 1. They are a good proxy for semester 2: 82% of students have the same number of units in both semesters, and the correlation is 0.92.
- Trial run, selecting the top 300 of 2,546 students (12%, CV):

| Ranked by | Precision | Failed units@K |
|---|---|---|
| P | 98% | 1,641 |
| P × semester-1 units | 97% | 1,707 |

The manager chooses between reaching slightly more at-risk students (P) and covering more failed units (P × units). The dashboard has a switch for this. Sort in descending order and take the top K; the default K = 100 is an assumption.

**Workload × risk matrix:** keep the 4 cells from the existing version. The risk boundary is the new threshold.

**Split K into 2 pools (new, recommended):**
- **Recovery:** students who passed less than 50% of semester-1 units. Their risk is obvious; first check whether they are still studying.
- **Prevention:** students who passed at least 50%, but whose P is high compared with the rest of their group.

Reason: with a single ranking, the top 100 would be almost entirely students who had already failed heavily in semester 1. The split (for example 70/30) is the manager's choice, so make it a slider. This is also the clearest semi-structured part of the DSS.

**Limitation:** the data does not record who received advising. We can only measure whether the list **targets the right students**, not whether support improves their results.

---

## 7. Scenarios

1. **Prediction time:** at admission vs the end of semester 1. The old "add semester 2" scenario must be dropped.
2. **Change K:** 50 / 100 / 200, always with the percentage of students.
3. **Recovery/prevention split:** 100/0, 70/30, 50/50.
4. **Poor-performance cut-off:** 50% vs 80%. This checks whether the conclusions depend on the cut-off:

| Cut-off | Poor-performance rate | Logistic, 7 variables, ROC-AUC (trial) | `pass_rate_1` rule |
|---|---|---|---|
| Below 50% (main) | 24% | 0.953 | 0.942 |
| Below 80% | 39% | 0.911 (full model: 0.921) | 0.886 |

**[ADVANCED – optional]** fairness check by gender and age; bootstrap confidence intervals for Precision@K.

---

## 8. Dashboard, slides, script

**Dashboard (keep 4 pages)**

| Page | Changes |
|---|---|
| 1. Overview | Replace the dropout rate with the poor semester-2 performance rate; 6 new groups |
| 2. Support list | Add a slider for the recovery/prevention split; replace the 0-unit list with "prevention pool: next in line" |
| 3. Student profile | Replace P(dropout) with P(poor semester-2 performance). The top 3 reasons for **each student** = coefficient × that student's standardised value (as section 6.3 of the existing notebook already does), now taken from the prediction model itself |
| 4. Model performance | New tables, results for both groups, calibration curve, no semester-2 scenario. Add a note: the probability is a statistical estimate, not a judgement of a student's ability |

**Slides (keep the 15 slides in the same order)**

| Slide | Work |
|---|---|
| 1 Cover | New title and question |
| 2–3 Data | 4,244 students, new target, why 180 students were removed |
| 4–5 EDA | Redraw the figures; slide 5 uses the key chart from Step 1 |
| 6 Segmentation | New 6-group table |
| 7 Models | Replace the 4-model table with Dummy, simple rule, 7-variable logistic, full logistic |
| 8 Interpretation | Odds-ratio table for the 7 variables, replacing the Random Forest importance chart |
| 9–10 Test, Precision@K | New numbers, calibration, both groups, comparison with B4 |
| 11 Decision | Add the two-pool split |
| 12 Scenarios | Remove the semester-2 scenario, add the 80% cut-off |
| 13–15 | New conclusions and limitations; the Questions slide stays |

---

## Order of work

1. ~~Change the target and column lists in the notebook, add the leakage `assert`.~~ Done (on `main`).
2. ~~Re-run Steps 1 to 5, lock the 7-variable logistic model and the threshold, run the test set once.~~ Done.
3. ~~Update Steps 6 and 7 (two-pool split, 80% cut-off).~~ Done.
4. ~~Update the dashboard and README.~~ Done.
5. Update the slides and script **only after the numbers are final**.

---

## Risks and likely questions

| Question / risk | Answer |
|---|---|
| "How is this different from predicting dropout?" | The target is academic performance in one semester, not the final outcome. Admit that the two overlap heavily: 876 of the 1,034 poor performers (85%) eventually dropped out. But 468 of the 1,344 dropouts (35%) did **not** perform poorly in semester 2. |
| "Does taking no assessments count as poor performance?" | 221 students took no assessments in semester 2 (21% of the poor-performance group) and may already have left. Keep them in the target and say so clearly. |
| "Isn't semester 1 enough to know?" | Yes for students who already failed heavily. The model is more useful for students who passed at least 50% of semester-1 units. |
| Leakage from semester 2 | All semester-2 columns and `Target` are banned as features, with an `assert`. |
| Unclear when `Debtor` and `Tuition fees up to date` were recorded | Run a version without these 2 columns. In a trial with the full model, ROC-AUC fell by only 0.002. |
| "Why not a more complex model?" | Random Forest was tried: 0.956 vs 0.953. The gap is smaller than the variation between folds (about 0.01), and logistic can explain each student's score. |
| "Is K = 100 realistic?" | The data covers 11 intake years, about 400 students per year, so K = 100 is about 25% of one intake. Always report K with its percentage. |
| Data from one institution only | Do not generalise to other institutions; list it as a limitation. |
| No enrolment-year column | Only a random split is possible; list it as a limitation. |

---

## Checklist

- [x] The 180 students with 0 semester-2 units are removed and the reason is stated; Enrolled students are kept
- [x] No semester-2 column or `Target` among the features
- [x] All baselines included: Dummy, `pass_rate_1` rule, and B1/B2/B3/B4 for top-K
- [x] Calibration curve and Brier score included
- [x] Ablation table and poor-performance composition table included
- [x] K always reported with its percentage
- [x] Scope stated: enrolled in semester-2 units, one institution, historical data
- [x] Results reported for all students and for those who passed at least 50% of semester-1 units
- [x] Test set run once, after the model and threshold are locked
- [x] 80% cut-off scenario included
- [ ] No numbers from the dropout version left in the slides, script, dashboard or README (dashboard and README done; slides and script still to do)
- [x] Overlap with dropout stated clearly

**Data source:** [UCI 697](https://archive.ics.uci.edu/dataset/697), CC BY 4.0, the same `data.csv` already in use. Intake years: [original data paper](https://www.mdpi.com/2306-5729/7/11/146).

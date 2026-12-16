# Project plan: Early dropout warning and advising prioritisation (UCI Student Dropout, one file)

**Title (for registration):**
Data-Driven Decision Support for Student Retention Advising: Early Dropout Risk Prediction and Value-Based Prioritisation of Academic Advising using the UCI Predict Students' Dropout and Academic Success Dataset

**Managerial question:** At the end of semester 1, the academic advising office can meet only K students during semester 2. Who should be invited first so that the most students are kept, giving priority to the students whose dropout would cost the institution the most?

**Decision-maker:** the head of student affairs or of the academic advising office (student success / academic advising manager).

**Why the decision is semi-structured:** the model only says who is at high risk. The manager still has to weigh each student's personal situation, the right kind of support (academic, financial or psychological), advisors' available hours and fairness across student groups.

> Anything marked **[ADVANCED – optional]** is not needed for the basic version.
> Figures marked "verified" were checked on the actual `data.csv`.

---

## 0. How this maps to the churn pipeline

| Churn project | This project |
|---|---|
| Customer | One student |
| Churn = 1 | **Dropout** = 1 |
| Behaviour features | Semester-1 results (units enrolled, units approved, average grade), tuition status, scholarship |
| Customer value (CLV) | **Units enrolled in semester 1** (`Curricular units 1st sem (enrolled)`), a proxy for the tuition and progress lost if the student drops out |
| Value × risk matrix | **Units × P(dropout)** matrix |
| Limited retention budget | **K advising sessions** in semester 2 |
| Choose customers to target | Choose the **top‑K students** to invite first |

Of the options considered, this is the **closest in complexity to the fraud repo**: **one CSV file**, one binary classification, a stratified 60/20/20 split, 3 basic models, a threshold chosen on validation and a single test run. What is added is the decision step (matrix and top‑K) and the dashboard, because the course asks for a DSS.

---

## Data

- **Source:** [UCI: Predict Students' Dropout and Academic Success (id 697)](https://archive.ics.uci.edu/dataset/697), file `data.csv`, CC BY 4.0 licence. Stored at `data/raw/data.csv`.
- **Size (verified):** 4,424 students, 36 features and 1 `Target` column. No missing values, no duplicate rows.
- **Context** (check on the UCI page): undergraduate students at a Portuguese polytechnic institution, several degree programmes, enrolled between 2008/09 and 2018/19.
- **Reading notes (verified):** the file uses `;` as separator, so read it with `pd.read_csv("data.csv", sep=";")`. The column `Daytime/evening attendance` has a trailing tab, so run `df.columns = df.columns.str.strip()`.

**Column groups (verified against the file):**

| Group | Example columns | Known when |
|---|---|---|
| At admission | `Marital status`, `Application mode`, `Course`, `Daytime/evening attendance`, `Previous qualification (grade)`, `Admission grade`, `Age at enrollment`, `Gender`, `International`, parents' occupation and qualification | Enrolment day |
| Financial | `Debtor`, `Tuition fees up to date`, `Scholarship holder` | Unclear when recorded (see Risks) |
| Semester 1 | `Curricular units 1st sem (credited / enrolled / evaluations / approved / grade / without evaluations)` | End of semester 1 |
| Semester 2 | `Curricular units 2nd sem (...)`, same structure | End of semester 2 |
| Macroeconomic | `Unemployment rate`, `Inflation rate`, `GDP` | At enrolment |
| Target | `Dropout`, `Enrolled`, `Graduate` | End of the programme |

Categorical columns (`Course`, `Application mode`, parents' occupation…) are already coded as integers. The code tables are on the UCI page and in the original paper.

---

## Step 1: Preprocessing and EDA

**The most important design decision: prediction time = end of semester 1.**
We stand at the end of semester 1 and use only **admission, financial and semester-1 information**. **No semester-2 columns**, because semester 2 has not happened yet when the decision is made. Using them would give nice results that are no longer an "early warning".

**Tasks**
1. Read the file (`sep=";"`), clean the column names, check duplicates and missing values (verified: none of either).
2. **Target:** `dropout = 1` if `Target == "Dropout"`, 0 if `"Graduate"`.
3. **Drop the `Enrolled` group** (students still studying when the data was collected): we do not know whether they will graduate or drop out, so any label would be wrong. Report the number of rows dropped. Verified counts: Dropout 1,421, Enrolled 794, Graduate 2,209, so **3,630 rows remain with a dropout rate of 39.1%**.
4. Drop the semester-2 columns (keep them aside for the Step 7 scenario).
5. Extra semester-1 features (simple):
   - `pass_rate_1` = `approved_1st / enrolled_1st` (0 if enrolled = 0)
   - `failed_units_1` = `enrolled_1st - approved_1st`
   - `no_eval_1` = 1 if `evaluations_1st == 0` (sat no exams)
6. Categorical columns with many codes (`Course`, `Application mode`, parents' occupation): group rare codes (below about 1%) into "Other" before one-hot encoding. Decide which codes are rare on the training set only.

**EDA (charts to include)**
- Dropout rate by `Course`, `Daytime/evening attendance`, `Scholarship holder`, `Debtor`, `Tuition fees up to date` and age group at enrolment.
- Distribution of `pass_rate_1` and the semester-1 average grade, dropout vs graduate. This is the key chart: students who drop out usually fail many units already in semester 1.
- Distribution of `Curricular units 1st sem (enrolled)`, i.e. "value".
- Correlation matrix of the numeric variables.

**Ethics note:** `Gender`, `Nacionality`, `International` and `Marital status` are sensitive. The basic version can **leave them out as features** and use them only to check for bias. State your choice clearly.

**Output:** Section 1 of `notebooks/dropout_dss.ipynb`, file `data/processed/clean.csv`.

---

## Step 2: Feature engineering

The data is a single file already at one row per student, so this step is **much lighter** than with OULAD:
- The semester-1 features from Step 1 (`pass_rate_1`, `failed_units_1`, `no_eval_1`).
- `financial_issue` = 1 if `Debtor == 1` or `Tuition fees up to date == 0`.
- `age_group`: ≤ 20, 21 to 25, over 25.
- One-hot encoding for categorical columns, scaling for numeric ones. Do this **inside a `Pipeline`** to avoid leakage during CV, as in the fraud repo.

**[ADVANCED – optional]** target encoding for `Course`; interaction between `financial_issue` and `pass_rate_1`.

**Output:** Section 2 of `notebooks/dropout_dss.ipynb`.

---

## Step 3: Segmentation

The basic version uses rules, with no clustering.

**Academic groups** by `pass_rate_1`:
- Good: ≥ 0.8
- Medium: 0.4 to below 0.8
- Weak: below 0.4, or sat no exams

**Financial groups:**
- Has an issue: `financial_issue = 1`
- Fine: everyone else

Combine them into 6 groups (academic × financial). Describe each group: number of students, dropout rate. The segmentation also suggests the **kind of support**: weak results call for tutoring or an academic advisor; financial issues call for a scholarship or a tuition payment plan.

**Value groups** by `Curricular units 1st sem (enrolled)`: high, medium, low. Choose the cut points from percentiles in EDA.

**[ADVANCED – optional]** K-means on the scaled features, choose k by elbow or silhouette, then name the clusters.

**Output:** Section 3 of `notebooks/dropout_dss.ipynb`.

---

## Step 4: Predicting P(dropout)

**Split as in the fraud repo:** stratified 60/20/20 into train, validation and test with a fixed `random_state` (verified sizes: 2,178 / 726 / 726). The data has no year-of-enrolment column, so a time-based split is not possible. State this as a limitation.

**Models** (scikit-learn, inside a `Pipeline` with `StandardScaler` and `OneHotEncoder`):
1. `DummyClassifier` as the floor.
2. **Logistic Regression**: the easiest to explain. A negative coefficient on `pass_rate_1` means passing more units, less risk.
3. **Decision Tree** (`max_depth` 3 to 5, so the tree can be drawn in the report, e.g. "passed under 40% of semester-1 units and owes tuition → very high risk").
4. **Random Forest**.

**Model selection:** 5-fold stratified CV on train, main metric **ROC-AUC** (classes are fairly balanced, 39.1% dropout), with PR-AUC alongside. Light tuning with `GridSearchCV`.

**[ADVANCED – optional]**
- Keep all 3 classes (Dropout / Enrolled / Graduate) as a multi-class problem.
- XGBoost or LightGBM, SHAP.
- Calibration.

**Output:** Section 4 of `notebooks/dropout_dss.ipynb`, `models/best_model.joblib`, model comparison table.

---

## Step 5: Evaluation

**Model metrics** (validation to choose, test run **once**)
- ROC-AUC, PR-AUC, confusion matrix.
- **Recall on the dropout class** matters more than precision: missing a student about to drop out is worse than inviting a student who is fine.
- Choose the threshold on validation: the one with the best F1, or the one reaching recall ≥ 80%. Lock it, then run the test.

**Managerial metrics**
- **Precision@K**: of the top K students, what share truly drop out.
- **Lift@K** = Precision@K / overall dropout rate.
- **Units@K**: total semester-1 units enrolled of the dropouts inside the top‑K, i.e. the "value targeted".
- Compare with **current practice (baselines)** at the same K:
  - B1 Random.
  - B2 Most failed semester-1 units first.
  - B3 Debtors first, then by failed units.

The test set has 726 students. Try K = 50, 100, 150.

**Output:** Section 5 of `notebooks/dropout_dss.ipynb`, model table, ROC/PR curves, Precision@K by K (model vs 3 baselines).

---

## Step 6: Decision (priority matrix and top‑K)

**6a. Value × risk matrix** (as in churn)

|  | Low P(dropout) | High P(dropout) |
|---|---|---|
| **High units** | Monitor: reminder email, workshop invitation | **Invite to 1-1 advising now** |
| **Low units** | No action needed | Group support (tutorial sessions, email) |

The high/low P boundary is the threshold from Step 5; the value boundary is the cut point from Step 3.

**6b. Priority score and top‑K**

```
priority_score = P(dropout) × max(units_enrolled_1st_sem, 1)
```

**Why the floor of 1:** 152 students (verified) enrolled in 0 units in semester 1, and 50.7% of them drop out, against 39.1% overall. Without the floor their score is always 0 and they could never be invited. With it they are ranked like a student enrolled in 1 unit. Units@K still uses the real number of units.

Sort descending and take the first K. No solver is needed: when every advising session costs the same, the knapsack reduces to sorting. Default K = number of advisors × sessions per advisor per semester. This is an **assumption** and becomes a slider on the dashboard.

Attach a **suggested type of support** from the Step 3 segmentation (academic / financial / both) to every student on the list.

**Limitation to state clearly:** the data has no record of who was advised, so we **cannot measure** whether advising keeps students. We can only measure whether the list **targets the right people**.

**[ADVANCED – optional]**
- Assume a save rate s (e.g. 20%) and a fee per unit, then compute "expected tuition retained". All numbers are assumptions and need a sensitivity analysis.
- Two kinds of resources (academic advising hours and a financial support fund) with separate limits, solved with PuLP.

**Output:** Section 6 of `notebooks/dropout_dss.ipynb`.

---

## Step 7: Scenarios (what-if)

The basic version has 3 scenarios:
1. **Warning time:** rerun the model with 3 feature sets:
   - (a) admission information only
   - (b) plus semester 1, the main option
   - (c) plus semester 2
   An earlier warning leaves more time to act but the model is less accurate. Plot ROC-AUC across the 3 points. This is the most important managerial trade-off in the project.
2. **Change K:** how does the number of dropouts reached change?
3. **Rank by P or by P × units:** how much does the list change?

**[ADVANCED – optional]** fairness check (recall by gender, age, nationality); bootstrap confidence intervals for Precision@K.

**Output:** Section 7 of `notebooks/dropout_dss.ipynb`.

---

## Step 8: DSS dashboard (Streamlit)

The app only reads the saved model and results and does not retrain.

| Page | Contents | What the manager does |
|---|---|---|
| 1. Overview | Dropout rate by course, scholarship, tuition status; the 6 academic × financial groups | Understand the situation |
| 2. Advising list | K slider, course filter, rank by P or P × units; top‑K table with suggested support; value × risk matrix; separate list of students enrolled in 0 units who are not in the top‑K, sorted by P | **Decide**: whom to invite and what support to offer |
| 3. Student profile | Pick a student: semester-1 results, finances, P(dropout), main reasons (LR coefficients or tree path) | Review each case |
| 4. Model performance | Model table, Precision@K vs baselines, results at the 3 warning times | Decide whether to trust the model |

**[ADVANCED – optional]** a "try a student" page: enter semester-1 results and finances by hand to see how P(dropout) changes, e.g. "what if they got a tuition payment plan".

---

## Folder structure

Notebook-only: every function lives in the notebook, in the section where it is first used. `app/` holds the dashboard, which repeats only the two ranking rules it re-applies live.

```
ds_proj/
├── data/
│   ├── raw/           # data.csv (not committed)
│   └── processed/     # clean.csv (not committed)
├── notebooks/
│   └── dropout_dss.ipynb   # all steps, one section per step
├── models/
├── results/           # CSV tables
├── figures/           # PNG charts for the report
├── app/               # Streamlit
├── requirements.txt
└── README.md
```

---

## Suggested timeline (estimate, adjust to your deadline)

| Week | Work |
|---|---|
| 1 | Steps 1, 2, 3: read the file, EDA, features, segmentation |
| 2 | Steps 4, 5: 3 models, threshold, test evaluation |
| 3 | Steps 6, 7: matrix, top‑K, baselines, warning-time scenario |
| 4 | Step 8: dashboard, report, slides |

The data is small, so every step runs in seconds. You may finish faster than this schedule.

---

## Risks and mitigations

| Risk | Effect | Mitigation |
|---|---|---|
| Using semester-2 columns in the main model | No longer an early warning; falsely good results | Drop semester 2; use it only in scenario (c) |
| Unclear when `Debtor` and `Tuition fees up to date` were recorded | They may carry future information | State it as an assumption; also run a version without these 2 columns and compare |
| Dropping the Enrolled group | Smaller sample, possible bias | State it; multi-class version is listed as advanced |
| Students with 0 units enrolled score 0 under P × units | High-risk students can never be invited | Floor the value at 1 unit (Step 6b) |
| Small data (3,630 rows) | Test results fluctuate | Report CV scores as mean ± standard deviation |
| No year of enrolment, random split | Cannot check whether the model works for later cohorts | State it as a limitation |
| No intervention data | Cannot prove how many students are kept | Evaluate targeting only |
| Seen as a duplicate of the class churn topics (#15, #24) | Topic must change | Stress the different domain, data and decision (academic advising and financial support); ask the lecturer early |

---

## Pre-submission checklist

- [ ] Main model uses no semester-2 columns
- [ ] Enrolled group dropped and the number of rows dropped reported
- [ ] Stratified 60/20/20 split, preprocessing inside a Pipeline, test run only once
- [ ] Dummy plus 3 managerial baselines included
- [ ] ROC-AUC, PR-AUC, recall, Precision@K, Lift@K, Units@K reported
- [ ] Value × risk matrix and top‑K with suggested support type
- [ ] Warning-time scenario at 3 points (admission / semester 1 / semester 2)
- [ ] Dashboard runs with a K slider
- [ ] Assumptions (K, units as value, timing of the financial columns) and limitations stated

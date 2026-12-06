# From Forecast to Slate

**Time-aware box office prediction, project segmentation and retrospective slate ranking for a film slate decision support system.** A data science course project.

The project builds a **decision support system (DSS)** for a studio slate committee that has a fixed production budget and must choose which film projects to back. The system:

1. **Describes and segments** the market. It uses genre family × budget tier, plus data-driven project archetypes found by clustering.
2. **Predicts** worldwide box office about 4 weeks before release, with calibrated intervals and $\widehat P(M \ge m)$.
3. **Prescribes** a budget-constrained slate (0–1 knapsack) and tests retrospectively whether forecast-ranked slates beat simpler rankings.
4. **Supports the decision** in a Streamlit *Slate Planner*. It offers three risk stances, investment policies (mandatory, flexible, or no-go allowed) and what-if analysis.

The full protocol is in [final_plan.md](final_plan.md) (Revision 9), and it takes precedence over this README.

**Status:** Steps 1–5 are implemented and run end to end: [00_audit](notebooks/00_audit.ipynb), [01_prepare](notebooks/01_prepare.ipynb), [02_eda](notebooks/02_eda.ipynb), [03_segmentation](notebooks/03_segmentation.ipynb), [04_models](notebooks/04_models.ipynb) and [05_evaluation](notebooks/05_evaluation.ipynb). The current scope stops at evaluation. Steps 6–8 (slate optimization, robustness, the Streamlit app) are planned but not built. All results are provisional until the manual sheets in `data/manual/` are filled in and the Step 1 protocol is frozen.

---

## 1. Data

| | |
|---|---|
| Source | [Kaggle, TMDB Box Office Prediction (2019)](https://www.kaggle.com/competitions/tmdb-box-office-prediction/data) only. Accept the competition rules to download it |
| `data/raw/train.csv` | 3,000 films with `revenue`: all analysis, segmentation, modeling and evaluation |
| `data/raw/test.csv` | 4,398 films without revenue: the Slate Planner's candidate pool only |
| `data/external/` | US CPI-U annual averages (BLS CUUR0000SA0 or FRED CPIAUCSL), as a common-dollar adjustment to 2017 $ |
| Target | $\log(1 + \text{revenue})$ in 2017 US dollars |

### Step 1 audit: main facts

| Check | train | test |
|---|---|---|
| Rows | 3,000 | 4,398 |
| Budget = 0 (unknown) | 27.1% | 27.5% |
| Shared `id` / `imdb_id`, duplicates | none | none |
| Release years | 1921 – Jul 2017 | 1918 – Aug 2017 |
| Same year distribution? | yes: KS p = 0.91, median 2004 for both | |
| Films 1990–2017 with no cast and no crew → `credits_missing` | 13 | 16 |
| Films flagged for the 1900s year check | 26 | 24 |

**Rolling origins** (§8; models A–D are also the planner models, §11.1). "Credible" means a budget of at least $10k.

| Origin / model | Fit | Calibrate | Evaluate | Eval films (credible) | `test.csv` candidates (credible) |
|---|---|---|---|---|---|
| 1 / A | ≤ 2007 | 2008–09 (207) | 2010–11 | 250 (193) | 273 |
| 2 / B | ≤ 2009 | 2010–11 (250) | 2012–13 | 266 (182) | 249 |
| 3 / C | ≤ 2011 | 2012–13 (266) | 2014–15 | 251 (167) | 257 |
| 4 / D | ≤ 2013 | 2014–15 (251) | 2016–17 | 165 (125) | 180 |
| Forward E | ≤ 2015 | 2016–17 (165) | — | — | hand-entered 2018+ only |

The tuning folds (≤ 2007) have 777 / 157, 934 / 213 and 1,147 / 105 films (fit / validation), so all pass the minimum sizes. Films before 1990 (609) are a history source only. The 2016–17 block is short because the data ends in August 2017.

---

## 2. Workflow: 8 steps

| Step | Weeks | Content | Notebook | Main `src/` modules |
|---|---|---|---|---|
| 1 Preprocessing + EDA | 1–2 | Audit and freeze, cleaning, 1900s year check, CPI, EDA | `00_audit`, `01_prepare`, `02_eda` | `parsing`, `cleaning`, `cpi`, `prepare` |
| 2 Feature engineering | 2–3 | Timing table, ≥ 28-day history, franchise, company aliases, sensitivity feature sets | `01_prepare` | `features`, `genres` |
| 3 Segmentation | 3–4 | Family × tier scorecard; K-means / GMM project archetypes (pre-release features only) | `03_segmentation` | `scorecard`, `clustering` |
| 4 Predictive modeling | 4–6 | Benchmarks, Ridge, LightGBM, smearing, Mondrian conformal, $\widehat P(M \ge m)$, SHAP | `04_models` | `models`, `conformal` |
| 5 Evaluation | 7 | 4 rolling origins; accuracy by block and tier; coverage; reliability | `05_evaluation` | `evaluate` |
| 6 Optimization | 8 | Knapsack with 90% spend floor; S0–S5; permutation and subsampling | `06_slate` | `slate`, `inference` |
| 7 Robustness + scenarios | 9 | Feature, genre, tier, segmentation and policy alternatives; risk stances; sensitivity | `07_robustness` | `slate`, `evaluate` |
| 8 DSS | 10–11 | Origin-specific planner models, investment policies, 4-page app | `app/` | `planner` |

### Key design decisions

- **No look-ahead:**
  - History features use only films released at least 28 days earlier.
  - Everything that is fitted (imputation, tiers, encodings, scaler, PCA, clusters, models, conformal quantiles) uses only the fit or calibration years of its origin.
  - Each planner candidate is scored by a model from before its release block.
- **The snapshot caveat:** TMDB keeps no edit history, so headline results are reported as a range from the minimal feature set to the main one.
- **The slate test is retrospective ranking** of released films. It measures ranking value, not the value of real green-light decisions.
- **The DSS recommends and the committee decides.** Risk stance, studio share, caps and investment policy are inputs that the manager sets.

---

## 3. Project structure

```
final_proj/
├── README.md                  this file
├── final_plan.md              full protocol, Revision 9 (source of truth)
├── requirements.txt           pinned for Python 3.11 / 3.12 (PuLP 2.x for the bundled CBC solver)
│
├── data/
│   ├── raw/                   train.csv, test.csv from Kaggle (never modified)
│   ├── external/              CPIAUCNS_monthly.csv (FRED CPI-U) + SOURCE.md
│   ├── manual/                hand-checked inputs, never overwritten by code:
│   │                            year_check.csv, genre_spotcheck.csv, company_aliases.csv, money_review.csv
│   └── processed/             data_dictionary.csv, films_{train,test}.parquet, cleaning_log.csv, inclusion_summary.csv
│
├── notebooks/                 one notebook per step, run in order
│   ├── 00_audit.ipynb         Step 1: audit, manual sheets, protocol freeze      ✔ runs
│   ├── 01_prepare.ipynb       Steps 1–2: cleaning, CPI, features                ✔ runs
│   ├── 02_eda.ipynb           Step 1: exploratory analysis (6 figures + findings) ✔ runs
│   ├── 03_segmentation.ipynb  Step 3: scorecard, tests, clustering (K-means k=5) ✔ runs
│   ├── 04_models.ipynb        Step 4: tuning, per-origin fits, smearing, conformal, SHAP      ✔ runs
│   ├── 05_evaluation.ipynb    Step 5: rolling-origin evaluation (accuracy, coverage, Brier)    ✔ runs
│   ├── 06_slate.ipynb         Step 6: retrospective slate ranking (not built)
│   └── 07_robustness.ipynb    Step 7: robustness and scenarios (not built)
│
├── src/                       reusable code (imported as `from src import ...`)
│   ├── config.py              frozen protocol: paths, seeds, origins, clustering, slate, planner settings
│   ├── parsing.py      ✔      raw CSVs, JSON-like columns, two-digit dates
│   ├── cleaning.py     ✔      cleaning rules, 1900s year-check flags
│   ├── genres.py       ✔      families, primary-genre rules, spot-check rule
│   ├── plots.py        ✔      shared figure style
│   ├── cpi.py          ✔      CPI-U annual averages, 2017-dollar conversion
│   ├── prepare.py      ✔      raw -> processed pipeline (python -m src.prepare)
│   ├── features.py     ✔      look-ahead-safe features, feature sets
│   ├── scorecard.py    ✔      family x tier scorecard, thin cells, Kruskal-Wallis / Dunn-Holm, fractional genres
│   ├── clustering.py   ✔      pre-release archetypes: prep + PCA, K-means / GMM selection, per-origin refit, matching
│   ├── models.py       ✔      design matrices, benchmark, budget-only, Ridge, LightGBM, tuning, smearing
│   ├── conformal.py    ✔      Mondrian split conformal by tier, P(M >= m)
│   ├── evaluate.py     ✔      rolling-origin harness and metrics (accuracy, coverage, hits, Brier, reliability)
│   ├── slate.py · inference.py             Steps 6 and 7
│   └── planner.py                          Step 8
│
├── artifacts/
│   ├── protocol/              step1_protocol.json (Step 1 decisions), step3_clustering.json (method and k)
│   ├── origins/               per origin A–E: tier_edges.json, scorecard_cells.csv, clustering.joblib,
│   │                            archetypes.csv, cluster_assignments.parquet, models.joblib, conformal.csv
│   └── results/               step3_*, step4_* (incl. step4_predictions.parquet), step5_* tables
│
├── app/
│   ├── streamlit_app.py       DSS entry point
│   └── pages/                 1 Market scorecard · 2 Forecast explorer · 3 Slate planner · 4 Evidence
│
├── tests/                     test_parsing.py ✔, test_no_leakage.py ✔, test_segmentation.py ✔ (11 tests pass)
├── figures/                   exported figures (step1_*, step1_eda_*, step2_*, step3_*, step4_*, step5_*)
└── report/                    final report and slides
```

Modules marked ✔ are implemented. The others are stubs that contain only a docstring naming their step and plan section.

---

## 4. Setup and how to run

Requirements: Python 3.11 or 3.12.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If drive C: is short of space, point pip's temporary folder at the project drive first (`$env:TMP = "$PWD\.pip_tmp"`), and add `--no-cache-dir`.

```powershell
jupyter notebook notebooks/          # run 00 → 07 in order, from the project root
pytest tests/
streamlit run app/streamlit_app.py
```

Every random step uses `RANDOM_STATE = 42` from `src/config.py`.

### Manual steps in Step 1

1. **`data/manual/year_check.csv`:** look up each film on IMDb and fill in `confirmed_year`. Three are real 1915–16 films.
2. **`data/manual/genre_spotcheck.csv`:** fill in `wikipedia_genre` and `wikipedia_family` from Wikipedia, without looking at TMDB.
3. **`data/manual/company_aliases.csv`:** set `confirmed = yes` for real duplicates, and leave false matches blank.
4. **`data/manual/money_review.csv`** (150 rows): fill in `corrected_value` only where the error is clear. `suggested_value` is a hint only.

Then rerun `00_audit.ipynb` with `FREEZE = True`, followed by `01_prepare.ipynb` and `02_eda.ipynb` to `05_evaluation.ipynb`, in order.

`03_segmentation` takes about 2 minutes (the bootstrap grid). It limits BLAS threads itself, because unlimited threads ran out of memory on this machine.

---

## 5. Limitations (summary; full list in the plan, §15)

- The TMDB sample leans toward well-known English-language releases, so multiples and hit rates are optimistic.
- Feature timing can't be verified, because the data is a single snapshot taken around 2018–19.
- Track records only cover films within this sample, and a few major films have no credits.
- The profit proxy $sR - B$ ignores marketing. The 2× hit threshold is a rule of thumb.
- The slate test ranks released films retrospectively, and the planner's candidates are not real pitches.
- There are only 4 evaluation blocks, and the last one is about 1.5 years long.
- Clusters are descriptive archetypes, not natural market categories.

---

## 6. Results so far (provisional)

These results use the provisional genre rule (`family_first`), and the manual sheets are not yet filled in. The details are in each notebook's findings section.

**Step 3: segmentation.**

* Family × tier cells separate returns only weakly: Kruskal–Wallis ε² = 0.036, and tier alone 0.001. Tier mainly changes the downside.
* The clustering choice is K-means with k = 5. Four of the archetypes reproduce genre families. The fifth is a low-budget, non-English / non-US segment.
* Since Revision 9 warm-starts each origin's refit, the archetypes are stable across origins (ARI 0.97–1.00).

**Step 4: models.**

* Tuning picks Ridge with α = 300 and an additive LightGBM (stumps, 1,000 trees).
* Budget dominates SHAP.
* Duan smearing factors are large (2.6–7).

**Step 5: evaluation over 4 blocks, 2010–17.**

| Metric | Result |
|---|---|
| RMSLE: LightGBM vs historical benchmark | Better in 4 of 4 blocks; Δ RMSLE −0.53 → −0.10, shrinking over time |
| RMSLE: LightGBM vs budget-only | Better in 4 of 4 blocks |
| RMSLE: LightGBM vs Ridge | Better in 3 of 4 blocks |
| Spearman ρ | 0.77–0.81 |
| Credible-budget films (slate pool) | LightGBM ≈ budget-only (pooled RMSLE 1.88 vs 1.89) |
| Minimal → main feature range | RMSLE 3.02 → 2.41, almost all of it from budget |
| 80% conformal coverage | 81% pooled (76–88% by block) |
| 75% lower bound | 73% (66% in 2010–11) |
| Smeared mean forecast | Overstates block revenue 1.4–3× |
| Hit rule "mean ≥ 2 × budget" | Not usable |
| Hit rule $\widehat P(M \ge 2) \ge 0.5$ | 61% precision against a 48% base rate |

**Decisions open for Step 6:**

* the forecast level used by the slate (smearing);
* the hit rule;
* the threshold for the short 2016–17 block.

# From Forecast to Slate

**Time-aware box office prediction, project segmentation and retrospective slate ranking for a film slate decision support system.** A data science course project.

The project builds a **decision support system (DSS)** for a studio slate committee that has a fixed production budget and must choose which film projects to back. The system:

1. **Describes and segments** the market. It uses genre family × budget tier, plus data-driven project archetypes found by clustering.
2. **Predicts** worldwide box office about 4 weeks before release, with calibrated intervals and $\widehat P(M \ge m)$.
3. **Prescribes** a budget-constrained slate (0–1 knapsack) and tests retrospectively whether forecast-ranked slates beat simpler rankings.
4. **Supports the decision** in a Streamlit *Slate Planner*. It offers three risk stances, investment policies (mandatory, flexible, or no-go allowed) and what-if analysis.

The full protocol is in [final_plan.md](final_plan.md) (Revision 12), and it takes precedence over this README.

**Status:** Steps 1–5 run end to end as an **8-stage notebook pipeline** (section 2), plus a stage of post-hoc experiments. One command runs everything: `python run_pipeline.py`. The **Streamlit dashboard (Step 8)** is built on top of the frozen artifacts (section 4, "The dashboard"), with the slate solver of Step 6 and a light retrospective replay; the full Step 6–7 notebooks (1,000 permutations and subsamples, robustness checks) are still to do. The manual sheets in `data/manual/` are done and the Step 1 protocol is **frozen** (`artifacts/protocol/step1_protocol.json`, `"frozen": true`).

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

## 2. The pipeline

The notebooks follow the order of Andrej Karpathy's [*A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/): understand the data before modeling, build the evaluation bench and dumb baselines before any clever model, then overfit, regularize and tune, and only at the end squeeze out extra gains. Every stage is checked before the next one starts.

| Stage | Notebook | Recipe step | In plain words | Plan |
|---|---|---|---|---|
| 01 | [01_data_audit](notebooks/01_data_audit.ipynb) | 1 · Become one with the data | Inspect the raw files, list what needs a human decision, write the protocol | §4.1 |
| 02 | [02_data_prepare](notebooks/02_data_prepare.ipynb) | 1 · Become one with the data | Clean, convert to 2017 $, build every input with the "known 4 weeks before release" rule | §4.2–4.4, §5 |
| 03 | [03_data_explore](notebooks/03_data_explore.ipynb) | 1 · Become one with the data | Look at the data from every angle; decide which time-context inputs carry new information | §4.5, §5 |
| 04 | [04_segments](notebooks/04_segments.ipynb) | 1 · Become one with the data | Genre × budget scorecard and film archetypes, formed without revenue | §6 |
| 05 | [05_baselines](notebooks/05_baselines.ipynb) | 2 · Evaluation skeleton + dumb baselines | Define the time-ordered splits; score no-model baselines; run a leak trap and an overfit-a-tiny-batch check | §7.1–7.2, §8 |
| 06 | [06_models](notebooks/06_models.ipynb) | 3–5 · Overfit, regularize, tune | Capacity curve, tuning on ≤ 2007, per-origin fits, error bands, SHAP | §7 |
| 07 | [07_evaluation](notebooks/07_evaluation.ipynb) | Evaluate | Score every model on 4 unseen 2-year blocks (2010–17) | §8 |
| 08 | [08_squeeze](notebooks/08_squeeze.ipynb) | 6 · Squeeze out the juice | Time inputs, time-decay weights, Ridge + LightGBM average: decided on ≤ 2007 with a rule fixed in advance | post-hoc |

**Every notebook has the same shape**, so a non-technical reader and an engineer can both use it:

1. a header with an **"In plain words"** summary and **"What it found"** for decision makers;
2. a **"For engineers"** table: files read and written, hand-over checks, runtime;
3. a technical overview, then numbered sections, each opening with a one-line plain-words note;
4. **findings** that give the numbers;
5. **hand-over checks**: assertions that stop the pipeline if this stage's output is not what the next stage needs.

**Steps of the plan not fully built:** 6 optimization notebook (`inference` with 1,000 permutations and subsamples) and 7 robustness and scenarios. The solver (`slate`), the planner logic (`planner`) and the DSS app (`app/`) exist; see section 4, "The dashboard".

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
├── final_plan.md              full protocol, Revision 12 (source of truth)
├── requirements.txt           pinned for Python 3.11 / 3.12 (PuLP 2.x for the bundled CBC solver)
│
├── data/
│   ├── raw/                   train.csv, test.csv from Kaggle (never modified)
│   ├── external/              CPIAUCNS_monthly.csv (FRED CPI-U) + SOURCE.md
│   ├── manual/                hand-checked inputs, never overwritten by code:
│   │                            year_check.csv, genre_spotcheck.csv, company_aliases.csv, money_review.csv
│   └── processed/             data_dictionary.csv, films_{train,test}.parquet, cleaning_log.csv, inclusion_summary.csv
│
├── notebooks/                 the pipeline, run in order (or: python run_pipeline.py)
│   ├── 01_data_audit.ipynb    audit, manual sheets, protocol freeze
│   ├── 02_data_prepare.ipynb  cleaning, CPI, features (incl. time context), look-ahead checks
│   ├── 03_data_explore.ipynb  EDA + time-context review
│   ├── 04_segments.ipynb      scorecard, tests, clustering (K-means k=5)
│   ├── 05_baselines.ipynb     evaluation skeleton, dumb baselines, leak trap, overfit check
│   ├── 06_models.ipynb        capacity curve, tuning, per-origin fits, smearing, conformal, SHAP
│   ├── 07_evaluation.ipynb    rolling-origin evaluation (accuracy, coverage, Brier)
│   └── 08_squeeze.ipynb       post-hoc experiments: time inputs, time-decay weights, ensemble
│
├── run_pipeline.py            runs the tests, then notebooks 01 → 08, stopping at the first failure
├── src/                       reusable code (imported as `from src import ...`)
│   ├── config.py              frozen protocol: paths, seeds, origins, clustering, slate, planner settings
│   ├── parsing.py      ✔      raw CSVs, JSON-like columns, two-digit dates
│   ├── cleaning.py     ✔      cleaning rules, 1900s year-check flags
│   ├── genres.py       ✔      families, primary-genre rules, spot-check rule
│   ├── plots.py        ✔      shared figure style
│   ├── cpi.py          ✔      CPI-U annual averages, 2017-dollar conversion
│   ├── prepare.py      ✔      raw -> processed pipeline (python -m src.prepare)
│   ├── features.py     ✔      look-ahead-safe features (incl. time context), feature sets
│   ├── scorecard.py    ✔      family x tier scorecard, thin cells, Kruskal-Wallis / Dunn-Holm, fractional genres
│   ├── clustering.py   ✔      pre-release archetypes: prep + PCA, K-means / GMM selection, per-origin refit, matching
│   ├── models.py       ✔      design matrices, constant / benchmark / budget-only, Ridge, LightGBM, time-decay weights, averaging, tuning, smearing
│   ├── conformal.py    ✔      Mondrian split conformal by tier, P(M >= m)
│   ├── evaluate.py     ✔      rolling-origin harness and metrics (accuracy, coverage, hits, Brier, reliability)
│   ├── slate.py        ✔      0-1 knapsack (PuLP / CBC) with spend floor and caps; S1 random greedy fill; risk-weighted forecast
│   ├── planner.py      ✔      origin per candidate, P(M >= m) from residuals, investment policies, pick robustness, hand-entered projects
│   └── inference.py                        Step 6 permutation / subsampling (still a stub)
│
├── artifacts/
│   ├── protocol/              step1_protocol.json (Step 1 decisions), step3_clustering.json (method and k)
│   ├── origins/               per origin A–E: tier_edges.json, scorecard_cells.csv, clustering.joblib,
│   │                            archetypes.csv, cluster_assignments.parquet, models.joblib, conformal.csv
│   └── results/               step3_*, baselines_*, step4_* (incl. step4_predictions.parquet), step5_*, squeeze_* tables
│
├── app/
│   ├── streamlit_app.py       DSS entry point (router: st.navigation)
│   ├── home.py                Home page
│   ├── views/                 1 Market scorecard · 2 Forecast explorer · 3 Slate planner · 4 Evidence
│   ├── common.py              shared loaders, sidebar, formatting
│   ├── build_data.py          builds app/data/ (per-film data) from the pipeline outputs
│   └── requirements.txt       runtime dependencies for Streamlit Community Cloud
│
├── tests/                     test_parsing.py ✔, test_no_leakage.py ✔, test_segmentation.py ✔, test_time_features.py ✔, test_models.py ✔ (20 tests)
├── figures/                   exported figures (step1_*, step2*, step3_*, baselines_*, models_*, step4_*, step5_*, squeeze_*)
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
python run_pipeline.py               # unit tests, then notebooks 01 → 08 (about 20 minutes)
python run_pipeline.py --from 05     # resume from a stage; --only 03 runs one stage
pytest tests/                        # tests only
```

Or open `notebooks/` in Jupyter and run 01 → 08 in order.

Every random step uses `RANDOM_STATE = 42` from `src/config.py`.

### The dashboard (Step 8)

```powershell
python run_pipeline.py               # once: produces data/processed/*.parquet and artifacts/results/step4_predictions.parquet
python app/build_data.py             # writes app/data/*.parquet and app/app_data.zip (about 1 minute)
streamlit run app/streamlit_app.py   # opens http://localhost:8501
```

| Page | Phase | What it does | Needs app/data |
|---|---|---|---|
| Home | | decisions D1–D11, data status, upload of `app_data.zip` | no |
| 1 Market scorecard | Intelligence | family × tier heatmap (thin cells greyed), risk–return map, archetype cards, yearly trends | trends only |
| 2 Forecast explorer | Design | candidate or hand-entered project: calibrated median forecast, 80% interval, 75% lower bound, P(M ≥ 2), P(M ≥ 1/s), SHAP waterfall, similar past films | yes |
| 3 Slate planner | Design → Choice | live knapsack: budget, risk stance / w, s, ρ, ρc, Hmax, policy (mandatory / flexible / no-go), lock / exclude; three-stance comparison, frontier, what-if on s and budget, pick robustness, cost of constraints, decision log | yes |
| 4 Evidence | Review | Step 5 accuracy, coverage, Brier; retrospective slate ranking per block (Δ / budget vs S1–S3, permutation p, precision@k, NDCG) | slate tab only |

**Forecast level used by the dashboard:** the **calibrated median**, exp(ŷ + median calibration residual of the film's tier) − 1, not the Duan-smeared mean. The smeared mean overstated block revenue 1.4–3× (`07_evaluation` §7) and often sat above the 80% interval. The median always lies between the 75% lower bound and the top of the 80% interval. The retrospective replay (page 4) uses the same median for S3, S4 and the risk stances.

**Deploying on Streamlit Community Cloud:** main file `app/streamlit_app.py`, Python 3.12. Dependencies come from `app/requirements.txt`. Pages 2–3 need the per-film data, which is derived from the Kaggle files. Either commit `app/data/` (check the competition's data rules first) or keep it out of the repository and upload `app/app_data.zip` with the sidebar uploader at the start of each session.

### Manual steps in Step 1

1. **`data/manual/year_check.csv`:** look up each film on IMDb and fill in `confirmed_year`. Three are real 1915–16 films.
2. **`data/manual/genre_spotcheck.csv`:** fill in `wikipedia_genre` and `wikipedia_family` from Wikipedia, without looking at TMDB.
3. **`data/manual/company_aliases.csv`:** set `confirmed = yes` for real duplicates, and leave false matches blank. **Done:** 117 of 146 pairs confirmed (spelling or suffix variants of one company, e.g. "Columbia Pictures Corporation" → "Columbia Pictures"). Left blank: different companies grouped by mistake (the Cyrillic names mapped to "Company Films", Europa Film vs Europa Corp, Fox Films Ltd. vs Fox Film Corporation), generic names, and TV channels vs their film arms (BBC, HBO, M6, Comedy Central).
4. **`data/manual/money_review.csv`** (150 rows): fill in `corrected_value` only where the error is clear. `suggested_value` is a hint only. **Decision: left blank.** Accepting every hint turned obscure films into blockbusters (revenues of $500–900M), so no money value is changed.

Then set `FREEZE = True` in `01_data_audit.ipynb` and run `python run_pipeline.py`. **Done:** the protocol is frozen.

`04_segments` takes the longest (the bootstrap grid). It limits BLAS threads itself, because unlimited threads ran out of memory on this machine.

---

## 5. Limitations (summary; full list in the plan, §15)

- The TMDB sample leans toward well-known English-language releases, so multiples and hit rates are optimistic.
- Feature timing can't be verified, because the data is a single snapshot taken around 2018–19.
- Track records only cover films within this sample, and a few major films have no credits.
- The profit proxy $sR - B$ ignores marketing. The 2× hit threshold is a rule of thumb.
- The slate test ranks released films retrospectively, and the planner's candidates are not real pitches.
- There are only 4 evaluation blocks, and the last one is about 1.5 years long. Its credible-budget slate pool has 124 films, below the 150 the plan aims for; it is kept as is and read as the least reliable block.
- Clusters are descriptive archetypes, not natural market categories.

---

## 6. Results (protocol frozen)

Genre families use the first-listed rule (`family_first`), confirmed by the genre spot-check (Revision 11). The year check is done (4 release years corrected). The company aliases are confirmed. The money review was left blank on purpose (see the manual-sheet notes). The details are in each notebook's findings section.

**Step 3: segmentation.**

* Family × tier cells separate returns only weakly: Kruskal–Wallis ε² = 0.036, and tier alone 0.001. Tier mainly changes the downside.
* The clustering choice is K-means with k = 5. Four of the archetypes reproduce genre families. The fifth is a low-budget, non-English / non-US segment.
* Since Revision 9 warm-starts each origin's refit, the archetypes are stable across origins (ARI 0.99–1.00).

**Stage 05: baselines and sanity checks (tuning folds ≤ 2007).**

* No model (constant): RMSLE 3.42 (typical error ×31). Genre × budget rule of thumb: 2.84 (×17). Budget alone: 2.74 (×15).
* Leak trap passed: LightGBM trained on shuffled revenue is no better than a constant (averaged over 10 shuffles).
* Overfit check passed: a large LightGBM memorises 200 films (training RMSLE 0.000) yet does worse than budget alone on 2007.

**Step 4: models.**

* Capacity curve: training RMSLE falls from 2.15 (2 leaves) to 0.04 (63 leaves) while validation rises from 2.53 to 2.65, so the simplest trees win.

* Tuning picks Ridge with α = 300 and an additive LightGBM (stumps, 600 trees).
* Budget dominates SHAP.
* Duan smearing factors are large (2.8–5.5 for LightGBM).

**Step 5: evaluation over 4 blocks, 2010–17.**

| Metric | Result |
|---|---|
| RMSLE: LightGBM vs historical benchmark | Better in 4 of 4 blocks; Δ RMSLE −0.50 → −0.08, shrinking over time |
| RMSLE: LightGBM vs budget-only | Better in 3 of 4 blocks (2014–15: +0.03) |
| RMSLE: LightGBM vs Ridge | Better in 2 of 4 blocks (pooled −0.02) |
| Spearman ρ | 0.77–0.81 |
| Credible-budget films (slate pool) | LightGBM no better than budget-only (pooled RMSLE 1.902 vs 1.878) |
| Minimal → main feature range | RMSLE 3.02 → 2.43, almost all of it from budget |
| 80% conformal coverage | 79% pooled (76–83% by block) |
| 75% lower bound | 73% (65% in 2010–11) |
| Smeared mean forecast | Overstates block revenue 1.4–3× |
| Hit rule "mean ≥ 2 × budget" | Not usable |
| Hit rule $\widehat P(M \ge 2) \ge 0.5$ | 60% precision against a 48% base rate |

**Stage 08: squeeze experiments.** None passes the pre-registered rule on the tuning folds (≥ 0.01 better and better in 2 of 3 folds), so the main model is unchanged. On 2010–17 every variant stays within ±0.05 RMSLE of LightGBM. Time-decay weights (half-life 20 years) are slightly better in all 4 blocks (pooled −0.011) despite losing on the tuning folds, a sign of drift worth re-testing on newer data. The Ridge + LightGBM average helps only in 2014–17 (pooled −0.010).

**Decisions open for Step 6:**

* the forecast level used by the slate (smearing);
* the hit rule;
* ~~the threshold for the short 2016–17 block~~ decided: kept as is, a known limitation (§5).

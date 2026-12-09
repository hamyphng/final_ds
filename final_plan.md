# Final project plan: Predicting Box Office and Selecting a Film Slate

## Title

**From Forecast to Slate: Time-Aware Box Office Prediction, Project Segmentation and Retrospective Slate Ranking for a Film Slate Decision Support System**

> Final plan, ready to freeze at Step 1 (audit). It follows the course workflow: **preprocessing + EDA → feature engineering → segmentation → predictive modeling → evaluation → optimization → robustness and scenarios → DSS**. Section 17 records how the plan got here.

---

## 1. Project overview

### Business context

A studio's slate committee has a fixed production budget and many possible projects. It needs to know which kinds of films have historically paid off, which of the current candidates look strongest, and how a slate changes with its own risk appetite. The project builds a **decision support system (DSS)** for that committee. It describes and segments the market, forecasts each candidate, and lets the committee generate and compare slates. A retrospective evaluation shows how far the tool can be trusted.

### Research questions

1. **Descriptive and segmentation:** How do worldwide revenue and revenue-to-budget multiples vary across genre families, budget tiers and release years? Which data-driven project segments (clusters of pre-release profiles) exist, and do they differ in returns and risk?
2. **Predictive:** How accurately can worldwide box office be predicted from information available before release, and how much does the model add over budget-only and historical-average benchmarks?
3. **Prescriptive (retrospective):** When the films released in a later period are ranked by forecast and a budget-constrained slate is formed from the top of the ranking, does that slate capture more of the realized returns than slates formed by simpler rankings?
4. **Robustness:** How stable are these conclusions under alternative cleaning, genre, segmentation and feature choices?
5. **Decision support:** Can the tool turn a manager's stated preferences (budget, risk stance, studio share, genre and segment limits) into concrete alternative slates, and show how the recommendation changes under what-if changes?

### Decision framing

| Dimension | Definition |
| --- | --- |
| Domain | Film production, slate planning |
| Decision level | Strategic / managerial |
| Decision type | Semi-structured |
| Decision-maker | Head of production and the slate committee of a hypothetical mid-size studio |
| Decision variables | Which candidate projects to include in the slate (binary), under a budget, genre caps, an optional segment cap and a tentpole cap |
| Objective | Maximize the forecast studio-profit proxy, weighted between expected and conservative forecasts according to the manager's risk stance |
| Forward use | **Slate Planner** (Step 8): candidates from `test.csv` treated as hypothetical pitches |
| Trust evidence | Retrospective slate ranking on held-out years (Step 6) |
| Data | Kaggle *TMDB Box Office Prediction* (`train.csv` for modeling and evidence, `test.csv` as the planner's candidate pool) and US CPI-U |

### Decision-maker and roles

**Why the problem is semi-structured.** Part of it can be computed: the budget constraint, the cost of each project, and the forecast with its uncertainty. Part of it can't: how much downside the studio accepts, what share of gross it actually keeps, how much genre or segment concentration is acceptable, and strategic reasons to back or avoid a project (talent relationships, franchise strategy, brand). The DSS computes the first part and makes the second part explicit as parameters the manager sets.

| Step (Simon's phases) | Machine (DSS) | Human (slate committee) |
| --- | --- | --- |
| Intelligence: what does the market look like? | Family × tier scorecard, project-segment (cluster) profiles, trends, hit rates (app page 1) | Decides which segments matter for the studio's strategy |
| Design: what are the options? | Forecasts, conformal intervals and SHAP drivers for every candidate. The optimizer generates feasible slates under the stated constraints (pages 2–3) | Sets budget, risk stance, $s$, genre cap $\rho$, optional segment cap $\rho_c$, tentpole cap $H_{max}$. Locks in or excludes specific projects |
| Choice: which slate? | Side-by-side comparison of conservative, balanced and aggressive slates, what-if sensitivity, and the robustness of each pick (page 3) | Chooses a slate, or adjusts and re-runs. Makes the final green-light call, including factors the model can't see |
| Review: can the tool be trusted? | Retrospective evidence: ranking skill against baselines on held-out years, interval coverage (page 4) | Judges how much weight to give the forecasts |

The DSS **recommends**; the committee **decides**. The retrospective ranking (Step 6) is the evidence for how much weight its recommendations deserve. It is not itself the decision.

---

## 2. Dataset

**Source:** [Kaggle, TMDB Box Office Prediction (2019)](https://www.kaggle.com/competitions/tmdb-box-office-prediction/data). Competition metric: RMSLE.

**Single source:** the project uses **only** the Kaggle competition files. It does not use the Hugging Face "TMDB box office" dataset from the original idea, or any other TMDB dump. These are different extracts with different coverage and fields, and mixing them would need a deliberate integration plan (ID matching, deduplication, reconciling snapshot dates), which is out of scope.

| File | Rows | Use |
| --- | --- | --- |
| `train.csv` | 3,000 films with `revenue` | All analysis, segmentation, modeling and evaluation |
| `test.csv` | 4,398 films, no revenue | Never used for evaluation. It is the **Slate Planner's hypothetical candidate pool** (Step 8), cleaned with the same rules |

**Columns:** `id, belongs_to_collection, budget, genres, homepage, imdb_id, original_language, original_title, overview, popularity, poster_path, production_companies, production_countries, release_date, runtime, spoken_languages, status, tagline, title, Keywords, cast, crew, revenue`. The nested fields (`genres`, `cast`, `crew`, `production_companies`, `production_countries`, `spoken_languages`, `Keywords`, `belongs_to_collection`) are JSON-like strings, parsed with `ast.literal_eval` and explicit handling of missing values.

**Study population:** films in this sample with valid recorded worldwide revenue, released in the main window (expected about 1990–2017, fixed after the audit). **Films released before the window** (609 in `train.csv`, 608 of them with a director credit) **are kept as a history source only**: they feed track records and collection history (§5.2) but are never fitted, calibrated or evaluated. **The data ends in August 2017** (last `train.csv` release 20 July 2017, only 40 films from 2017), so the last block is really about 1.5 years long.

---

## 3. Workflow at a glance

| Step | Content | Weeks | Key outputs |
| --- | --- | --- | --- |
| 1 | **Preprocessing + EDA:** audit, protocol freeze, cleaning, dates, CPI, exploratory analysis | 1–2 | Cleaning log, `prepare.py`, EDA figures |
| 2 | **Feature engineering:** timing table, franchise, track records (≥ 28 days), company, release timing, sensitivity feature sets | 2–3 | Feature pipeline with no look-ahead |
| 3 | **Segmentation:** genre family × budget tier scorecard, plus **clustering** (K-means / GMM) of pre-release project profiles | 3–4 | Scorecard, cluster profiles |
| 4 | **Predictive modeling:** benchmarks, Ridge, LightGBM, smearing, split conformal, $\widehat P(M \ge m)$, SHAP | 4–6 | Calibrated forecasts per origin |
| 5 | **Evaluation:** rolling-origin evaluation over 4 blocks | 7 | Forecast accuracy, coverage, calibration |
| 6 | **Optimization / prescriptive:** 0–1 knapsack and retrospective slate ranking (S0–S5) | 8 | Strategy comparison with uncertainty |
| 7 | **Robustness + scenarios:** alternative choices, risk-stance scenarios, sensitivity | 9 | Robustness and scenario tables |
| 8 | **DSS:** Slate Planner and 4-page app | 10–11 | Working DSS, worked decision example |
| — | Report and presentation | 11–12 | Final submission |

**Time ordering used everywhere.** Steps 3–8 share one set of rolling origins (defined in Step 5). At each origin, everything that is *fitted* (imputation, tiers, encodings, clusters, models, conformal quantiles) uses only that origin's fit or calibration years.

---

## 4. Step 1 — Preprocessing and EDA (weeks 1–2)

### 4.1 Audit and protocol freeze (week 1)

- Row counts, unique IDs, duplicates, missingness, share of zero and tiny budgets and revenues, year histogram, genre / language / country composition.
- **`train.csv` vs `test.csv`:** check for overlapping `id` and `imdb_id`, compare release-year coverage (the competition split is random over the same years: the audit found matching year distributions, KS p = 0.91 with both medians at 2004, zero-budget shares of 27.1% vs 27.5%, and no shared `id` or `imdb_id`), and compare missing budget, runtime and other fields. The test-year histogram fixes how many planner candidates fall into each block (Step 8).
- Genre-order spot-check, using the fixed procedure and switch rule in §6.1.
- Year counts to confirm the tuning-CV folds (§7.2) and the evaluation blocks (§8).
- **Freeze** before modeling: the inclusion rules, the year window, the tuning period, the clustering selection period and the evaluation blocks.
- Deliverables: `01_data_audit.ipynb`, data dictionary, cleaning log.

### 4.2 Currency

All money is converted to **2017 US dollars** with annual-average US CPI-U (BLS series CUUR0000SA0, or FRED CPIAUCSL). Record the source file and retrieval date. US CPI-U is used as a **common-dollar adjustment** so that films from different years are on one scale. It is not a precise measure of inflation in every market that contributes to worldwide gross, or of film production costs.

$$X^{2017} = X \cdot \frac{CPI_{2017}}{CPI_{year}}$$

### 4.3 Outcomes

- **Model target:** $y = \log(1 + R^{2017})$, worldwide revenue in 2017 dollars.
- **Revenue multiple:** $M = R / B$, only where the budget is positive and credible.
- **Descriptive hit:** $M \ge 2$, a fixed comparison threshold rather than an accounting break-even. Under the slate proxy $\pi = sR - B$, break-even before marketing occurs at $R/B = 1/s$ (2× when $s=0.5$; 2.5× when $s=0.4$). Real break-even is not observable here and can be higher after marketing and other costs.
- **Studio-profit proxy (slate steps only; not accounting profit):** $\pi = s \cdot R - B$, with studio share $s = 0.5$ and a sensitivity case at $s = 0.4$. This is an assumption for the slate steps. The dataset contains no studio receipts or marketing costs.

### 4.4 Cleaning rules

1. Keep raw values and record every change in a cleaning log.
2. Check duplicate `id` and `imdb_id`.
3. **Dates:** parse `m/d/yy` with an explicit rule (`yy > 17 → 1900s, else 2000s`) and confirm no year is after 2017. Don't rely on the library's default century pivot. This rule misreads films from **1900–1917 as 2000–2017**, which would put very old films into the evaluation blocks. So every film the rule maps to 2000–2017 is cross-checked:
   - **IMDb id check:** IMDb ids are assigned roughly in order of when titles were added, and films from around 1990 have ids near `tt0100000`. Flag any film parsed as 2000–2017 whose numeric `imdb_id` is **below 100000**.
   - **Plausibility check:** also flag films parsed as 2000–2017 with no `crew` and `cast` entries, a runtime under 40 minutes, or a CPI-adjusted budget that is implausible for that year.
   - Look up each flagged film's year by hand on its IMDb page (by `imdb_id`). Move confirmed cases to `1900 + yy`, and record every change in the cleaning log. The same procedure runs on `test.csv`.
4. **Zero budget means unknown.** These films **stay in the revenue model**: budget is imputed inside each training fold and a `budget_missing` flag is added. They are left out of multiple and hit analysis, out of the cluster outcome profiles, and out of the slate pool.
5. **Very small budgets or revenues** (under $10k): correct one only when the error is clear (for example, a value obviously recorded in millions), and document it. Otherwise keep it for the revenue model and exclude it from multiple-based summaries.
6. Don't drop films just because their revenue is low. Report the counts and the included-vs-excluded comparison for every analysis subset.
7. **Missing credits:** a film with no cast and no crew entries at all (13 in `train.csv` and 16 in `test.csv` in 1990–2017, including major releases such as *Logan* and *Jurassic World*) gets `credits_missing = 1`. Its director and cast track-record features are set to missing and imputed, **not** coded as `no_history`, because the people are unknown, not new.
8. **Excluded everywhere:** `popularity` (a score taken when the data was collected), `homepage`, `tagline`, `poster_path`, `Keywords` (curated after release), and `overview`.

### 4.5 Exploratory data analysis (week 2)

- Distributions of budget, revenue and multiple (log scale), before and after CPI adjustment.
- Trends by release year: film counts, median budget and revenue, share of sequels, share of missing budgets.
- Missingness map, and a comparison of films with vs without a credible budget (year, language, genre, revenue).
- Budget vs revenue (log–log) overall and by genre family. Correlations among the numeric pre-release fields.
- Deliverables: `02_data_prepare.ipynb` (with a reproducible `prepare.py`), `03_data_explore.ipynb`, 5–6 figures.

---

## 5. Step 2 — Feature engineering (weeks 2–3)

### 5.1 Prediction point and information timing

**Prediction point (t₀):** about **4 weeks before the film's theatrical release date**. By then the film is finished (final cut, final runtime), the cast and crew are locked, the distributor and release date are announced, and the production budget is fixed. No audience or box-office signal exists yet: no opening weekend, reviews, votes or post-release popularity.

**Snapshot caveat (applies to this whole section):** TMDB stores only the *current* value of each field. The Kaggle file is a single snapshot taken when the data was collected (about 2018–19), with **no edit history and no timestamp per field**. Nobody can check from this data what a field said 4 weeks before release, or whether it was added or corrected later. The table below is therefore a **plausibility judgement**, not a verified record. The plan treats "the stored values equal the values known at t₀" as an **unverifiable assumption**, and measures how much the results depend on it with the minimal feature set (§5.3). This also applies to *missingness*: whether a field is empty (for example, budget = 0) may itself reflect how much attention the film got after release.

**Rule for the data:** a feature is allowed only if (a) its real-world value is known at t₀, and (b) the value stored in TMDB is not plausibly *changed by* the film's performance.

**History features** (director and cast track records, `is_sequel` and all collection history) use only films released **at least 28 days before** the film's own release date. Their outcomes were public at t₀, so this matches what a studio would know. They are computed this way for every film in the fit, calibration and evaluation sets. The major-studio flag and all encodings are fitted on the **fit years** only (§8).

| Field / feature | Known in reality at t₀? | Risk in the TMDB value (snapshot taken ~2018–19) | Use |
| --- | --- | --- | --- |
| `budget` | Yes, fixed by then | Public figures can be revised after release; zeros mean unknown | **Main** (log, 2017 $, plus `budget_missing`) |
| `release_date` → year, month, quarter, weekday, holiday flags | Yes, announced | May record the first release anywhere, not the US date | **Main** |
| `genres` | Yes | Curated, but stable genre labels | **Main** |
| `belongs_to_collection` (sequel / franchise) | Yes for sequels; a *first* film is only known to be a franchise later | A first film is tagged with its collection only after sequels exist, which is **leakage** | **Main**, with a fix: `is_sequel = 1` only if a film of the same collection was released ≥ 28 days earlier (the film is a sequel). All collection history uses the same ≥ 28-day cut-off |
| `runtime` | Yes, final cut | Small edits between versions | **Main** |
| `production_companies` → major-studio flag, count | Yes | Lists may be filled in later, and are more complete for hits | **Main** (flag = film lists one of the **top 10** companies by film count in the fit set) |
| `production_countries`, `original_language`, `spoken_languages` | Yes | Low | **Main** |
| `cast`, `crew` → sizes and department sizes | Mostly; the billed cast and key crew are locked | Credit lists are much longer for popular films (TMDB users add more) | **Main**: top-3 billed cast and director only. Cast and crew *size* counts → **sensitivity model only** |
| Director / top-3 cast track record | Yes, from earlier films | Only covers earlier films within this sample | **Main** (earlier films only, plus `no_history` flag) |
| `Keywords` | Partly | Added by users, more for popular films | **Excluded** |
| `popularity` | No | Measured at scrape time | **Excluded** |
| `homepage`, `tagline`, `poster_path`, `overview`, `status`, `title` | Mostly | Their presence and completeness track later popularity | **Excluded** |
| `revenue` | No | Outcome | **Target only** |

**Main model** = every row marked Main. **Metadata-only sensitivity model** = budget, release timing, genres, sequel flag, language and country (it drops people, company and runtime). An **extended sensitivity model** adds cast and crew size counts, to show how much a possibly leaky field changes results. A **minimal feature set** keeps only the fields least exposed to post-release editing (§5.3).

### 5.2 Feature construction (main model)

| Group | Features | Construction |
| --- | --- | --- |
| Budget | log budget (2017 $), `budget_missing` | Imputed inside each fold |
| **Franchise** | `is_sequel` (core feature): a film of the same collection was released **≥ 28 days before** this film's release date; `collection_prior_films`; `collection_prior_mean_logrev` | From `belongs_to_collection`. **All** collection-history variables use only films of the same collection released ≥ 28 days before this film's release (before t₀), so their box office was public at prediction time. A first film of a later franchise is coded 0 (see §5.1). **`is_sequel` and `collection_prior_films` use release dates from `train.csv` and `test.csv` together**, because they need no outcome: `train.csv` alone finds 182 sequels against 306 with both files. `collection_prior_mean_logrev` uses `train.csv` outcomes only |
| Genre | 20 genre indicators, genre family, number of genres | From `genres` |
| Timing | release year, month, quarter, summer and holiday flags, weekday | From `release_date` |
| Origin | `original_language == en`, US production, number of countries, number of spoken languages | JSON fields |
| Runtime | minutes (median-imputed) and a missing flag | |
| Company | major-studio flag (any of the **top 10** companies by film count in the fit set, N fixed now); number of companies | Fit inside each fold. **Company names are normalised first** with a fixed alias map in `data/manual/company_aliases.csv` (for example "Columbia Pictures Corporation" → "Columbia Pictures"), so one studio can't take two top-10 slots |
| **Track records** | Director and top-3 billed cast: number of earlier films in the data, mean and max of earlier log revenue, `no_history` flag | Use only films released **≥ 28 days before** this film's release date, including `train.csv` films from before the study window. Never use the film's own or later outcomes. Films with `credits_missing = 1` get missing values here, not `no_history` (§4.4) |

A unit test checks that no history feature uses a film released less than 28 days before, or after, the film it describes.

### 5.3 Sensitivity feature sets

- **Metadata-only:** drops track records, company and runtime. It shows how much the people and studio features add on top of budget, genre, timing and sequel status.
- **Minimal (assumption check for the snapshot caveat):** release year, month and season, the 20 genre indicators, original language, and production country. These are fields that are fixed by the release itself and rarely change after it. It deliberately leaves out budget, `budget_missing`, the sequel flag and everything derived from people or companies, because those can be revised, completed or filled in after release. A second variant, **Minimal + budget**, adds back only log budget, handled exactly as in the main model: every film is kept, log budget is imputed inside each fit set, and `budget_missing` is added. The minimal set is run through **both** the rolling evaluation and the slate ranking. **Headline results are reported as a range from the minimal model to the main model**, so the reader sees how much of the gain depends on the timing assumption.
- **Extended:** main features plus cast and crew size counts (number of cast members, crew members, crew per department). These may reflect later TMDB curation, so they are reported only as a sensitivity check.
- **Main + cluster (optional):** main features plus the project-segment ID from §6.2 (one-hot). Reported as a sensitivity variant; the main model does not depend on it.
- **Same evaluation set for every model:** all models (benchmarks, Ridge, LightGBM, minimal, minimal + budget, metadata-only, extended, main + cluster) are scored on the **same films** in each evaluation block, including films with an unknown budget. A supplementary table repeats the comparison for all models on the credible-budget subset, which is the set the slate ranking uses.

---

## 6. Step 3 — Segmentation (weeks 3–4)

Two complementary segmentations. Genre family × budget tier is the **managerial** segmentation: categories the committee already uses, imposed by rule. Clustering is the **data-driven** segmentation: project archetypes discovered from pre-release profiles. Revenue is never used to form either one, only to describe them afterwards.

### 6.1 Genre family × budget tier (managerial segments)

Genre families are **simplified managerial categories** for slate planning, not a film-studies taxonomy. That is why the fractional-genre robustness check (Step 7) stays in the plan.

**Primary genre:** use the first-listed TMDB genre, unless the week-1 spot-check triggers the fallback below. Both the rule and the fallback are fixed **now**, before any revenue is looked at.

- **Spot-check (week 1, blind to revenue):** draw 30 films at random with a fixed seed. For each one, write down the main genre from the first sentence of its Wikipedia article without looking at TMDB's revenue or budget, then compare it with the TMDB first-listed genre's *family*.
- **Switch rule:** if the families disagree for **more than 9 of the 30 films (> 30%)**, use the fixed priority order for all films, **but only if the priority order disagrees on fewer of the same 30 films** (Revision 11). Otherwise the first-listed rule stays, because the fallback would fit Wikipedia no better.
- **Fixed priority order (fallback):** a film's primary genre is the highest-ranked genre it has in this list. Format-defining genres come first, then distinctive sub-genres, then broad genres:
  1. Animation · 2. Documentary · 3. TV Movie · 4. Horror · 5. Science Fiction · 6. Fantasy · 7. War · 8. Western · 9. Family · 10. Music · 11. Action · 12. Adventure · 13. Thriller · 14. Crime · 15. Mystery · 16. History · 17. Romance · 18. Comedy · 19. Foreign · 20. Drama
- Whichever rule is used, the other is reported as a robustness check (Step 7).

| Family | TMDB genres |
| --- | --- |
| Action / Adventure / Sci-Fi | Action, Adventure, Science Fiction, Fantasy, War, Western |
| Comedy | Comedy |
| Drama / Romance | Drama, Romance, History, Music, Foreign |
| Thriller / Horror | Thriller, Horror, Mystery, Crime |
| Family / Animation | Family, Animation |
| Other | Documentary, TV Movie, and films with **no genre** (7 in `train.csv`, 16 in `test.csv`). Kept in the model, but shown as **one pooled row** outside the family × tier cells: it has only about 20 credible-budget films, nearly all in the Low tier |

**Budget tiers:** tertiles of 2017-dollar budget, computed from the training data at each origin (Low / Mid / High), with dollar labels for readability.

**Thin cells:** every table and chart shows *n*. Any family × tier cell with fewer than 30 films is greyed out. The historical benchmark falls back to the tier-level value for those cells.

**Scorecard:** by family, tier, cell and year: median revenue, median multiple, IQR, hit rate, 10th-percentile multiple, *n*. Kruskal–Wallis across families and tiers, with Dunn post-hoc tests and Holm correction. Differences are described as associations, not causal effects.

**Robustness:** repeat the scorecard with fractional genre membership (weight 1/k across a film's k genres).

### 6.2 Clustering of pre-release project profiles (data-driven segments)

**Managerial purpose.** Genre × tier cuts the market along two axes chosen in advance. Clustering asks which *combinations* of pre-release characteristics actually occur together, for example "mid-budget English-language franchise action from a major studio" or "low-budget non-US drama". The committee uses these **project archetypes** in three ways:
1. **Market intelligence:** profiles of each archetype's typical returns and downside (app page 1).
2. **Diversification (optional):** a cap on the share of the slate budget in any one archetype, $\rho_c$, in the Slate Planner (Step 8). This complements the genre cap, because two films in different genres can still be the same kind of bet.
3. **Feature (optional):** the cluster ID as an extra model feature, tested only as the "Main + cluster" sensitivity variant (§5.3).

**Inputs: pre-release features only, never revenue.** Clustering uses: log budget (imputed) and `budget_missing`, the 6 genre-family indicators and the number of genres, `is_sequel`, release month as $\sin/\cos$ of $2\pi\,\text{month}/12$, the summer and holiday flags, runtime, `original_language == en`, US production, the major-studio flag, the director `no_history` flag and `credits_missing`. Track-record *outcome* variables (mean earlier log revenue) are left out, so that segments describe the kind of project, not past box office.

**Method.**
1. **Preprocess** on the fit years only: standardize numeric inputs, keep binaries as 0/1 and scale them to unit variance, then PCA keeping 90% of variance (reduces the effect of correlated genre dummies).
2. **Candidates:** K-means (k-means++, 20 restarts) and a Gaussian mixture model (GMM; full and diagonal covariance) for $k = 3, \dots, 10$.
3. **Choosing k and the method (on films ≤ 2007 only, the tuning period, then frozen):**
   - K-means: **silhouette score**, with the elbow of within-cluster SSE as a secondary check.
   - GMM: **BIC** (lowest).
   - **Stability:** refit on 50 bootstrap samples and compute the adjusted Rand index (ARI) against the full-data solution. Require a median ARI of at least 0.7.
   - **Usability:** every cluster must hold at least 5% of the fit films, and it must be possible to describe each one in a sentence.
   - Silhouette and BIC are not on a common scale, so the choice runs in two stages. **Within each method**, pick k (K-means by silhouette, GMM by lowest BIC) among the candidates that pass stability and usability. **Between the two winners**, choose the higher median bootstrap ARI, then the higher silhouette computed on hard assignments for both methods. Ties go to the smaller k. The choice is recorded before any evaluation block is looked at.
4. **Per-origin refit (no leakage):** at each rolling origin (§8), the scaler, PCA, major-studio list and clustering are **refit on that origin's fit years only**, with the frozen method and k. Calibration, evaluation and `test.csv` films are **assigned** to clusters (nearest centroid for K-means, highest posterior for GMM).
   - **Warm start (Revision 9):** the first origin (A) is fitted from scratch (k-means++, 20 restarts). Every later origin **starts from the previous origin's archetypes**: the previous origin's fitted model labels this origin's fit films, and the mean of each archetype in this origin's own PCA space is the starting centroid (K-means `init`, GMM `means_init`). The algorithm then runs to convergence on this origin's fit films only, so nothing from outside the fit years enters. Reason: K-means has near-tied local optima. In Step 3, the plain refit at origin D jumped to a different solution with a 3.3% cluster (breaking the size rule), while the warm-started solution had an SSE only 0.5% higher, a smallest cluster of 13% and ARI 0.99 with origin C.
   - **Matching:** clusters are still matched to the previous origin with the Hungarian algorithm on centroid distances (computed on the same films, on origin A's scale), to keep consistent names; after a warm start this is a check and is normally the identity.
   - **Checks at every origin:** the size rule (≥ 5%) and the ARI with the previous origin on the films both were fitted on. The plain refit's SSE is reported next to the warm start's as a diagnostic.

**Profiling (after clustering, on the fit years of each origin).**
- **Who is in it:** size, median budget, genre-family mix, sequel share, major-studio share, English-language share, typical release months.
- **How it performed:** median multiple, IQR, hit rate, 10th-percentile multiple, *n* (credible-budget films only). This is described *after* the clusters are formed, never used to form them.
- **A short name and one-line description** for each cluster, used in the app.
- **Comparison with genre × tier:** cross-tabulation of clusters against cells, ARI and normalized mutual information between the two segmentations, and Kruskal–Wallis effect size ($\varepsilon^2$) of log multiple across clusters vs across cells. This shows whether the data-driven segments separate returns better than the managerial ones.

**Deliverables:** `04_segments.ipynb`: scorecard, model-selection plots (silhouette, BIC, ARI), cluster profile table and named archetypes, cluster-vs-cell comparison.

---

## 7. Step 4 — Predictive modeling (weeks 4–6)

### 7.1 Models

| Model | Purpose |
| --- | --- |
| Historical benchmark | Training median log revenue of the film's family × tier cell, with a tier fallback. Films with an unknown budget use their family's median among unknown-budget training films (the all-family median if fewer than 30) |
| Budget-only | Linear regression on log budget and `budget_missing` |
| Ridge | Interpretable multivariable baseline on the main features |
| **LightGBM** (main) | Nonlinear main model on the main features. Also fit on the sensitivity feature sets (§5.3) |
| CatBoost or XGBoost (optional) | Only if time permits, after the core results are frozen. Compared on the same folds, and doesn't replace the simple benchmarks |

### 7.2 Tuning

- Expanding-window time-series CV on films released **≤ 2007** only, so tuning never touches any calibration or evaluation year. Hyperparameters are then frozen for all origins.
- Most films in the data are from after 2000, so the first folds would be too small if validation started in the early 1990s. Planned folds: fit from the window start (about 1990) to 2002, validate on 2003–04. Then fit to 2004, validate on 2005–06. Then fit to 2006, validate on 2007.
- **Minimum size rule:** each fold needs at least 500 films in its fit set and 100 in its validation set. If the Step 1 year counts don't meet this, the first validation year moves later (and folds merge) until they do. The final folds are frozen in Step 1, before any model is fitted.

### 7.3 Back-transformation

- **Point forecasts for the slate and the planner (S3, S4, risk stances, app), Revision 12:** the **calibrated median**, $\hat R^{med}_i = \exp(\hat y_i + q_{0.50}) - 1$, where $q_{0.50}$ is the median calibration residual $r = y - \hat y$ of the film's tier (same Mondrian groups and pooled fallback as the interval, §7.4). It needs no smearing factor and always lies between the 75% lower bound and the top of the 80% interval.
- **Duan-smeared mean (evaluation only):** $\hat R = e^{\hat y}\cdot \overline{e^{r}} - 1$ on the calibration years, as originally planned. Step 5 still reports its dollar calibration (`07_evaluation` §7). It overstated block revenue 1.4–3×, which is why the slate uses the median (Revision 12).
- **Conservative bound (S5):** $\tilde R_i = \exp(\hat y_i + q_{0.25}) - 1$, with **no smearing factor**. Exponentiation preserves quantiles, so this stays a genuine 25th-percentile (75% lower) bound. Multiplying by $\overline{e^r}$ would push it up and break its coverage meaning. Interval endpoints are converted the same way.

### 7.4 Prediction intervals and probabilities (split conformal)

The exact years are in the §8 table. For each origin:

1. **Fit** the model (plus imputation, tiers and encodings) on the fit years.
2. **Calibrate:** predict the calibration years with that fixed model and compute residuals $r_j = y_j - \hat y_j$.
3. **Conformal quantiles by budget tier** (Mondrian conformal; tiers Low / Mid / High / Unknown budget). For a two-sided 80% interval: $[\hat y + q_{0.10},\; \hat y + q_{0.90}]$, where $q_\tau$ is the finite-sample-corrected quantile of that tier's calibration residuals ($\lceil (n+1)\tau \rceil$-th order statistic). One-sided 75% lower bound for S5: $\hat y + q_{0.25}$ (on the log scale). A tier with fewer than 30 calibration films uses the pooled residuals.
4. **Probability of reaching a multiple $m$.** An 80% interval does not give the probability of exceeding a threshold, so this probability is estimated directly from the empirical distribution of the tier's calibration residuals $r_1,\dots,r_n$:
   $$\widehat P(M_i \ge m) = \frac{1}{n}\sum_{j=1}^{n} \mathbb{1}\!\left[\exp(\hat y_i + r_j) - 1 \ge m\,B_i\right], \qquad m = 2 \text{ (and } m = 1/s \text{ in the planner)}$$
   It uses the same tier-specific residuals as the intervals (Mondrian, pooled if fewer than 30), and is defined only for films with a credible budget. It rests on the same exchangeability assumption, so its calibration is **checked in Step 5**.
5. **Evaluate** on the evaluation block: empirical coverage and median width, overall, by tier and by block, against the nominal 80% / 75%.

- The same fitted model gives the point forecasts and the intervals, so intervals are always centred on the forecast being scored.
- Exchangeability between the calibration and evaluation years is an assumption. Block-level coverage is the check, and drift shows up as under-coverage in later blocks.

### 7.5 Explainability

SHAP summary and dependence plots for the top 5 features. Reported as model behavior, not causal effects.

**Deliverables:** `05_baselines.ipynb` (evaluation skeleton, input-independent baseline, sanity checks), `06_models.ipynb`, model comparison, calibrated forecasts and residual sets per origin.

---

## 8. Step 5 — Evaluation: rolling origins (week 7)

One evaluation replaces a separate test window and backtest. The same origins are used by segmentation (§6.2), modeling (Step 4), the slate ranking (Step 6) and the planner (Step 8).

| Origin | **Fit** (model, imputation, tiers, encodings, clusters) | **Calibrate** (conformal quantiles, smearing) | **Evaluate** (all reported metrics, slate ranking) |
| --- | --- | --- | --- |
| — | Tuning and clustering choice only: within ≤ 2007 | — | — |
| 1 | ≤ 2007 | 2008–2009 | 2010–2011 |
| 2 | ≤ 2009 | 2010–2011 | 2012–2013 |
| 3 | ≤ 2011 | 2012–2013 | 2014–2015 |
| 4 | ≤ 2013 | 2014–2015 | 2016–2017 |

- Within an origin the three sets never overlap. An evaluation block can be a later origin's calibration set, which is fine because each origin is a separate forecast made with information available then.
- Block boundaries are checked in Step 1: each calibration and evaluation block should hold at least about 150 films (if not, use 3 origins with 3-year blocks). The final table is frozen before any model is fitted.
- The 2-year calibration gap means the point model at each origin doesn't see the 2 most recent years. A robustness check (Step 7) refits the point model on fit + calibration years and compares accuracy. Intervals are only reported for the calibrated model.
- The evaluation blocks are never used for tuning, feature choice, cluster choice or threshold setting.

**Metrics per block and pooled:** RMSLE, MAE on log scale, Spearman ρ, calibration by budget tier, conformal coverage, and precision and recall of predicted hits ($\hat M \ge 2$), **computed on credible-budget films only**, because a multiple needs a budget. Every accuracy metric is also broken down **by budget tier and by release period (block)**, in one table each. For $\widehat P(M \ge 2)$: Brier score against the historical-cell hit rate, and a reliability diagram (10 bins, pooled across blocks, *n* per bin shown). Paired model-vs-benchmark differences are reported **per block**, so the reader sees 4 independent comparisons rather than a resampled illusion of precision.

**Segment stability over time:** the share of evaluation films assigned to each cluster, and the cluster-level median multiple per block, to show whether archetypes and their returns drift.

The same per-origin predictions feed Step 6, so that step adds no extra modeling.

**Deliverables:** `07_evaluation.ipynb` (and `08_squeeze.ipynb` for post-hoc experiments), accuracy and coverage tables, reliability diagram.

---

## 9. Step 6 — Optimization / prescriptive: retrospective slate ranking (week 8)

**What this is:** a retrospective ranking test. In each evaluation block, the pool is the films that **were actually made and released** in that block and have a credible budget. Each strategy ranks the pool with its forecast. A budget-constrained slate is then formed from the ranking, and the slate is scored with the films' actual revenues.

**What it shows:** whether a forecast orders later films well enough that a slate built from its top picks earns more than slates built from simpler orderings. In other words, it tests the decision value of the *ranking*.

**What it does not show:** that a studio using the model would have made better green-light decisions. A real pipeline contains projects that were never made, decisions happen months or years before t₀ when less is known, and choosing a film can't change its outcome here. The report and the app call this "retrospective slate ranking" throughout, never "green-light recommendations".

### 9.1 Optimization model

**0–1 knapsack with portfolio constraints, solved with PuLP / CBC:**

$$\max_{x}\; \sum_{i \in \text{pool}} x_i \,(s\,\tilde R_i - B_i)$$

subject to

$$0.9\,\text{Budget} \le \sum_i x_i B_i \le \text{Budget}, \qquad \sum_{i \in f} x_i B_i \le \rho \cdot \text{Budget}\;\;\forall \text{ family } f, \qquad \sum_{i \in \text{High}} x_i \le H_{max}, \qquad x_i \in \{0,1\}$$

and, optionally, the segment cap $\sum_{i \in c} x_i B_i \le \rho_c \cdot \text{Budget}$ for every cluster $c$ (off in the main comparison; tested in Step 7).

- **Budget** = 20% of the pool's total budget (it scales with pool size). $\rho = 0.4$, $H_{max}$ = 3.
- **Spend floor:** every strategy, including S0, S1 and every permutation and subsample re-run, must commit **at least 90% of Budget**. Without it, a cautious strategy could win by leaving money unspent, and Δ / Budget would compare slates with different capital at risk. If the floor makes a problem infeasible (rare with a 20% budget share), it drops to the largest feasible spend and the block is flagged.
- **Return on capital actually spent**, $\pi_S / \sum_{i \in S} B_i$, is also reported for every strategy, as a secondary check.
- $\tilde R_i$ depends on the strategy below.

### 9.2 Strategies

| # | Strategy | $\tilde R_i$ / rule | Tests |
| --- | --- | --- | --- |
| S0 | Hindsight oracle | Actual revenue | Ceiling: the best possible slate |
| S1 | Random ranking | Random-order greedy fill (below), 1,000 draws, averaged | Baseline luck |
| S2 | Historical cell | Cell median multiple × $B_i$ | Rules of thumb |
| S3 | Budget-only model | Calibrated median forecast (§7.3, Revision 12) | Value of budget alone |
| S4 | **Main model** | Calibrated median LightGBM forecast (§7.3, Revision 12) | Value of richer prediction |
| S5 | **Main model, conservative** | $\exp(\hat y_i + q_{0.25}) - 1$: the 75% conformal lower bound, **not smeared** (§7.3) | Value of using uncertainty |

**Random-order greedy fill (used for S1).** (1) Shuffle the pool with a recorded seed. (2) Walk down the shuffled list and add a film if the slate still satisfies the budget, family-cap and tentpole constraints; otherwise skip it. (3) Continue to the end of the list. (4) If the slate spends less than 90% of Budget, discard it and draw again. The discard rate is reported. This gives a uniform-in-order random feasible slate under exactly the constraints the other strategies face.

### 9.3 Metrics

**Realized outcome:** the actual revenues of the chosen films.

**Primary metrics** (stable denominators, reported per block):
1. **Realized profit difference against the baselines**, scaled by the slate budget: $\Delta_{A,B} = (\pi_A - \pi_B)/\text{Budget}$ for S4 − S1, S4 − S2, S4 − S3 and S5 − S4. Every strategy has the same fixed budget, so the scale is stable across blocks.
2. **Ranking metrics on the whole pool** (they don't depend on the optimizer or its constraints):
   - **Precision@k** for hits ($M \ge 2$), with k = 10 and k = 20% of the pool.
   - **NDCG@k**, with gain = the film's **percentile rank** of realized profit in the pool (0–1). Using ranks instead of dollars stops one blockbuster from dominating.
   - Spearman ρ between forecast and realized profit.
3. **Uncertainty inside each block:**
   - **Permutation test:** shuffle the forecasts within the pool 1,000 times and re-run the ranking and the slate, using the **same knapsack, constraints and 90% spend floor** as the tested strategy. This keeps the optimizer fixed, so only ranking skill is tested. As an optimizer-free cross-check, the strategy's $T$ is also placed within the 1,000 S1 greedy-fill draws, which follow the same constraints and floor. For the prespecified budget-scaled realized-profit statistic $T$, use the one-sided p-value $p=(1+\#\{T_{perm}\ge T_{obs}\})/(P+1)$ against no ranking skill. State the tested strategy and statistic before running permutations.
   - **Paired subsampling over pool films:** draw 80% of the pool **without replacement**, 1,000 times. Re-run both strategies on each subsample, with Budget re-set to 20% of the subsample's total budget and the same spend floor, and report a 90% interval for $\Delta$. Subsampling avoids duplicate films, which an ordinary bootstrap would create and the knapsack would treat as separate projects. Because subsamples are smaller than the pool, the interval is a stability measure for this design, not an exact CI.
   - Both measure variation *within* a block only. Variation across years is shown by the **sign consistency** of $\Delta$ across the 4 blocks (for example "positive in 3 of 4"), not by pooling films.
4. **Robustness to blockbusters:** repeat metric 1 with each film's profit winsorized at the pool's 1st and 99th percentiles, and report the median film multiple in the slate.

**Secondary metric: oracle-captured** $(\pi_S - \pi_{S1})/(\pi_{S0} - \pi_{S1})$. It is unstable because its denominator varies a lot from block to block, can be close to zero, and is often dominated by one blockbuster that the oracle picks. It is therefore shown only as a pooled ratio (summing numerators and denominators across blocks), with the numerator and denominator printed next to it. It's omitted for any block where the denominator is below 5% of the slate budget, and it is never used as a headline number.

The secondary slate descriptives are realized multiple $\sum R / \sum B$, hit rate, number of films, the worst film's loss, and the slate's mix across genre families and clusters.

**Deliverables:** `06_slate.ipynb`, strategy comparison per block with permutation p-values and subsampling intervals.

---

## 10. Step 7 — Robustness and scenarios (week 9)

### 10.1 Robustness checks

- Minimal vs metadata-only vs main vs extended features, both in forecast accuracy and in slate ranking. This is the main check on the snapshot assumption.
- **Main + cluster** vs main (does the archetype add predictive signal?).
- Point model refit on fit + calibration years vs the calibrated model (accuracy only).
- Flexible policy (no spend floor) replayed for S3–S5, reporting realized profit, spend and return on capital spent, to show how much the floor drives the results.
- **Segment cap on** ($\rho_c = 0.4$) vs off, for S4 and S5: cost in realized profit vs gain in diversification.
- Clustering alternatives: the runner-up method or k from §6.2, and stability of the archetypes across origins.
- Primary vs fractional genre (scorecard).
- Tertile vs fixed-dollar tiers.
- Inclusion rules for small budgets and revenues.
- Performance by budget tier and language.

### 10.2 Risk-stance scenarios (also used by the Slate Planner)

One risk weight $w$ blends the central and conservative forecasts: $\tilde R_i = (1-w)\,\hat R^{med}_i + w\,\hat R^{q25}_i$. The central forecast is the calibrated median since Revision 12.

| Scenario | $w$ | $\rho$ | $H_{max}$ |
| --- | --- | --- | --- |
| Aggressive | 0 (S4 forecast) | 0.5 | 3 |
| Balanced | 0.5 | 0.4 | 2 |
| Conservative | 1 (S5 forecast) | 0.3 | 1 |

The stances share the S4 / S5 *forecasts* but use their own caps, so they are not the same slates as S4 and S5. S4 and S5 keep the fixed caps ($\rho = 0.4$, $H_{max} = 3$) as the primary tests in Step 6. All three are replayed in each evaluation block with the Step 6 machinery and metrics, so each scenario the planner offers has its own retrospective evidence.

### 10.3 Sensitivity

$s \in \{0.4, 0.5\}$; budget share 10% / 20% / 30%; with and without the family cap; with and without the segment cap.

**Deliverables:** `07_robustness.ipynb`, robustness and scenario tables.

---

## 11. Step 8 — Decision support system (weeks 10–11)

### 11.1 Planner models: origin-specific, with no look-ahead

A candidate must never be scored by a model that learned from films released after it. `test.csv` is a random split over the same years as `train.csv` (confirmed in Step 1), so its candidates are historical, and none are from 2018 onward. Each candidate is therefore scored by the **latest origin whose calibration period ends before the candidate's release year**. These are the same frozen models (and cluster assignments) as the retrospective evaluation, so the planner needs no new model:

| Planner model (= origin) | Fit | Calibrate | Scores `test.csv` candidates released in |
| --- | --- | --- | --- |
| A (origin 1) | ≤ 2007 | 2008–2009 | 2010–2011 |
| B (origin 2) | ≤ 2009 | 2010–2011 | 2012–2013 |
| C (origin 3) | ≤ 2011 | 2012–2013 | 2014–2015 |
| D (origin 4) | ≤ 2013 | 2014–2015 | 2016–2017 |
| Forward (E) | ≤ 2015 | 2016–2017 | **Only** hypothetical projects entered by hand with a release date in 2018 or later |

- If Step 1 changes the blocks, this table follows them. The candidate counts per block come from the `test.csv` year histogram.
- **Candidates released before 2010 have no valid origin.** They are excluded from the planner and the count is shown on the page.
- **A slate is planned for one block at a time.** All candidates in a slate share a decision period and a model, so a slate never mixes decision times.
- Outcome-based history (track records, `collection_prior_mean_logrev`) for test candidates uses `train.csv` films released ≥ 28 days before the candidate, because test films have no revenue. `is_sequel` and `collection_prior_films` use release dates from both files, as in §5.2.
- **Candidate counts (credible budget, from the Step 1 audit):** 273 (2010–11), 249 (2012–13), 257 (2014–15) and 180 (2016–17). The 2,193 credible-budget candidates released before 2010 are excluded.
- Smearing, conformal quantiles and the $\widehat P(M \ge m)$ residuals all come from the same origin's calibration years. Candidates get their cluster from the same origin's clustering.

### 11.2 App: Streamlit + Plotly, 4 pages

1. **Market scorecard (intelligence):** family × tier heatmap (median multiple, hit rate, P10 multiple, *n*), with a year filter. A **project-archetype** view shows each cluster's name, description, profile and return/downside summary.
2. **Forecast explorer (design):** pick a candidate, or enter a hypothetical project (genre, budget, sequel, month, director's history...). It shows the calibrated median forecast, the 80% conformal interval, $\widehat P(M \ge 2)$ and $\widehat P(M \ge 1/s)$ from the empirical calibration residuals (§7.4), the project's archetype, and a SHAP breakdown. A hypothetical project dated 2018 or later uses the Forward model (E); one dated 2010–2017 uses the origin for its block.
3. **Slate Planner (design → choice), the forward-looking core:**
   - **Candidate pool:** `test.csv` films with a credible budget, released in **one selectable planning block** (2010–11, 2012–13, 2014–15 or 2016–17; default the latest) and scored by that block's origin model. They're treated as *hypothetical pitches*: they're real, already-released films, and no realized outcomes are shown.
   - **Manager inputs:** total budget, risk stance (Aggressive / Balanced / Conservative, or a custom $w$), studio share $s$, genre cap $\rho$, optional **archetype cap** $\rho_c$ (off by default), tentpole cap $H_{max}$, **investment policy** (below), and per-project **lock-in / exclude** switches.
   - **Investment policy.** The retrospective comparison (Step 6) always keeps the 90% spend floor so that strategies are comparable. In the planner, management chooses:

     | Policy | Rule | When to use it |
     | --- | --- | --- |
     | Mandatory | $\sum x_i B_i \ge 0.9\,\text{Budget}$, as in Step 6 | The studio has committed the capital, for example output deals or distribution obligations. The page warns when the slate includes films with negative risk-weighted forecast profit |
     | Flexible | No spend floor. The knapsack maximizes risk-weighted forecast profit, so it leaves out films with a negative contribution and may leave budget unspent | Capital can be held back or used elsewhere |
     | No-go allowed | Flexible, plus hurdles: a film is eligible only if $\widehat P(M_i \ge 1/s) \ge p_{min}$ (default 0.5), and the slate's risk-weighted return on capital spent must be at least $h$ (default 10%). If no slate passes, the recommendation is **"invest nothing this period"**, with the closest-to-passing candidates listed | The committee wants an explicit stop signal |

     Defaults are shown on the page, and $p_{min}$ and $h$ are manager inputs.
   - **Output:** the recommended slate as a table (forecast, interval, $\widehat P(M \ge 1/s)$, archetype, top-3 SHAP drivers per film) and slate totals: spend and unspent budget, **profit proxy and return on capital actually spent, both at the calibrated median forecast**, conservative-bound profit, and genre, tier and archetype mix.
   - **Scenario comparison:** the three risk-stance slates side by side, showing overlapping films, expected vs conservative profit, and concentration.
   - **What-if:** sliders for $s$ and budget re-solve instantly, and a small sensitivity chart shows slate profit as $s$ and budget vary. A "**pick robustness**" score shows the share of 200 subsample re-solves (80% of the pool) that include each film, marking robust vs marginal picks. Adding a hypothetical project from page 2 shows whether it would enter the slate.
4. **Evidence (review):** the retrospective replay from Steps 6–7 for each block and scenario, with profit difference against the baselines, subsampling interval, permutation p-value, ranking metrics and interval coverage. It's labelled as historical evidence for trusting the planner.

The app loads frozen artifacts (origin models, clusterings, Steps 5–7 outputs). The knapsack is re-solved live with PuLP / CBC (well under a second at these pool sizes), but no model is retrained inside the app.

**Deliverables:** `app/` (Streamlit), a worked example of a committee session (inputs → three scenarios → chosen slate).

---

## 12. Deliverables and report outline

| Step | Output |
| --- | --- |
| 1 Preprocessing + EDA | Audit notebook, data dictionary, cleaning log, inclusion summary, EDA figures |
| 2 Feature engineering | Feature pipeline with timing table and look-ahead unit test |
| 3 Segmentation | Family × tier scorecard and tests; cluster model selection, named archetypes, cluster-vs-cell comparison |
| 4 Predictive modeling | Benchmarks, Ridge, LightGBM, smearing, conformal intervals, $\widehat P(M \ge m)$, SHAP |
| 5 Evaluation | Comparison across 4 rolling blocks, by tier and period; coverage; reliability diagram |
| 6 Optimization | Knapsack slate optimizer, retrospective ranking of 5 strategies against an oracle, with permutation and subsampling uncertainty |
| 7 Robustness + scenarios | Feature-set, genre, tier, segmentation and policy alternatives; aggressive / balanced / conservative replay; sensitivity tables |
| 8 DSS | 4-page Streamlit app with the forward Slate Planner; decision-maker and roles description; worked committee example |

**Report chapters:** 1 Introduction, business problem and decision-maker roles · 2 Literature (box office forecasting, market segmentation and clustering, film portfolio risk, knapsack and slate selection) · 3 Data, preprocessing and EDA · 4 Feature engineering · 5 Segmentation · 6 Predictive modeling · 7 Evaluation · 8 Prescriptive analytics: slate optimization and retrospective evidence · 9 Robustness and scenarios · 10 Decision support system: Slate Planner, what-if analysis, worked example · 11 Conclusions, limitations, managerial implications.

---

## 13. Twelve-week schedule

| Week | Step | Work | Deliverable |
| --- | --- | --- | --- |
| 1 | 1 | Audit, train/test comparison, genre spot-check, freeze protocol | Audit and protocol |
| 2 | 1–2 | Cleaning, date cross-check, CPI, EDA; start features | `prepare.py`, EDA figures |
| 3 | 2–3 | Track records, franchise, company, look-ahead test; family × tier scorecard and tests | Feature pipeline, scorecard |
| 4 | 3–4 | Clustering selection on ≤ 2007, per-origin refits, profiles; benchmarks and rolling-origin harness | Archetypes, baseline results |
| 5 | 4 | Ridge, LightGBM, tuning on ≤ 2007 | Main model |
| 6 | 4 | Smearing, conformal, $\widehat P(M \ge m)$, SHAP | Calibrated forecasts |
| 7 | 5 | Rolling evaluation, 4 blocks; segment stability | Forecast results |
| 8 | 6 | Knapsack with spend floor, S0–S5, greedy-fill S1, permutation and subsampling | Slate ranking results |
| 9 | 7 | Robustness, risk-stance scenarios, sensitivity | Robustness and scenario chapter |
| 10 | 8 | `test.csv` preparation and origin mapping, Forward model, app pages 1–3 (Slate Planner, investment policies, scenarios, what-if) | Working planner |
| 11 | 8 | App page 4, worked decision example, report draft | Full DSS and draft report |
| 12 | — | Presentation, revision, reproducibility check | Final submission |

**Cut order if behind:** SHAP individual examples → GMM comparison (keep K-means only) → archetype cap in the planner → fractional-genre check → pick-robustness score → app page 4 (move it to report figures) → custom $w$ (keep the 3 preset stances). Never cut the audit, the rolling evaluation, S0–S5, the K-means segmentation with its profiles, or the Slate Planner with its 3 scenarios.

---

## 14. Technology

| Task | Tools |
| --- | --- |
| Data | pandas, NumPy, `ast` |
| Statistics | SciPy, statsmodels, scikit-posthocs |
| Segmentation | scikit-learn (StandardScaler, PCA, KMeans, GaussianMixture, silhouette_score, adjusted_rand_score), SciPy `linear_sum_assignment` |
| ML | scikit-learn (Ridge, linear), LightGBM |
| Intervals | Hand-coded split conformal (or MAPIE) |
| Explainability | SHAP |
| Optimization | PuLP 2.x + its bundled CBC solver (PuLP ≥ 3 no longer bundles CBC) |
| Visualization and app | Matplotlib / Plotly, Streamlit |
| CPI | BLS CPI-U annual averages (CSV) |

---

## 15. Limitations

- **Population:** films with recorded budget and revenue on TMDB lean toward well-known, mostly English-language wide releases. Flops are under-represented, so multiples and hit rates are likely optimistic. Results apply to this sample, not the whole industry.
- **Feature timing cannot be verified:** TMDB keeps only current values, with no edit history or per-field timestamps, and the Kaggle file is one snapshot from about 2018–19. The timing table (§5.1) is a plausibility judgement, and "stored value = value known at t₀" is an untestable assumption. The minimal-feature range shows its likely size but can't remove it. The prediction point is 4 weeks before release, which is later than a real green-light decision. Values such as budget may have been revised after release. The metadata-only and extended models show how much the results depend on these choices.
- **Track records are partial:** they only see earlier films *within this ~3,000-film sample*, so many people have no history. They understate true star power.
- **Profit proxy:** $s \cdot R - B$ ignores marketing, distribution terms and ancillary revenue. The 2× hit threshold is a rule of thumb, not an accounting break-even.
- **Slate cost uses the stored budget:** every strategy, including the Minimal-model variants that leave budget out of the forecast, uses the TMDB snapshot budget as the project's cost. That budget may have been revised after release, which is the same snapshot caveat applied to the cost side.
- **Segments are descriptive:** clusters depend on the chosen inputs, scaling and k, and on a ~3,000-film sample. They are useful archetypes for planning, not natural categories of the film market. Their stability across origins is reported.
- **The Slate Planner's candidates are not real pitches:** `test.csv` films were made and released. They stand in for a pipeline so the decision process can be shown, and the planner's recommendations have no realized outcome to check. Each candidate is scored only by a model from before its release period, but test films released before 2010 can't be planned for. Trust in them rests on the retrospective evidence (Step 6).
- **The slate step is retrospective ranking:** the pool is films that were actually made and released, not a studio's real pipeline of pitches. Forecasts are made 4 weeks before release, not at green-light, and choosing a film can't change its outcome. The results show ranking value on released films only. They are not evidence that real green-light decisions would improve.
- **Conformal assumptions:** the intervals assume calibration and evaluation years are exchangeable. Market drift can break this, so block-level coverage is reported.
- **The last block is short:** the data ends in August 2017, so the 2016–17 block covers about 1.5 years (164 films, 124 with a credible budget), and its results are the noisiest. The block meets the ≥ 150-film rule (§8) on all films, but its **credible-budget slate pool (124) is below 150**. Decided at the protocol freeze: the block is **kept as is** (not merged, no 3-block fallback), and its slate results are read as the least reliable of the four.
- **Missing credits:** a few major films have no cast or crew in the Kaggle file, so their track records are imputed (`credits_missing`), not observed.
- **Few independent periods:** 4 evaluation blocks. Differences are shown block by block, and pooled confidence intervals are wide. Resampling films doesn't add independent years.
- **Observational:** genre, budget and segment differences are associations, not causal effects. SHAP describes the model, not the market.
- **Genre assignment:** TMDB's first-listed genre is an imperfect "primary" label, so the fractional-genre check is reported alongside.

## 16. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Evaluation blocks too small | Set boundaries in Step 1 for ≥ 150 films per block; fall back to 3 blocks |
| Model barely beats benchmarks | Valid finding. Report it; the slate step then shows whether ranking still helps |
| Thin cells | *n* ≥ 30 rule, tier fallback, greyed-out cells |
| Clusters unstable or hard to interpret | Stability (median ARI ≥ 0.7) and minimum-size rules; warm-started per-origin refits (Revision 9); fall back to a smaller k or to genre × tier only |
| Leakage in track records, encodings or clusters | Strict release-date ordering, all fitting (including scaler, PCA and clustering) inside each origin's fit years, a unit test that no feature uses a later film |
| Kaggle data access | Download manually with a Kaggle account (competition rules must be accepted) |
| Two-digit years put 1900s films into the evaluation blocks | IMDb-id and plausibility cross-check, with manual confirmation (§4.4) |
| Cautious strategies win by under-spending | 90% spend floor for all strategies, and return on capital spent reported |
| Planner scores candidates with a model that learned from later films | Origin-specific planner models; one block per slate; pre-2010 candidates excluded |
| Mandatory floor forces unprofitable films into a slate | Flexible and No-go policies in the planner, plus a warning on negative-contribution picks |

## 17. Change log

This table supersedes the earlier per-round tables. Cast and crew **size** counts appear **only** in the Extended sensitivity model. Rows before Revision 7 refer to the old phase names; they map to the new steps as follows: P0 + P1 → Step 1 (§4) and Step 3 scorecard (§6.1); old §4 genre/tiers → §6.1; old §5 features → Step 2 (§5); P2 → Step 4 (§7); P3 → Step 5 (§8); P4 → Step 6 (§9) and scenarios → §10.2; P5 → Step 7 (§10); P6 → Step 8 (§11).

| Source of the change | Change | Where (old naming before Rev. 7) |
| --- | --- | --- |
| First review | No prescriptive step: added a knapsack slate step, later framed as retrospective ranking | §P4 |
| First review | Thin main feature set: the main model now has director and top-3 cast track records (≥ 28 days earlier), runtime and the major-studio flag. Cast and crew **size counts are not in the main model** (Extended only, because TMDB credit lists grow with popularity) | §5.1–5.3 |
| First review | The sequel / collection flag is a core feature, coded as a sequel only (an earlier collection film exists) to avoid tagging a first film as a franchise | §5.2 |
| First review | Test window and backtest merged into one rolling evaluation of 4 blocks, reused by the slate step | §P3 |
| Revision 2 | Prediction point t₀ = 4 weeks before release, with a feature-by-feature timing table | §5.1 |
| Revision 2 | Explicit fit / calibrate / evaluate years per origin; Mondrian conformal by budget tier | §P2–P3 |
| Revision 2 | Slate step reframed as retrospective ranking, with explicit "shows / does not show" statements | §P4 |
| Revision 3 | TMDB is a single snapshot with no edit history, so feature timing is an unverifiable assumption. Added the Minimal feature set, and headline results are a minimal-to-main range | §5.1, §5.3, §10 |
| Revision 3 | Oracle-captured made secondary. Primary metrics are budget-scaled profit differences, precision@k, NDCG@k, Spearman and per-block permutation and bootstrap tests (bootstrap later replaced by subsampling, Revision 5) | §P4 |
| Revision 4 | Minimal + budget keeps all films (imputed budget + `budget_missing`). Every model is scored on the same films, plus a supplementary credible-budget table | §5.3 |
| Revision 4 | The ≥ 28-day cut-off also applies to `is_sequel` and all collection history | §5.1–5.2 |
| Revision 4 | S5 back-transforms as $\exp(\hat y + q_{0.25}) - 1$ without smearing; S3 and S4 use smearing | §P2, §P4 |
| Revision 4 | Spot-check procedure, switch threshold and the full 20-genre fallback order fixed in advance | §4 |
| Revision 4 | Tuning CV starts validating at 2003, with minimum fold sizes of 500 fit / 100 validation films, confirmed in P0 | §P2 |
| Revision 5 | Knapsack spend floor ≥ 90% of Budget for all strategies, with return on capital spent reported | §P4 |
| Revision 5 | S1 defined as random-order greedy fill with redraw below the floor. The permutation test uses the same knapsack, constraints and floor, cross-checked against the S1 draws | §P4 |
| Revision 5 | Two-digit-year cross-check (IMDb id < 100000, plausibility flags, manual confirmation) | §3 |
| Revision 5 | Major-studio flag fixed at the top 10 companies. Bootstrap replaced by 80% subsampling without replacement. Limitation added: slate cost uses the stored budget | §5, §P4, §10 |
| Revision 5 | DSS framing: decision-maker and roles section (machine vs human, why semi-structured). Forward-looking **Slate Planner** on `test.csv`. Aggressive / balanced / conservative scenarios via risk weight $w$, replayed retrospectively. What-if and pick robustness. App grows to 4 pages; schedule updated | §1, §P4, §P6, §7, §8 |
| Revision 6 | Planner look-ahead removed: each `test.csv` candidate is scored by the latest P3 origin whose calibration ends before its release year. One block per slate; pre-2010 candidates excluded; the Forward model is only for hand-entered 2018+ projects | §P6 |
| Revision 6 | $\widehat P(M \ge m)$ estimated from tier-specific empirical calibration residuals, not from the interval. Checked with Brier score and a reliability diagram | §P2, §P3, §P6 |
| Revision 6 | Planner investment policies: Mandatory (90% floor), Flexible (no floor), No-go allowed (hurdles $p_{min}$, $h$; can recommend investing nothing). The retrospective step keeps the 90% floor, and a Flexible replay is added as a robustness check | §P4–P6 |
| Revision 6 | Minor: data source is Kaggle only (not Hugging Face); CPI-U described as a common-dollar adjustment; genre families described as managerial categories; the profit proxy is labelled as not accounting profit; expected profit and return on capital spent reported in the planner; metrics by budget tier and period; train/test overlap and coverage audit; optional CatBoost/XGBoost | §2–5, §P0, §P2–P3, §P6 |
| Revision 7 | Restructured into the 8-step course flow (preprocessing + EDA → feature engineering → segmentation → predictive modeling → evaluation → optimization → robustness + scenarios → DSS). Methodological content unchanged; an explicit EDA subsection added | §3–§11 (new) |
| Revision 7 | **Clustering added** (§6.2): K-means and GMM on pre-release features only (never revenue), k and method chosen on ≤ 2007 by silhouette / BIC plus bootstrap ARI stability and minimum size, refit per origin on fit years, profiled and named as project archetypes, compared with genre × tier. Optional uses: archetype cap $\rho_c$ in the planner, "Main + cluster" sensitivity model, archetype view in the app | §5.3, §6.2, §9.1, §10, §11 |
| Revision 7 | Schedule re-sequenced to the 8 steps (clustering in weeks 3–4); robustness, risks, limitations, deliverables and report chapters updated for segmentation; fixed a broken $\rho$ symbol and the step order in the conformal procedure | §12–§16 |
| Revision 8 | Audit-driven fixes: exact row counts; pre-1990 films kept as a history source only; data ends August 2017 (short last block, added to limitations); train/test random split confirmed (KS p = 0.91) | §2, §4.1, §15 |
| Revision 8 | `is_sequel` and `collection_prior_films` use release dates from both files (182 → 306 sequels in `train.csv`); outcome-based history stays `train.csv`-only, in modeling and in the planner | §5.2, §11.1 |
| Revision 8 | Company names normalised with a fixed alias map before the top-10 major-studio flag | §5.2 |
| Revision 8 | `credits_missing` flag for films with no cast and no crew; their track records are imputed, not coded `no_history`; also a clustering input | §4.4, §5.2, §6.2, §15 |
| Revision 8 | Films with no genre go to Other; Other shown as one pooled row outside the family × tier cells | §6.1 |
| Revision 8 | Clustering choice made comparable across methods: k chosen within each method, then K-means vs GMM by bootstrap ARI and hard-assignment silhouette | §6.2 |
| Revision 8 | Unknown-budget films: historical benchmark uses a family median; hit precision and recall on credible-budget films only | §7.1, §8 |
| Revision 8 | Risk stances relabelled "S4 / S5 forecast" (own caps, reported separately from S4 and S5); planner candidate counts per block; PuLP 2.x pinned for CBC | §10.2, §11.1, §14 |
| Revision 9 | Per-origin clustering refits are **warm-started** from the previous origin's archetypes (origin A from scratch); Hungarian matching kept as a check; size rule and ARI vs previous origin checked at every origin; plain-refit SSE reported as a diagnostic. Decided after Step 3 found a near-tie between K-means optima at origin D (plain refit: 3.3% cluster; warm start: SSE +0.5%, smallest cluster 13%). Uses fit-year films only, so no new leakage | §6.2, §16 |
| Revision 10 | Notebooks reorganised into an 8-stage pipeline following Karpathy's *Recipe for Training Neural Networks* (01 audit, 02 prepare, 03 explore, 04 segments, **05 baselines** (new: evaluation skeleton, input-independent baseline, shuffled-target leak trap, overfit-a-tiny-batch check), 06 models (adds a capacity curve), 07 evaluation, **08 squeeze** (new, post-hoc)); `run_pipeline.py` runs tests and stages in order with hand-over assertions. Time-context features built with the ≥ 28-day rule (§5.1); the lean set of 3 forms the sensitivity feature set `main_time`. Post-hoc experiments (`main_time`, time-decay weights, Ridge + LightGBM average) are decided on the tuning folds with a pre-registered rule and never change the main model | §5.2–5.3, §7, deliverables of §4–§8 |
| Revision 11 | Genre switch rule amended: switch to the priority order only if it agrees with Wikipedia better than the first-listed rule on the same 30 films. Decided after the spot-check (first-listed 10/30 disagree, priority order 11/30), which the original rule would have switched to a worse-fitting rule. The spot-check never uses revenue or budget, so the change cannot favour any result. Outcome: first-listed rule kept | §6.1 |
| Revision 12 | Slate, planner and app use the **calibrated median forecast** $\exp(\hat y + q_{0.50}) - 1$ (median calibration residual of the film's tier) instead of the Duan-smeared mean for S3, S4 and the risk stances. Decided after Step 5: the smeared mean overstated block revenue 1.4–3× (LightGBM Σ actual / Σ forecast 0.34–0.73) and often exceeded the 80% interval. The plain $e^{\hat y}$ was rejected because the model under-forecasts the credible-budget tiers (median residual +0.4 to +0.55), which put it below the 75% lower bound for some films. Step 5 evaluation is unchanged and still reports the smeared mean | §7.3, §9.2, §10.2, §11.2 |

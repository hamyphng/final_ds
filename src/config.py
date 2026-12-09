"""Frozen protocol (final_plan.md, Revision 12). Confirmed in Step 1 (01_data_audit), then not changed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EXTERNAL = ROOT / "data" / "external"
MANUAL = ROOT / "data" / "manual"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "figures"

RANDOM_STATE = 42

# ---- Step 1: preprocessing (§4) --------------------------------------------
BASE_CPI_YEAR = 2017
YEAR_WINDOW = (1990, 2017)          # study window; earlier films = history source only
TWO_DIGIT_PIVOT = 17                # yy > 17 -> 19yy, else 20yy (then cross-checked)
IMDB_OLD_ID_FLAG = 100_000          # parsed 2000-2017 with imdb id below this -> manual check
TINY_MONEY = 10_000                 # budgets / revenues below this are reviewed

# ---- Step 2: features (§5) ---------------------------------------------------
HISTORY_GAP_DAYS = 28               # history features use films released >= 28 days earlier
MAJOR_STUDIO_TOP_N = 10
TOP_BILLED_CAST = 3
# Time-context features (proposal, not yet in the plan): rolling market / genre history
MARKET_LOOKBACK_DAYS = 3 * 365      # "recent market" = films released 3 years to 28 days before
MARKET_SHRINK_N = 20                # genre-family rates shrunk toward the market with this pseudo-count
COMPETITION_DAYS = 14               # release crowding: films released within +/- 14 days
BIG_BUDGET_2017 = 100e6             # "tentpole" competitor: credible budget >= $100M (2017 $)

# ---- Step 3: segmentation (§6) -----------------------------------------------
HIT_MULTIPLE = 2.0
MIN_CELL_N = 30
CLUSTER_K_RANGE = range(3, 11)
CLUSTER_SELECTION_END = 2007        # k and method chosen on films <= 2007, then frozen
CLUSTER_PCA_VARIANCE = 0.90
CLUSTER_KMEANS_RESTARTS = 20
CLUSTER_BOOTSTRAPS = 50
CLUSTER_MIN_ARI = 0.7
CLUSTER_MIN_SHARE = 0.05
CLUSTER_WARM_START = True            # Revision 9: origins after A start from the previous origin's archetypes

# ---- Step 4: modeling (§7) ---------------------------------------------------
TUNING_FOLDS = [(2002, (2003, 2004)), (2004, (2005, 2006)), (2006, (2007, 2007))]
MIN_FOLD_FIT, MIN_FOLD_VAL = 500, 100
INTERVAL_LEVEL = 0.80               # two-sided: q_0.10, q_0.90
LOWER_BOUND_Q = 0.25                # S5 conservative bound
MIN_CONFORMAL_TIER_N = 30

# ---- Step 5: rolling origins (§8); also the planner models A-D (§11.1) -------
ORIGINS = [
    {"origin": 1, "planner": "A", "fit_end": 2007, "calib": (2008, 2009), "eval": (2010, 2011)},
    {"origin": 2, "planner": "B", "fit_end": 2009, "calib": (2010, 2011), "eval": (2012, 2013)},
    {"origin": 3, "planner": "C", "fit_end": 2011, "calib": (2012, 2013), "eval": (2014, 2015)},
    {"origin": 4, "planner": "D", "fit_end": 2013, "calib": (2014, 2015), "eval": (2016, 2017)},
]
FORWARD_MODEL = {"planner": "E", "fit_end": 2015, "calib": (2016, 2017), "scores": "hand-entered 2018+ projects"}
MIN_BLOCK_N = 150

# ---- Step 6: slate optimisation (§9) -----------------------------------------
STUDIO_SHARE = 0.5
BUDGET_SHARE = 0.20
SPEND_FLOOR = 0.90
GENRE_CAP = 0.4                     # rho
TENTPOLE_CAP = 3                    # H_max
SEGMENT_CAP = None                  # rho_c: off in the main comparison
N_PERMUTATIONS = 1_000
N_RANDOM_DRAWS = 1_000              # S1 greedy fill
N_SUBSAMPLES = 1_000
SUBSAMPLE_FRACTION = 0.80

# ---- Step 7: robustness and scenarios (§10) ----------------------------------
RISK_STANCES = {                    # w blends mean (S4) and q25 (S5) forecasts
    "aggressive":   {"w": 0.0, "rho": 0.5, "h_max": 3},
    "balanced":     {"w": 0.5, "rho": 0.4, "h_max": 2},
    "conservative": {"w": 1.0, "rho": 0.3, "h_max": 1},
}
STUDIO_SHARE_SENSITIVITY = (0.4, 0.5)
BUDGET_SHARE_SENSITIVITY = (0.10, 0.20, 0.30)
SEGMENT_CAP_ROBUSTNESS = 0.4

# ---- Step 8: Slate Planner (§11) ---------------------------------------------
INVESTMENT_POLICIES = ("mandatory", "flexible", "no_go_allowed")
NO_GO_P_MIN = 0.5                   # eligible if P(M >= 1/s) >= p_min
NO_GO_HURDLE = 0.10                 # slate risk-weighted return on capital spent >= h
PICK_ROBUSTNESS_RESOLVES = 200

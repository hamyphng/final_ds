"""Run the whole pipeline end to end: unit tests, then notebooks 01-08 in order, stopping at the first failure.

    python run_pipeline.py              # tests + all notebooks
    python run_pipeline.py --from 05    # resume from a stage (earlier outputs must exist)
    python run_pipeline.py --only 03    # one stage
    python run_pipeline.py --skip-tests

Each notebook is executed in place, so its saved outputs always match the code. Every notebook ends with
hand-over checks (assertions); a failing check stops the run before bad data reaches the next stage.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"
STAGES = [
    ("01", "01_data_audit", "Recipe 1 · become one with the data: audit and protocol"),
    ("02", "02_data_prepare", "Recipe 1 · cleaning, 2017 dollars, features"),
    ("03", "03_data_explore", "Recipe 1 · exploratory analysis and time context"),
    ("04", "04_segments", "Recipe 1 · genre x budget scorecard and archetypes"),
    ("05", "05_baselines", "Recipe 2 · evaluation skeleton, dumb baselines, sanity traps"),
    ("06", "06_models", "Recipe 3-5 · overfit, regularize, tune, calibrate"),
    ("07", "07_evaluation", "evaluation on unseen years"),
    ("08", "08_squeeze", "Recipe 6 · squeeze out the juice (experiments)"),
]


def run(cmd: list[str], cwd: Path) -> None:
    env = os.environ | {v: "2" for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default="01", help="first stage to run (01-08)")
    ap.add_argument("--only", help="run a single stage (01-08)")
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()

    if not args.skip_tests:
        print("== unit tests")
        run([sys.executable, "-m", "pytest", "-q", "tests"], ROOT)

    stages = [s for s in STAGES if (s[0] == args.only if args.only else s[0] >= args.start)]
    for num, name, what in stages:
        print(f"== {name}: {what}", flush=True)
        t0 = time.time()
        run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
             "--ExecutePreprocessor.timeout=-1", f"{name}.ipynb"], NOTEBOOKS)
        print(f"   done in {time.time() - t0:.0f}s", flush=True)
    print("pipeline finished")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"pipeline stopped: {' '.join(map(str, e.cmd[-1:]))} failed (exit {e.returncode})")

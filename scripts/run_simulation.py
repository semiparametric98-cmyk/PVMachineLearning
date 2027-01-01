"""Run the simulation study (7 conditions x 6 training sizes x 10 replicates).

    python scripts/run_simulation.py --smoke
    python scripts/run_simulation.py --output outputs/results
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybrid_pv.simulation import CONDITIONS, N_REPLICATES, TRAINING_DAYS, run_replicate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="outputs/results", help="output folder")
    parser.add_argument("--workers", type=int, default=-1, help="parallel processes (-1: all)")
    parser.add_argument("--smoke", action="store_true",
                        help="two conditions, 3 and 6 days, one replicate; compare with the archive")
    args = parser.parse_args()
    start = time.time()

    conditions = [2, 4] if args.smoke else list(CONDITIONS)
    replicates = [0] if args.smoke else range(N_REPLICATES)
    sizes = (3, 6) if args.smoke else TRAINING_DAYS
    runs = pd.concat(Parallel(n_jobs=args.workers, verbose=0 if args.smoke else 5)(
        delayed(run_replicate)(r, c, sizes) for r in replicates for c in conditions))
    keys = ["condition", "training_days", "replicate"]
    runs = runs.sort_values(keys).reset_index(drop=True)
    print(f"{len(runs)} rows in {time.time() - start:.0f} s")

    archive = pd.read_csv(ROOT / "results" / "simulation_runs.csv")
    old = runs[keys].merge(archive, on=keys)
    print("Largest absolute difference from the archived RMSE (W):")
    print((runs - old).drop(columns=keys).abs().max().round(4).to_string())

    if not args.smoke:
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        runs.to_csv(out / "simulation_runs.csv", index=False)


if __name__ == "__main__":
    main()

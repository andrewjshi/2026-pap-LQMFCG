"""Run the validation suite and the two trading examples.

    python run_all.py            # everything, a few minutes
    python run_all.py --quick    # coarse grids and no Monte Carlo
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["tests/run_checks.py", "tests/check_figure2.py", "exp1/run.py", "exp2/run.py"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    status = 0
    for script in STEPS:
        command = [sys.executable, str(HERE / script)]
        if args.quick and script in {"tests/run_checks.py", "exp1/run.py"}:
            command.append("--quick")
        start = time.time()
        completed = subprocess.run(command, cwd=HERE, capture_output=True, text=True)
        outcome = "ok" if completed.returncode == 0 else "FAILED"
        print(f"{outcome:6s} {script}  ({time.time() - start:.0f}s)")
        if completed.returncode != 0:
            print(completed.stdout[-2000:])
            print(completed.stderr[-2000:])
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())

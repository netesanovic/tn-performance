"""Runs the result checks, every CPU figure script and the e8 counter analysis; stops at the first failure.

    python scripts/plot_all.py                       newest job of every experiment
    python scripts/plot_all.py --job e1=1635708      passed on to every script

check_results.py runs first; its errors are reported but do not stop the figures (flags never do).
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURE_SCRIPTS = ["plot_roofline_cpu.py", "plot_rank.py", "plot_cubic.py", "plot_ttgt_phases.py",
                  "plot_transpose_simd.py", "plot_strong.py", "plot_weak.py", "plot_numa.py", "plot_packing.py",
                  "plot_tt_chain.py", "table_ceilings.py", "e8_counters.py"]


def run(script, args):
    return subprocess.run([sys.executable, str(HERE / script), *args], check=False).returncode


def main():
    args = sys.argv[1:]
    if "-h" in args or "--help" in args:
        print(__doc__)
        return
    if run("check_results.py", args) != 0:
        print("check_results.py found errors (see above); figures are made anyway, check before using them")
    for script in FIGURE_SCRIPTS:
        if run(script, args) != 0:
            raise SystemExit(f"{script} failed")


if __name__ == "__main__":
    main()

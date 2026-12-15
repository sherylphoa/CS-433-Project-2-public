"""Regenerate the experiment outputs used by the report.

Usage (from the repo root):   python run.py
Everyone adds their finished experiment scripts to STEPS.
"""
import subprocess
import sys

STEPS = [
    "experiments/explore_data.py",
    "experiments/compare_models.py",
    "experiments/baselines.py",
    "experiments/habitat_threshold.py",
    "experiments/phylogeny.py",
    "experiments/trait_importance.py",
    "experiments/forward_selection.py",
    "experiments/stability_summary.py",
    "experiments/make_report_numbers.py",
]


def main(steps=STEPS):
    for script in steps:
        print(f"== running {script}", flush=True)
        subprocess.run([sys.executable, "-X", "utf8", script], check=True)


if __name__ == "__main__":
    main()

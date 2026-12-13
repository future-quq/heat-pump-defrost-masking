"""Run the original stages in a new workspace. Never train in the release tree."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

from verify_release import ROOT, inventory, verify

STAGES = (
    ("src/data/download_and_audit.py", "src/data/extract_events.py",
     "src/baselines/physical_baselines.py", "experiments/plot_sprint1_figs.py",
     "experiments/check_sensitivity.py"),
    ("src/physics/mechanism_audit.py", "experiments/run_sprint2_models.py --cnn --train",
     "experiments/sprint2_strict_history.py", "experiments/plot_sprint2_figs.py",
     "experiments/sprint2_report.py"),
    ("experiments/run_sprint3_analysis.py", "experiments/sprint3_report.py",
     "experiments/plot_sprint3_figs.py", "figures_code/export_cases.py",
     "figures_code/plot_schematic.py", "figures_code/plot_ijr_figs.py",
     "experiments/verify_sprint3.py --seal"),
)


def prepare(work):
    work = work.resolve()
    if work.is_relative_to(ROOT) or work.exists():
        raise ValueError("Choose a new directory outside this repository")
    work.mkdir(parents=True, exist_ok=False)
    for folder in ["data/processed", "results/figures", "cache"]:
        (work / folder).mkdir(parents=True)
    for name in inventory(ROOT / "SHA256SUMS_RELEASE"):
        if name == "data/raw_manifest.csv" or (name.endswith(".py") and
                name.startswith(("src/", "experiments/", "figures_code/", "tests/test_sprint"))):
            target = work / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT / name, target)


def seal_second(work):
    paths = [work / "SHA256SUMS", work / "results/mechanism_audit.csv",
             *work.glob("results/sprint2_*"), *work.glob("results/figures/Fig[345]_*")]
    with (work / "SHA256SUMS_SPRINT2").open("x", encoding="utf8", newline="\n") as out:
        for p in sorted(paths):
            with p.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            print(digest, p.relative_to(work).as_posix(), sep="  ", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, help="New local directory for results and caches")
    parser.add_argument("--plan", action="store_true", help="List commands without creating files")
    parser.add_argument("--through", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    verify()
    if not args.plan:
        if not args.work_dir:
            parser.error("Supply --work-dir or use --plan")
        work = args.work_dir.expanduser().resolve()
        prepare(work)
        env = dict(os.environ, HP_DATA_DIR=str(work / "cache"),
                   HP_S3_CACHE=str(work / "cache/sprint3"), PYTHONUTF8="1",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(work))

    def run(command):
        print("python", command, flush=True)
        if not args.plan:
            subprocess.run([sys.executable, "-u", *command.split()], check=True, cwd=work, env=env)

    for stage, commands in enumerate(STAGES[:args.through], 1):
        for command in commands:
            run(command)
        if stage == 2:
            print("Seal local stage 2 outputs")
            if not args.plan:
                seal_second(work)
    tests = ["tests/" + next((ROOT / "tests").glob(f"test_sprint{i}_*.py")).name
             for i in range(1, args.through + 1)]
    run("-m pytest -q " + " ".join(tests))


if __name__ == "__main__":
    main()

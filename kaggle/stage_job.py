"""Package one already-registered campaign session for a private Kaggle submission."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from shutil import copy2

from rankfrag.design import TAG, check_freeze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--week", required=True, type=int, choices=(1, 2))
    parser.add_argument("--job", required=True, type=int)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--runtime-dataset", required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    check_freeze()
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))["weekly_schedule"]
    if not 0 < args.job <= len(schedule[args.week - 1]):
        parser.error("Choose a planned job number from that quota window.")
    job = schedule[args.week - 1][args.job - 1]
    name = f"rankfrag-core-w{args.week}-{args.job:02}"
    source = args.out / "dataset"
    source.mkdir(parents=True, exist_ok=False)
    dataset = f"{args.owner}/{name}-source"
    (source / "rankfrag-job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    (source / "dataset-metadata.json").write_text(
        json.dumps({"id": dataset, "title": name + " source", "licenses": [{"name": "MIT"}]}),
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "bundle", "create", str(source / "rankfrag.bundle"), "main", f"refs/tags/{TAG}"],
        check=True,
    )
    if args.resume:
        copy2(args.resume, source / "rankfrag-previous.zip")
    subprocess.run(
        [
            sys.executable,
            "kaggle/stage_core_notebook.py",
            "--slug",
            name,
            "--source-dataset",
            dataset,
            "--runtime-dataset",
            args.runtime_dataset,
            "--out",
            str(args.out / "notebook"),
        ],
        check=True,
    )
    print(f"Prepared {name} for {job['model']} {job['benchmark']} {', '.join(job['templates'])}.")


if __name__ == "__main__":
    main()

import csv
import hashlib
import json
import subprocess
from pathlib import Path

PLAN = Path("prereg/frozen_plan.json")
MANIFEST = Path("configs/manifest.csv")
TAG = "prereg-v1"
FROZEN_PATHS = (
    "prereg/PREREGISTRATION.md",
    str(PLAN),
    str(MANIFEST),
    "configs/models.yaml",
    "configs/grid.yaml",
    "configs/artifacts.json",
    "data/subsets",
    "src/rankfrag",
    "scripts/run_cells.py",
    "scripts/run_campaign_shard.py",
    "scripts/run_analysis.py",
    "requirements.lock",
)


def file_sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_freeze():
    """Require the frozen design and source to match the registration tag."""
    try:
        subprocess.run(
            ["git", "rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"],
            check=True,
            capture_output=True,
        )
        changed = subprocess.check_output(
            ["git", "diff", "--name-only", TAG, "--", *FROZEN_PATHS], text=True
        ).strip()
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "--", *FROZEN_PATHS],
            text=True,
        ).strip()
    except subprocess.CalledProcessError as error:
        raise RuntimeError("Core execution requires the prereg-v1 Git tag.") from error
    if changed or untracked:
        raise RuntimeError(f"Frozen inputs differ from registration: {changed} {untracked}")
    plan = json.loads(PLAN.read_text("utf-8"))
    with MANIFEST.open(newline="", encoding="utf-8") as rows:
        manifest = list(csv.DictReader(rows))
    if not manifest or plan["manifest_sha256"] != file_sha256(MANIFEST):
        raise RuntimeError("Frozen manifest is empty or its hash differs.")
    return plan, manifest


def read_subset(benchmark, partition, *, expected_hash=None, prefix=None):
    path = Path(f"data/subsets/{benchmark}_{partition}.json")
    if expected_hash is not None and file_sha256(path) != expected_hash:
        raise ValueError(f"Unexpected subset hash for {path}")
    record = json.loads(path.read_text("utf-8"))
    ids = record["item_ids"]
    if record["partition"] != partition or len(ids) != len(set(ids)):
        raise ValueError(f"Invalid subset: {path}")
    if prefix is not None and not 0 < prefix <= len(ids):
        raise ValueError(f"Invalid subset size for {path}: {prefix}")
    return ids[:prefix]

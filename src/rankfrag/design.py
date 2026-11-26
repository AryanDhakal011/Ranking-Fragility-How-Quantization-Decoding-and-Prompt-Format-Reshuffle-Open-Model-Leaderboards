import csv
import hashlib
import json
import subprocess
from pathlib import Path

import yaml

from .publication import check_publication, matches_publication_append

PLAN = Path("prereg/frozen_plan.json")
MANIFEST = Path("configs/manifest.csv")
TAG = "prereg-v1"
FROZEN_PATHS = (
    "prereg/PREREGISTRATION.md",
    str(PLAN),
    str(MANIFEST),
    "configs/models.yaml",
    "configs/grid.yaml",
    "configs/run_settings.yaml",
    "configs/artifacts.json",
    "data/subsets",
    "src/rankfrag",
    "scripts/run_cells.py",
    "scripts/run_campaign_shard.py",
    "scripts/monitor_campaign.py",
    "scripts/sync_campaign.py",
    "scripts/run_analysis.py",
    "scripts/build_ggufs.py",
    "scripts/simulate_inference.py",
    "scripts/simulate_decisiveness.py",
    "scripts/simulate_scoring_v11.py",
    "scripts/simulate_variance_v11.py",
    "scripts/simulate_reversal_v11.py",
    "scripts/simulate_prediction_v11.py",
    "scripts/simulate_bca_v12.py",
    "scripts/stage_registration_v13.py",
    "scripts/record_publication.py",
    "scripts/check_estimand_bias_v13.py",
    "scripts/check_interval_coverage_v13.py",
    "scripts/check_synthetic_coverage_v14.py",
    "scripts/crosscheck_headline.py",
    "scripts/export_release.py",
    "scripts/make_paper_assets.py",
    "scripts/plot_estimates.py",
    "scripts/audit_calibration_v12.py",
    "scripts/validate_grammar.py",
    "requirements.lock",
    "requirements-conversion.lock",
    "kaggle/build_llama.sh",
    "kaggle/notebook_pilot_v13.ipynb",
    "kaggle/core_worker.py",
    "kaggle/stage_job.py",
    "kaggle/stage_runtime_cache.py",
    "kaggle/stage_core_notebook.py",
    "kaggle/restore_cuda_runtime.py",
)


def file_sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_freeze():
    """Require the frozen design and source to match the registration tag."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
        changed = subprocess.check_output(
            ["git", "diff", "--name-only", TAG, "--", *FROZEN_PATHS], text=True
        ).strip()
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "--", *FROZEN_PATHS],
            text=True,
        ).strip()
    except subprocess.CalledProcessError as error:
        raise RuntimeError("Core execution requires the prereg-v1 Git tag.") from error
    preregistration = "prereg/PREREGISTRATION.md"
    if changed.splitlines() == [preregistration] and matches_publication_append(TAG, preregistration):
        changed = ""
    if changed or untracked:
        raise RuntimeError(f"Frozen inputs differ from registration: {changed} {untracked}")
    plan = json.loads(PLAN.read_text("utf-8"))
    with MANIFEST.open(newline="", encoding="utf-8") as rows:
        manifest = list(csv.DictReader(rows))
    if not manifest or plan["manifest_sha256"] != file_sha256(MANIFEST):
        raise RuntimeError("Frozen manifest is empty or its hash differs.")
    if plan.get("decisiveness_interval") != 0.95:
        raise RuntimeError("The main design uses 95% decisiveness intervals.")
    if plan.get("study_mode") not in {"estimation", "confirmatory"} or not plan.get(
        "primary_rank_estimands"
    ):
        raise RuntimeError("The preregistration must declare its study mode and primary estimands.")
    settings = yaml.safe_load(Path("configs/run_settings.yaml").read_text(encoding="utf-8"))
    if (
        settings["backend"] != "cuda"
        or type(settings["slots"]) is not int
        or settings["slots"] != 1
        or not settings["gpu_name"]
        or settings["stop_rule"] not in {"none", "guarded_blank_line"}
        or not isinstance(settings["mc_generation_cap"], int)
        or settings["mc_generation_cap"] < 1
        or (settings["stop_rule"] == "none" and settings["mc_generation_cap"] <= 32)
        or any(plan.get(field) != settings[field] for field in settings if field != "backend")
    ):
        raise RuntimeError("Frozen plan and calibrated run settings must be complete and match.")
    check_publication(commit, TAG)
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

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZipFile

from rankfrag.design import check_freeze, file_sha256


def restore(path, raw, model):
    with ZipFile(path) as archive:
        for entry in archive.infolist():
            name = Path(entry.filename)
            if entry.is_dir():
                continue
            if (
                name.is_absolute()
                or ".." in name.parts
                or not name.is_relative_to(Path(model))
                or (
                    name.suffix not in {".jsonl", ".log"} and not name.name.endswith(".replay.json")
                )
            ):
                raise ValueError(f"Unexpected resume archive member {entry.filename}")
            dest = raw / name
            if dest.exists():
                raise ValueError(f"Resume would overwrite an existing shard: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, dest.open("xb") as out:
                shutil.copyfileobj(source, out)


def main():
    parser = argparse.ArgumentParser(
        description="Execute a registered Kaggle session for one model."
    )
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--llama", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    plan, manifest = check_freeze()
    spec = json.loads(args.job.read_text(encoding="utf-8"))
    model = spec["model"]
    benchmark = spec["benchmark"]
    templates = spec["templates"]
    available = {
        cell["template"]
        for cell in manifest
        if (cell["model"], cell["benchmark"]) == (model, benchmark)
    }
    if not templates or len(set(templates)) != len(templates) or set(templates) - available:
        parser.error("The job must select unique, registered blocks for one model and benchmark.")
    checkpoints = {
        cell["quant"]: cell["gguf_sha256"] for cell in manifest if cell["model"] == model
    }
    minutes = float(spec["max_minutes"])
    if not checkpoints or not 0 < minutes:
        parser.error("Use a registered model and a positive session run time.")
    session_id = str(uuid4())
    raw = Path("results/raw")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.resume is not None:
        restore(args.resume, raw, model)
        subprocess.run([sys.executable, "scripts/monitor_campaign.py"], check=True)
    with TemporaryDirectory(prefix="rankfrag-weights-") as work:
        # Weights are regenerated from pinned sources and validated before any generation.
        subprocess.run(
            [
                sys.executable,
                "scripts/build_ggufs.py",
                "--model",
                model,
                "--llama",
                str(args.llama),
                "--server",
                str(args.engine / "llama-server"),
                "--quantize",
                str(args.engine / "llama-quantize"),
                "--storage",
                work,
                "--quants",
                "Q8_0",
                "Q4_K_M",
                "Q3_K_M",
                "--backend",
                "cuda",
            ],
            check=True,
        )
        artifacts = Path(work) / "ggufs"
        for quant, digest in checkpoints.items():
            if file_sha256(artifacts / model / f"{quant}.gguf") != digest:
                raise ValueError(f"Regenerated GGUF differs from preregistration: {model} {quant}")
        base = args.output / model.replace("/", "--")
        try:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/run_campaign_shard.py",
                    "--model",
                    model,
                    "--benchmark",
                    benchmark,
                    "--templates",
                    *templates,
                    "--artifacts",
                    str(artifacts),
                    "--server",
                    str(args.engine / "llama-server"),
                    "--session-id",
                    session_id,
                    "--max-minutes",
                    str(minutes),
                ],
                check=True,
            )
        finally:
            if (raw / model).exists():
                shutil.make_archive(str(base), "zip", raw, model)
                integrity = subprocess.run(
                    [sys.executable, "scripts/monitor_campaign.py"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                replay_counts = dict.fromkeys(plan["replay_min_agreement"], 0)
                sample_size = 0
                for report in (raw / model).rglob("*.replay.json"):
                    replay = json.loads(report.read_text(encoding="utf-8"))
                    if replay["session_id"] != session_id:
                        continue
                    source = report.with_suffix("").with_suffix(".jsonl")
                    if file_sha256(source) != replay["source_sha256"]:
                        raise ValueError(f"Replay report is out of sync: {report}")
                    sample_size += len(replay["item_ids"])
                    for method in replay_counts:
                        replay_counts[method] += replay["matching_predictions"][method]
                agreement = (
                    {method: count / sample_size for method, count in replay_counts.items()}
                    if sample_size
                    else {}
                )
                (args.output / f"{base.name}-operations.json").write_text(
                    json.dumps(
                        {
                            "session_id": session_id,
                            "model": model,
                            "audit_exit_code": integrity.returncode,
                            "replay_items": sample_size,
                            "replay_agreement": agreement,
                            "below_calibration": [
                                method
                                for method, fraction in agreement.items()
                                if fraction < plan["replay_min_agreement"][method]
                            ],
                            "stdout": integrity.stdout,
                            "stderr": integrity.stderr,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
    if not (raw / model).exists():
        raise RuntimeError("The session produced no campaign shards.")
    if integrity.returncode:
        raise RuntimeError(f"Campaign archive requires integrity review: {base}.zip")


if __name__ == "__main__":
    main()

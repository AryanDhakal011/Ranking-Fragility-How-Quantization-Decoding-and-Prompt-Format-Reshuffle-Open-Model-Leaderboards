import argparse
import json
import shutil
from pathlib import Path

from rankfrag.analysis.load import generation_empty, read_grid
from rankfrag.design import FROZEN_PATHS, check_freeze, file_sha256

# Release parsed outputs. Free generations can reproduce benchmark item text.
FIELDS = (
    "key",
    "model_id",
    "model_revision",
    "gguf_sha256",
    "item_id",
    "quant",
    "benchmark",
    "template",
    "arm",
    "seed",
    "gold",
    "L_pred",
    "L_rule",
    "strict_pred",
    "lenient_pred",
    "L_correct",
    "strict_correct",
    "lenient_correct",
    "gen_tokens",
    "truncated",
    "residual_think",
    "llamacpp_commit",
    "timestamp",
    "backend",
    "gpu_name",
    "gpu_driver",
    "session_id",
    "slots",
    "stop_rule",
    "mc_generation_cap",
)


def export(args):
    plan, manifest = check_freeze()
    approval = (
        json.loads(args.quality_reviews.read_text(encoding="utf-8")) if args.quality_reviews else {}
    )
    exclusions = {} if args.quota_exhausted else None
    grids, _quality = read_grid(args.raw, manifest, plan, approval, exclusions=exclusions)
    args.out.mkdir(parents=True, exist_ok=False)
    if exclusions is not None:
        (args.out / "missing_blocks.json").write_text(
            json.dumps(exclusions, indent=2) + "\n", encoding="utf-8"
        )
    raw = args.out / "parsed-results"
    adjusted_reviews = {}
    for benchmark, grid in sorted(grids.items()):
        for (model, quant, template), rows in sorted(grid.items()):
            relative = Path(model) / quant / benchmark / f"{template}__greedy.jsonl"
            output = raw / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("w", encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    record = {key: row[key] for key in FIELDS if key in row}
                    record["generated_empty"] = generation_empty(row)
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
            if relative.as_posix() in approval:
                adjusted_reviews[relative.as_posix()] = {
                    "sha256": file_sha256(output),
                    "source_sha256": file_sha256(args.raw / relative),
                    "reason": approval[relative.as_posix()]["reason"],
                }
    (args.out / "quality-reviews.json").write_text(
        json.dumps(adjusted_reviews, indent=2) + "\n", encoding="utf-8"
    )
    if Path("results/calibration").is_dir():
        shutil.copytree("results/calibration", args.out / "calibration")
    if Path("results/processed").is_dir():
        shutil.copytree("results/processed", args.out / "processed")
    for name in FROZEN_PATHS:
        source = Path(name)
        if source.is_file():
            dest = args.out / "registration" / source
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
        elif source == Path("data/subsets"):
            shutil.copytree(source, args.out / "registration" / source)


def main():
    parser = argparse.ArgumentParser(description="Export complete output labels and frozen inputs.")
    parser.add_argument("--raw", type=Path, default=Path("results/raw"))
    parser.add_argument("--quality-reviews", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quota-exhausted", action="store_true")
    export(parser.parse_args())


if __name__ == "__main__":
    main()

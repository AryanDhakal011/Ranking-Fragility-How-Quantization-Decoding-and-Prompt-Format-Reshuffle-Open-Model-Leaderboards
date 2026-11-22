import argparse
import json
from pathlib import Path

from rankfrag.design import read_subset

PROVENANCE = (
    "model_id",
    "model_revision",
    "gguf_sha256",
    "quant",
    "benchmark",
    "template",
    "llamacpp_commit",
    "arm",
    "seed",
)
PREDICTIONS = ("L_pred", "strict_pred", "lenient_pred")

parser = argparse.ArgumentParser(description="Compare matching full MMLU parity cells.")
parser.add_argument("left", type=Path)
parser.add_argument("right", type=Path)
args = parser.parse_args()
reserve = set(read_subset("mmlu", "parity"))


def load_rows(path):
    with path.open(encoding="utf-8") as stream:
        lines = [json.loads(line) for line in stream]
    rows = {row["item_id"]: row for row in lines}
    if len(lines) != len(reserve) or set(rows) != reserve:
        raise ValueError(f"{path} must contain each reserved parity item once")
    if len({tuple(row[field] for field in PROVENANCE) for row in lines}) != 1:
        raise ValueError(f"Mixed artifact or protocol provenance within {path}")
    return rows


left = load_rows(args.left)
right = load_rows(args.right)
keys = sorted(reserve)
first = keys[0]
if any(left[first][field] != right[first][field] for field in PROVENANCE):
    raise ValueError("Parity requires identical model weights, engine revision and context")
if any(left[key]["gold"] != right[key]["gold"] for key in keys):
    raise ValueError("Gold labels differ across parity shards")
matches = {
    field: sum(left[key][field] == right[key][field] for key in keys) for field in PREDICTIONS
}
counts = {
    field: {
        "left": sum(left[key][field] for key in keys),
        "right": sum(right[key][field] for key in keys),
    }
    for field in ("L_correct", "strict_correct", "lenient_correct")
}
print(
    json.dumps(
        {
            "n": len(keys),
            "matches": matches,
            "agreement": {field: correct / len(keys) for field, correct in matches.items()},
            "accuracy_counts": counts,
            "provenance": {field: left[first][field] for field in PROVENANCE},
        },
        indent=2,
    )
)

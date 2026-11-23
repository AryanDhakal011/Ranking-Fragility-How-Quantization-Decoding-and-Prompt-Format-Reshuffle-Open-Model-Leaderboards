import argparse
import json
from pathlib import Path

from rankfrag.design import file_sha256

parser = argparse.ArgumentParser(description="Compare paired raw-prompt stop policies.")
parser.add_argument("baseline", type=Path)
parser.add_argument("blank_line", type=Path)
args = parser.parse_args()


def load(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    indexed = {row["key"]: row for row in rows}
    if not indexed or len(indexed) != len(rows):
        raise ValueError(f"Empty or duplicate keys in {path}")
    return indexed


base = load(args.baseline)
stop = load(args.blank_line)
if base.keys() != stop.keys():
    raise ValueError("The stop comparison requires the same full item set.")
provenance = (
    "item_id",
    "gold",
    "model_id",
    "model_revision",
    "gguf_sha256",
    "backend",
    "gpu_name",
    "gpu_driver",
    "session_id",
    "slots",
    "llamacpp_commit",
    "quant",
    "benchmark",
    "template",
    "arm",
    "seed",
)
for key in base:
    a, b = base[key], stop[key]
    if a.get("stop_rule") or b.get("stop_rule"):
        if (a.get("stop_rule"), b.get("stop_rule")) != ("none", "guarded_blank_line") or (
            a.get("mc_generation_cap") != b.get("mc_generation_cap")
        ):
            raise ValueError("The guarded and no-stop arms require the same generation cap.")
    elif a.get("pilot_stop_at_blank_line") or b.get("pilot_stop_at_blank_line") is not True:
        raise ValueError("Supply the baseline and explicit blank-line pilot, in that order.")
    if any(a.get(field) != b.get(field) for field in provenance):
        raise ValueError(f"Different model or execution conditions for {key}")

print(
    json.dumps(
        {
            "n": len(base),
            "baseline_sha256": file_sha256(args.baseline),
            "blank_line_sha256": file_sha256(args.blank_line),
            "diagnostics": {
                label: {
                    "cap_hits": sum(row["truncated"] for row in rows.values()),
                    "generated_tokens": sum(row["gen_tokens"] for row in rows.values()),
                    "strict_invalid": sum(row["strict_pred"] is None for row in rows.values()),
                }
                for label, rows in (("baseline", base), ("blank_line", stop))
            },
            "matching_labels": {
                field: sum(base[key][field] == stop[key][field] for key in base)
                for field in ("L_pred", "strict_pred", "lenient_pred")
            },
            "matching_strict_and_lenient": sum(
                all(base[key][field] == stop[key][field] for field in ("strict_pred", "lenient_pred"))
                for key in base
            ),
        },
        indent=2,
    )
)

import argparse
import json
from pathlib import Path

from rankfrag.data import DATASETS, SEED, load_items, ordered_items

parser = argparse.ArgumentParser()
parser.add_argument("benchmarks", nargs="*", choices=DATASETS)
args = parser.parse_args()
destination = Path("data/subsets")
destination.mkdir(parents=True, exist_ok=True)
for bench in args.benchmarks or DATASETS:
    repo, config, split, revision, core_size = DATASETS[bench]
    items = ordered_items(load_items(bench), stratify=bench == "mmlu")
    core, pilot = items[:core_size], items[core_size : core_size + 60]
    assert len(core) == core_size and len(pilot) == 60
    assert len({item.item_id for item in core + pilot}) == core_size + 60
    partitions = [("core", core), ("pilot", pilot)]
    if bench == "mmlu":
        assert len({item.subject for item in core[:57]}) == 57
        assert len({item.subject for item in pilot[:57]}) == 57
        parity = items[core_size + 60 : core_size + 260]
        assert len(parity) == 200
        assert len({item.item_id for item in core + pilot + parity}) == core_size + 260
        partitions.append(("parity", parity))
    for partition, part in partitions:
        record = {
            "repo": repo,
            "config": config,
            "split": split,
            "revision": revision,
            "seed": SEED,
            "partition": partition,
            "item_ids": [item.item_id for item in part],
        }
        path = destination / f"{bench}_{partition}.json"
        content = json.dumps(record, indent=2) + "\n"
        if path.exists() and json.loads(path.read_text("utf-8")) != record:
            raise RuntimeError(f"Refusing to replace the recorded subset {path}")
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"{path}: {len(part)} items", flush=True)

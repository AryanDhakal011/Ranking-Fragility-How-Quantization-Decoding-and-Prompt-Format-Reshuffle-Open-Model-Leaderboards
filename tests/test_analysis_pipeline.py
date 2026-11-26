import json
import runpy
import sys
from itertools import product
from pathlib import Path

import pandas as pd
import yaml

from rankfrag import design
from rankfrag.runner import key_for
from rankfrag.server import LLAMA_COMMIT

REPO = Path(__file__).resolve().parent.parent


def test_analysis_entry_point_recovers_planted_reversal(tmp_path, monkeypatch, capsys):
    # Only the registration lookup is substituted. All rows pass through the real loader.
    model_yaml = (REPO / "configs/models.yaml").read_text(encoding="utf-8")
    models = yaml.safe_load(model_yaml)["candidates"][:2]
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/models.yaml").write_text(model_yaml, encoding="utf-8")
    (tmp_path / "data/subsets").mkdir(parents=True)
    ids = [f"mmlu:synthetic:{i}" for i in range(20)]
    subset = tmp_path / "data/subsets/mmlu_core.json"
    subset.write_text(json.dumps({"partition": "core", "item_ids": ids}), encoding="utf-8")
    plan = {
        "benchmarks": {"mmlu": {"n": len(ids), "subset_sha256": design.file_sha256(subset)}},
        "slots": 1,
        "hardware_blocking": True,
        "stop_rule": "none",
        "mc_generation_cap": 64,
        "gpu_name": "synthetic",
        "bootstrap_replicates": 100,
        "seed": 20261122,
    }
    manifest = []
    raw = tmp_path / "raw"
    for i, quant, template in product(range(2), ("F16", "Q4_K_M"), ("T0", "T4")):
        model_id, revision = models[i]["id"], models[i]["revision"]
        digest = "a" * 64
        manifest.append(
            {
                "model": model_id,
                "quant": quant,
                "template": template,
                "benchmark": "mmlu",
                "revision": revision,
                "gguf_sha256": digest,
            }
        )
        directory = raw / model_id / quant / "mmlu"
        directory.mkdir(parents=True, exist_ok=True)
        accuracy_count = (18 if i == int(quant == "Q4_K_M") else 4) - int(template == "T4")
        rows = []
        for j, item in enumerate(ids):
            correct = j < accuracy_count
            rows.append(
                json.dumps(
                    {
                        "model_id": model_id,
                        "model_revision": revision,
                        "gguf_sha256": digest,
                        "item_id": item,
                        "quant": quant,
                        "benchmark": "mmlu",
                        "template": template,
                        "key": key_for(model_id, quant, template, "mmlu", item, "greedy", None),
                        "llamacpp_commit": LLAMA_COMMIT,
                        "backend": "cuda",
                        "gpu_name": "synthetic",
                        "gpu_driver": "synthetic-driver",
                        "session_id": "synthetic-session",
                        "slots": 1,
                        "arm": "greedy",
                        "seed": None,
                        "gold": "A",
                        "L_correct": correct,
                        "strict_correct": correct,
                        "lenient_correct": correct,
                        "strict_pred": "A" if correct else "B",
                        "lenient_pred": "A" if correct else "B",
                        "gen_text": "A" if correct else "B",
                        "stop_rule": "none",
                        "mc_generation_cap": 64,
                        "truncated": False,
                    }
                )
            )
        (directory / f"{template}__greedy.jsonl").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(design, "check_freeze", lambda: (plan, manifest))
    monkeypatch.setattr(
        sys, "argv", ["monitor_campaign.py", "--raw", str(raw), "--require-complete"]
    )
    runpy.run_path(str(REPO / "scripts/monitor_campaign.py"), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "completed": 160,
        "expected": 160,
        "partial_blocks": 0,
        "empty": 0,
        "truncated": 0,
        "strict_parse_failures": 0,
        "wall_items_per_second_by_session": {},
    }
    output = tmp_path / "processed"
    monkeypatch.setattr(sys, "argv", ["run_analysis.py", "--raw", str(raw), "--out", str(output)])
    runpy.run_path(str(REPO / "scripts/run_analysis.py"), run_name="__main__")
    points = pd.read_parquet(output / "paper_metrics.parquet").set_index("metric")
    assert points.loc["headline_dprr", "value"] == 1
    assert points.loc["strict_minus_constrained_dprr", "value"] == 0
    variance = pd.read_parquet(output / "ranking_variance_sensitivity.parquet").iloc[0]
    assert variance["relevant_ss"] > 0
    assert variance["corrected_share"] > 0.95
    release = tmp_path / "release"
    monkeypatch.setattr(
        sys, "argv", ["export_release.py", "--raw", str(raw), "--out", str(release)]
    )
    runpy.run_path(str(REPO / "scripts/export_release.py"), run_name="__main__")
    first = next((release / "parsed-results").rglob("*.jsonl"))
    record = json.loads(first.read_text(encoding="utf-8").splitlines()[0])
    assert "gen_text" not in record and record["generated_empty"] is False
    public = tmp_path / "reproduced"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_analysis.py", "--raw", str(release / "parsed-results"), "--out", str(public)],
    )
    runpy.run_path(str(REPO / "scripts/run_analysis.py"), run_name="__main__")
    reproduced = pd.read_parquet(public / "paper_metrics.parquet").set_index("metric")
    pd.testing.assert_frame_equal(points, reproduced)

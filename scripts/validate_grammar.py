import argparse
import json
import re
from pathlib import Path

import yaml

from rankfrag.data import load_items
from rankfrag.design import read_subset
from rankfrag.server import engine
from rankfrag.templates import build_prompt

parser = argparse.ArgumentParser(description="Compare grammar choice with raw ranked token logits.")
parser.add_argument("--server", required=True, type=Path)
parser.add_argument("--gguf", required=True, type=Path)
parser.add_argument("--model", required=True)
parser.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
parser.add_argument("--contexts", nargs="+", default=["mmlu:T0", "arc:T4"])
parser.add_argument("--per-context", type=int, default=50)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
registry = yaml.safe_load(Path("configs/models.yaml").read_text("utf-8"))
model = next(m for m in registry["candidates"] + registry["substitutes"] if m["id"] == args.model)
args.out.parent.mkdir(parents=True, exist_ok=True)
if args.out.exists():
    parser.error("Choose a fresh output path for each validation run.")
report = []
with engine(
    args.server.resolve(),
    args.gguf.resolve(),
    args.out.with_suffix(".log"),
    slots=1,
    backend=args.backend,
) as server:
    for context in args.contexts:
        bench, template = context.split(":")
        indexed = {item.item_id: item for item in load_items(bench)}
        for key in read_subset(bench, "pilot")[: args.per_context]:
            prompt = build_prompt(indexed[key], template, model.get("no_think"))
            rendered = server.render(prompt, model.get("no_think"))
            tokens = server.tokens(rendered + prompt.constrained_suffix, chat=prompt.chat)
            selected = server.complete(tokens, limit=1, slot=0, grammar=prompt.grammar)
            allowed = re.compile(r"[A-D]" if template == "T2" else r" ?[A-D]")
            expected = None
            for top_k in (128, 1024, 8192):
                raw = server.post(
                    "/completion",
                    prompt=tokens,
                    n_predict=1,
                    id_slot=0,
                    n_probs=top_k,
                    post_sampling_probs=False,
                    temperature=-1,
                    cache_prompt=True,
                    return_tokens=True,
                )
                ranked = raw["completion_probabilities"][0]["top_logprobs"]
                expected = next(
                    (
                        candidate["token"].strip()
                        for candidate in ranked
                        if allowed.fullmatch(candidate["token"])
                    ),
                    None,
                )
                if expected is not None:
                    break
            report.append(
                {
                    "item_id": key,
                    "template": template,
                    "expected": expected,
                    "actual": selected["content"].strip(),
                    "top_k": top_k,
                    "token_ids": tokens if len(report) % args.per_context < 3 else None,
                }
            )

args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
matches = sum(entry["expected"] == entry["actual"] for entry in report)
print(f"Constrained agreement: {matches}/{len(report)}")
if len(report) < 100 or matches / len(report) < 0.99:
    raise SystemExit("Grammar agreement requires at least 100 pilot examples and 99% agreement.")

import argparse
import json
from pathlib import Path

import yaml
from gguf import GGUFReader

from rankfrag.data import load_items
from rankfrag.design import read_subset
from rankfrag.server import engine
from rankfrag.templates import build_prompt


def scalar(reader, name, default=None):
    field = reader.get_field(name)
    return field.parts[field.data[0]].item() if field is not None else default


def main():
    parser = argparse.ArgumentParser(
        description="Check BOS and hybrid prompt prefixes on pilot IDs."
    )
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    registry = yaml.safe_load(Path("configs/models.yaml").read_text(encoding="utf-8"))
    models = {m["id"]: m for m in registry["candidates"] + registry["substitutes"]}
    indexed = {item.item_id: item for item in load_items("mmlu")}
    items = [indexed[item] for item in read_subset("mmlu", "pilot")[:2]]
    args.out.mkdir(parents=True, exist_ok=True)
    for model_id in args.models:
        gguf = args.artifacts / model_id / "Q4_K_M.gguf"
        reader = GGUFReader(gguf)
        bos = scalar(reader, "tokenizer.ggml.bos_token_id")
        auto_bos = scalar(reader, "tokenizer.ggml.add_bos_token")
        del reader
        hybrid = models[model_id].get("no_think")
        label = model_id.replace("/", "--")
        dump = []
        with engine(
            args.server.resolve(), gguf.resolve(), args.out / f"{label}.log", slots=1, backend="cpu"
        ) as server:
            for template in ("T0", "T1", "T4", "T5"):
                for item in items:
                    prompt = build_prompt(item, template, hybrid)
                    rendered = server.render(prompt, hybrid)
                    tokens = server.tokens(rendered, chat=prompt.chat)
                    leading_bos = bos is not None and tokens[0] == bos
                    leading_count = next(
                        (position for position, token in enumerate(tokens) if token != bos),
                        len(tokens),
                    )
                    count = tokens.count(bos) if bos is not None else 0
                    result = server.complete(tokens, limit=32, slot=0)
                    dump.append(
                        {
                            "template": template,
                            "item_id": item.item_id,
                            "leading_bos": leading_bos,
                            "leading_bos_count": leading_count,
                            "bos_count": count,
                            "gguf_add_bos": auto_bos,
                            "bos_ok": leading_count <= 1
                            and (prompt.chat or auto_bos is None or bool(auto_bos) == leading_bos),
                            "configured_hybrid": hybrid,
                            "rendered_suffix": rendered[-96:] if prompt.chat and hybrid else None,
                            "residual_think": "<think>" in result["content"],
                            "token_ids": tokens,
                        }
                    )
        (args.out / f"{label}.json").write_text(json.dumps(dump, indent=2), encoding="utf-8")
        print(
            f"{model_id}: BOS {sum(row['bos_ok'] for row in dump)}/{len(dump)} and "
            f"{sum(row['residual_think'] for row in dump)} responses with a thinking marker.",
            flush=True,
        )


if __name__ == "__main__":
    main()

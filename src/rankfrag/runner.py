import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from queue import SimpleQueue

from .extract import gsm_lenient, gsm_strict, mc_lenient, mc_strict
from .server import LLAMA_COMMIT
from .templates import build_prompt


def key_for(model, quant, template, benchmark, item_id, arm, seed):
    fields = (model, quant, template, benchmark, item_id, arm, str(seed))
    return hashlib.sha1("|".join(fields).encode()).hexdigest()


def score_item(server, model, quant, benchmark, template, item, metadata, slot):
    start = time.monotonic()
    prompt = build_prompt(item, template, model.get("no_think"))
    rendered = server.render(prompt, model.get("no_think"))
    g_tokens = server.tokens(rendered, chat=prompt.chat)
    limit = metadata.get("mc_generation_cap", prompt.max_tokens)
    if len(g_tokens) + limit > 2048:
        raise ValueError(f"{item.item_id} exceeds slot context")
    l_pred = None
    if prompt.letter_choices:
        l_tokens = (
            server.tokens(rendered + prompt.constrained_suffix, chat=prompt.chat)
            if prompt.constrained_suffix
            else g_tokens
        )
        grammar = server.letter_grammar(prompt.letter_choices)
        l_result = server.complete(l_tokens, limit=1, slot=slot, grammar=grammar)
        l_pred = l_result["content"].strip()
        if l_pred not in ("A", "B", "C", "D"):
            raise ValueError(f"Invalid constrained result for {item.item_id}: {l_pred!r}")
    blank_line = metadata.get("pilot_stop_at_blank_line") or metadata.get("t0_stop_at_blank_line")
    stop = ("\n\n",) if blank_line else prompt.stop
    options = {}
    if metadata.get("stop_rule"):
        stop = ()
        options["mc_stop_rule"] = metadata["stop_rule"]
    gen = server.complete(g_tokens, limit=limit, slot=slot, stop=stop, **options)
    text = gen["content"]
    if benchmark == "gsm8k":
        strict = gsm_strict(text, template)
        lenient = gsm_lenient(text, template)
        gold = Decimal(item.gold)
    else:
        strict = mc_strict(text, template)
        lenient = mc_lenient(text, template, item.options)
        gold = item.gold
    length_stop = gen.get("stop_type") == "limit"
    return {
        "key": key_for(model["id"], quant, template, benchmark, item.item_id, "greedy", None),
        "model_id": model["id"],
        "model_revision": model["revision"],
        "quant": quant,
        "benchmark": benchmark,
        "item_id": item.item_id,
        "template": template,
        "arm": "greedy",
        "seed": None,
        "gold": item.gold,
        "L_pred": l_pred,
        "L_rule": "letter_token_ids_v1" if prompt.letter_choices else None,
        "L_correct": l_pred == gold if prompt.letter_choices else None,
        "gen_text": text,
        "gen_tokens": gen["tokens_predicted"],
        "finish_reason": "length" if length_stop else "stop",
        "truncated": bool(length_stop or gen.get("truncated")),
        "strict_pred": str(strict) if strict is not None else None,
        "strict_correct": strict == gold,
        "lenient_pred": str(lenient) if lenient is not None else None,
        "lenient_correct": lenient == gold,
        "prompt_tokens": len(g_tokens),
        "latency_ms": (time.monotonic() - start) * 1000,
        "timings": gen.get("timings"),
        "residual_think": "<think>" in text,
        "llamacpp_commit": LLAMA_COMMIT,
        "timestamp": datetime.now(UTC).isoformat(),
        **metadata,
    }


def completed_keys(path, expected):
    keys = set()
    if not path.exists():
        return keys
    with path.open(encoding="utf-8") as rows:
        for index, line in enumerate(rows, 1):
            row = json.loads(line)
            if row["key"] in keys:
                raise ValueError(f"Duplicate key at {path}:{index}")
            if any(row.get(field) != value for field, value in expected.items()):
                raise ValueError(f"Mismatched run provenance at {path}:{index}")
            keys.add(row["key"])
    return keys


def run_cell(server, model, quant, benchmark, template, items, metadata, path: Path, deadline):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lockfile")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        keys = completed_keys(
            path,
            {
                "model_id": model["id"],
                "model_revision": model["revision"],
                "quant": quant,
                "benchmark": benchmark,
                "template": template,
                "llamacpp_commit": LLAMA_COMMIT,
                **metadata,
            },
        )
        expected = {
            key_for(model["id"], quant, template, benchmark, item.item_id, "greedy", None)
            for item in items
        }
        if keys - expected:
            raise ValueError(f"Shard contains unexpected items: {path}")
        pending = [
            item
            for item in items
            if key_for(model["id"], quant, template, benchmark, item.item_id, "greedy", None)
            not in keys
        ]
        slots = metadata["slots"]
        available = SimpleQueue()
        for slot in range(slots):
            available.put(slot)

        def score(item):
            slot = available.get()
            try:
                return score_item(server, model, quant, benchmark, template, item, metadata, slot)
            finally:
                available.put(slot)

        with ThreadPoolExecutor(max_workers=slots) as pool, path.open("a", encoding="utf-8") as out:
            for start in range(0, len(pending), slots):
                if time.monotonic() >= deadline:
                    break
                futures = [pool.submit(score, item) for item in pending[start : start + slots]]
                for future in futures:
                    row = future.result()
                    out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    keys.add(row["key"])
                    if len(keys) % 25 == 0:
                        out.flush()
                        os.fsync(out.fileno())
        return len(keys), len(expected)
    finally:
        os.close(fd)
        lock.unlink()

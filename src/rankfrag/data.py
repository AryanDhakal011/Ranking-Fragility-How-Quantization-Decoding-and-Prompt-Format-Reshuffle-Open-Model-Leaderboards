import random
import re
from collections import defaultdict
from dataclasses import dataclass

from datasets import load_dataset

from .extract import gsm_gold

SEED = 20261122
LETTERS = "ABCD"
DATASETS = {
    "mmlu": ("cais/mmlu", "all", "test", "c30699e8356da336a370243923dbaf21066bb9fe", 400),
    "arc": (
        "allenai/ai2_arc",
        "ARC-Challenge",
        "test",
        "210d026faf9955653af8916fad021475a3f00453",
        300,
    ),
    "hellaswag": (
        "Rowan/hellaswag",
        None,
        "validation",
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        300,
    ),
    "gsm8k": ("openai/gsm8k", "main", "test", "740312add88f781978c0658806c59bc2815b9866", 200),
}


@dataclass(frozen=True)
class Item:
    item_id: str
    question: str
    subject: str
    options: tuple[str, ...]
    gold: str


def clean_hellaswag(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r" +", " ", re.sub(r"\[.*?\]", "", text))


def load_items(benchmark: str) -> list[Item]:
    repo, config, split, revision, _ = DATASETS[benchmark]
    rows = load_dataset(repo, config, split=split, revision=revision)
    items = []
    for index, row in enumerate(rows):
        item_id = f"{benchmark}:{split}:{index}"
        if benchmark == "mmlu":
            item = Item(
                item_id,
                row["question"],
                row["subject"].replace("_", " "),
                tuple(row["choices"]),
                LETTERS[row["answer"]],
            )
        elif benchmark == "arc":
            options = row["choices"]
            if len(options["text"]) != 4:
                continue
            item = Item(
                item_id,
                row["question"],
                "science",
                tuple(options["text"]),
                LETTERS[options["label"].index(row["answerKey"])],
            )
        elif benchmark == "hellaswag":
            context = row["ctx_a"] + " " + row["ctx_b"].capitalize()
            question = clean_hellaswag(row["activity_label"] + ": " + context)
            item = Item(
                item_id,
                question,
                "everyday situations",
                tuple(map(clean_hellaswag, row["endings"])),
                LETTERS[int(row["label"])],
            )
        else:
            item = Item(item_id, row["question"], "math", (), str(gsm_gold(row["answer"])))
        if benchmark != "gsm8k" and (len(item.options) != 4 or item.gold not in LETTERS):
            raise ValueError(f"Invalid benchmark row {item_id}")
        items.append(item)
    return items


def ordered_items(items: list[Item], stratify: bool, seed: int = SEED) -> list[Item]:
    rng = random.Random(seed)
    if not stratify:
        return rng.sample(items, len(items))
    groups = defaultdict(list)
    for item in items:
        groups[item.subject].append(item)
    subjects = sorted(groups)
    rng.shuffle(subjects)
    for group in groups.values():
        rng.shuffle(group)
    return [
        groups[subject][index]
        for index in range(max(map(len, groups.values())))
        for subject in subjects
        if index < len(groups[subject])
    ]

from rankfrag.budget import CORE_COUNTS, allocate, block_groups, block_minutes, budget_scope

MODELS = ["a", "b", "c", "d", "e"]


def test_carries_complete_groups_into_next_window():
    measured = {"mmlu": 7, "arc": 7, "hellaswag": 7}
    quotas = [12, 30]
    counts, cuts, required = budget_scope(measured, *quotas, MODELS)
    assert counts == CORE_COUNTS
    assert cuts == []
    assert required == 26.25
    weeks, pending = allocate(
        block_groups(MODELS, counts, 20261122), block_minutes(measured, counts, 5), quotas
    )
    assert not pending and weeks[0] and weeks[1]
    assert sum(job["estimated_block_minutes"] for job in weeks[0]) <= 60 * (quotas[0] - 0.5)
    sequence = [job for week in weeks for job in week]
    assert sum(len(job["templates"]) for job in sequence) == 60
    first_hellaswag = next(i for i, job in enumerate(sequence) if job["benchmark"] == "hellaswag")
    assert all(job["benchmark"] != "hellaswag" for job in sequence[:first_hellaswag])
    assert all(job["benchmark"] == "hellaswag" for job in sequence[first_hellaswag:])


def test_cuts_only_when_both_windows_are_too_small():
    measured = {"mmlu": 8, "arc": 8, "hellaswag": 8}
    counts, cuts, required = budget_scope(measured, 10, 11, MODELS)
    assert counts == {"mmlu": 300, "arc": 250}
    assert cuts and required < 20

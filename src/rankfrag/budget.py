import math
import random

CORE_COUNTS = {"mmlu": 400, "arc": 300, "hellaswag": 300}
CORE_TEMPLATES = ("T0", "T1", "T4", "T5")
SAFETY_HOURS = 0.5


def available_hours(gpu_hours):
    if not math.isfinite(gpu_hours) or gpu_hours < 0:
        raise ValueError("Account quota must be a finite nonnegative value.")
    return max(0.0, gpu_hours - SAFETY_HOURS)


def block_groups(models, benchmarks, seed):
    rng = random.Random(seed)
    groups = []
    for tier in (("mmlu", "arc"), ("hellaswag",)):
        combinations = [
            (model, benchmark)
            for model in sorted(models)
            for benchmark in tier
            if benchmark in benchmarks
        ]
        rng.shuffle(combinations)
        for model, benchmark in combinations:
            templates = list(CORE_TEMPLATES)
            rng.shuffle(templates)
            groups.append((model, benchmark, templates))
    return groups


def block_minutes(measured_hours, counts, n_models):
    return {
        benchmark: 75
        * measured_hours[benchmark]
        * n
        / (CORE_COUNTS[benchmark] * len(CORE_TEMPLATES) * n_models)
        for benchmark, n in counts.items()
    }


def allocate(groups, costs, quota_windows, session_minutes=150):
    """Reserve complete blocks in priority order without borrowing quota across weeks."""
    limits = [60 * available_hours(hours) for hours in quota_windows]
    weeks = [[] for _ in limits]
    unassigned = []
    week = 0
    for model, benchmark, templates in groups:
        cost = costs[benchmark]
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError(f"Missing measured block time for {benchmark}.")
        if cost > session_minutes:
            raise ValueError(f"A {benchmark} block exceeds the selected session limit.")
        for template in templates:
            while week < len(limits) and limits[week] + 1e-9 < cost:
                week += 1
            if week == len(limits):
                unassigned.append((model, benchmark, template))
                continue
            jobs = weeks[week]
            latest = jobs[-1] if jobs else None
            if (
                not latest
                or (latest["model"], latest["benchmark"]) != (model, benchmark)
                or latest["estimated_block_minutes"] + cost > session_minutes
            ):
                latest = {
                    "model": model,
                    "benchmark": benchmark,
                    "templates": [],
                    "max_minutes": session_minutes,
                    "estimated_block_minutes": 0.0,
                }
                jobs.append(latest)
            latest["templates"].append(template)
            latest["estimated_block_minutes"] += cost
            limits[week] -= cost
    return weeks, unassigned


def budget_scope(measured_hours, gpu_hours, next_gpu_hours, models, seed=20261122):
    """Apply cuts only if the full design cannot fit in two quota windows."""
    counts = CORE_COUNTS.copy()
    cuts = []

    def estimate():
        return 1.25 * sum(
            measured_hours[bench] * n / CORE_COUNTS[bench] for bench, n in counts.items()
        )

    def fits():
        minutes = block_minutes(measured_hours, counts, len(models))
        largest_block = max(minutes.values())
        # This check concerns account quota. Session sizing is enforced separately.
        return not allocate(
            block_groups(models, counts, seed),
            minutes,
            [gpu_hours, next_gpu_hours],
            session_minutes=max(150, largest_block),
        )[1]

    if not fits():
        counts["hellaswag"] = 200
        cuts.append("HellaSwag reduced to the first 200 registered items.")
    if not fits():
        cuts.append("Template cut skipped because the registered grid already has four templates.")
        counts.update(mmlu=300, arc=250)
        cuts.append("MMLU reduced to 300 items and ARC-Challenge to 250.")
    if not fits():
        counts.pop("hellaswag")
        cuts.append("HellaSwag deferred to preserve the complete Tier 1 grid.")
    if not fits():
        raise RuntimeError("The smallest permitted Tier 1 grid exceeds two planned quota windows.")
    return counts, cuts, estimate()

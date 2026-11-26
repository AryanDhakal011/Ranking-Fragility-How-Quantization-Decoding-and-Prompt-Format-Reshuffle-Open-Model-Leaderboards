CORE_COUNTS = {"mmlu": 400, "arc": 300, "hellaswag": 300}


def budget_scope(measured_hours, gpu_hours):
    """Apply the ordered cuts while preserving the required paired four-template design."""
    counts = CORE_COUNTS.copy()
    cuts = []

    def estimate():
        return 1.25 * sum(
            measured_hours[bench] * n / CORE_COUNTS[bench] for bench, n in counts.items()
        )

    if estimate() > gpu_hours:
        counts["hellaswag"] = 200
        cuts.append("HellaSwag reduced to the first 200 registered items.")
    if estimate() > gpu_hours:
        cuts.append("Template cut skipped because the registered grid already has four templates.")
        counts.update(mmlu=300, arc=250)
        cuts.append("MMLU reduced to 300 items and ARC-Challenge to 250.")
    if estimate() > gpu_hours:
        counts.pop("hellaswag")
        cuts.append("HellaSwag deferred to preserve the complete Tier 1 grid.")
    if estimate() > gpu_hours:
        raise RuntimeError(
            "The smallest permitted Tier 1 grid exceeds the verified remaining quota."
        )
    return counts, cuts, estimate()

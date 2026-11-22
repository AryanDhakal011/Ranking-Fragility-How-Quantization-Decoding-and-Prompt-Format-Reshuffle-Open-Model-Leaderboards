# Benchmark subsets

These JSON files contain only reproducible IDs and dataset revision metadata. The row suffix is the zero-based row index in the pinned split before filtering. MMLU is subject-balanced in prefixes. ARC excludes items outside the four-option format. HellaSwag uses validation labels and activity-prefix preprocessing. GSM8K uses test answers decoded after their numeric marker.

Core and pilot lists are disjoint within each benchmark. Paper analyses must use the item count and subset hash declared at the freeze. See [verification notes](../docs/VERIFIED.md) for repository and license evidence.

MMLU has a separate 200-item parity reserve following the core and pilot blocks in the seeded order. Its IDs are disjoint from both. Backend validation outputs stay outside the core analysis.

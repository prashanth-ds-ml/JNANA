# Eval set v1.1 vs v1.0 (samples_1000.json, July 2025)

v1.0 was a simple random sample of 1,000 items from an earlier list of 13,325 items.
Rebuilding the final set from the raw logs with rules R1-R5 (build_dataset.py) showed that the items below fail them.
Each was replaced by an item drawn at random (Python random.Random(20250705).sample) from the 12,287 items that are in the earlier list, in the final set, and not already in the eval set.

| Removed | Reason | Added |
|---|---|---|
| 857-4 | excluded: fewer than 5 distinct raters (4 distinct intern raters) | 1499-2 |

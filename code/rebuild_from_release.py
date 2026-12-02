"""Rebuild the JNANA final set and agreement statistics from the PUBLIC release files only.

Usage (inside the release folder):  python code/rebuild_from_release.py [release_dir]
Reads data/responses.csv (anonymised responses) and checks the result against data/jnana_final.jsonl.
Applies the same rules as the paper (R2-R5; R1, removing the author's test account, was applied before release):
  R3 a rater's first response to an item is their label (repeats still count for R5)
  R4 at least 5 distinct raters
  R5 every response by every rater is Correct
"""
import csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path

REL = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
CATS = ["Correct", "Incorrect", "Doubt"]
MIN_RATERS = 5

rows = list(csv.DictReader(open(REL / "data" / "responses.csv", encoding="utf-8")))
by_item = defaultdict(list)
for r in rows:
    by_item[(int(r["content_id"]), int(r["qa_index"]))].append(r)
first = {}
for k, v in by_item.items():
    f = {}
    for r in sorted(v, key=lambda x: x["timestamp_utc"]):
        f.setdefault(r["rater"], r)
    first[k] = sorted(f.values(), key=lambda x: x["timestamp_utc"])

status = {}
for k, v in by_item.items():
    labels = {r["label"] for r in v}
    status[k] = ("few_raters" if len(first[k]) < MIN_RATERS else "included" if labels == {"Correct"}
                 else "doubt" if "Doubt" in labels else "incorrect")
included = {k for k, s in status.items() if s == "included"}

five = [[r["label"] for r in first[k][:MIN_RATERS]] for k in by_item if len(first[k]) >= MIN_RATERS]
n, N = MIN_RATERS, len(five)
P_bar = sum((sum(Counter(v)[c] ** 2 for c in CATS) - n) / (n * (n - 1)) for v in five) / N
p = {c: sum(Counter(v)[c] for v in five) / (N * n) for c in CATS}
P_e = sum(x * x for x in p.values())
kappa = (P_bar - P_e) / (1 - P_e)
ac1_pe = sum(x * (1 - x) for x in p.values()) / (len(CATS) - 1)
ac1 = (P_bar - ac1_pe) / (1 - ac1_pe)

released = {(r["content_id"], r["qa_index"]) for r in map(json.loads, open(REL / "data" / "jnana_final.jsonl", encoding="utf-8"))}
print(f"responses {len(rows):,} | items {len(by_item):,} | {dict(Counter(status.values()))}")
print(f"final set rebuilt: {len(included):,} | released: {len(released):,} | identical: {included == released}")
print(f"agreement on {N:,} items: observed {P_bar:.4f}, Fleiss kappa {kappa:.4f}, Gwet AC1 {ac1:.4f}, "
      f"unanimous {sum(len(set(v)) == 1 for v in five):,}")
# train split = final-set items on passages without any eval item (passage-disjoint from the eval set)
ok_train = True
train_path, eval_path = REL / "data" / "jnana_train.jsonl", REL / "data" / "jnana_eval.jsonl"
if train_path.exists() and eval_path.exists():
    ev_pass = {r["content_id"] for r in map(json.loads, open(eval_path, encoding="utf-8"))}
    train = {(r["content_id"], r["qa_index"]) for r in map(json.loads, open(train_path, encoding="utf-8"))}
    ok_train = train == {k for k in released if k[0] not in ev_pass}
    print(f"train split: {len(train):,} items, passage-disjoint from eval and = final minus eval passages: {ok_train}")
sys.exit(0 if included == released and ok_train else 1)

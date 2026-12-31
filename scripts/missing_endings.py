"""List the captions whose ONLY grammar problem is a missing accusative ending ("قميص أحمر" for "قميصًا أحمر").

The project author decided (2026-12-31, after seeing the results) that a missing ending is not an error: the text is
still clear and many writers leave it out. A WRONG ending ("كلبين" for "كلبان") stays an error; for "أزرقًا" see colour_tanween.py.
The label files are not changed. This list is read by error_analysis.py, choice_vs_mistakes.py and
corrected_mistake_rates.py when they get --ignore-missing-endings.

A caption is listed if case_only = 1 and the second labeller's note says "missing accusative".
Usage: python scripts/missing_endings.py     Output: results/missing_ending_only.csv
"""
import pandas as pd

rows = []
for d in ["eval_sample_v2", "eval_sample_v3_teacher"]:
    r = lambda n: pd.read_csv(f"results/{d}/{n}", dtype={"item_id": str}).set_index("item_id").fillna("")
    lab, note = r("labels_final.csv"), r("labels_r2.csv").note
    ids = [i for i in lab.index if lab.case_only[i] == 1 and "missing accusative" in note[i]]
    rows += [{"sample": d, "item_id": i, "method": r("key.csv").method[i], "caption": r("blind_items.csv").caption[i]} for i in ids]
t = pd.DataFrame(rows)
t.to_csv("results/missing_ending_only.csv", index=False)
print(t.groupby(["sample", "method"]).size())

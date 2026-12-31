"""List the captions whose ONLY grammar problem is tanween on a colour word ("قميصًا أزرقًا" for "قميصًا أزرق").

The project author decided (2026-12-31, after seeing the results) that this is not counted as an error either, although
formal grammar does not allow it (these colour words take no tanween). Other wrong endings ("كلبين يلعبان", "فوق طفلاً")
stay errors. The label files are not changed. With missing_endings.py, this list is read by error_analysis.py,
choice_vs_mistakes.py and corrected_mistake_rates.py when they get --accept-endings.

A caption is listed if case_only = 1 and it has a colour word of the form "أفعل" with tanween.
Usage: python scripts/colour_tanween.py     Output: results/colour_tanween_only.csv
"""
import pandas as pd

COLOURS = "أبيض أسود أزرق أحمر أخضر أصفر".split()
# both spellings: tanween before or after the alef
FORMS = [c + e for c in COLOURS for e in ("\u064b\u0627", "\u0627\u064b", "\u0627")]

rows = []
for d in ["eval_sample", "eval_sample_v2", "eval_sample_v3_teacher"]:
    r = lambda n: pd.read_csv(f"results/{d}/{n}", dtype={"item_id": str}).set_index("item_id")
    lab, cap, key = r("labels_final.csv"), r("blind_items.csv").caption, r("key.csv").method
    for i in lab.index:
        words = [w.strip(".,،") for w in cap[i].split()]
        if lab.grammar[i] == 1 and lab.case_only[i] == 1 and any(w in FORMS for w in words):
            rows.append({"sample": d, "item_id": i, "method": key[i], "caption": cap[i]})
t = pd.DataFrame(rows)
t.to_csv("results/colour_tanween_only.csv", index=False)
print(t.groupby(["sample", "method"]).size())

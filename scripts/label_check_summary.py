"""Compare a person's check of 20 AI error labels with the AI, and recount errors without case-ending-only errors.

Reads human_eval/label_check/{sample,answers_2026-12-30}.csv and results/eval_sample_v2/{labels_final,key}.csv.
"lenient" = a grammar error does not count when case endings are the caption's only grammar problem (case_only = 1).
Usage: python scripts/label_check_summary.py
"""
import numpy as np
import pandas as pd

TYPES = ["hallucination", "wrong_action", "wrong_attribute", "grammar", "dialect_or_foreign"]
key = pd.read_csv("results/eval_sample_v2/key.csv").set_index("item_id").method
lab = pd.read_csv("results/eval_sample_v2/labels_final.csv")
ans = pd.read_csv("human_eval/label_check/answers_2026-12-30.csv").merge(lab, on="item_id")
ans["ai_error"] = ans[TYPES].max(axis=1)
print(pd.crosstab(ans.ai_error, ans.verdict))
print(ans.loc[ans.verdict == "disagree", ["item_id", *TYPES, "case_only", "note"]].to_string(index=False))

lab["method"] = lab.item_id.map(key)
lab["photo"] = lab.item_id.str[:3]
lab["any_strict"] = lab[TYPES].max(axis=1)
lab["any_lenient"] = lab.assign(grammar=lab.grammar * (lab.case_only != 1))[TYPES].max(axis=1)
print((100 * lab.groupby("method")[["any_strict", "any_lenient"]].mean()).round(0))
ix = np.random.default_rng(0).integers(0, 100, (10000, 100))
for col in ("any_strict", "any_lenient"):
    w = lab.pivot(index="photo", columns="method", values=col)
    for a, b in [("C100", "A"), ("C100", "B"), ("A", "B")]:
        x = 100 * (w[a] - w[b]).values
        lo, hi = np.percentile(x[ix].mean(1), [2.5, 97.5])
        print(f"{col}: {a} minus {b} {x.mean():+.0f} ({lo:.0f} to {hi:.0f})", "clear" if lo > 0 or hi < 0 else "not clear")

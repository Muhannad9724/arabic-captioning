"""Human evaluation, both raters together: differences between methods with 95% ranges, and agreement.

Resamples photos (10,000 times, seed 0); each photo keeps the answers of all raters.
Usage: python scripts/human_eval_pairs.py human_eval/answers/rater_*.csv
"""
import sys
import numpy as np
import pandas as pd

key = pd.read_csv("results/eval_sample_v2/key.csv", dtype=str).set_index("item_id").method
d = pd.concat([pd.read_csv(f, dtype=str) for f in sys.argv[1:]])
d["m"] = d.best.map(lambda x: key.get(x, "same"))
w = d.pivot(index="photo_no", columns="rater", values="m")
assert w.notna().all().all(), "a rater has missing photos"
ix = np.random.default_rng(0).integers(0, len(w), (10000, len(w)))
for name, cols in [(c, [c]) for c in w] + [("all raters", list(w))]:
    print(f"\n{name}:", w[cols].stack().value_counts().to_dict())
    for a, b in [("A", "C100"), ("A", "B"), ("C100", "B")]:
        x = ((w[cols] == a).mean(axis=1) - (w[cols] == b).mean(axis=1)).values
        lo, hi = np.percentile(x[ix].mean(1), [2.5, 97.5])
        print(f"  {a} minus {b}: {100*x.mean():+.1f} points ({100*lo:.1f} to {100*hi:.1f})", "clear" if lo > 0 or hi < 0 else "not clear")
if w.shape[1] == 2:
    a, b = w.columns
    print("\nSame method picked:", int((w[a] == w[b]).sum()), "of", len(w))
    print(pd.crosstab(w[a], w[b]))

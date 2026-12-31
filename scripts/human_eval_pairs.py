"""Human evaluation, all raters together: differences between methods with 95% ranges, and agreement.

Resamples photos (10,000 times, seed 0); each photo keeps the answers of all raters.
Usage: python scripts/human_eval_pairs.py human_eval/answers/rater_*.csv
       python scripts/human_eval_pairs.py --teacher human_eval/answers_teacher/rater_*.csv   (second page, FINDINGS.md 3.22)
       python scripts/human_eval_pairs.py --final human_eval/answers_final/rater_*.csv   (last page, FINDINGS.md 3.25)
"""
import sys
import numpy as np
import pandas as pd

teacher, final = "--teacher" in sys.argv, "--final" in sys.argv
files = [f for f in sys.argv[1:] if f not in ("--teacher", "--final")]
PAIRS = [("Cteacher", "C100"), ("Cteacher", "A"), ("A", "C100")] if teacher else [("A", "C100"), ("A", "B"), ("C100", "B")]
if final:
    PAIRS = [("Cteacher", "A"), ("Cteacher", "C100"), ("Cteacher", "B"), ("A", "C100"), ("A", "B"), ("C100", "B")]
key = pd.read_csv(f"results/eval_sample_{'v4_final' if final else 'v3_teacher' if teacher else 'v2'}/key.csv", dtype=str).set_index("item_id").method
d = pd.concat([pd.read_csv(f, dtype=str) for f in files])
d["m"] = d.best.map(lambda x: key.get(x, "same"))
w = d.pivot(index="photo_no", columns="rater", values="m")
assert w.notna().all().all(), "a rater has missing photos"
ix = np.random.default_rng(0).integers(0, len(w), (10000, len(w)))
for name, cols in [(c, [c]) for c in w] + [("all raters", list(w))]:
    print(f"\n{name}:", w[cols].stack().value_counts().to_dict())
    for a, b in PAIRS:
        x = ((w[cols] == a).mean(axis=1) - (w[cols] == b).mean(axis=1)).values
        lo, hi = np.percentile(x[ix].mean(1), [2.5, 97.5])
        print(f"  {a} minus {b}: {100*x.mean():+.1f} points ({100*lo:.1f} to {100*hi:.1f})", "clear" if lo > 0 or hi < 0 else "not clear")
if w.shape[1] == 2:
    a, b = w.columns
    print("\nSame method picked:", int((w[a] == w[b]).sum()), "of", len(w))
    print(pd.crosstab(w[a], w[b]))

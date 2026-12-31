"""Did raters avoid captions with mistakes? (second evaluation, C trained on Gemma captions)

Joins the raters' answers with the blind error labels of the same 100 photos. Compares how often the
Gemma-trained C was picked when its caption had a mistake and when it had none. 95% ranges: 1,000
re-picks of photos, seed 0. This check was thought of after seeing the results.
"With a mistake" does not count captions whose only problem is a case ending.

With --ignore-missing-endings only MISSING endings are not counted; wrong endings are mistakes (missing_endings.py).
With --accept-endings (the reported rule) tanween on a colour word is not counted either (colour_tanween.py).

Usage: python scripts/choice_vs_mistakes.py [--ignore-missing-endings | --accept-endings]
"""
import glob
import sys
import numpy as np
import pandas as pd

D = "results/eval_sample_v3_teacher/"
VISUAL = ["hallucination", "wrong_action", "wrong_attribute"]


def read(name):
    return pd.read_csv(D + name, dtype={"item_id": str}).set_index("item_id")


lab = read("labels_final.csv")
lab["method"] = read("key.csv").method
lab["photo_no"] = read("blind_items.csv").photo_no
lab["visual mistake"] = lab[VISUAL].max(axis=1)
lab["grammar_real"] = lab.grammar * (1 - lab.case_only)
lists = ["results/missing_ending_only.csv", "results/colour_tanween_only.csv"]
if "--ignore-missing-endings" in sys.argv or "--accept-endings" in sys.argv:
    skip = pd.concat([pd.read_csv(f, dtype=str) for f in (lists if "--accept-endings" in sys.argv else lists[:1])])
    lab["grammar_real"] = lab.grammar.where(~lab.index.isin(skip.item_id[skip["sample"] == "eval_sample_v3_teacher"]), 0)
lab["any mistake except endings"] = lab[["visual mistake", "grammar_real", "dialect_or_foreign"]].max(axis=1)
kinds = ["visual mistake", "any mistake except endings"]
by = {m: g.set_index("photo_no").sort_index() for m, g in lab.groupby("method")}
rng = np.random.default_rng(0)
boots = [rng.choice(np.arange(1, 101), 100) for _ in range(1000)]

print("Captions with a mistake (%):")
print((100 * lab.groupby("method")[kinds].mean()).round().astype(int).to_string())
print("\nDifferences, points (95% range), any mistake except endings:")
for x, y in [("Cteacher", "C100"), ("Cteacher", "A"), ("C100", "A")]:
    d = by[x][kinds[1]] - by[y][kinds[1]]
    lo, hi = np.percentile([d.loc[b].mean() for b in boots], [2.5, 97.5])
    print(f"  {x} minus {y}: {100*d.mean():+.0f} ({100*lo:+.0f} to {100*hi:+.0f})")

ans = pd.concat([pd.read_csv(f, dtype={"best": str}) for f in sorted(glob.glob("human_eval/answers_teacher/rater_*.csv"))])
ans["picked"] = ans.best.map(lab.method).eq("Cteacher").astype(float)
print("\nHow often the Gemma-trained C was picked, by whether its caption has a mistake:")
for k in kinds:
    bad = by["Cteacher"][k]
    groups = [("both", ans)] + list(ans.groupby("rater"))
    for who, g in groups:
        p = g.groupby("photo_no").picked.mean().sort_index()
        line = f"  {k}, {who}: with {100*p[bad == 1].mean():.0f}% ({int(bad.sum())} photos), without {100*p[bad == 0].mean():.0f}%"
        if who == "both":
            s = [p.loc[b].values[bad.loc[b].values == 1].mean() - p.loc[b].values[bad.loc[b].values == 0].mean() for b in boots]
            lo, hi = np.percentile(s, [2.5, 97.5])
            line += f", difference {100*(p[bad == 1].mean() - p[bad == 0].mean()):+.0f} ({100*lo:+.0f} to {100*hi:+.0f})"
        print(line)

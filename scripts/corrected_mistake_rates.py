"""Correct the AI mistake rates of the second evaluation with the person's checks (FINDINGS.md 3.22).

Two random checks by the project author: 20 captions (12 with an AI-marked mistake, 8 without) and 60 more without.
corrected rate = AI rate x share of marks accepted + (1 - AI rate) x share of missed mistakes.
The share accepted is one number for all methods (10 of 12); the share missed is per method.
95% ranges: 20,000 draws; photos are re-picked (paired) and the checked shares are drawn from Beta(k + 0.5, n - k + 0.5).
"fine points" = found mistakes that are only a small difference in wording by the person's own note (marked by Claude):
the calculation is repeated without them.
With --ignore-missing-endings a missing accusative ending is not a mistake (missing_endings.py).
With --accept-endings (the reported rule) tanween on a colour word is not a mistake either (colour_tanween.py).
Usage: python scripts/corrected_mistake_rates.py [--ignore-missing-endings | --accept-endings]
"""
import sys
import numpy as np
import pandas as pd

V = "results/eval_sample_v3_teacher/"
T = ["hallucination", "wrong_action", "wrong_attribute", "grammar", "dialect_or_foreign"]
M = {"A": "A: Translate (English caption, then TranslateGemma 12B)", "C100": "C: LoRA fine-tuning (100% of data)",
     "Cteacher": "C: LoRA fine-tuning (Gemma captions)"}


def read(p):
    return pd.read_csv(p, dtype={"item_id": str}).set_index("item_id")


lab = read(V + "labels_final.csv").join(read(V + "key.csv").method).join(read(V + "blind_items.csv").photo_no)
lists = ["results/missing_ending_only.csv", "results/colour_tanween_only.csv"]
if "--ignore-missing-endings" in sys.argv or "--accept-endings" in sys.argv:
    skip = pd.concat([pd.read_csv(f, dtype=str) for f in (lists if "--accept-endings" in sys.argv else lists[:1])])
    lab.loc[skip.item_id[skip["sample"] == "eval_sample_v3_teacher"], "grammar"] = 0
lab["ai"] = lab[T].max(axis=1)
ai = lab.pivot(index="photo_no", columns="method", values="ai")
c1 = read("human_eval/label_check_teacher/answers_2026-12-31.csv").join(lab[["ai", "method"]])
c1["person"] = [r.ai if r.verdict == "agree" else int(r.first_answer == "yes") for r in c1.itertuples()]
c1["fine_point"] = (c1.index == "008-2").astype(int)
c2 = read("human_eval/label_check_missed/answers_2026-12-31.csv").join(lab[["ai", "method"]])
c2["person"] = (c2.mistake == "yes").astype(int)
marked = c1[c1.ai == 1].person
ok = pd.concat([c1[c1.ai == 0], c2])[["method", "person", "fine_point"]]
print("AI marks accepted:", marked.sum(), "of", len(marked))
rng = np.random.default_rng(0)
N = 20000
picks = rng.integers(0, 100, (N, 100))
for title, found in [("ALL mistakes the person found", ok.person), ("WITHOUT fine points", ok.person * (1 - ok.fine_point))]:
    acc, acc_d = marked.mean(), rng.beta(marked.sum() + .5, len(marked) - marked.sum() + .5, N)
    rate, draw, rows = {}, {}, []
    for m, name in M.items():
        f = found[ok.method == m]
        k, n = int(f.sum()), len(f)
        a, a_d = ai[m].mean(), ai[m].values[picks].mean(1)
        rate[m] = a * acc + (1 - a) * k / n
        draw[m] = a_d * acc_d + (1 - a_d) * rng.beta(k + .5, n - k + .5, N)
        lo, hi = np.percentile(draw[m], [2.5, 97.5])
        rows.append({"Method": name, "AI rate": f"{100*a:.0f}%", "missed by the AI": f"{k} of {n}", "corrected rate": f"{100*rate[m]:.0f}% ({100*lo:.0f}-{100*hi:.0f})"})
    print("\n" + title + "\n" + pd.DataFrame(rows).to_string(index=False))
    for x, y in [("Cteacher", "C100"), ("Cteacher", "A"), ("A", "C100")]:
        lo, hi = np.percentile(draw[x] - draw[y], [2.5, 97.5])
        print(f"  {x} minus {y}: {100*(rate[x]-rate[y]):+.0f} ({100*lo:+.0f} to {100*hi:+.0f})", "clear" if lo > 0 or hi < 0 else "not clear")

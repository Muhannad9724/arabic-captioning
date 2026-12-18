"""Analyse the human-evaluation answers exported from the rating page.

Input: one or more CSV files copied from the page ("Copy all as CSV" for the owner, or
"Copy my answers" from a rater), columns:
  rater,photo_no,item_id,accurate,main_point,fluent,acceptable,best,saved_at
The hidden key (results/eval_sample/key.csv) maps each item_id to its method.

Reports, per method: % "yes" for each question (with a 95% bootstrap interval over photos),
and how often its caption was picked as best. Agreement between raters: Krippendorff's
alpha (nominal) and raw % agreement for each question and for the best-caption choice.

Usage: python human_eval/analyze.py answers.csv [more.csv ...] [--out results/human_eval_summary.csv]
"""
import argparse
import numpy as np
import pandas as pd

QS = ["accurate", "main_point", "fluent", "acceptable"]
NAMES = {"A": "A: Translate (English caption, then OPUS-MT)",
         "B": "B: Zero-shot Arabic (Qwen3-VL-4B, P4)",
         "C100": "C: LoRA fine-tuning (100% of data)"}


def kripp_alpha_nominal(units):
    """units: list of lists, the values given by the raters for one unit (missing left out)."""
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    cats = sorted({v for u in units for v in u}, key=str)
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))  # coincidence matrix
    for u in units:
        m = len(u)
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    o[idx[a], idx[b]] += 1 / (m - 1)
    n_c = o.sum(1); n = n_c.sum()
    d_o = (n - np.trace(o)) / n
    d_e = (n * n - (n_c ** 2).sum()) / (n * (n - 1))
    return 1.0 if d_e == 0 else 1 - d_o / d_e


def pct_agree(units):
    units = [u for u in units if len(u) >= 2]
    pairs = [(a == b) for u in units for i, a in enumerate(u) for b in u[i + 1:]]
    return float(np.mean(pairs)) if pairs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--key", default="results/eval_sample/key.csv")
    ap.add_argument("--out", default="results/human_eval_summary.csv")
    a = ap.parse_args()

    d = pd.concat([pd.read_csv(f, dtype={"item_id": str, "best": str}) for f in a.csv])
    d = d.drop_duplicates(["rater", "item_id"], keep="last")
    key = pd.read_csv(a.key, dtype=str).set_index("item_id")["method"]
    d["method"] = d.item_id.map(key)
    assert d.method.notna().all(), "unknown item_id in the answers"
    d["best_method"] = d.best.map(lambda b: "tie" if b == "tie" else key.get(b, np.nan))
    raters = sorted(d.rater.unique())
    print(f"{len(raters)} raters: {', '.join(map(str, raters))}; "
          f"photos rated by each: {d.groupby('rater').photo_no.nunique().to_dict()}")

    rng = np.random.default_rng(0)
    rows = []
    for m in NAMES:
        s = d[d.method == m]
        row = {"Method": NAMES[m]}
        for q in QS:
            per_photo = s.groupby("photo_no")[q].mean().dropna()
            boots = [rng.choice(per_photo.values, len(per_photo)).mean() for _ in range(1000)]
            row[f"{q} %yes"] = round(100 * per_photo.mean(), 1)
            row[f"{q} 95% CI"] = f"{100*np.percentile(boots, 2.5):.1f}-{100*np.percentile(boots, 97.5):.1f}"
        b = d.drop_duplicates(["rater", "photo_no"]).best_method
        row["picked best %"] = round(100 * (b == m).mean(), 1)
        rows.append(row)
    res = pd.DataFrame(rows)
    ties = d.drop_duplicates(["rater", "photo_no"]).best_method.eq("tie").mean()
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))
    print(f"'All equal' chosen: {100*ties:.1f}%")

    print("\nAgreement between raters (Krippendorff's alpha, nominal; % pairwise agreement):")
    agree = []
    for q in QS:
        units = [g[q].dropna().tolist() for _, g in d.groupby("item_id")]
        agree.append({"question": q, "alpha": round(kripp_alpha_nominal(units), 3), "% agree": round(100 * pct_agree(units), 1)})
    units = [g.best.dropna().tolist() for _, g in d.drop_duplicates(["rater", "photo_no"]).groupby("photo_no")]
    agree.append({"question": "best caption", "alpha": round(kripp_alpha_nominal(units), 3), "% agree": round(100 * pct_agree(units), 1)})
    ag = pd.DataFrame(agree); print(ag.to_string(index=False))
    res.to_csv(a.out, index=False); ag.to_csv(a.out.replace(".csv", "_agreement.csv"), index=False)
    print(f"\nSaved {a.out} and {a.out.replace('.csv', '_agreement.csv')}")


if __name__ == "__main__":
    main()

"""Analyse the human-evaluation answers copied from the rating page.

On each of 100 test photos, raters pick one of the three captions (shown in random order,
method hidden) or "same". The current page asks one question:
  best      - which caption is the best for this photo?
The old page asked three questions, and files from it still work:
  accurate  - which caption matches the photo best?
  arabic    - which caption has the best, most natural Arabic?
  relevant  - which caption mentions the most important things in the photo?
Input CSV columns (from "Copy all" or "Copy my answers"):
  rater,photo_no,best,saved_at     (old page: accurate,arabic,relevant instead of best; answers are item ids like 017-2, or "same")
The hidden key (results/eval_sample_v2/key.csv) maps item ids to methods.
Answers from the old page (A captions by OPUS-MT) are in human_eval/answers_old_version/: analyse those
with --a-name "A (previous translator): Translate (English caption, then OPUS-MT)" and never mix the two.

Reports, per question: how often each method was picked (and "same"), with a 95% bootstrap
interval over photos; agreement between raters: Krippendorff's alpha (nominal) and % agreement.

Usage: python human_eval/analyze.py answers.csv [more.csv ...] [--out results/human_eval_summary.csv]
"""
import argparse
import numpy as np
import pandas as pd

QS = {"best": "Best caption overall", "accurate": "Matches the photo best", "arabic": "Best Arabic", "relevant": "Mentions the most important things"}
NAMES = {"A": "A: Translate (English caption, then TranslateGemma 12B)",
         "B": "B: Zero-shot Arabic (Qwen3-VL-4B, P4)",
         "C100": "C: LoRA fine-tuning (100% of data)",
         "Cteacher": "C: LoRA fine-tuning (Gemma captions)",
         "same": "About the same"}


def kripp_alpha_nominal(units):
    """units: one list per photo with the labels the raters gave (2+ raters needed)."""
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    cats = sorted({v for u in units for v in u})
    ix = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for u in units:
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    o[ix[a], ix[b]] += 1 / (len(u) - 1)
    n_c = o.sum(1); n = n_c.sum()
    d_o = (n - np.trace(o)) / n
    d_e = (n * n - (n_c ** 2).sum()) / (n * (n - 1))
    return 1.0 if d_e == 0 else 1 - d_o / d_e


def pct_agree(units):
    pairs = [a == b for u in units if len(u) >= 2 for i, a in enumerate(u) for b in u[i + 1:]]
    return float(np.mean(pairs)) if pairs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--key", default="results/eval_sample_v2/key.csv")
    ap.add_argument("--a-name", default=NAMES["A"], help="how to call method A in the tables")
    ap.add_argument("--out", default="results/human_eval_summary.csv")
    a = ap.parse_args()
    NAMES["A"] = a.a_name

    d = pd.concat([pd.read_csv(f, dtype=str) for f in a.csv]).drop_duplicates(["rater", "photo_no"], keep="last")
    qs = {q: label for q, label in QS.items() if q in d.columns}  # one question (new page) or three (old page)
    if not qs or ("best" in qs and len(qs) > 1):
        raise SystemExit("Give files from one page version only: 'best', or accurate/arabic/relevant.")
    key = pd.read_csv(a.key, dtype=str).set_index("item_id")["method"].to_dict()
    names = [m for m in NAMES if m == "same" or m in key.values()]   # only the methods of this page
    key["same"] = "same"
    for q in qs:
        d[q] = d[q].map(lambda v: key.get(v) if isinstance(v, str) and v else np.nan)
    print(f"Raters: {d.groupby('rater').photo_no.nunique().to_dict()} (photos answered)")

    rng = np.random.default_rng(0)
    photos = d.photo_no.unique()
    boots = [rng.choice(photos, len(photos)) for _ in range(1000)]
    pos = {p: i for i, p in enumerate(photos)}
    idx = [np.array([pos[p] for p in b]) for b in boots]
    rows = []
    for m in names:
        row = {"Method": NAMES[m]}
        for q, label in qs.items():
            # per photo: how many answers picked m, and how many answers there were
            g = d.dropna(subset=[q]).groupby("photo_no")[q]
            hit = g.apply(lambda s: (s == m).sum()).reindex(photos, fill_value=0).values
            tot = g.size().reindex(photos, fill_value=0).values
            bs = [hit[i].sum() / max(tot[i].sum(), 1) for i in idx]
            row[label] = f"{100*hit.sum()/max(tot.sum(),1):.0f}% ({100*np.percentile(bs, 2.5):.0f}-{100*np.percentile(bs, 97.5):.0f})"
        rows.append(row)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\nHow often each method was picked (95% interval over photos):")
    print(res.to_string(index=False))

    ag = []
    for q, label in qs.items():
        units = [g[q].dropna().tolist() for _, g in d.groupby("photo_no")]
        ag.append({"question": label, "Krippendorff alpha": round(kripp_alpha_nominal(units), 3),
                   "% pairwise agreement": round(100 * pct_agree(units), 1)})
    ag = pd.DataFrame(ag)
    print("\nAgreement between raters:")
    print(ag.to_string(index=False))
    res.to_csv(a.out, index=False)
    ag.to_csv(a.out.replace(".csv", "_agreement.csv"), index=False)
    print(f"\nSaved {a.out} and {a.out.replace('.csv', '_agreement.csv')}")


if __name__ == "__main__":
    main()

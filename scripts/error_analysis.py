"""Error analysis: un-blind the error labels and add automatic checks.

1. Labels (100 test photos x 3 methods, labelled blind by two AI labellers, disputes settled by
   a third, see LABEL_GUIDE.md in the sample folder) are joined with the hidden key, and the
   share of captions with each error type is reported per method, with 95% bootstrap intervals
   (1,000 re-picks of photos, seed 0). Agreement between the two labellers: Cohen's kappa.
2. Automatic checks on ALL 1,000 test captions of each method: Latin letters, other non-Arabic
   letters, empty captions, repeated words, words per caption.

Usage: python scripts/error_analysis.py         (new translator: results/eval_sample_v2/)
       python scripts/error_analysis.py --old   (previous translator, OPUS-MT: results/eval_sample/)
       python scripts/error_analysis.py --teacher   (A, C100 and C trained on Gemma captions:
                                                     results/eval_sample_v3_teacher/)
       add --ignore-missing-endings to not count a missing accusative ending as an error
       (see missing_endings.py; saved as results/error_analysis_{v2,v3_teacher}_rule_*.csv)
       add --accept-endings for the reported rule: also tanween on a colour word is not an error
       (see colour_tanween.py; saved as results/error_analysis_{v2,v3_teacher}_rule2_*.csv)
Outputs: results/error_analysis_v2_{labels,paired,agreement,auto}.csv, with --teacher
results/error_analysis_v3_teacher_*.csv. With --old nothing is saved
(the old tables are results/error_analysis_labels.csv and results/error_analysis_auto.csv).
"""
import argparse
import re
import numpy as np
import pandas as pd

COLS = ["hallucination", "wrong_action", "wrong_attribute", "grammar", "dialect_or_foreign"]
NAMES = {"A": "A: Translate (English caption, then TranslateGemma 12B)",
         "B": "B: Zero-shot Arabic (Qwen3-VL-4B, P4)",
         "C100": "C: LoRA fine-tuning (100% of data)"}
FILES = {"A": "results/test_A_E3_gemma12b.csv", "B": "results/test_B_P4_4B.csv", "C100": "results/test_C100_e3.csv"}


def kappa(x, y):
    po = (x == y).mean(); pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", action="store_true", help="the sample with the previous translator (OPUS-MT)")
    ap.add_argument("--teacher", action="store_true", help="the second evaluation: A, C100 and C trained on Gemma captions")
    ap.add_argument("--ignore-missing-endings", action="store_true", help="a missing accusative ending is not an error")
    ap.add_argument("--accept-endings", action="store_true", help="missing accusative endings and tanween on colour words are not errors")
    args = ap.parse_args()
    old, teacher = args.old, args.teacher
    if old and teacher:
        ap.error("use --old or --teacher, not both")
    if old and (args.ignore_missing_endings or args.accept_endings):
        ap.error("missing endings are listed only for the two newer samples")
    D = "results/eval_sample/" if old else "results/eval_sample_v3_teacher/" if teacher else "results/eval_sample_v2/"
    out = "results/error_analysis_v3_teacher" if teacher else "results/error_analysis_v2"
    if args.accept_endings:
        out += "_rule2"
    elif args.ignore_missing_endings:
        out += "_rule"
    pairs = [("C100", "A"), ("C100", "B"), ("A", "B")]
    if teacher:
        del NAMES["B"], FILES["B"]
        NAMES["Cteacher"] = "C: LoRA fine-tuning (Gemma captions)"
        FILES["Cteacher"] = "results/test_Cteacher_e3.csv"
        pairs = [("Cteacher", "C100"), ("Cteacher", "A"), ("C100", "A")]
    if old:
        NAMES["A"] = "A (previous translator): Translate (English caption, then OPUS-MT)"
        FILES["A"] = "results/test_A_E3_opus.csv"

    def save(table, name):
        if not old:
            table.to_csv(f"{out}_{name}.csv", index=False)

    key = pd.read_csv(D + "key.csv", dtype=str).set_index("item_id").method
    items = pd.read_csv(D + "blind_items.csv", dtype={"item_id": str}).set_index("item_id")
    lab = pd.read_csv(D + "labels_final.csv", dtype={"item_id": str}).set_index("item_id")
    r1 = pd.read_csv(D + "labels_r1.csv", dtype={"item_id": str}).set_index("item_id").loc[lab.index]
    r2 = pd.read_csv(D + "labels_r2.csv", dtype={"item_id": str}).set_index("item_id").loc[lab.index]
    lists = ["results/missing_ending_only.csv", "results/colour_tanween_only.csv"]
    if args.ignore_missing_endings or args.accept_endings:
        skip = pd.concat([pd.read_csv(f, dtype=str) for f in (lists if args.accept_endings else lists[:1])])
        lab.loc[skip.item_id[skip["sample"] == D.split("/")[1]], ["grammar", "case_only"]] = 0
    lab["method"] = key.loc[lab.index]; lab["photo_no"] = items.photo_no.loc[lab.index]
    lab["grammar_lenient"] = lab.grammar * (1 - lab.case_only)   # not counting missing case endings only
    lab["any_visual"] = lab[["hallucination", "wrong_action", "wrong_attribute"]].max(axis=1)
    lab["any_error"] = lab[COLS].max(axis=1)
    show = COLS + ["grammar_lenient", "any_visual", "any_error"]

    print("Agreement between the two blind labellers (before the judge):")
    save(pd.DataFrame([{"error": c, "agree_pct": round(100 * (r1[c] == r2[c]).mean(), 1),
                        "kappa": round(kappa(r1[c], r2[c]), 2)} for c in COLS]), "agreement")
    for c in COLS:
        print(f"  {c:20s} agree {100*(r1[c]==r2[c]).mean():5.1f}%  Cohen's kappa {kappa(r1[c], r2[c]):.2f}")

    rng = np.random.default_rng(0)
    photos = np.array(sorted(lab.photo_no.unique()))
    boots = [rng.choice(photos, len(photos)) for _ in range(1000)]
    rows = []
    for m, name in NAMES.items():
        s = lab[lab.method == m].set_index("photo_no")[show]
        row = {"Method": name, "captions": len(s)}
        for c in show:
            bs = [s.loc[b, c].mean() for b in boots]
            row[c] = f"{100*s[c].mean():.0f}% ({100*np.percentile(bs,2.5):.0f}-{100*np.percentile(bs,97.5):.0f})"
        rows.append(row)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print("\nShare of captions with each error (95% interval), 100 test photos:")
    print(res.to_string(index=False))
    save(res, "labels")

    # paired differences on the same photos for the main columns
    print("\nPaired differences (percentage points, 95% interval; same photos):")
    paired = []
    for x, y in pairs:
        for c in ["any_visual", "grammar", "grammar_lenient", "any_error"]:
            sx = lab[lab.method == x].set_index("photo_no")[c]; sy = lab[lab.method == y].set_index("photo_no")[c]
            d = (sx - sy.loc[sx.index]); bs = [d.loc[b].mean() for b in boots]
            paired.append({"comparison": f"{x} minus {y}", "error": c, "points": round(100 * d.mean()),
                           "low": round(100 * np.percentile(bs, 2.5)), "high": round(100 * np.percentile(bs, 97.5))})
            print(f"  {x:4s} - {y:4s} {c:16s} {100*d.mean():+5.0f}  ({100*np.percentile(bs,2.5):+.0f} to {100*np.percentile(bs,97.5):+.0f})")

    save(pd.DataFrame(paired), "paired")

    # automatic checks on all 1,000 test captions
    auto = []
    for m, f in FILES.items():
        c = pd.read_csv(f).caption.fillna("").astype(str)
        words = c.str.split()
        auto.append({"Method": NAMES[m],
                     "captions": len(c),
                     "with Latin letters": int(c.str.contains(r"[A-Za-z]").sum()),
                     "with other non-Arabic letters": int(c.apply(lambda t: bool(re.search(r"[^\u0600-\u06FF\u0750-\u077F\s\d\.\,\-\(\)\"'!?:؛،A-Za-z]", t))).sum()),
                     "empty": int((c.str.strip() == "").sum()),
                     "repeated word": int(words.apply(lambda w: any(w[i] == w[i + 1] for i in range(len(w) - 1))).sum()),
                     "mean words": round(words.str.len().mean(), 1)})
    au = pd.DataFrame(auto)
    print("\nAutomatic checks, all 1,000 test captions:")
    print(au.to_string(index=False))
    save(au, "auto")


if __name__ == "__main__":
    main()

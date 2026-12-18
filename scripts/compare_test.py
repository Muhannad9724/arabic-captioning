"""Compare final methods on the 1,000 TEST photos: scores and paired bootstrap tests.

Same method as compare_prompts.py (which is dev only): 1,000 random re-picks of the photos,
seed 0; CIDEr word weights stay fixed, so the CIDEr ranges are approximate.

Usage:
    python scripts/compare_test.py "B (AIN-7B)=results/test_B_P4_AIN.csv" "B (Qwen 4B)=results/test_B_P4_4B.csv" \
        "A=results/test_A_E3_opus.csv"
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from compare_prompts import cider_per_image, has_non_arabic  # noqa: E402
from evaluate import compute_scores, load_references  # noqa: E402
from semantic_score import make_scorer, semantic_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="NAME=path.csv")
    a = ap.parse_args()
    refs = load_references("rev", "test")
    images = sorted(refs)
    systems = {}
    for item in a.files:
        name, path = item.split("=", 1)
        df = pd.read_csv(path, keep_default_na=False)
        if sorted(df.image) != images:
            raise SystemExit(f"{path}: photos do not match the 1,000 test photos")
        systems[name] = df.set_index("image").caption.to_dict()

    scorer = make_scorer()
    rows, cider, bert = [], {}, {}
    for name, preds in systems.items():
        s = compute_scores(preds, refs)
        b = semantic_scores(scorer, preds, refs)
        cider[name] = cider_per_image(preds, refs)
        bert[name] = np.array([b[i] for i in images])
        rows.append({"Method": name, "BLEU-1": s["BLEU-1"], "BLEU-4": s["BLEU-4"], "ROUGE-L": s["ROUGE-L"],
                     "CIDEr": s["CIDEr"], "BERTScore": bert[name].mean(),
                     "avg words": np.mean([len(c.split()) for c in preds.values()]),
                     "non-Arabic": sum(has_non_arabic(c) for c in preds.values())})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    picks = np.random.default_rng(0).integers(0, len(images), size=(1000, len(images)))
    names = list(systems)
    print("\nPaired bootstrap (1,000 re-picks of the test photos):")
    for k, x in enumerate(names):
        for y in names[k + 1:]:
            for metric, per in [("CIDEr", cider), ("BERTScore", bert)]:
                d = per[x] - per[y]; boot = d[picks].mean(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                print(f"  {x} - {y} [{metric}]: {d.mean():+.3f} (95% range {lo:+.3f} to {hi:+.3f}); "
                      f"{x} wins {np.mean(boot > 0):.0%} of re-picks")


if __name__ == "__main__":
    main()

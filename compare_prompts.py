"""Compare the zero-shot prompts on the same dev photos.

Usage:
    python compare_prompts.py --limit 100 P1=results/dev100_P1.csv P2=results/dev100_P2.csv

Prints one table (all scores, length, non-Arabic count), a test of whether the
differences are real (paired bootstrap), and a few captions side by side.
Uses the DEV split only.
"""
import argparse
import random

import numpy as np
import pandas as pd
from pycocoevalcap.cider.cider import Cider

from arabic_norm import normalize_arabic
from evaluate import compute_scores, load_references
from semantic_score import make_scorer, semantic_scores


def has_non_arabic(text):
    """True if the caption has any letter outside the Arabic alphabet (digits/punctuation are fine)."""
    return any(ch.isalpha() and not "\u0600" <= ch <= "\u06FF" for ch in text)


def cider_per_image(preds, refs):
    """CIDEr of each photo, as an array in sorted photo order."""
    images = sorted(refs)
    res = {i: [normalize_arabic(preds[i])] for i in images}
    gts = {i: [normalize_arabic(c) for c in refs[i]] for i in images}
    return np.array(Cider().compute_score(gts, res)[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="NAME=path.csv, one per prompt")
    parser.add_argument("--limit", type=int, default=None, help="first N dev photos (sorted by name)")
    parser.add_argument("--skip", type=int, default=0, help="ignore the first N photos (applied before --limit)")
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args()

    refs = load_references("rev", "dev")
    refs = {i: refs[i] for i in sorted(refs)[args.skip:][:args.limit]}
    images = sorted(refs)

    systems = {}
    for item in args.files:
        name, path = item.split("=", 1)
        df = pd.read_csv(path, keep_default_na=False)   # an empty caption stays "", not NaN
        if sorted(df["image"]) != images:
            raise SystemExit(f"{path}: photos do not match the {len(images)} chosen dev photos exactly.")
        systems[name] = df.set_index("image")["caption"].to_dict()

    # Table. The human row scores caption #0 against the other four, so it has 4 references, not 5.
    scorer = make_scorer()
    four = {i: refs[i][1:] for i in images}
    entries = {name: (preds, refs) for name, preds in systems.items()}
    entries["Human"] = ({i: refs[i][0] for i in images}, four)
    rows = []
    for name, (preds, answer_key) in entries.items():
        s = compute_scores(preds, answer_key)
        bert = semantic_scores(scorer, preds, answer_key)
        rows.append({"prompt": name, "BLEU-1": s["BLEU-1"], "BLEU-4": s["BLEU-4"],
                     "ROUGE-L": s["ROUGE-L"], "CIDEr": s["CIDEr"],
                     "BERTScore": sum(bert.values()) / len(bert),
                     "avg words": np.mean([len(c.split()) for c in preds.values()]),
                     "non-Arabic": sum(has_non_arabic(c) for c in preds.values()),
                     "n": s["n_images"]})
    print("\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Paired bootstrap: re-pick the photos many times and see who wins on CIDEr.
    # (Word weights inside CIDEr stay fixed, so this is a good approximation.)
    print("\nIs the CIDEr difference real? (1,000 random re-picks of the photos)")
    per_image = {name: cider_per_image(preds, refs) for name, preds in systems.items()}
    picks = np.random.default_rng(0).integers(0, len(images), size=(1000, len(images)))
    names = list(systems)
    for k, a in enumerate(names):
        for b in names[k + 1:]:
            diff = per_image[a] - per_image[b]
            boot = diff[picks].mean(axis=1)
            low, high = np.percentile(boot, [2.5, 97.5])
            print(f"  {a} - {b}: {diff.mean():+.3f}  (95% range {low:+.3f} to {high:+.3f}); "
                  f"{a} wins {np.mean(boot > 0):.0%} of re-picks")

    print("\nExamples (chosen at random, same photos for every prompt)")
    for img in sorted(random.Random(0).sample(images, args.examples)):
        print(f"\n{img}\n  Human: {refs[img][0]}")
        for name in names:
            print(f"  {name}: {systems[name][img]}")


if __name__ == "__main__":
    main()

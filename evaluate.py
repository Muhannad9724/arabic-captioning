"""Score generated Arabic captions against reference captions.

Usage:
    python evaluate.py --sanity
    python evaluate.py --pred results/my_captions.csv --ref rev --split test

A predictions file is a CSV with two columns: image, caption (one row per image).
--ref chooses the answer key: "rev" (Flickr8k-Rev, main) or "mt" (machine-translated).
"""
import argparse
import random
from pathlib import Path

import pandas as pd
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider

from arabic_norm import normalize_arabic

CAPTIONS = Path("data/processed/captions.csv")


def load_references(ref_source="rev", split="test"):
    """Return {image: [reference captions]} for one dataset and one split."""
    df = pd.read_csv(CAPTIONS)
    df = df[(df["source"] == ref_source) & (df["split"] == split)]
    return df.groupby("image")["caption"].apply(list).to_dict()


def compute_scores(predictions, references):
    """predictions: {image: caption}; references: {image: [captions]}. Returns a dict of scores."""
    images = sorted(set(predictions) & set(references))
    missing = set(references) - set(predictions)
    if missing:
        print(f"Warning: {len(missing)} images have no prediction and are skipped.")

    # Both sides go through the SAME cleaning. Words are split on spaces.
    res = {img: [normalize_arabic(predictions[img])] for img in images}
    gts = {img: [normalize_arabic(c) for c in references[img]] for img in images}

    scores = {}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    for n, value in enumerate(bleu, start=1):
        scores[f"BLEU-{n}"] = value
    scores["ROUGE-L"], _ = Rouge().compute_score(gts, res)
    scores["CIDEr"], _ = Cider().compute_score(gts, res)
    scores["n_images"] = len(images)
    return scores


def print_scores(title, scores):
    print(f"\n{title}")
    for name, value in scores.items():
        print(f"  {name:8s} {value:.3f}" if isinstance(value, float) else f"  {name:8s} {value}")


def sanity_checks():
    refs = load_references("rev", "test")
    images = sorted(refs)

    # 1. Perfect: prediction identical to its single reference -> BLEU-4 must be 1.0
    perfect_refs = {img: [refs[img][0]] for img in images}
    perfect_pred = {img: refs[img][0] for img in images}
    s1 = compute_scores(perfect_pred, perfect_refs)
    print_scores("Test 1 - perfect captions (BLEU-4 should be 1.000)", s1)

    # 2. Nonsense: every prediction is a caption of a DIFFERENT random image -> scores near 0
    random.seed(0)
    shuffled = images[:]
    random.shuffle(shuffled)
    nonsense_pred = {img: refs[other][0] for img, other in zip(images, shuffled)}
    s2 = compute_scores(nonsense_pred, refs)
    print_scores("Test 2 - captions of the wrong image (scores should be low)", s2)

    # 3. Human vs human: caption #0 scored against the other four
    human_pred = {img: refs[img][0] for img in images}
    human_refs = {img: refs[img][1:] for img in images}
    s3 = compute_scores(human_pred, human_refs)
    print_scores("Test 3 - one human vs the other four (human agreement)", s3)

    ok = abs(s1["BLEU-4"] - 1.0) < 1e-6 and s2["CIDEr"] < s3["CIDEr"]
    print("\nSanity checks PASSED." if ok else "\nSanity checks FAILED - tell Claude.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", action="store_true", help="run the three sanity tests")
    parser.add_argument("--pred", help="CSV of predictions with columns image, caption")
    parser.add_argument("--ref", default="rev", choices=["rev", "mt"])
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--limit", type=int, default=None,
                        help="only score the first N photos of the split (sorted by name)")
    args = parser.parse_args()

    if args.sanity:
        sanity_checks()
        return
    preds = pd.read_csv(args.pred).set_index("image")["caption"].to_dict()
    refs = load_references(args.ref, args.split)
    if args.limit:
        refs = {img: refs[img] for img in sorted(refs)[:args.limit]}
    print_scores(f"Scores of {args.pred} against '{args.ref}' references ({args.split})",
                 compute_scores(preds, refs))


if __name__ == "__main__":
    main()
"""Meaning-based score (BERTScore) for Arabic captions, using AraBERT.

BLEU and CIDEr compare exact words. BERTScore compares meaning, so a correct
caption written with different words is not punished as much.

Usage:
    python semantic_score.py --sanity
    python semantic_score.py --pred results/dev100_P1.csv --split dev --limit 100

Each caption is compared with every human caption of its photo; the best match counts.
"""
import argparse
import random

import pandas as pd
from bert_score import BERTScorer

from arabic_norm import normalize_arabic
from evaluate import load_references

# Keep these two fixed: scores from different models or layers cannot be compared.
MODEL = "aubmindlab/bert-base-arabertv02"
LAYER = 9


def make_scorer():
    scorer = BERTScorer(model_type=MODEL, num_layers=LAYER)
    scorer._tokenizer.model_max_length = 512   # AraBERT's limit; captions are far shorter
    return scorer


def semantic_scores(scorer, predictions, references):
    """Return {image: BERTScore F1} for the images that have a prediction."""
    images = sorted(set(predictions) & set(references))
    missing = len(references) - len(images)
    if missing:
        print(f"Warning: {missing} images have no prediction and are skipped.")
    cands = {i: normalize_arabic(predictions[i]) for i in images}
    # A caption with no Arabic at all is empty after cleaning: it scores 0.
    scores = {i: 0.0 for i in images}
    usable = [i for i in images if cands[i]]
    if len(usable) < len(images):
        print(f"Note: {len(images) - len(usable)} captions contain no Arabic and score 0.")
    refs = [[normalize_arabic(c) for c in references[i]] for i in usable]
    _, _, f1 = scorer.score([cands[i] for i in usable], refs)
    scores.update(zip(usable, f1.tolist()))
    return scores


def mean(scores):
    return sum(scores.values()) / len(scores)


def sanity_checks(scorer):
    """Correct human captions must score clearly higher than captions of the wrong photo."""
    refs = load_references("rev", "dev")
    images = sorted(refs)
    others = images[:]
    random.seed(0)
    random.shuffle(others)
    four = {i: refs[i][1:] for i in images}
    right = semantic_scores(scorer, {i: refs[i][0] for i in images}, four)
    wrong = semantic_scores(scorer, {i: refs[o][0] for i, o in zip(images, others)}, four)
    wins = sum(right[i] > wrong[i] for i in images) / len(images)
    print(f"Right photo: {mean(right):.3f}")
    print(f"Wrong photo: {mean(wrong):.3f}")
    print(f"Right beats wrong on {wins:.1%} of {len(images)} dev photos")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", action="store_true")
    parser.add_argument("--pred", help="CSV of predictions with columns image, caption")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--limit", type=int, default=None,
                        help="only score the first N photos of the split (sorted by name)")
    args = parser.parse_args()

    scorer = make_scorer()
    if args.sanity:
        sanity_checks(scorer)
        return
    preds = pd.read_csv(args.pred).set_index("image")["caption"].to_dict()
    refs = load_references("rev", args.split)
    if args.limit:
        refs = {i: refs[i] for i in sorted(refs)[:args.limit]}
    scores = semantic_scores(scorer, preds, refs)
    print(f"BERTScore F1 of {args.pred}: {mean(scores):.3f} ({len(scores)} images)")


if __name__ == "__main__":
    main()

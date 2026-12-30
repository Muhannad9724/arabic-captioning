"""Control for the teacher experiment (FINDINGS.md 3.22): the longest of the 5 Rev captions of each TRAIN photo.

Longest = most words; if two are equal, the one with more letters, then the first one.
Output: results/longest_rev_train.csv (image, caption), read by train_lora.py --captions.
Usage: python scripts/longest_captions.py
"""
import pandas as pd

d = pd.read_csv("data/processed/captions.csv")
d = d[(d.source == "rev") & (d.split == "train")].copy()
d["words"], d["letters"] = d.caption.str.split().str.len(), d.caption.str.len()
best = d.sort_values(["image", "words", "letters", "cap_idx"], ascending=[True, False, False, True]).drop_duplicates("image")
best[["image", "caption"]].to_csv("results/longest_rev_train.csv", index=False)
print(f"{len(best)} photos. Words: all Rev captions {d.words.mean():.2f}, longest {best.words.mean():.2f} "
      f"(min {best.words.min()}, max {best.words.max()}); 8 words or more: {(best.words >= 8).mean():.0%}")

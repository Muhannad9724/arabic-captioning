"""Score the LoRA layers ablation (attention + MLP against attention only) on the 1,000 DEV photos.

The new run is compared with the existing attention-only runs of rank 16 (same rank), 32 and 64 (similar adapter size).
Each run keeps the version (epoch) with the best dev CIDEr, as in scripts/ablation_score.py.
Writes results/ablation_layers.csv (all scored versions) and results/ablation_layers_significance.csv
(paired bootstrap: 1,000 re-picks of photos, seed 0).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablation_score import trainable_params  # noqa: E402
from compare_prompts import cider_per_image, has_non_arabic  # noqa: E402
from evaluate import compute_scores, load_references  # noqa: E402
from semantic_score import make_scorer, semantic_scores  # noqa: E402

NEW = "C: LoRA fine-tuning (25% of data, attention + MLP, rank 16)"
OLD = "C: LoRA fine-tuning (25% of data, attention only, rank {})"
# method, adapter folder, caption files, versions (for the old runs only the version already kept)
RUNS = [(NEW, "lora25_attn_mlp", "C25_attn_mlp", (1, 2, 3)), (OLD.format(16), "lora25", "C25", (3,)),
        (OLD.format(32), "lora25_r32", "C25_r32", (2,)), (OLD.format(64), "lora25_r64", "C25_r64", (2,))]


def main():
    refs = load_references("rev", "dev")
    images = sorted(refs)
    scorer = make_scorer()
    rows, per = [], {}
    for method, folder, name, epochs in RUNS:
        info = json.loads(Path("checkpoints", folder, "training.json").read_text())
        for e in epochs:
            path = f"results/dev1000_{name}_e{e}.csv"
            preds = pd.read_csv(path, keep_default_na=False).set_index("image")["caption"].to_dict()
            if sorted(preds) != images:
                raise SystemExit(f"{path} does not cover exactly the 1,000 dev photos")
            s, bert = compute_scores(preds, refs), semantic_scores(scorer, preds, refs)
            per[(method, e)] = {"CIDEr": cider_per_image(preds, refs), "BERTScore": np.array([bert[i] for i in images])}
            rows.append({"Method": method, "epoch": e, **{m: round(float(s[m]), 4) for m in ("BLEU-1", "BLEU-4", "ROUGE-L", "CIDEr")},
                         "BERTScore": round(float(np.mean(list(bert.values()))), 4),
                         "avg_words": round(float(np.mean([len(c.split()) for c in preds.values()])), 2),
                         "non_arabic": sum(has_non_arabic(c) for c in preds.values()),
                         "trainable_params": trainable_params(f"checkpoints/{folder}", info),
                         "peak_gpu_gb": round(info["peak_gpu_gb"], 1), "train_minutes": round(info["log"][-1]["minutes"], 1),
                         "train_loss": round(info["log"][e - 1]["loss"], 3)})
    every = pd.DataFrame(rows)
    every.to_csv("results/ablation_layers.csv", index=False)
    print(every.to_string(index=False))
    best = int(every[every.Method == NEW].sort_values("CIDEr").epoch.iloc[-1])
    print(f"\nBest new version: epoch {best}. New minus attention only:")
    picks = np.random.default_rng(0).integers(0, len(images), size=(1000, len(images)))
    sig = []
    for method, _, _, (e,) in RUNS[1:]:
        for metric in ("CIDEr", "BERTScore"):
            d = per[(NEW, best)][metric] - per[(method, e)][metric]
            low, high = np.percentile(d[picks].mean(axis=1), [2.5, 97.5])
            sig.append({"compared with": method, "metric": metric, "difference": round(float(d.mean()), 4),
                        "ci95_low": round(float(low), 4), "ci95_high": round(float(high), 4), "clear": bool(low > 0 or high < 0)})
    sig = pd.DataFrame(sig)
    sig.to_csv("results/ablation_layers_significance.csv", index=False)
    print(sig.to_string(index=False))


if __name__ == "__main__":
    main()

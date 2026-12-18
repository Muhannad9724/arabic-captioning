"""Score the LoRA rank ablation on the DEV split with every metric of the main comparison table.

Writes:
  results/ablation_rank_all_versions.csv   every saved version (epoch) of every rank
  results/ablation_rank.csv                one row per rank: the version with the best dev CIDEr
  results/ablation_rank_significance.csv   paired bootstrap between ranks (CIDEr and BERTScore)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from compare_prompts import cider_per_image, has_non_arabic  # noqa: E402
from evaluate import compute_scores, load_references  # noqa: E402
from semantic_score import make_scorer, semantic_scores  # noqa: E402

# rank -> (adapter folder, prefix of the dev caption files)
RUNS = {
    8: ("checkpoints/lora25_r8", "results/dev1000_C25_r8"),
    16: ("checkpoints/lora25", "results/dev1000_C25"),          # the existing 25% run, reused
    32: ("checkpoints/lora25_r32", "results/dev1000_C25_r32"),
    64: ("checkpoints/lora25_r64", "results/dev1000_C25_r64"),
}
EPOCHS = (1, 2, 3)


def trainable_params(folder, info):
    if "trainable_params" in info:
        return info["trainable_params"]
    # The existing rank-16 run predates that field: read it from its training log.
    text = Path("checkpoints/logs/train25.log").read_text(encoding="utf-8", errors="replace")
    return int(re.search(r"trainable params: ([\d,]+)", text).group(1).replace(",", ""))


def main():
    refs = load_references("rev", "dev")
    images = sorted(refs)
    scorer = make_scorer()
    rows, per_image = [], {}
    ready = {rank: run for rank, run in RUNS.items()
             if Path(run[0], "training.json").exists() and all(Path(f"{run[1]}_e{e}.csv").exists() for e in EPOCHS)}
    for rank in RUNS:
        if rank not in ready:
            print(f"Note: rank {rank} is not finished yet and is left out of this scoring.", flush=True)
    for rank, (folder, prefix) in ready.items():
        info = json.loads(Path(folder, "training.json").read_text(encoding="utf-8"))
        for epoch in EPOCHS:
            path = f"{prefix}_e{epoch}.csv"
            preds = pd.read_csv(path, keep_default_na=False).set_index("image")["caption"].to_dict()
            if sorted(preds) != images:
                raise SystemExit(f"{path} does not cover exactly the 1,000 dev photos")
            s = compute_scores(preds, refs)
            bert = semantic_scores(scorer, preds, refs)
            per_image[(rank, epoch)] = (cider_per_image(preds, refs), np.array([bert[i] for i in images]))
            rows.append({
                "rank": rank, "lora_alpha": 2 * rank, "epoch": epoch, "predictions": path,
                **{m: round(float(s[m]), 4) for m in ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "CIDEr")},
                "BERTScore": round(float(np.mean(list(bert.values()))), 4),
                "avg_words": round(float(np.mean([len(c.split()) for c in preds.values()])), 2),
                "non_arabic": sum(has_non_arabic(c) for c in preds.values()),
                "n_images": s["n_images"],
                "trainable_params": trainable_params(folder, info),
                "peak_gpu_gb": round(info["peak_gpu_gb"], 1),
                "train_minutes": round(info["log"][-1]["minutes"], 1),
                "adapter": f"{folder}/epoch{epoch}",
            })
            print(rows[-1], flush=True)
    every = pd.DataFrame(rows)
    every.to_csv("results/ablation_rank_all_versions.csv", index=False)
    # Same rule as the main runs: keep the version with the highest dev CIDEr.
    best = every.loc[every.groupby("rank")["CIDEr"].idxmax()].sort_values("rank")
    best.to_csv("results/ablation_rank.csv", index=False)
    print(best.to_string(index=False))

    picks = np.random.default_rng(0).integers(0, len(images), size=(1000, len(images)))
    chosen = {r.rank: (r.rank, r.epoch) for r in best.itertuples()}
    sig = []
    ranks = sorted(chosen)
    for a, b in [(hi, lo) for i, lo in enumerate(ranks) for hi in ranks[i + 1:]]:
        for k, metric in enumerate(("CIDEr", "BERTScore")):
            diff = per_image[chosen[a]][k] - per_image[chosen[b]][k]
            boot = diff[picks].mean(axis=1)
            low, high = np.percentile(boot, [2.5, 97.5])
            sig.append({"comparison": f"rank {a} - rank {b}", "metric": metric,
                        "difference": round(float(diff.mean()), 4), "ci95_low": round(float(low), 4),
                        "ci95_high": round(float(high), 4), "share_of_repicks_won": round(float(np.mean(boot > 0)), 3),
                        "clear": bool(low > 0 or high < 0)})
    sig = pd.DataFrame(sig)
    sig.to_csv("results/ablation_rank_significance.csv", index=False)
    print(sig.to_string(index=False))


if __name__ == "__main__":
    main()

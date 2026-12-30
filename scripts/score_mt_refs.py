"""Score the final test captions of every method against BOTH kinds of Arabic references.

  rev = Flickr8k-Rev: 5 captions per photo, validated by native speakers (our main references)
  mt  = Arabic Flickr8k (ElJundi et al., 2020): 3 captions per photo, machine-translated from English

The brief asks to keep machine-translated references apart from human-checked ones, so both are reported separately.
Writes results/test_scores_rev_vs_mt_rerun.csv (the original is results/test_scores_rev_vs_mt.csv).

NOTE: this is the run with the PREVIOUS Approach A translator (OPUS-MT). For the new translator see
results/gemma_test_rev5.csv and results/gemma_test_mt.csv, made with scripts/compare_test.py [--refs mt].
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from compare_prompts import cider_per_image  # noqa: E402,F401
from evaluate import compute_scores, load_references  # noqa: E402
from semantic_score import make_scorer, semantic_scores  # noqa: E402

METHODS = {
    "A (previous translator): Translate (English caption, then OPUS-MT)": "results/test_A_E3_opus.csv",
    "B: Zero-shot Arabic (Qwen3-VL-4B, P4)": "results/test_B_P4_4B.csv",
    "C: LoRA fine-tuning (25% of data)": "results/test_C25_e3.csv",
    "C: LoRA fine-tuning (50% of data)": "results/test_C50_e3.csv",
    "C: LoRA fine-tuning (100% of data)": "results/test_C100_e3.csv",
}
for extra in Path("results").glob("test_B_*_AIN.csv"):      # AIN-7B, once it exists
    METHODS["B: Zero-shot Arabic (AIN-7B)"] = str(extra)


def main():
    refs = {"rev": load_references("rev", "test"), "mt": load_references("mt", "test")}
    images = sorted(refs["rev"])
    assert sorted(refs["mt"]) == images, "the two reference sets must cover the same test photos"
    scorer = make_scorer()
    rows = []
    for name, path in METHODS.items():
        preds = pd.read_csv(path, keep_default_na=False).set_index("image")["caption"].to_dict()
        assert sorted(preds) == images, path
        for ref_name, ref in refs.items():
            s = compute_scores(preds, ref)
            bert = semantic_scores(scorer, preds, ref)
            rows.append({"method": name, "references": ref_name, "n_refs_per_photo": len(next(iter(ref.values()))),
                         **{m: round(float(s[m]), 4) for m in ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "CIDEr")},
                         "BERTScore": round(float(np.mean(list(bert.values()))), 4), "n_images": s["n_images"]})
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv("results/test_scores_rev_vs_mt_rerun.csv", index=False)
    wide = out.pivot(index="method", columns="references", values=["CIDEr", "BLEU-4", "BERTScore"])
    print(wide.round(3).to_string())
    for ref_name in ("rev", "mt"):
        order = out[out.references == ref_name].sort_values("CIDEr", ascending=False)["method"].tolist()
        print(f"ranking by CIDEr ({ref_name}):", order)


if __name__ == "__main__":
    main()

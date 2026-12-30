"""How often is the accusative ending written after "wears" (يرتدي)?

Counts only "قميص" (shirt), where the ending is visible in writing: "يرتدي قميصًا" (with) against
"يرتدي قميص" (without). An earlier count also included "سترة" (jacket) and "قبعة" (hat); that was wrong,
because words ending in ة do not normally show this ending in writing.

Also counts "أبيضًا", "أزرقًا", ... : these colour words never take that ending, so writing it is a mistake.
Usage: python scripts/count_case_endings.py
"""
import pandas as pd

WITH = r"يرتدي قميص(?:ا|ًا|اً)(?:\s|$|[.,،])"
WITHOUT = r"يرتدي قميص(?:\s|$|[.,،])"
WRONG_COLOUR = r"(?:أبيض|أسود|أزرق|أحمر|أصفر|أخضر)(?:ًا|اً|ا)(?:\s|$|[.,،])"

caps = pd.read_csv("data/processed/captions.csv")
sets = {"Rev training captions": caps[(caps.split == "train") & (caps.source == "rev")].caption}
for name, path in {"A: Translate (TranslateGemma 12B)": "results/test_A_E3_gemma12b.csv",
                   "A (previous translator, OPUS-MT)": "results/test_A_E3_opus.csv",
                   "B: Zero-shot Arabic (Qwen3-VL-4B, P4)": "results/test_B_P4_4B.csv",
                   "C: LoRA fine-tuning (100% of data)": "results/test_C100_e3.csv"}.items():
    sets[name + ", test"] = pd.read_csv(path).caption
rows = [{"Captions": n, "count": len(s), "shirt without ending": int(s.fillna("").str.contains(WITHOUT).sum()),
         "shirt with ending": int(s.fillna("").str.contains(WITH).sum()),
         "colour with wrong ending": int(s.fillna("").str.contains(WRONG_COLOUR).sum())} for n, s in sets.items()]
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv("results/case_endings.csv", index=False)

"""Build the page where a person looks for mistakes the AI missed (FINDINGS.md 3.22).

Uses sample.csv (made by sample.py). The page does not name the methods. The AI's opinion is shown in Arabic after the answer.
Output: index.html and img/ (Flickr8k photos, both git-ignored).
Usage: python human_eval/label_check_missed/sample.py && python human_eval/label_check_missed/build.py
"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image

V, OUT = Path("results/eval_sample_v3_teacher"), Path("human_eval/label_check_missed")


def read(p):
    return pd.read_csv(p, dtype={"item_id": str}).set_index("item_id")


s = read(OUT / "sample.csv").join(read(V / "blind_items.csv").caption)
reason = read(V / "reasons_ar.csv").reason_ar
(OUT / "img").mkdir(exist_ok=True)
items = []
for r in s.itertuples():
    f = f"img/p{r.photo_no:03d}.jpg"
    x = Image.open(f"data/images/Flicker8k_Dataset/{r.image}").convert("RGB")
    x.thumbnail((800, 800))
    x.save(OUT / f, "JPEG", quality=80)
    items.append({"id": r.Index, "cap": r.caption, "why": reason.get(r.Index, ""), "img": f})
data = "[\n" + ",\n".join(json.dumps(i, ensure_ascii=False).replace("<", "\\u003c") for i in items) + "\n]"
t = (OUT / "template.html").read_text()
assert t.count("/*ITEMS*/[]") == 1
(OUT / "index.html").write_text(t.replace("/*ITEMS*/[]", data))
print(len(items), "captions,", len(list((OUT / "img").iterdir())), "photo files")

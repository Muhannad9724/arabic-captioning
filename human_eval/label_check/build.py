"""Build the page where a person checks a small sample of the AI error labels (FINDINGS.md 3.21).

Sample: 20 of the 300 captions, all from different photos. For each method: 3 captions where the AI marked
at least one error and 3 where it marked none (random, seed 42).
Plus one random caption with each of two rare error types that the 18 missed: hallucination, and dialect or foreign.
Then shuffled. The page does not name the method.
The sample has far more errors than the full set by design, so report captions with and without AI errors separately
(column "part" in sample.csv marks the two extra captions).
Output: human_eval/label_check/index.html (contains Flickr8k photos, so git-ignored) and sample.csv.
Usage: python human_eval/label_check/build.py
"""
import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

V = Path("results/eval_sample_v2")
OUT = Path("human_eval/label_check")
TYPES = ["hallucination", "wrong_action", "wrong_attribute", "grammar", "dialect_or_foreign"]
lab = pd.read_csv(V / "labels_final.csv").merge(pd.read_csv(V / "blind_items.csv"), on="item_id").merge(
    pd.read_csv(V / "key.csv"), on="item_id")
notes = [pd.read_csv(V / f"labels_r{i}.csv").fillna("").set_index("item_id").note for i in (1, 2)]
lab["err"] = lab[TYPES].max(axis=1)
rng = np.random.default_rng(42)
pick, used = [], set()
for m in sorted(lab.method.unique()):
    for e in (1, 0):
        pool = lab[(lab.method == m) & (lab.err == e) & ~lab.photo_no.isin(used)]
        got = pool.iloc[rng.choice(len(pool), 3, replace=False)]
        used |= set(got.photo_no)
        pick.append(got)
for t in ("hallucination", "dialect_or_foreign"):
    pool = lab[(lab[t] == 1) & ~lab.photo_no.isin(used)]
    got = pool.iloc[rng.choice(len(pool), 1)].assign(part=f"extra: {t}")
    used |= set(got.photo_no)
    pick.append(got)
s = pd.concat(pick)
s["part"] = s.part.fillna("random")
s = s.iloc[rng.permutation(len(s))]
items = []
for r in s.itertuples():
    im = Image.open(f"data/images/Flicker8k_Dataset/{r.image}").convert("RGB")
    im.thumbnail((800, 800))
    b = io.BytesIO(); im.save(b, "JPEG", quality=80)
    why = [f"Labeller {i}: {n[r.item_id]}" for i, n in enumerate(notes, 1) if n[r.item_id]]
    if r.decided_by == "judge":
        why.append("The two labellers disagreed, so a third AI decided" + (f": {r.judge_note}" if isinstance(r.judge_note, str) else "."))
    items.append({"id": r.item_id, "cap": r.caption, "ai": [t for t in TYPES if getattr(r, t)], "why": why,
                  "img": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()})
html = (OUT / "template.html").read_text().replace("/*ITEMS*/[]", json.dumps(items, ensure_ascii=False).replace("<", "\\u003c"))
(OUT / "index.html").write_text(html)
s[["item_id", "photo_no", *TYPES, "decided_by", "part"]].to_csv(OUT / "sample.csv", index=False)
print(s.groupby(["method", "err"]).size().to_dict(), s.photo_no.nunique(), "photos;", s[TYPES].sum().to_dict(), f"{len(html)/1e6:.1f} MB")
for i in items: print(i["id"], i["cap"], i["ai"], i["why"])

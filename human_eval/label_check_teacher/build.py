"""Build the page where a person checks the AI error labels of the second evaluation (FINDINGS.md 3.22).

Part 1: 20 random captions from 20 different photos (seed 42), shuffled. Gemma-trained C: 6 with an AI-marked
mistake and 4 without; A and C100: 3 and 2 each. The person first says if they see a mistake, then sees the AI's answer.
Part 2 (optional): every other caption where the AI marked a mistake, shuffled.
The page does not name the methods. Part 1 has more mistakes than the full set by design, so report captions with and
without AI-marked mistakes separately.
Output: index.html and img/ (Flickr8k photos, both git-ignored) and sample.csv.
Usage: python human_eval/label_check_teacher/build.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

V = Path("results/eval_sample_v3_teacher")
OUT = Path("human_eval/label_check_teacher")
TYPES = ["hallucination", "wrong_action", "wrong_attribute", "grammar", "dialect_or_foreign"]


def read(name):
    return pd.read_csv(V / name, dtype={"item_id": str})


lab = read("labels_final.csv").merge(read("blind_items.csv"), on="item_id").merge(read("key.csv")[["item_id", "method"]], on="item_id")
notes = [read(f"labels_r{i}.csv").fillna("").set_index("item_id").note for i in (1, 2)]
lab["err"] = lab[TYPES].max(axis=1)
rng = np.random.default_rng(42)
pick, used = [], set()
for m, n_err, n_ok in [("Cteacher", 6, 4), ("A", 3, 2), ("C100", 3, 2)]:
    for e, n in ((1, n_err), (0, n_ok)):
        pool = lab[(lab.method == m) & (lab.err == e) & ~lab.photo_no.isin(used)]
        got = pool.iloc[rng.choice(len(pool), n, replace=False)]
        used |= set(got.photo_no)
        pick.append(got)
p1 = pd.concat(pick)
p1 = p1.iloc[rng.permutation(len(p1))].assign(part=1)
p2 = lab[(lab.err == 1) & ~lab.item_id.isin(p1.item_id)]
p2 = p2.iloc[rng.permutation(len(p2))].assign(part=2)
s = pd.concat([p1, p2])
(OUT / "img").mkdir(exist_ok=True)
names = {im: f"img/p{no:03d}.jpg" for im, no in zip(s.image, s.photo_no)}
for im, f in names.items():
    x = Image.open(f"data/images/Flicker8k_Dataset/{im}").convert("RGB")
    x.thumbnail((800, 800))
    x.save(OUT / f, "JPEG", quality=80)
items = []
for r in s.itertuples():
    why = [f"Labeller {i}: {n[r.item_id]}" for i, n in enumerate(notes, 1) if n[r.item_id]]
    if r.decided_by == "judge":
        why.append("The two labellers disagreed, so a third AI decided" + (f": {r.judge_note}" if isinstance(r.judge_note, str) else "."))
    items.append({"id": r.item_id, "part": r.part, "cap": r.caption, "ai": [t for t in TYPES if getattr(r, t)], "why": why, "img": names[r.image]})
data = "[\n" + ",\n".join(json.dumps(i, ensure_ascii=False).replace("<", "\\u003c") for i in items) + "\n]"
t = (OUT / "template.html").read_text()
assert t.count("/*ITEMS*/[]") == 1
(OUT / "index.html").write_text(t.replace("/*ITEMS*/[]", data))
s[["item_id", "photo_no", "part", *TYPES, "case_only", "decided_by"]].to_csv(OUT / "sample.csv", index=False)
print(s.groupby(["part", "method", "err"]).size().to_dict(), p1.photo_no.nunique(), "photos in part 1;", len(names), "photo files")

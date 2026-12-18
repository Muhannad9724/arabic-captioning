"""Build the human-evaluation website files from results/eval_sample/blind_items.csv.
Writes human_eval/site/items.json (ids + caption text only, NO method names) and
human_eval/site/img/NNN.jpg (photos resized to 640 px; not committed: Flickr8k photos
must not be redistributed). Run: python human_eval/build_site.py
"""
import json
from pathlib import Path
import pandas as pd
from PIL import Image

items = pd.read_csv("results/eval_sample/blind_items.csv").fillna("")
site = Path("human_eval/site"); (site / "img").mkdir(parents=True, exist_ok=True)
photos = []
for p, g in items.groupby("photo_no"):
    name = f"img/{p:03d}.jpg"
    im = Image.open(f"data/images/Flicker8k_Dataset/{g.image.iloc[0]}").convert("RGB")
    im.thumbnail((640, 640)); im.save(site / name, quality=82)
    photos.append({"p": int(p), "img": name,
                   "caps": [{"id": r.item_id, "t": r.caption} for r in g.itertuples()]})
(site / "items.json").write_text(json.dumps(photos, ensure_ascii=False))
print(len(photos), "photos ->", site)

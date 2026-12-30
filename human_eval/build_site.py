"""Build the human-evaluation page: one self-contained HTML file with the 100 photos inside it.

Reads results/eval_sample_v2/blind_items.csv (ids + caption text, NO method names), shrinks each
photo to 560 px, and puts photos and captions into human_eval/site/template.html.
Output: human_eval/site/index.html. It contains Flickr8k photos, so it is git-ignored
(the photos must not be redistributed); rebuild it with: python human_eval/build_site.py

Publishing: the page stores answers in the collection "answers_v4" (the old page used "answers").
The published page must declare these database rules, next to the old ones:
  {"path": "answers_v4", "read": "admin", "write": "owner"}
  {"path": "answers_v4/{self}", "read": "interact", "write": "interact"}
"""
import base64
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image

items = pd.read_csv("results/eval_sample_v2/blind_items.csv").fillna("")
site = Path("human_eval/site")
photos = []
for p, g in items.groupby("photo_no"):
    im = Image.open(f"data/images/Flicker8k_Dataset/{g.image.iloc[0]}").convert("RGB")
    im.thumbnail((560, 560))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=78)
    photos.append({"p": int(p), "img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                   "caps": [{"id": r.item_id, "t": r.caption} for r in g.itertuples()]})
data = json.dumps(photos, ensure_ascii=False).replace("<", "\\u003c")
html = (site / "template.html").read_text().replace("/*PHOTOS*/[]", data)
(site / "index.html").write_text(html)
print(len(photos), "photos ->", site / "index.html", f"({len(html)/1e6:.1f} MB)")

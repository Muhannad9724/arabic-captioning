"""Build the human-evaluation page: one self-contained HTML file with the 100 photos inside it.

Reads results/eval_sample_v2/blind_items.csv (ids + caption text, NO method names), shrinks each
photo to 560 px, and puts photos and captions into human_eval/site/template.html.
Output: human_eval/site/index.html. It contains Flickr8k photos, so it is git-ignored
(the photos must not be redistributed); rebuild it with: python human_eval/build_site.py

Publishing: the page stores answers in the collection "answers_v4" (the old page used "answers").
The published page must declare these database rules, next to the old ones:
  {"path": "answers_v4", "read": "admin", "write": "owner"}
  {"path": "answers_v4/{self}", "read": "interact", "write": "interact"}

--teacher builds the second page (FINDINGS.md 3.22: A, C100, C trained on Gemma captions; 100 other photos) from
results/eval_sample_v3_teacher/ into human_eval/site_teacher/index.html. It is a separate artifact with its own
collection "answers_teacher" (same two rules, with that name).

--final builds the last page (FINDINGS.md 3.25: all four methods, 100 other photos, raters from outside the project) from
results/eval_sample_v4_final/ into human_eval/site_final/index.html, with its own collection "answers_final".
The file also works without claude.ai: raters open it in a browser and send back the text from "نسخ إجاباتي".
"""
import argparse
import base64
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", action="store_true", help="the page of the teacher experiment")
ap.add_argument("--final", action="store_true", help="the page of the last evaluation, with four captions per photo")
args = ap.parse_args()
teacher, final = args.teacher, args.final
assert not (teacher and final), "use --teacher or --final, not both"
items = pd.read_csv(f"results/eval_sample_{'v4_final' if final else 'v3_teacher' if teacher else 'v2'}/blind_items.csv").fillna("")
site = Path("human_eval/site")
out = Path("human_eval/site_final" if final else "human_eval/site_teacher" if teacher else site)
out.mkdir(exist_ok=True)
photos = []
for p, g in items.groupby("photo_no"):
    im = Image.open(f"data/images/Flicker8k_Dataset/{g.image.iloc[0]}").convert("RGB")
    im.thumbnail((560, 560))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=78)
    photos.append({"p": int(p), "img": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                   "caps": [{"id": r.item_id, "t": r.caption} for r in g.itertuples()]})
data = json.dumps(photos, ensure_ascii=False).replace("<", "\\u003c")
html = (site / "template.html").read_text().replace("/*PHOTOS*/[]", data)
if teacher:                                     # own browser key and collection, so answers cannot mix
    for a, b in [("arcap-human-eval-v4", "arcap-human-eval-teacher"), ('COL = "answers_v4"', 'COL = "answers_teacher"'),
                 ("<title>أي وصف أفضل؟</title>", "<title>أي وصف أفضل؟ (٢)</title>"),
                 ("<h1>أي وصف أفضل؟<small>", "<h1>أي وصف أفضل؟ (٢)<small>")]:
        assert html.count(a) == 1, a
        html = html.replace(a, b)
if final:
    for a, b in [("arcap-human-eval-v4", "arcap-human-eval-final"), ('COL = "answers_v4"', 'COL = "answers_final"'),
                 ("<title>أي وصف أفضل؟</title>", "<title>أي وصف أفضل؟ (٣)</title>"),
                 ("<h1>أي وصف أفضل؟<small>", "<h1>أي وصف أفضل؟ (٣)<small>"),
                 ("with three Arabic captions", "with four Arabic captions"),
                 ("واقرأ الأوصاف الثلاثة", "واقرأ الأوصاف الأربعة")]:
        assert html.count(a) == 1, a
        html = html.replace(a, b)
(out / "index.html").write_text(html)
print(len(photos), "photos ->", out / "index.html", f"({len(html)/1e6:.1f} MB)")

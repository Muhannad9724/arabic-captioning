"""Build the page where a person checks the teacher's first 30 captions (training photos only).
Output: human_eval/teacher_check/index.html (contains Flickr8k photos, so git-ignored).
Usage: python human_eval/teacher_check/build.py
"""
import base64, io, json, sys
from pathlib import Path
import pandas as pd
from PIL import Image
sys.path.insert(0, "scripts")
from teacher_captions import train_photos

new = pd.read_csv("results/teacher_gemma4_31b_prompt2_train.csv").set_index("image").caption
cur = pd.read_csv("data/processed/captions.csv").query("source=='rev'").groupby("image").caption.first()
items = []
for n, image in enumerate(train_photos()[:30], 1):
    im = Image.open(f"data/images/Flicker8k_Dataset/{image}").convert("RGB"); im.thumbnail((700, 700))
    b = io.BytesIO(); im.save(b, "JPEG", quality=80)
    items.append({"cap": new[image], "old": cur[image], "img": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()})
    print(n, image, len(new[image].split()), new[image])
d = Path("human_eval/teacher_check")
(d / "index.html").write_text((d / "template.html").read_text(encoding="utf-8").replace("/*ITEMS*/[]", json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")), encoding="utf-8")

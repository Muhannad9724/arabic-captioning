"""Pick 100 test photos and build a blind caption sheet for error analysis and human evaluation.

Each photo gets its three final captions (A, B, C100) in a random order, under neutral ids
(e.g. 017-2). The key that maps ids to methods is written to a separate file, so labellers
and raters never see which method wrote a caption.

Usage: python scripts/make_eval_sample.py
Outputs (results/eval_sample/):
  blind_items.csv   item_id, photo_no, image, caption        <- given to labellers / raters
  key.csv           item_id, method                          <- kept hidden until scoring
"""
from pathlib import Path
import numpy as np
import pandas as pd

N_PHOTOS = 100
SEED = 0
METHODS = {  # code -> saved test predictions (final settings)
    "A": "results/test_A_E3_opus.csv",
    "B": "results/test_B_P4_4B.csv",
    "C100": "results/test_C100_e3.csv",
}

out = Path("results/eval_sample"); out.mkdir(parents=True, exist_ok=True)
preds = {m: pd.read_csv(f).set_index("image")["caption"].fillna("") for m, f in METHODS.items()}
caps = pd.read_csv("data/processed/captions.csv")
test_images = sorted(caps[caps.split == "test"].image.unique())
assert len(test_images) == 1000 and all(len(p) == 1000 for p in preds.values())

rng = np.random.default_rng(SEED)
photos = sorted(rng.choice(test_images, N_PHOTOS, replace=False))
items, key = [], []
for i, img in enumerate(photos, 1):
    order = rng.permutation(list(METHODS))
    for j, m in enumerate(order, 1):
        iid = f"{i:03d}-{j}"
        items.append({"item_id": iid, "photo_no": i, "image": img, "caption": preds[m][img]})
        key.append({"item_id": iid, "method": m})
pd.DataFrame(items).to_csv(out / "blind_items.csv", index=False)
pd.DataFrame(key).to_csv(out / "key.csv", index=False)
print(f"{N_PHOTOS} photos, {len(items)} captions -> {out}/blind_items.csv (key in {out}/key.csv)")

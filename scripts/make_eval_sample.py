"""Pick 100 test photos and build a blind caption sheet for error analysis and human evaluation.

Each photo gets its three final captions (A, B, C100) in a random order, under neutral ids
(e.g. 017-2). The key that maps ids to methods is written to a separate file, so labellers
and raters never see which method wrote a caption.

Usage: python scripts/make_eval_sample.py            (current sample, new translator)
       python scripts/make_eval_sample.py --a-file results/test_A_E3_opus.csv --out results/eval_sample   (old sample)
       python scripts/make_eval_sample.py --teacher   (100 NEW test photos; A, C100 and C trained on Gemma captions; FINDINGS.md 3.22)
       python scripts/make_eval_sample.py --final     (100 NEW test photos; all four methods A, B, C100, Cteacher; FINDINGS.md 3.25)
The seed fixes the photos and the order, so only the A captions differ between the two samples.
An existing sample is never overwritten.
Outputs (results/eval_sample_v2/):
  blind_items.csv   item_id, photo_no, image, caption        <- given to labellers / raters
  key.csv           item_id, method                          <- kept hidden until scoring
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

N_PHOTOS = 100
SEED = 0
ap = argparse.ArgumentParser()
ap.add_argument("--a-file", default="results/test_A_E3_gemma12b.csv", help="Approach A test captions")
ap.add_argument("--out", default="results/eval_sample_v2")
ap.add_argument("--teacher", action="store_true", help="new sample for the teacher experiment, without the photos rated before")
ap.add_argument("--final", action="store_true", help="last evaluation: all four methods, without the photos rated before")
args = ap.parse_args()
if args.teacher and args.final:
    ap.error("use --teacher or --final, not both")
METHODS = {  # code -> saved test predictions (final settings)
    "A": args.a_file,
    "B": "results/test_B_P4_4B.csv",
    "C100": "results/test_C100_e3.csv",
}
if args.teacher:
    del METHODS["B"]
    METHODS["Cteacher"] = "results/test_Cteacher_e3.csv"
    args.out = "results/eval_sample_v3_teacher"
if args.final:
    METHODS["Cteacher"] = "results/test_Cteacher_e3.csv"
    args.out = "results/eval_sample_v4_final"

out = Path(args.out)
if (out / "key.csv").exists():
    raise SystemExit(f"{out} already holds a sample; samples are never overwritten")
out.mkdir(parents=True, exist_ok=True)
preds = {m: pd.read_csv(f).set_index("image")["caption"].fillna("") for m, f in METHODS.items()}
caps = pd.read_csv("data/processed/captions.csv")
test_images = sorted(caps[caps.split == "test"].image.unique())
assert len(test_images) == 1000 and all(len(p) == 1000 for p in preds.values())

if args.teacher:
    rated = set(pd.read_csv("results/eval_sample_v2/blind_items.csv").image)
    test_images = [i for i in test_images if i not in rated]
    assert len(test_images) == 900
if args.final:
    rated = {i for s in ("v2", "v3_teacher") for i in pd.read_csv(f"results/eval_sample_{s}/blind_items.csv").image}
    test_images = [i for i in test_images if i not in rated]
    assert len(test_images) == 800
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

"""Ask a strong model on Amazon Bedrock (the "teacher") for one Arabic caption per TRAINING photo.

The captions are for a new fine-tuning run (FINDINGS.md 5). Only photos from the official train split are used;
the script stops if a dev or test photo appears. The teacher sees the photo and the prompt, not the file name or old captions.
Login: the machine's IAM role (no key in the code). Safe to stop and start again: finished photos are skipped.

Usage:
    python scripts/teacher_captions.py --limit 30 --dry-run     # checks only, sends nothing
    python scripts/teacher_captions.py --limit 30 --max-usd 1   # the 30-photo trial
    python scripts/teacher_captions.py --max-usd 14             # all 6,000 (the trial photos come first)
"""
import argparse
import csv
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import pandas as pd

MODEL = "us.openai.gpt-6.1-terra"          # US-only routing
PRICE_IN, PRICE_OUT = 1.10, 5.50           # USD per 1M tokens, AWS model card, 2026-12-30
IMAGES = Path("data/images/Flicker8k_Dataset")
SPLITS = Path("data/raw")
PROMPT = (
    "اكتب جملة واحدة بالعربية الفصحى تصف هذه الصورة، من 8 إلى 12 كلمة.\n"
    "اذكر من أو ما في الصورة، وماذا يفعل، وأين، مع أهم التفاصيل الواضحة مثل الألوان أو الملابس أو العدد.\n"
    "لا تذكر إلا ما تراه بوضوح، ولا تخمّن.\n"
    "اكتب بلغة طبيعية كما يكتب العربي، والتزم بقواعد النحو، ومنها تنوين النصب (مثل: يرتدي قميصًا أحمر).\n"
    "لا تشكّل الكلمات تشكيلًا كاملًا. اكتب الجملة فقط."
)
FIELDS = ["image", "caption", "stop", "tokens_in", "tokens_out"]


def train_photos():
    """All train photos in one fixed random order, after checking them against the official split files."""
    names = {s: set((SPLITS / f"Flickr_8k.{s}Images.txt").read_text(encoding="utf-8").split()) for s in ("train", "dev", "test")}
    df = pd.read_csv("data/processed/captions.csv")
    photos = sorted(df[(df.source == "rev") & (df.split == "train")].image.unique())
    bad = set(photos) & (names["dev"] | names["test"])
    if bad or not set(photos) <= names["train"]:
        raise SystemExit(f"STOP: {len(bad)} dev/test photos in the list, or photos outside the train split")
    random.Random(1).shuffle(photos)
    return photos


def ask(client, image, effort):
    """One request. Returns a row for the CSV file."""
    r = client.converse(
        modelId=MODEL,
        messages=[{"role": "user", "content": [
            {"text": PROMPT}, {"image": {"format": "jpeg", "source": {"bytes": (IMAGES / image).read_bytes()}}}]}],
        inferenceConfig={"maxTokens": 2000},
        additionalModelRequestFields={"reasoning": {"effort": effort}})
    text = " ".join(p["text"] for p in r["output"]["message"]["content"] if "text" in p)
    return {"image": image, "caption": re.sub(r"\s+", " ", text).strip(), "stop": r["stopReason"],
            "tokens_in": r["usage"]["inputTokens"], "tokens_out": r["usage"]["outputTokens"]}


def cost(rows):
    return sum(int(r["tokens_in"]) * PRICE_IN + int(r["tokens_out"]) * PRICE_OUT for r in rows) / 1e6


def run(client, todo, out, spent, max_usd, workers, effort):
    """Ask for all photos, save each answer at once, and stop before the money limit."""
    lock, state = Lock(), {"usd": spent, "n": 0, "failed": 0}
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()

        def one(image):
            with lock:
                if state["usd"] >= max_usd or state["failed"] >= 5:
                    return
            try:
                row = ask(client, image, effort)
            except Exception as e:                       # not saved, so the next start tries this photo again
                with lock:
                    state["failed"] += 1
                    print(f"FAILED {image}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            with lock:
                state["usd"] += cost([row]); state["n"] += 1
                if row["caption"] and row["stop"] == "end_turn":
                    w.writerow(row); f.flush()
                else:
                    state["failed"] += 1
                    print(f"NOT SAVED {image}: stop={row['stop']}", flush=True)
                if state["n"] % 100 == 0:
                    print(f"{state['n']} done, ${state['usd']:.2f}", flush=True)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, todo))
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="only the first N photos of the fixed order")
    p.add_argument("--out", default="results/teacher_gpt61terra_train.csv")
    p.add_argument("--max-usd", type=float, default=1.0, help="stop when this much is spent (all runs of this file together)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--effort", default="low", help="how long the teacher thinks before answering")
    p.add_argument("--region", default="us-east-1")
    p.add_argument("--dry-run", action="store_true", help="check the photos and the plan, send nothing")
    a = p.parse_args()

    out = Path(a.out)
    photos = train_photos()[:a.limit]
    old = list(csv.DictReader(open(out, encoding="utf-8"))) if out.exists() else []
    done = {r["image"] for r in old}
    todo = [x for x in photos if x not in done]
    missing = [x for x in todo if not (IMAGES / x).exists()]
    print(f"{len(photos)} train photos, {len(done & set(photos))} done, {len(todo)} to go, {len(missing)} files missing. "
          f"No dev or test photos. Spent so far ${cost(old):.2f}, limit ${a.max_usd:.2f}.")
    if missing:
        raise SystemExit("STOP: photo files are missing")
    if a.dry_run:
        return
    import boto3
    from botocore.config import Config
    client = boto3.client("bedrock-runtime", region_name=a.region,
                          config=Config(retries={"mode": "adaptive", "max_attempts": 8}, read_timeout=120))
    t = time.time()
    s = run(client, todo, out, cost(old), a.max_usd, a.workers, a.effort)
    print(f"Finished: {s['n']} answers, {s['failed']} problems, ${s['usd']:.2f} in total, {time.time() - t:.0f} s. File: {out}")


if __name__ == "__main__":
    main()

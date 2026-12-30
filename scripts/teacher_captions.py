"""Ask Gemma 4 31B on Amazon Bedrock (the "teacher") for one Arabic caption per TRAINING photo.

The captions are for a new fine-tuning run (FINDINGS.md 5). Only photos from the official train split are used;
the script stops if a dev or test photo appears. The teacher sees the photo and the prompt, not the file name or old captions.
Login: the machine's IAM role (no key in the code). It needs the permission bedrock-mantle:CreateInference. Safe to stop and start again: finished photos are skipped.

Usage:
    python scripts/teacher_captions.py --limit 30 --dry-run     # checks only, sends nothing
    python scripts/teacher_captions.py --limit 30 --max-usd 1   # the 30-photo trial
    python scripts/teacher_captions.py --max-usd 3              # all 6,000 (the trial photos come first)
"""
import argparse
import base64
import csv
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import pandas as pd

MODEL = "google.gemma-4-31b"               # Apache 2.0 licence
URL = "https://bedrock-mantle.{region}.api.aws/openai/v1/chat/completions"   # the only AWS address that serves Gemma 4
PRICE_IN, PRICE_OUT = 0.14, 0.40           # USD per 1M tokens, AWS price page (us-east-1), 2026-12-30
IMAGES = Path("data/images/Flicker8k_Dataset")
SPLITS = Path("data/raw")
# Second version. The first one had the example "يرتدي قميصًا أحمر", and 23 of 30 trial captions then described clothes.
PROMPT = (
    "اكتب جملة واحدة بالعربية الفصحى تصف هذه الصورة، من 8 إلى 12 كلمة.\n"
    "ابدأ بأهم ما في الصورة: من أو ما فيها، وماذا يفعل، وأين.\n"
    "ثم أضف تفصيلًا واحدًا أو اثنين مما يظهر فعلًا ويميّز المشهد. لا تذكر الملابس أو ألوانها إلا إذا كانت لافتة أو مهمة في الصورة.\n"
    "لا تذكر عددًا إلا إذا كان واضحًا تمامًا. لا تذكر إلا ما تراه بوضوح، ولا تخمّن.\n"
    "اكتب وصفًا محايدًا بلا مشاعر ولا مبالغة ولا عبارات إنشائية.\n"
    "اكتب بلغة طبيعية كما يكتب العربي، والتزم بقواعد النحو والإملاء، ومنها كتابة تنوين النصب.\n"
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


class Client:
    """Sends signed requests to the bedrock-mantle address, and tries again when AWS is busy."""

    def __init__(self, region, service="bedrock-mantle", tries=6):
        import boto3
        self.url, self.region, self.service, self.tries = URL.format(region=region), region, service, tries
        self.login = boto3.Session().get_credentials()
        if self.login is None:
            raise SystemExit("STOP: this machine has no AWS login. Attach the IAM role first.")

    def send(self, body):
        import requests
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest
        data = json.dumps(body).encode()
        for n in range(self.tries):
            req = AWSRequest("POST", self.url, data=data, headers={"Content-Type": "application/json"})
            SigV4Auth(self.login.get_frozen_credentials(), self.service, self.region).add_auth(req)
            r = requests.post(self.url, data=data, headers=dict(req.headers), timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (429, 500, 502, 503, 504) or n == self.tries - 1:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            time.sleep(2 ** n + random.random())


def ask(client, image, effort):
    """One request. Returns a row for the CSV file."""
    photo = base64.b64encode((IMAGES / image).read_bytes()).decode()
    r = client.send({
        "model": MODEL, "max_completion_tokens": 2000, "reasoning_effort": effort,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{photo}"}},
            {"type": "text", "text": PROMPT}]}]})
    answer = r["choices"][0]
    return {"image": image, "caption": re.sub(r"\s+", " ", answer["message"]["content"] or "").strip(),
            "stop": answer["finish_reason"],
            "tokens_in": r["usage"]["prompt_tokens"], "tokens_out": r["usage"]["completion_tokens"]}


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
                if row["caption"] and row["stop"] == "stop":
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
    p.add_argument("--out", default="results/teacher_gemma4_31b_prompt2_train.csv")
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
    client = Client(a.region)
    t = time.time()
    s = run(client, todo, out, cost(old), a.max_usd, a.workers, a.effort)
    print(f"Finished: {s['n']} answers, {s['failed']} problems, ${s['usd']:.2f} in total, {time.time() - t:.0f} s. File: {out}")


if __name__ == "__main__":
    main()

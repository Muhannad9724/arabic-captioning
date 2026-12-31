"""Approach C: fine-tune Qwen3-VL on Arabic captions with LoRA.

The big model stays frozen. We only train a small set of extra numbers (the "adapter").

Usage:
    python train_lora.py --trial --epochs 10 --out checkpoints/trial20     # 20 photos: does it learn?
    python train_lora.py --percent 25 --out checkpoints/lora25             # 25% of the training photos
    python train_lora.py --captions results/teacher_gemma4_31b_prompt2_train.csv --out checkpoints/lora_teacher

The adapter is saved after every epoch in <out>/epoch1, <out>/epoch2, ...
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

# Avoid wasted gaps in GPU memory (must be set before torch starts using the GPU)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import pandas as pd
import torch

import peft_fix  # noqa: F401  (must come before peft)
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader
from transformers import (AutoModelForImageTextToText, AutoProcessor,
                          get_cosine_schedule_with_warmup)

from prompts import PROMPTS

IMAGE_DIR = Path("data/images/Flicker8k_Dataset")
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
SPLIT_DIR = Path("data/raw")
# Which layers of the language part get LoRA. The part that sees the photo always stays frozen.
ATTENTION, MLP = "q_proj|k_proj|v_proj|o_proj", "gate_proj|up_proj|down_proj"
LAYERS = {"attention": rf".*language_model.*\.({ATTENTION})",
          "attention+mlp": rf".*language_model.*\.({ATTENTION}|{MLP})"}


def training_rows(percent, trial, captions=None):
    """Return [(image, caption)] for the chosen share of the TRAIN photos (Rev captions, or the ones in a CSV file)."""
    df = pd.read_csv("data/processed/captions.csv")
    df = df[(df["source"] == "rev") & (df["split"] == "train")]
    if captions:
        new, train = pd.read_csv(captions), set(df["image"])
        if new["caption"].isna().any() or new["image"].duplicated().any() or set(new["image"]) != train:
            raise SystemExit(f"STOP: {captions} must have exactly one caption for each of the {len(train)} train photos")
        df = new
    photos = sorted(df["image"].unique())
    if trial:
        photos = photos[:20]
    else:
        # One fixed shuffle: the 25% photos are inside the 50% photos, which are inside the 100%.
        random.Random(0).shuffle(photos)
        photos = photos[:round(len(photos) * percent / 100)]

    # Safety check against the official split files: stop if any dev or test photo got in.
    for name in ("devImages", "testImages"):
        held_out = set((SPLIT_DIR / f"Flickr_8k.{name}.txt").read_text(encoding="utf-8").split())
        leaked = held_out & set(photos)
        if leaked:
            raise SystemExit(f"STOP: {len(leaked)} photos from {name} are in the training data!")
    df = df[df["image"].isin(set(photos))]
    return list(zip(df["image"], df["caption"])), len(photos)


class Collator:
    """Turn a list of (image, caption) into one training batch."""

    def __init__(self, processor, prompt):
        self.processor, self.prompt = processor, prompt
        tok = processor.tokenizer
        tok.padding_side = "right"
        self.marker = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        self.end = tok.convert_tokens_to_ids("<|im_end|>")

    def __call__(self, batch):
        chats = [[
            {"role": "user", "content": [
                {"type": "image", "image": Image.open(IMAGE_DIR / image).convert("RGB")},
                {"type": "text", "text": self.prompt}]},
            {"role": "assistant", "content": [{"type": "text", "text": caption}]},
        ] for image, caption in batch]
        inputs = self.processor.apply_chat_template(
            chats, tokenize=True, return_dict=True, return_tensors="pt", padding=True)
        # The model learns only from the caption and its end mark. -100 means "ignore this token".
        labels = torch.full_like(inputs["input_ids"], -100)
        for row, ids in enumerate(inputs["input_ids"].tolist()):
            n = len(self.marker)
            start = max(i for i in range(len(ids) - n + 1) if ids[i:i + n] == self.marker) + n
            stop = ids.index(self.end, start) + 1
            labels[row, start:stop] = inputs["input_ids"][row, start:stop]
        inputs["labels"] = labels
        return inputs


def caption_loss(model, batch):
    """Loss on the caption only. Scoring words for the prompt too would waste several GB of memory."""
    labels = batch["labels"]
    first = (labels != -100).any(dim=0).nonzero()[0].item()
    keep = labels.shape[1] - first + 1                 # caption part, plus the token just before it
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    return model(**inputs, labels=labels[:, -keep:], logits_to_keep=keep).loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--percent", type=int, default=100, choices=[25, 50, 100])
    parser.add_argument("--trial", action="store_true", help="use only 20 train photos, to check that training works")
    parser.add_argument("--captions", default=None, help="CSV file (image, caption) to train on instead of the Rev captions")
    parser.add_argument("--out", required=True)
    parser.add_argument("--prompt", default="P4", choices=list(PROMPTS))
    parser.add_argument("--epochs", type=int, default=3, help="passes through the training data")
    parser.add_argument("--batch-size", type=int, default=4, help="captions on the GPU at once (8 runs out of memory)")
    parser.add_argument("--accumulate", type=int, default=2, help="batches per update, so one update sees 4 x 2 = 8 captions")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16, help="size of the LoRA adapter")
    parser.add_argument("--layers", default="attention", choices=list(LAYERS), help="layers that get LoRA")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="stop after this many updates (smoke test only; the learning-rate schedule is unchanged)")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose another --out, so nothing is overwritten.")
    torch.manual_seed(0)
    rows, n_photos = training_rows(args.percent, args.trial, args.captions)
    print(f"Training on {n_photos} photos, {len(rows)} captions. No dev or test photos found.")

    processor = AutoProcessor.from_pretrained(MODEL)
    collate = Collator(processor, PROMPTS[args.prompt])
    first = collate(rows[:1])
    learned = first["labels"][0][first["labels"][0] != -100]
    print("The model learns only this part:", processor.tokenizer.decode(learned))
    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=3)

    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=LAYERS[args.layers]))
    model.print_trainable_parameters()
    trainable, _ = model.get_nb_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    per_epoch = math.ceil(len(loader) / args.accumulate)   # updates per epoch
    total = per_epoch * args.epochs
    schedule = get_cosine_schedule_with_warmup(optimizer, math.ceil(0.05 * total), total)

    out.mkdir(parents=True)
    log, begin, step = [], time.time(), 0
    model.train()
    for epoch in range(1, args.epochs + 1):
        losses = []
        for n, batch in enumerate(loader, start=1):
            batch = batch.to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = caption_loss(model, batch)
            if not torch.isfinite(loss):
                raise SystemExit(f"STOP: the loss became {loss.item()} at step {step}.")
            (loss / args.accumulate).backward()
            losses.append(loss.item())
            if n % args.accumulate and n < len(loader):
                continue                       # wait for the next batch before updating
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
            if step % 25 == 0:
                print(f"step {step}/{total}  loss {sum(losses[-100:]) / len(losses[-100:]):.3f}  "
                      f"{(time.time() - begin) / step:.2f} s/step", flush=True)
        if args.max_steps and step >= args.max_steps:
            print(f"Smoke test: stopped after {step} updates, loss {sum(losses) / len(losses):.3f}", flush=True)
            model.save_pretrained(out / "smoke")
            break
        log.append({"epoch": epoch, "loss": sum(losses) / len(losses), "minutes": (time.time() - begin) / 60})
        print(f"Epoch {epoch} done: average loss {log[-1]['loss']:.3f}", flush=True)
        if not args.trial or epoch == args.epochs:
            model.save_pretrained(out / f"epoch{epoch}")
    peak = torch.cuda.max_memory_reserved() / 1e9
    info = {**vars(args), "model": MODEL, "photos": n_photos, "captions": len(rows), "steps": step, "trainable_params": trainable,
            "seconds_per_step": (time.time() - begin) / step, "peak_gpu_gb": peak, "log": log}
    (out / "training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Done. {info['seconds_per_step']:.2f} s/step, peak GPU memory {peak:.1f} GB. Saved in {out}")


if __name__ == "__main__":
    main()

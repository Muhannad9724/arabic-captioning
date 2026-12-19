"""Caption many photos with Qwen3-VL and save the results to a CSV file.

Examples:
    python caption_batch.py --limit 16                      # quick test on 16 photos
    python caption_batch.py --out results/zeroshot_qwen4b.csv  # all 1,000 test photos
    python caption_batch.py --prompt P2 --split dev --limit 100 --out results/dev100_P2.csv
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

from prompts import PROMPTS

IMAGE_DIR = Path("data/images/Flicker8k_Dataset")

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
parser.add_argument("--prompt", default="P1", choices=list(PROMPTS), help="name of the prompt to use")
parser.add_argument("--adapter", default=None, help="folder of a trained LoRA adapter (Approach C)")
parser.add_argument("--split", default="test")
parser.add_argument("--limit", type=int, default=None, help="only caption the first N photos")
parser.add_argument("--skip", type=int, default=0, help="ignore the first N photos (applied before --limit)")
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--out", default="results/zeroshot_qwen4b.csv")
# Image resolution (only for the resolution ablation). Left out = the processor's default:
# each photo at its own size (a 500x375 Flickr8k photo becomes 192 image tokens).
parser.add_argument("--max-pixels", type=int, default=None, help="shrink photos larger than this")
parser.add_argument("--min-pixels", type=int, default=None, help="enlarge photos smaller than this")
# Decoding (only for the beam-search ablation). Left out = greedy, as in every other run.
parser.add_argument("--num-beams", type=int, default=None, help="beam search with this many beams")
args = parser.parse_args()

# 1. The list of photos to caption (sorted, so the order is always the same)
captions = pd.read_csv("data/processed/captions.csv")
images = sorted(captions[captions["split"] == args.split]["image"].unique())
images = images[args.skip:]
if args.limit:
    images = images[:args.limit]

# 2. Resume: skip photos already captioned in an earlier, interrupted run
out_path = Path(args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
done = set(pd.read_csv(out_path)["image"]) if out_path.exists() else set()
todo = [img for img in images if img not in done]
print(f"{len(images)} photos in total, {len(done)} already done, {len(todo)} to go. "
      f"Prompt: {args.prompt}, split: {args.split}")

# 3. Load the model once
processor = AutoProcessor.from_pretrained(args.model)
processor.tokenizer.padding_side = "left"   # needed when generating several answers at once
if args.max_pixels:
    processor.image_processor.size["longest_edge"] = args.max_pixels
if args.min_pixels:
    processor.image_processor.size["shortest_edge"] = args.min_pixels
model = AutoModelForImageTextToText.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="cuda")
if args.adapter:
    import peft_fix  # noqa: F401  (must come before peft)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()  # add what was learned

# 4. Caption the photos in small groups (batches) to use the GPU efficiently
for start in tqdm(range(0, len(todo), args.batch_size), desc="Batches"):
    batch = todo[start:start + args.batch_size]
    conversations = [[{"role": "user", "content": [
        {"type": "image", "image": Image.open(IMAGE_DIR / name).convert("RGB")},
        {"type": "text", "text": PROMPTS[args.prompt]},
    ]}] for name in batch]
    inputs = processor.apply_chat_template(
        conversations, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        beams = {"num_beams": args.num_beams} if args.num_beams else {}
        output = model.generate(**inputs, max_new_tokens=60, do_sample=False, **beams)
    answers = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
    rows = pd.DataFrame({"image": batch,
                         "caption": [a.strip().split("\n")[0] for a in answers]})
    # Save after every batch, so nothing is lost if the run stops
    rows.to_csv(out_path, mode="a", header=not out_path.exists(), index=False, encoding="utf-8")

print(f"Done. Captions saved to {out_path}")

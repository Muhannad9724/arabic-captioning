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

IMAGE_DIR = Path("data/images/Flicker8k_Dataset")

# The prompts we compare (P = Arabic, Approach B; E = English, Approach A). Choose one by name with --prompt.
PROMPTS = {
    "P1": "اكتب جملة واحدة قصيرة باللغة العربية الفصحى تصف هذه الصورة.",
    "P2": "اكتب جملة واحدة قصيرة (أقل من 12 كلمة) باللغة العربية الفصحى تصف الصورة: من أو ما الموجود فيها، وماذا يفعل، وأين. اذكر الألوان إن كانت واضحة. لا تذكر أي شيء غير موجود في الصورة. اكتب الجملة فقط.",
}
# P3 = P2 plus one example of the style we want, on a new line
PROMPTS["P3"] = PROMPTS["P2"] + "\nمثال على الأسلوب المطلوب: رجل يرتدي قميصا أحمر يركب دراجة في الشارع."
# P4 = P3 plus one clearer "Arabic only" sentence, because P1-P3 sometimes switch to Chinese or English
PROMPTS["P4"] = PROMPTS["P3"] + "\nاستخدم كلمات عربية فقط، ولا تكتب أي كلمة بلغة أخرى."

# English prompts for Approach A (caption in English, then translate).
PROMPTS["E1"] = "Write one short sentence in English describing this image."   # basic, like P1
# E2 = the English version of P4, so Approaches A and B get equal instructions
PROMPTS["E2"] = (
    "Write one short sentence (fewer than 12 words) in English describing the image: who or what is in it, "
    "what they are doing, and where. Mention colors if they are clear. Do not mention anything that is not "
    "in the image. Write only the sentence."
    "\nExample of the required style: A man in a red shirt is riding a bicycle in the street."
    "\nUse English words only.")
# E3 = E2 with a shorter word limit, to test whether length causes Approach A's lower scores
PROMPTS["E3"] = PROMPTS["E2"].replace("fewer than 12 words", "fewer than 8 words")

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
parser.add_argument("--prompt", default="P1", choices=list(PROMPTS), help="name of the prompt to use")
parser.add_argument("--split", default="test")
parser.add_argument("--limit", type=int, default=None, help="only caption the first N photos")
parser.add_argument("--skip", type=int, default=0, help="ignore the first N photos (applied before --limit)")
parser.add_argument("--batch-size", type=int, default=8)
parser.add_argument("--out", default="results/zeroshot_qwen4b.csv")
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
model = AutoModelForImageTextToText.from_pretrained(
    args.model, dtype=torch.bfloat16, device_map="cuda")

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
        output = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    answers = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
    rows = pd.DataFrame({"image": batch,
                         "caption": [a.strip().split("\n")[0] for a in answers]})
    # Save after every batch, so nothing is lost if the run stops
    rows.to_csv(out_path, mode="a", header=not out_path.exists(), index=False, encoding="utf-8")

print(f"Done. Captions saved to {out_path}")

"""Step 2, first test: ask Qwen3-VL-2B to describe ONE test photo in Arabic."""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "Qwen/Qwen3-VL-2B-Instruct"            # the model's name on Hugging Face
IMAGE_DIR = Path("data/images/Flicker8k_Dataset")

# 1. Pick the first test photo (always the same one, so the result is repeatable)
captions = pd.read_csv("data/processed/captions.csv")
test = captions[captions["split"] == "test"]
image_name = sorted(test["image"].unique())[0]
image = Image.open(IMAGE_DIR / image_name).convert("RGB")
print("Photo:", image_name)

# 2. Load the model onto the GPU (downloads about 4.5 GB the first time)
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, dtype=torch.bfloat16, device_map="cuda")

# 3. Build the request: the photo plus an Arabic instruction
#    "Write one short sentence in Modern Standard Arabic describing this picture."
messages = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text", "text": "اكتب جملة واحدة قصيرة باللغة العربية الفصحى تصف هذه الصورة."},
]}]
inputs = processor.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt").to(model.device)

# 4. Generate the answer (greedy = always pick the most likely next word, so it is repeatable)
output = model.generate(**inputs, max_new_tokens=60, do_sample=False)
new_tokens = output[:, inputs["input_ids"].shape[1]:]          # keep only the answer, not the question
caption = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()

# 5. Show the model's caption next to the human captions for the same photo
print("\nModel caption:\n ", caption)
print("\nHuman captions (Flickr8k-Rev):")
for ref in test[(test["image"] == image_name) & (test["source"] == "rev")]["caption"]:
    print("  -", ref)
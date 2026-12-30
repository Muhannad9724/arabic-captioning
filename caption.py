"""Photo in, Arabic caption out: run any of our three approaches on your own photos.

Examples:
    python caption.py photo.jpg                          # Approach C (best model, LoRA 100%)
    python caption.py photo.jpg --method B               # zero-shot Arabic
    python caption.py photo.jpg --method A               # English caption, then TranslateGemma 12B
    python caption.py my_photos/ --out my_captions.csv   # every .jpg/.png in a folder
    python caption.py photo.jpg --method C --adapter checkpoints/lora25/epoch3

The settings match the final test runs exactly (same prompts, greedy decoding, 60 new tokens,
keep the first line), so a test photo gets the same caption as in results/test_*.csv.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from prompts import PROMPTS

# The final setting of each approach (chosen on dev, see FINDINGS.md)
METHODS = {
    "A": {"prompt": "E3", "translator": "gemma", "adapter": None},
    "B": {"prompt": "P4", "translator": None, "adapter": None},
    "C": {"prompt": "P4", "translator": None, "adapter": "checkpoints/lora100/epoch3"},
}
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_images(paths):
    """Turn the given files and folders into a sorted list of image files."""
    found = []
    for p in map(Path, paths):
        if p.is_dir():
            found += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_TYPES)
        elif p.is_file():
            found.append(p)
        else:
            raise SystemExit(f"Not found: {p}")
    return found


def load_model(model_name, adapter=None):
    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "left"      # needed when generating several answers at once
    model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        import peft_fix  # noqa: F401  (must come before peft)
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return processor, model


def describe(processor, model, images, prompt, batch_size=8):
    """Caption a list of image files with one prompt. Returns one line of text per image."""
    captions = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        chats = [[{"role": "user", "content": [
            {"type": "image", "image": Image.open(f).convert("RGB")},
            {"type": "text", "text": prompt}]}] for f in batch]
        inputs = processor.apply_chat_template(
            chats, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=60, do_sample=False)
        answers = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        captions += [a.strip().split("\n")[0] for a in answers]
    return captions


def main():
    parser = argparse.ArgumentParser(description="Arabic image captions with Qwen3-VL.")
    parser.add_argument("images", nargs="+", help="image files and/or folders")
    parser.add_argument("--method", default="C", choices=list(METHODS),
                        help="A: English then translate, B: zero-shot Arabic, C: LoRA fine-tuned (default)")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--adapter", default=None, help="LoRA folder for method C (default: the 100%% model)")
    parser.add_argument("--prompt", default=None, choices=list(PROMPTS), help="override the method's prompt")
    parser.add_argument("--translator", default=None, choices=["gemma", "opus", "nllb", "qwen"],
                        help="method A only: another translator (opus = the previous one, much smaller)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", default=None, help="also save a CSV with columns image, caption")
    args = parser.parse_args()

    setting = METHODS[args.method]
    adapter = args.adapter or setting["adapter"]
    if adapter and not Path(adapter).exists():
        raise SystemExit(f"Adapter folder not found: {adapter}")
    images = find_images(args.images)

    processor, model = load_model(args.model, adapter)
    captions = describe(processor, model, images, PROMPTS[args.prompt or setting["prompt"]], args.batch_size)

    english = None
    if setting["translator"]:                     # Approach A: translate the English captions
        from translate import load_translator
        del model
        torch.cuda.empty_cache()                  # free the GPU before loading the translator
        translate = load_translator(args.translator or setting["translator"])
        english = captions
        captions = []
        for start in range(0, len(english), 16):
            with torch.no_grad():
                captions += [a.strip().split("\n")[0] for a in translate(english[start:start + 16])]

    for i, (f, c) in enumerate(zip(images, captions)):
        print(f"{f.name}\t{c}" + (f"\t(English: {english[i]})" if english else ""))
    if args.out:
        table = {"image": [f.name for f in images], "caption": captions}
        if english:
            table["english"] = english
        pd.DataFrame(table).to_csv(args.out, index=False, encoding="utf-8")
        print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()

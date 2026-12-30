"""Approach A, step 2: translate English captions into Arabic.

Usage:
    python translate.py --translator opus --pred results/dev100_E2_4B_en.csv --out results/dev100_E2_opus.csv

--translator: "gemma" (TranslateGemma 12B, the official Approach A translator since 2026-12-30),
"opus" (OPUS-MT, the previous one), "nllb" (NLLB-200 1.3B) or "qwen" (the captioning model itself, text only).
TranslateGemma is gated: accept its licence on Hugging Face and run `hf auth login` first.
It needs about 24 GB of disk; set HF_HUB_CACHE=/some/big/disk if the main disk is too small.
Input and output files have the same two columns: image, caption.
"""
import argparse

import pandas as pd
import torch
from tqdm import tqdm
from transformers import (AutoModelForImageTextToText, AutoModelForSeq2SeqLM,
                          AutoProcessor, AutoTokenizer)

MODELS = {
    "opus": "Helsinki-NLP/opus-mt-tc-big-en-ar",
    "nllb": "facebook/nllb-200-distilled-1.3B",
    "qwen": "Qwen/Qwen3-VL-4B-Instruct",
    "gemma": "google/translategemma-12b-it",
}
GEMMA_REVISION = "d1b225e1caa17f1ddc7e62065d8637d0923f34e2"   # exact model version used
QWEN_PROMPT = ("Translate this image caption into Modern Standard Arabic. "
               "Write only the Arabic translation.\n\n")


def load_translator(name):
    """Return a function that turns a list of English sentences into Arabic ones."""
    if name == "qwen":
        processor = AutoProcessor.from_pretrained(MODELS[name])
        processor.tokenizer.padding_side = "left"
        model = AutoModelForImageTextToText.from_pretrained(
            MODELS[name], dtype=torch.bfloat16, device_map="cuda")

        def translate(sentences):
            chats = [[{"role": "user", "content": [{"type": "text", "text": QWEN_PROMPT + s}]}]
                     for s in sentences]
            inputs = processor.apply_chat_template(
                chats, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt", padding=True).to(model.device)
            output = model.generate(**inputs, max_new_tokens=128, do_sample=False)
            return processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return translate

    if name == "gemma":
        # Prompt format from the official model card: one text item with the two language codes;
        # the model's own chat template writes the instruction around it. "ar" is its plain Arabic
        # code (all others are tied to a country, e.g. ar-EG), so we use it for Modern Standard Arabic.
        processor = AutoProcessor.from_pretrained(MODELS[name], revision=GEMMA_REVISION)
        processor.tokenizer.padding_side = "left"
        model = AutoModelForImageTextToText.from_pretrained(
            MODELS[name], revision=GEMMA_REVISION, dtype=torch.bfloat16, device_map="cuda")

        def translate(sentences):
            chats = [[{"role": "user", "content": [{"type": "text", "source_lang_code": "en",
                                                    "target_lang_code": "ar", "text": s}]}]
                     for s in sentences]
            inputs = processor.apply_chat_template(
                chats, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt", padding=True).to(model.device)
            output = model.generate(**inputs, max_new_tokens=128, do_sample=False)   # greedy
            return processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return translate

    extra = {}
    if name == "nllb":
        tokenizer = AutoTokenizer.from_pretrained(MODELS[name], src_lang="eng_Latn")
        extra["forced_bos_token_id"] = tokenizer.convert_tokens_to_ids("arb_Arab")  # Modern Standard Arabic
        prefix = ""
    else:
        tokenizer = AutoTokenizer.from_pretrained(MODELS[name])
        prefix = ">>ara<< "                       # tells OPUS-MT which kind of Arabic to write
    model = AutoModelForSeq2SeqLM.from_pretrained(MODELS[name], dtype=torch.float32).to("cuda")

    def translate(sentences):
        inputs = tokenizer([prefix + s for s in sentences], return_tensors="pt", padding=True).to("cuda")
        output = model.generate(**inputs, **extra, num_beams=4, do_sample=False, max_new_tokens=128)
        return tokenizer.batch_decode(output, skip_special_tokens=True)
    return translate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--translator", required=True, choices=list(MODELS))
    parser.add_argument("--pred", required=True, help="CSV of English captions with columns image, caption")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    df = pd.read_csv(args.pred, keep_default_na=False)
    english = df["caption"].tolist()
    translate = load_translator(args.translator)
    arabic = []
    for start in tqdm(range(0, len(english), args.batch_size), desc="Batches"):
        with torch.no_grad():
            answers = translate(english[start:start + args.batch_size])
        arabic += [a.strip().split("\n")[0] for a in answers]
    pd.DataFrame({"image": df["image"], "caption": arabic}).to_csv(args.out, index=False, encoding="utf-8")
    print(f"Done. {len(arabic)} translations saved to {args.out}")


if __name__ == "__main__":
    main()

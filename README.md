# Arabic Image Captioning Using Vision–Language Models

Master's deep learning course project. We ask whether fine-tuning a pretrained vision–language model on Arabic captions
gives better results than translating its English captions, or than asking it for Arabic captions directly.

**Short answer:** yes, but no single model is best on every measure. Fine-tuning on the Flickr8k captions gives the highest
automatic scores and the fewest errors. In the final human evaluation, however, people most often chose the model fine-tuned on
captions written by Gemma, although that model makes more errors than the one fine-tuned on Flickr8k captions.

## Methods

All methods start from the same model, [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct).

```mermaid
flowchart LR
  P[Photo] --> Q1[Qwen3-VL-4B] -->|English caption| T[TranslateGemma 12B] --> R[Arabic caption]
  P --> Q2[Qwen3-VL-4B, no training] --> R
  P --> Q3[Qwen3-VL-4B + LoRA, Flickr8k captions] --> R
  P --> Q4[Qwen3-VL-4B + LoRA, Gemma captions] --> R
```

| Method | How it works | Name in the files |
|---|---|---|
| Translation (TranslateGemma 12B) | The model writes an English caption; a separate model translates it into Arabic | A |
| Direct inference (Qwen3-VL-4B) | The model is asked in Arabic for a caption, without training | B |
| LoRA fine-tuning (Flickr8k captions) | Trained on five human-revised captions per photo, using 25%, 50% or 100% of the training photos | C25, C50, C100 |
| LoRA fine-tuning (Gemma captions) | Trained on one new caption per photo, written by Gemma 4 31B | Cteacher |

## Results

We call a difference **clear** when its 95% bootstrap range does not include zero.

**Automatic scores** on the 1,000 test photos of Flickr8k, with the Flickr8k-Rev captions as references:

| Method | CIDEr | BLEU-4 | BERTScore |
|---|---|---|---|
| Translation (TranslateGemma 12B) | 0.591 | 0.120 | 0.765 |
| Direct inference (Qwen3-VL-4B) | 0.571 | 0.123 | 0.777 |
| LoRA fine-tuning (Flickr8k captions, 25%) | 1.248 | 0.339 | 0.847 |
| LoRA fine-tuning (Flickr8k captions, 50%) | 1.315 | 0.358 | 0.853 |
| LoRA fine-tuning (Flickr8k captions, 100%) | **1.398** | **0.390** | **0.859** |
| LoRA fine-tuning (Gemma captions) | 0.411 | 0.096 | 0.736 |
| Human captions (one caption scored against the other four) | 1.133 | 0.249 | 0.819 |

The low scores of the Gemma-tuned model do not prove that its captions are poor. They have about 11 words and the references about 6,
and CIDEr penalizes that difference.

**Final human evaluation.** Three raters chose the best caption for 100 other test photos, without seeing the method:

| Method | All three raters | Two outside raters only |
|---|---|---|
| Translation (TranslateGemma 12B) | 21% | 24% |
| Direct inference (Qwen3-VL-4B) | 9% | 10% |
| LoRA fine-tuning (Flickr8k captions, 100%) | 17% | 19% |
| LoRA fine-tuning (Gemma captions) | **39%** | **34%** |
| About the same | 15% | 12% |

With all three raters, the Gemma-tuned model is clearly ahead of every other method. With the two outside raters only, its lead over translation
(TranslateGemma) is not clear (10.5 points, 95% range -0.5 to 21).

**Captions with at least one error**, on two different sets of 100 test photos, so the two columns cannot be compared:

| Method | First set (AI labels) | Second set (AI labels, corrected by a person's check) |
|---|---|---|
| Translation (TranslateGemma 12B) | 17% | 40% |
| Direct inference (Qwen3-VL-4B) | 43% | not included |
| LoRA fine-tuning (Flickr8k captions, 100%) | **7%** | **19%** |
| LoRA fine-tuning (Gemma captions) | not included | 50% |

The Flickr8k-tuned model clearly makes the fewest errors in both sets (in the second, after the correction). In the second set, the Gemma-tuned
model clearly makes more errors than translation (TranslateGemma) by the AI labels alone (43% against 22%), but after the correction the
difference is not clear.

[FINDINGS.md](FINDINGS.md) has all ranges and tests, two earlier human evaluations (3.17 and 3.22), a second model for direct
inference (AIN-7B, 3.18) and the ablation studies.

## Limits

- **Raters:** one of the three final raters is an author of this project, added after the answers were seen; the plan was to count only
  outside raters. Both raters of the two earlier evaluations are authors.
- **Agreement is low** in the final evaluation (Krippendorff's alpha 0.08), so the choice for a single photo is mostly personal taste.
- **Error labels** come from AI models, and only one author checked a part of them.
- **Two kinds of Arabic case endings are not counted as errors:** a missing accusative ending ("قميص أحمر" for "قميصًا أحمر") and tanween on a
  colour word ("أزرقًا" for "أزرق"). If both were counted, the first set would be 23% for translation (TranslateGemma) and 19% for the
  Flickr8k-tuned model, which is not a clear difference. The second set would be 43% for translation (TranslateGemma), 25%
  for the Flickr8k-tuned model and 48% for the Gemma-tuned model.
- **The translation model was changed after its test results were known.** The first one, OPUS-MT, made grammatical errors in 40% of the
  captions; TranslateGemma does in 9%. TranslateGemma also adds 12 billion parameters, so this method is a much larger system than the others.
- **The references** were translated from English and then corrected by people. They are short, which favours short captions.

## Quick start

Scoring runs on a normal computer. Captioning and training need a GPU with 24 GB of memory (translation with TranslateGemma needs more).

```bash
git clone https://github.com/Muhannad9724/arabic-captioning.git && cd arabic-captioning
python -m venv .venv && source .venv/bin/activate      # Python 3.13
pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

The photos and captions are not in this repository because of their licences. Download them as described in
[REPRODUCE.md](REPRODUCE.md#2-data), then:

```bash
python prepare_data.py          # prepares the captions and checks that no test photo is used in training
python evaluate.py --sanity     # must print "Sanity checks PASSED."
python evaluate.py --pred results/test_C100_e3.csv --ref rev --split test    # scores saved captions (CIDEr 1.398)
```

Write an Arabic caption for your own photo:

```bash
python caption.py photo.jpg --method B     # direct inference, no training needed
python caption.py photo.jpg                # Flickr8k-tuned model (100%); train it first, see REPRODUCE.md
```

The trained LoRA adapters are not included because of their size.

## What is in this repository

| Path | Content |
|---|---|
| [REPRODUCE.md](REPRODUCE.md) | every command: data, captioning, training, scoring, human evaluation |
| [FINDINGS.md](FINDINGS.md) | what we learned, with significance tests and limits |
| [EXPERIMENTS.md](EXPERIMENTS.md) | log of every run with its settings and scores |
| [DATA.md](DATA.md) | data sources, licences and quality |
| `prepare_data.py` | builds the caption table with the official split |
| `prompts.py` | the Arabic (P1-P4) and English (E1-E3) prompts |
| `caption.py`, `caption_batch.py` | caption your own photos / a whole data split |
| `translate.py` | translation with TranslateGemma, OPUS-MT, NLLB or Qwen |
| `train_lora.py`, `run_approach_c.sh`, `run_teacher_c.sh` | LoRA fine-tuning |
| `evaluate.py`, `semantic_score.py`, `arabic_norm.py` | BLEU, ROUGE-L, CIDEr / BERTScore / Arabic normalization (scoring only) |
| `compare_prompts.py` | compares prompts and translation models on the development set |
| `scripts/` | ablations, significance tests, error analysis, Gemma captions |
| `human_eval/` | rating pages, anonymous answers and their analysis |
| `results/` | every generated caption and score table |

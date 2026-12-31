# How to reproduce the results

Method names in the files: **A** = translation, **B** = direct inference, **C25/C50/C100** = LoRA fine-tuning on Flickr8k captions,
**Cteacher** = LoRA fine-tuning on Gemma captions, **Clongest** = its control (longest Flickr8k-Rev caption). `e3` = after epoch 3.

> **Save new captions under a new name.** All our captions are already in `results/`. `caption_batch.py` skips every photo that is already in
> its output file, so with our file names it would generate nothing. `translate.py` does the opposite and overwrites its output file.
> The commands below therefore write to `my_results/`.

| Steps | Needs |
|---|---|
| 2 Data, 5 Scoring, 6 Human evaluation, 7 Error analysis | a normal computer |
| 3 Captioning, 4 Training, 8 Development tests | a GPU with 24 GB (we used an NVIDIA A10G) |
| 3 Translation with TranslateGemma | a larger GPU (we used an NVIDIA L40S, 46 GB) |

## 1. Setup

```bash
git clone https://github.com/Muhannad9724/arabic-captioning.git && cd arabic-captioning
python -m venv .venv && source .venv/bin/activate      # Python 3.13
pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Model weights download from Hugging Face on first use: Qwen3-VL-4B about 9 GB,
TranslateGemma 12B about 24 GB, OPUS-MT about 0.5 GB, AraBERT (for BERTScore) about 0.5 GB.

TranslateGemma needs three more things:
- **Licence:** accept it at https://huggingface.co/google/translategemma-12b-it, then run `hf auth login`.
- **GPU memory:** it used 25 GB in bfloat16 with batch size 16, so a 24 GB card is too small.
- **Disk:** set `HF_HUB_CACHE=/path/on/a/big/disk` if the main disk is too small.

## 2. Data

Put the files here (licences are in [DATA.md](DATA.md)):

| Put it here | Where to get it |
|---|---|
| `data/raw/Flickr_8k.trainImages.txt`, `Flickr_8k.devImages.txt`, `Flickr_8k.testImages.txt` | `Flickr8k_text.zip`, github.com/jbrownlee/Datasets/releases |
| `data/raw/flickr8k-rev.txt` | github.com/AshwagAlsayed/aic-flickr8k-rev, folder `data/Flickr8k_text/` |
| `data/raw/Flickr8k.arabic.full.txt` | github.com/ObeidaElJundi/Arabic-Image-Captioning, folder `data/Flickr8k_text/` |
| `data/images/Flicker8k_Dataset/*.jpg` | `Flickr8k_Dataset.zip`, same releases page as the first row |

```bash
python prepare_data.py            # builds data/processed/captions.csv and checks that no test photo is in train
python evaluate.py --sanity       # must print "Sanity checks PASSED."; needs captions.csv
python semantic_score.py --sanity
mkdir -p my_results
```

We always use the official split: 6,000 train, 1,000 dev and 1,000 test photos. The prompts, the first translation model and the number of epochs
were chosen on dev. The other training settings were fixed in advance; the ablations on dev came later. Each final setting was run once on test,
with one exception: the translation model was replaced after its test results were known (FINDINGS.md, 3.21).

## 3. Translation and direct inference

```bash
# Direct inference (B): Arabic prompt P4
python caption_batch.py --prompt P4 --split test --out my_results/test_B.csv
# Translation (A): English caption with prompt E3, then TranslateGemma
python caption_batch.py --prompt E3 --split test --out my_results/test_A_english.csv
python translate.py --translator gemma --pred my_results/test_A_english.csv --out my_results/test_A.csv
# The previous translation model, OPUS-MT
python translate.py --translator opus --pred my_results/test_A_english.csv --out my_results/test_A_opus.csv
```

Captioning is greedy, with at most 60 new tokens and batch size 8, and keeps the first line. TranslateGemma is greedy, with 128 new tokens and
batch size 16.

Your own photos:

```bash
python caption.py photo.jpg --method B                      # direct inference
python caption.py photo.jpg --method A                      # translation (TranslateGemma); also prints the English caption
python caption.py photo.jpg --method A --translator opus    # translation with the much smaller OPUS-MT
python caption.py photo.jpg                                 # Flickr8k-tuned, needs checkpoints/lora100/epoch3 (step 4)
python caption.py photo.jpg --adapter checkpoints/lora25/epoch3    # another adapter
python caption.py my_photos/ --out my_captions.csv          # every photo in a folder
```

## 4. LoRA fine-tuning

LoRA rank 16, alpha 32, dropout 0.05 on the attention layers (q, k, v, o) of the language model; learning rate 1e-4; batch size 4 with 2 accumulation
steps; 3 epochs. On an A10G, 100% of the data takes about 4.8 hours (97 minutes per epoch, 20 GB of GPU memory) and 25% about 1.2 hours.

```bash
# Flickr8k captions, on 25%, 50% and 100% of the training photos
for p in 25 50 100; do
  python train_lora.py --percent $p --epochs 3 --out checkpoints/lora$p
  python caption_batch.py --prompt P4 --adapter checkpoints/lora$p/epoch3 --split test --out my_results/test_C$p.csv
done

# Gemma captions, and the control with the longest Flickr8k-Rev caption (about 1 hour of training each)
python train_lora.py --captions results/teacher_gemma4_31b_prompt2_train.csv --epochs 3 --out checkpoints/lora_teacher
python train_lora.py --captions results/longest_rev_train.csv --epochs 3 --out checkpoints/lora_longest
for name in teacher longest; do
  python caption_batch.py --prompt P4 --adapter checkpoints/lora_$name/epoch3 --split test --out my_results/test_C$name.csv
done
```

Epoch 3 was chosen on dev. Our own runs used `run_approach_c.sh` and `run_teacher_c.sh`, which also caption and score dev after every epoch. They write to
`results/`, so to use them again, work in a copy of the repository and first move its `results/dev1000_C*` files away.

The Gemma captions are already in `results/`. To write new ones, use `scripts/teacher_captions.py` (Amazon Bedrock; needs an AWS account
and costs money: ours cost $0.47) and then `scripts/fix_teacher_captions.py`. `scripts/longest_captions.py` builds the control captions.

## 5. Scoring

These commands score our saved captions. Use a file from `my_results/` to score your own.

```bash
python evaluate.py --pred results/test_C100_e3.csv --ref rev --split test    # BLEU, ROUGE-L, CIDEr
python evaluate.py --pred results/test_C100_e3.csv --ref mt  --split test    # against the machine-translated captions
python semantic_score.py --pred results/test_C100_e3.csv --split test        # BERTScore; about 2 minutes on a CPU
# Several methods with bootstrap ranges of their differences; about 4 minutes on a CPU
python scripts/compare_test.py "A=results/test_A_E3_gemma12b.csv" "C100=results/test_C100_e3.csv"
```

`compare_test.py` also accepts `--refs mt` (machine-translated captions as references) and `--human-check` (every method against references 1-4, as for the human
captions). `arabic_norm.py` normalizes Arabic text for scoring only.

## 6. Human evaluation

Each evaluation used 100 different test photos and one question per photo: which caption is best?

```bash
# First evaluation: A, B, C100 (FINDINGS.md 3.17)
python human_eval/analyze.py human_eval/answers/rater_*.csv --out my_results/first.csv
python scripts/human_eval_pairs.py human_eval/answers/rater_*.csv

# Second evaluation: A, C100, Cteacher (FINDINGS.md 3.22)
python human_eval/analyze.py human_eval/answers_teacher/rater_*.csv --key results/eval_sample_v3_teacher/key.csv --out my_results/second.csv
python scripts/human_eval_pairs.py --teacher human_eval/answers_teacher/rater_*.csv

# Final evaluation: all four methods (FINDINGS.md 3.25)
python human_eval/analyze.py human_eval/answers_final/rater_*.csv --key results/eval_sample_v4_final/key.csv --out my_results/final.csv
python scripts/human_eval_pairs.py --final human_eval/answers_final/rater_*.csv
```

- `analyze.py` gives the choices per method and Krippendorff's alpha. `human_eval_pairs.py` gives the differences with 95% ranges.
- `python human_eval/build_site.py` (or with `--teacher` or `--final`) builds the rating page. It needs the photos, and the page must stay private because it
  contains them.
- `scripts/make_eval_sample.py` drew the photos. It stops if a sample already exists, so our samples cannot be overwritten.
- `human_eval/answers_old_version/` holds answers about the OPUS-MT captions. They are not part of the results.

## 7. Error analysis

Two AI models labelled every caption without knowing the method, and a third settled disagreements (`labels_*.csv` in the sample folders).
`--accept-endings` applies the rule used in our reports: two kinds of case endings are not errors (FINDINGS.md, 3.21c). Without it, the scripts print higher rates.
The scripts write their tables to `results/`; with our data these files stay the same.

```bash
python scripts/error_analysis.py --accept-endings              # first set: A, B, C100
python scripts/error_analysis.py --teacher --accept-endings    # second set: A, C100, Cteacher
python scripts/corrected_mistake_rates.py --accept-endings     # second set, corrected with a person's check
python scripts/choice_vs_mistakes.py --accept-endings          # did raters avoid captions with errors?
python scripts/count_case_endings.py                           # missing or wrong case endings per method
```

The lists of accepted endings come from `scripts/missing_endings.py` and `scripts/colour_tanween.py`. The pages where a person checked the AI labels are built by
`human_eval/label_check_teacher/build.py` and `human_eval/label_check_missed/build.py` (they need the photos); `scripts/label_check_teacher_summary.py` summarizes the answers.

## 8. Development tests

These tests use dev photos only.

```bash
# Arabic prompts P1-P4 on the first 100 dev photos
for p in P1 P2 P3 P4; do python caption_batch.py --prompt $p --split dev --limit 100 --out my_results/dev100_$p.csv; done
python compare_prompts.py --limit 100 P1=my_results/dev100_P1.csv P2=my_results/dev100_P2.csv P3=my_results/dev100_P3.csv P4=my_results/dev100_P4.csv

# The first choice of translation model, on the other 900 dev photos
python caption_batch.py --prompt E3 --split dev --skip 100 --out my_results/dev900_english.csv
for t in opus nllb qwen; do python translate.py --translator $t --pred my_results/dev900_english.csv --out my_results/dev900_$t.csv; done
python compare_prompts.py --skip 100 opus=my_results/dev900_opus.csv nllb=my_results/dev900_nllb.csv qwen=my_results/dev900_qwen.csv
```

The scripts below write to fixed names in `results/`. To run one again, work in a copy of the repository and first move away the files it writes (the `out=` lines
in the script). All except `run_ain.sh` also need `checkpoints/lora25` from step 4.

| Test | Script | Then |
|---|---|---|
| AIN-7B, a second model for direct inference (also runs once on test) | `scripts/run_ain.sh` | |
| LoRA rank 8, 16, 32, 64 | `scripts/run_rank_ablation.sh` | `python scripts/ablation_score.py` |
| LoRA on attention and MLP layers (after the rank test) | `scripts/run_layers_ablation.sh` | `python scripts/ablation_layers_score.py` |
| Image size | `scripts/run_resolution_ablation.sh` | |
| Beam search | `scripts/run_beam_ablation.sh` | |

## 9. Files in this repository

| Path | Content |
|---|---|
| `prepare_data.py` | builds the caption table with the official split |
| `prompts.py` | the Arabic (P1-P4) and English (E1-E3) prompts |
| `caption.py`, `caption_batch.py` | caption your own photos / a whole data split |
| `translate.py` | translation with TranslateGemma, OPUS-MT, NLLB or Qwen |
| `train_lora.py`, `run_approach_c.sh`, `run_teacher_c.sh` | LoRA fine-tuning |
| `evaluate.py`, `semantic_score.py`, `arabic_norm.py` | BLEU, ROUGE-L, CIDEr / BERTScore / Arabic normalization (scoring only) |
| `compare_prompts.py` | compares prompts and translation models on dev |
| `scripts/` | ablations, significance tests, error analysis, Gemma captions |
| `human_eval/` | rating pages, answers and their analysis |
| `results/` | every generated caption and score table |

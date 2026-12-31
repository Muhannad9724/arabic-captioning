# Arabic image captioning: translate, ask directly, or fine-tune?

Master's deep-learning course project. We compare three ways to get Arabic captions from one
pretrained vision-language model, **Qwen/Qwen3-VL-4B-Instruct**:

| Method | What it does |
|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | Qwen writes an English caption (prompt E3), a separate 12B translator (`google/translategemma-12b-it`) turns it into Arabic |
| B: Zero-shot Arabic (direct) | Qwen is asked in Arabic for an Arabic caption (prompt P4), no training |
| C: LoRA fine-tuning (25/50/100% of data) | LoRA adapters (rank 16) trained on Arabic captions of the train photos, then prompt P4 |

Final test results (1,000 official Flickr8k test photos, Flickr8k-Rev references):

| Method | BLEU-4 | CIDEr | BERTScore |
|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 0.120 | 0.591 | 0.765 |
| B: Zero-shot Arabic (direct) | 0.123 | 0.571 | 0.777 |
| B: Zero-shot Arabic (AIN-7B, second model) | 0.105 | 0.486 | 0.743 |
| C: LoRA fine-tuning (25% of data) | 0.339 | 1.248 | 0.847 |
| C: LoRA fine-tuning (50% of data) | 0.358 | 1.315 | 0.853 |
| C: LoRA fine-tuning (100% of data) | 0.390 | 1.398 | 0.859 |
| C: LoRA fine-tuning (longest existing caption per photo) | 0.273 | 1.094 | 0.820 |
| C: LoRA fine-tuning (captions by Gemma 4 31B) | 0.096 | 0.411 | 0.736 |
| Human captions (caption 0 scored against the other four) | 0.249 | 1.133 | 0.819 |

**Previous translator.** Until 2026-12-30, Approach A used OPUS-MT (`Helsinki-NLP/opus-mt-tc-big-en-ar`): BLEU-4 0.127, CIDEr 0.613,
BERTScore 0.762. We changed it after its test results were known, because our error analysis showed that translation grammar was
A's main weakness. The scores are a tie, but captions with a grammar error fell from 40% to 9% (100 test photos, blind AI labels; two kinds of case endings not counted, see below).
With 12B extra parameters, A is now a much larger system than B and C. Details and limits: `FINDINGS.md`, section 3.21.

**Other training captions (new, 2026-12-31).** People preferred A's longer captions, so we trained two more C models on one caption per photo:
one written by a much larger model, Gemma 4 31B, and, as a control, the longest of the five existing captions. The Gemma-trained model gets the lowest
scores of all Qwen setups. Its captions are much longer (10.6 words) than the references (about 6), which these scores punish, so the scores alone do not tell us whether the
captions are bad. People liked them: on 100 other test photos, the same two raters picked the best of three captions without seeing the method:

| Method | Picked as best (95% range over photos) |
|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 36% (28-44) |
| C: LoRA fine-tuning (100% of data) | 16% (11-20) |
| C: LoRA fine-tuning (captions by Gemma 4 31B) | 42% (34-49) |
| About the same | 7% (4-10) |

The Gemma-trained model clearly beats the first C (26 points, 95% range 15.5 to 36.5) and is not clearly different from A (5.5 points, -9 to 19.5). Limits: two raters who agreed on only
47 of 100 photos, both of them authors of this project, and one of them very fast.

**Liked more, but wrong more often.** We checked the same 300 captions for errors, blind: AI labels, corrected with one author's check of 80 captions. Two kinds of case endings are not counted as errors: a missing accusative ending ("قميص أحمر" for "قميصًا أحمر") and tanween on a colour word ("أزرقًا" for "أزرق").

| Method | At least one error, AI labels | Corrected (95% range) |
|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 22% | 40% (26-56) |
| C: LoRA fine-tuning (100% of data) | 17% | 19% (10-31) |
| C: LoRA fine-tuning (captions by Gemma 4 31B) | 43% | 50% (35-63) |

The Gemma-trained model clearly makes more errors than the first C (+32 points, 15 to 44), but the difference from A is not clear (+10, -9 to 27). If these endings were counted, the corrected rates would be A 43%, the first C 25% and the Gemma-trained C 48%.
Details: `FINDINGS.md`, section 3.22.

**Final human evaluation: all four methods (2026-12-31).** 100 other test photos, method hidden. Three raters: one author and two people from outside the project.

| Method | All three raters (95% range over photos) | Outside raters only |
|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 21% (16-26) | 24% (18-30) |
| B: Zero-shot Arabic (direct) | 9% (5-13) | 10% (6-16) |
| C: LoRA fine-tuning (100% of data) | 17% (12-21) | 19% (14-24) |
| C: LoRA fine-tuning (captions by Gemma 4 31B) | 39% (33-44) | 34% (28-40) |
| About the same | 15% (11-19) | 12% (8-16) |

Every rater picked the Gemma-trained model most often. It is clearly ahead of all other methods with three raters; with the two outside raters alone, its lead over A is not clear (10.5 points, -0.5 to 21).
The plan was to count only outside raters; the author was added after seeing the results. Agreement is low (Krippendorff's alpha 0.08). Details: `FINDINGS.md`, section 3.25.

**What people preferred (first evaluation, before the Gemma-trained model).** On 100 test photos, two raters picked the best of three captions without seeing the method:

| Method | Picked as best (95% range over photos) |
|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 50% (42-57) |
| B: Zero-shot Arabic (direct) | 21% (15-28) |
| C: LoRA fine-tuning (100% of data) | 27% (20-35) |
| About the same | 2% (0-6) |

A was picked clearly more often than C (22.5 points, 95% range 8.5 to 36.5) and B, the opposite of the CIDEr ranking. The raters agreed on
64 of 100 photos (Krippendorff's alpha 0.44). Limits: only two raters, both of them authors of this project. In the blind error check (AI labels), 17% of A's captions had an error, 43% of B's and 7% of C's, clearly the fewest. If the two kinds of case endings above were counted, A would be at 23% and C at 19%, not a clear difference (`FINDINGS.md`, sections 3.21b and 3.21c).

Where to read more: `EXPERIMENTS.md` (every run with its settings and scores), `FINDINGS.md`
(what we learned, significance tests, limits), `DATA.md` (data sources, licences, quality).

## 1. Setup

```bash
git clone https://github.com/Muhannad9724/arabic-captioning.git && cd arabic-captioning
python -m venv .venv && source .venv/bin/activate          # Python 3.13
pip install torch==2.14.1 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Model weights download from Hugging Face on first use (Qwen3-VL-4B about 9 GB, TranslateGemma 12B about 24 GB, OPUS-MT about 1 GB,
AraBERT for BERTScore about 0.5 GB). Model inference and training need a GPU with 24 GB
(we used an NVIDIA A10G); scoring runs on a CPU.

TranslateGemma (Approach A) needs more:
- **Licence:** accept it at https://huggingface.co/google/translategemma-12b-it, then run `hf auth login`.
- **GPU:** it used 25 GB in bfloat16 with batch size 16, so a 24 GB card is too small. We used an NVIDIA L40S (46 GB).
- **Disk:** set `HF_HUB_CACHE=/path/on/a/big/disk` if the main disk is too small.

## 2. Data

The data is not in this repository (see `DATA.md` for licences). Put the files here:

```
data/raw/Flickr8k.token.txt, Flickr_8k.trainImages.txt, Flickr_8k.devImages.txt, Flickr_8k.testImages.txt
                                     <- Flickr8k_text.zip  (mirror: github.com/jbrownlee/Datasets/releases)
data/raw/flickr8k-rev.txt            <- github.com/AshwagAlsayed/aic-flickr8k-rev  (data/Flickr8k_text/)
data/raw/Flickr8k.arabic.full.txt    <- github.com/ObeidaElJundi/Arabic-Image-Captioning
data/images/Flicker8k_Dataset/*.jpg  <- Flickr8k_Dataset.zip  (same mirror as the text files)
```

```bash
python prepare_data.py          # builds data/processed/captions.csv and checks that no test photo is in train
python evaluate.py --sanity     # checks the scorer (must print "Sanity checks PASSED.")
python semantic_score.py --sanity
```

We always use the official split: 6,000 train, 1,000 dev, 1,000 test photos. Every choice
(prompts, first translator, epochs) was made on dev; each final setting was run once on test.
The other training settings, such as LoRA rank 16, were fixed in advance; the ablations on dev came later.
One exception: A's translator was changed after test (see above).

## 3. Caption your own photos ("photo in, Arabic caption out")

```bash
python caption.py photo.jpg                          # C: LoRA 100% (best scores); needs checkpoints/lora100/epoch3
python caption.py photo.jpg --method B               # B: zero-shot Arabic
python caption.py photo.jpg --method A               # A: English caption, then TranslateGemma (also prints the English)
python caption.py photo.jpg --method A --translator opus   # A with the previous, much smaller translator
python caption.py my_photos/ --out my_captions.csv   # every image in a folder, saved as CSV
python caption.py photo.jpg --adapter checkpoints/lora25/epoch3   # another adapter
```

The adapters are not on GitHub (they are model weights); train them with step 5.

## 4. Reproduce A and B on the test set

```bash
# B: zero-shot Arabic, prompt P4
python caption_batch.py --prompt P4 --split test --out results/test_B_P4_4B.csv
# A: English caption (prompt E3), then translation
python caption_batch.py --prompt E3 --split test --out results/test_A_E3_4B_en.csv
python translate.py --translator gemma --pred results/test_A_E3_4B_en.csv --out results/test_A_E3_gemma12b.csv
# previous translator: --translator opus --out results/test_A_E3_opus.csv
```

How the prompts and the first translator were chosen (dev only), and the second model for B:

```bash
# Arabic prompts P1-P4 on the first 100 dev photos, then compare them
for p in P1 P2 P3 P4; do python caption_batch.py --prompt $p --split dev --limit 100 --out results/dev100_${p}_4B.csv; done
python compare_prompts.py --limit 100 P1=results/dev100_P1_4B.csv P2=results/dev100_P2_4B.csv P3=results/dev100_P3_4B.csv P4=results/dev100_P4_4B.csv
# translators on the other 900 dev photos (English prompts E1-E3 were compared in the same way on the first 100)
python caption_batch.py --prompt E3 --split dev --skip 100 --out results/dev900_E3_4B_en.csv
for t in opus nllb qwen; do python translate.py --translator $t --pred results/dev900_E3_4B_en.csv --out results/dev900_E3_$t.csv; done
python compare_prompts.py --skip 100 opus=results/dev900_E3_opus.csv nllb=results/dev900_E3_nllb.csv qwen=results/dev900_E3_qwen.csv
# AIN-7B: chooses its prompt on dev, then runs once on test
bash scripts/run_ain.sh
```

Captioning everywhere: greedy, at most 60 new tokens, batch 8, keep the first line. TranslateGemma: greedy, 128 new tokens, batch 16.
Prompts are in `prompts.py`.

## 5. Reproduce C (LoRA fine-tuning)

```bash
bash run_approach_c.sh      # trains on 25%, 50%, 100% of train (3 epochs each), scores every epoch on DEV
# one final setting per data size, once on test (version 3 = after epoch 3):
for p in 25 50 100; do
  python caption_batch.py --prompt P4 --adapter checkpoints/lora$p/epoch3 --split test --out results/test_C${p}_e3.csv
done
```

Training settings (`train_lora.py`): LoRA rank 16, alpha 32, dropout 0.05 on q/k/v/o of the
language model, learning rate 1e-4, batch 4 x 2 accumulation, 3 epochs. The 100% run takes about 4.8 h on an A10G (97 min per epoch, peak 20 GB GPU memory).
Other training captions: `python scripts/teacher_captions.py --max-usd 3` (Gemma 4 31B on Amazon Bedrock, needs an AWS login, cost us $0.47), `python scripts/fix_teacher_captions.py`,
`python scripts/longest_captions.py`, then `./run_teacher_c.sh` (trains both models, about 1 h each, and scores them on DEV). The caption files we used are in `results/`.
Test: `python caption_batch.py --prompt P4 --adapter checkpoints/lora_teacher/epoch3 --split test --out results/test_Cteacher_e3.csv` (and `lora_longest` in the same way).
Rank ablation (dev only): `bash scripts/run_rank_ablation.sh`, then `python scripts/ablation_score.py`.
LoRA-layers ablation, attention + MLP (dev only): `bash scripts/run_layers_ablation.sh`, then `python scripts/ablation_layers_score.py`.
Image-resolution ablation (dev only, no training): `bash scripts/run_resolution_ablation.sh`
(`caption_batch.py --max-pixels / --min-pixels`; left out = each photo at its own size).
Beam-search ablation (dev only, no training): `bash scripts/run_beam_ablation.sh`
(`caption_batch.py --num-beams`; left out = greedy).

## 6. Score

```bash
python evaluate.py --pred results/test_C100_e3.csv --ref rev --split test     # BLEU-1..4, ROUGE-L, CIDEr
python evaluate.py --pred results/test_C100_e3.csv --ref mt  --split test     # against machine-translated refs
python semantic_score.py --pred results/test_C100_e3.csv --split test         # BERTScore (AraBERT)
python scripts/compare_test.py "A=results/test_A_E3_gemma12b.csv" "C100=results/test_C100_e3.csv"   # scores + paired bootstrap
#   --refs mt: machine-translated references; --human-check: every method against references 1-4, like the human row
```

`arabic_norm.py` normalises Arabic text (alef forms, diacritics, punctuation) for scoring only.

## 7. Error analysis and human evaluation

```bash
python scripts/make_eval_sample.py   # 100 random test photos, captions of A, B, C100 shuffled; key kept apart
python scripts/error_analysis.py     # error rates per method from the blind labels + automatic checks
python scripts/missing_endings.py    # list captions with only a missing accusative ending
python scripts/colour_tanween.py     # list captions with only tanween on a colour word; then add --accept-endings to the error scripts for the reported rates
python human_eval/build_site.py      # rating page with the photos inside (built page is not committed)
python scripts/count_case_endings.py # missing or wrong case endings per method
python human_eval/analyze.py human_eval/answers/rater_*.csv --out human_eval/answers/summary_2raters.csv   # picks per method, Krippendorff's alpha
python scripts/human_eval_pairs.py human_eval/answers/rater_*.csv   # differences between methods with 95% ranges
# second page: A, C100 and C trained on Gemma captions, 100 other test photos (FINDINGS.md 3.22)
python scripts/make_eval_sample.py --teacher && python human_eval/build_site.py --teacher
python human_eval/analyze.py human_eval/answers_teacher/rater_*.csv --key results/eval_sample_v3_teacher/key.csv --out human_eval/answers_teacher/summary.csv
python scripts/human_eval_pairs.py --teacher human_eval/answers_teacher/rater_*.csv
# final page: all four methods, 100 other test photos (FINDINGS.md 3.25)
python scripts/make_eval_sample.py --final && python human_eval/build_site.py --final
python human_eval/analyze.py human_eval/answers_final/rater_*.csv --key results/eval_sample_v4_final/key.csv --out human_eval/answers_final/summary_3raters.csv
python scripts/human_eval_pairs.py --final human_eval/answers_final/rater_*.csv
python scripts/error_analysis.py --teacher   # mistakes in the same 300 captions (blind AI labels)
python scripts/choice_vs_mistakes.py         # did raters avoid captions with mistakes?
python human_eval/label_check_teacher/build.py   # page where a person checks these AI labels (built page is not committed)
python scripts/label_check_teacher_summary.py   # the person's check against the AI labels
python human_eval/label_check_missed/sample.py && python human_eval/label_check_missed/build.py   # page: 60 captions the AI called correct, did it miss a mistake?
python scripts/corrected_mistake_rates.py   # mistake rates corrected with the person's two checks
```

The sample with the new A captions is `results/eval_sample_v2/`; the old one (OPUS-MT) is `results/eval_sample/`.
The error labels (`labels_*.csv` in both) were made by AI labellers working blind
(two independent labellers, a third settling disagreements); see `FINDINGS.md`.
People's answers are in `human_eval/answers/` (one question per photo: which caption is the best?).
`human_eval/answers_old_version/` holds answers about the previous translator's captions; they are not used in the results.

## Repository map

| File | Purpose |
|---|---|
| `prepare_data.py` | builds `data/processed/captions.csv`, leakage check |
| `prompts.py` | prompts P1-P4 (Arabic) and E1-E3 (English) |
| `caption_batch.py` / `caption.py` | captioning on a split / on your own photos |
| `translate.py` | TranslateGemma, OPUS-MT, NLLB or Qwen translation (Approach A) |
| `train_lora.py`, `run_approach_c.sh`, `run_teacher_c.sh` | Approach C |
| `evaluate.py`, `semantic_score.py`, `arabic_norm.py` | scoring |
| `scripts/` | AIN-7B run, test significance tests, rank ablation, MT-reference scoring, error analysis |
| `human_eval/` | rating page and its analysis |
| `results/` | every caption file and score table |

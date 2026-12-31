# Arabic Image Captioning (master's deep learning course project)

## Goal
Compare three ways to get Arabic image captions from a pretrained vision-language model:
A) caption in English, then translate; B) ask the model in Arabic directly (zero-shot);
C) LoRA fine-tuning of Qwen3-VL-4B on 25%, 50% and 100% of training data.

Main model for A, B and C: Qwen/Qwen3-VL-4B-Instruct (chosen 2026-12-17 on dev; 2B is kept only as a model-size comparison).
Translator for A: google/translategemma-12b-it (since 2026-12-30, bfloat16, greedy). It replaced OPUS-MT after the OPUS-MT test
results were known; OPUS-MT files and scores are kept as "A (previous translator)". See FINDINGS.md 3.21.

Human evaluation: rating page asks one question per photo (best of A, B, C100; 100 test photos). Only answers in human_eval/answers/ count;
human_eval/answers_old_version/ (OPUS-MT captions) is kept as a record and not used. Two raters done (M and R2, both project authors, so not independent): A 50%, C 27%, B 21%. See FINDINGS.md 3.17.

Teacher experiment (FINDINGS.md 3.22, 2026-12-31): two extra C models trained on 1 caption per train photo, by Gemma 4 31B ("Cteacher") or the longest Rev caption ("Clongest", the control).
Test CIDEr 0.411 and 1.094 (C100 1.398). Main measure = people's choice between A, C100 and Cteacher on 100 new test photos (results/eval_sample_v3_teacher/, answers in human_eval/answers_teacher/):
done by M and R2 on 2026-12-31: Cteacher 42%, A 36%, C100 16%. Cteacher clearly beats C100, no clear difference from A.
But blind AI labels on the same captions: any mistake Cteacher 43%, A 28%, C100 26% (Cteacher clearly worse than both). Author's check of 20 labels: AI missed a mistake in 4 of 8 captions it marked correct; in 60 more it missed 8. Corrected rates: Cteacher 48%, A 43%, C100 25% (Cteacher clearly worse than C100, not clear against A).

Final human evaluation (FINDINGS.md 3.25, 2026-12-31): A, B, C100, Cteacher on 100 new test photos (results/eval_sample_v4_final/, answers in human_eval/answers_final/). Raters M (author), R3 and R4 (outside), equal weight (author's decision, against the written plan):
Cteacher 39%, A 21%, C100 17%, B 9%. Cteacher clearly ahead of all; with the outside raters only, not clear against A. Reports must say one rater is an author and give both results. The second author may be added next.

Error rule (since 2026-12-31, author's decision): a missing accusative ending and tanween on a colour word ("أزرقًا") are NOT errors; other wrong endings are. Scripts: --accept-endings. The numbers above use the old rule; reported rates now (any error):
first sample A 17%, B 43%, C100 7%; second sample corrected A 40%, C100 19%, Cteacher 50%. Say in reports what changes if both are counted (first: A 23%, C100 19%, not clear; second: A 43%, C100 25%, Cteacher 48%). See FINDINGS.md 3.21c.

LoRA layers ablation (FINDINGS.md 3.23): attention + MLP on 25% data, dev CIDEr 1.264 against 1.222 (not clear), BERTScore 0.849 against 0.843 (clear). Main models use attention only.

## Data (already prepared)
- data/raw/: flickr8k-rev.txt (main, 5 captions/image), Flickr8k.arabic.full.txt (machine-translated, 3/image),
  official Flickr8k split files (6000 train / 1000 dev / 1000 test).
- data/processed/captions.csv: one row per caption (image, cap_idx, caption, source=rev|mt, split).
- Always use the official split. Never let a test image into training.

## Existing code (do not change without tests)
- prepare_data.py: builds captions.csv, checks for leakage.
- arabic_norm.py: Arabic normalization, used ONLY for scoring.
- evaluate.py: BLEU-1..4, ROUGE-L, CIDEr. `python evaluate.py --sanity` must still pass after any change.
- Human agreement on test (Rev refs): BLEU-4 0.249, CIDEr 1.133.

## Compute
- Laptop (Windows, conda env "arcap"): code, data prep, scoring. No GPU work.
- AWS EC2 g6.xlarge (L4 24 GB) or g5.xlarge: all model inference and training.
  TranslateGemma needs about 25 GB of GPU memory in bfloat16: it ran on an L40S (46 GB), weights on the second disk (/opt/dlami/nvme).

## How to work with me
- I'm learning: go in small steps, explain what each change does and why, in simple language.
- Show me the plan before big changes. One task at a time.
- After each experiment, add a line to EXPERIMENTS.md (date, settings, scores, one-line note),
  and add what we learned to FINDINGS.md (notes for the final report).
# Experiments

One line per experiment. Scores use the Rev references.
"Non-Arabic" = captions containing any non-Arabic letter. BERTScore = AraBERT v02, layer 9, F1 (captions with no Arabic score 0).

## Approach B: zero-shot prompt selection (dev split only)

Settings for all rows: Qwen/Qwen3-VL-2B-Instruct, first 100 dev photos sorted by name, batch size 8, greedy decoding, max 60 new tokens.
Human level on the same photos (caption 0 against the other 4): BLEU-4 0.195, CIDEr 1.019, BERTScore 0.815.
CIDEr differences between P1-P4 are not reliable: every 95% bootstrap range includes 0.

| Date | Prompt | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | P1 | 0.390 | 0.092 | 0.339 | 0.374 | 0.673 | 7.7 | 15/100 | Short basic prompt; 7 captions have no Arabic at all. |
| 2026-12-17 | P2 | 0.391 | 0.072 | 0.329 | 0.348 | 0.705 | 7.2 | 17/100 | More detailed instructions; most captions with non-Arabic letters. |
| 2026-12-17 | P3 | 0.408 | 0.083 | 0.331 | 0.370 | 0.709 | 6.5 | 12/100 | P2 + example; sometimes copies the example (bicycle in the street for a boxing match). |
| 2026-12-17 | P4 | 0.392 | 0.070 | 0.336 | 0.343 | 0.725 | 6.8 | 13/100 | P3 + "Arabic words only"; did not stop the language switching. |

## Model size check (dev split only)

Same 100 dev photos and settings as above, but with Qwen/Qwen3-VL-4B-Instruct.
CIDEr change from 2B to 4B (95% bootstrap range): P1 -0.083 (-0.152 to -0.011), P2 +0.210 (+0.103 to +0.314),
P3 +0.200 (+0.090 to +0.311), P4 +0.285 (+0.165 to +0.414).

| Date | Model | Prompt | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | 4B | P1 | 0.325 | 0.071 | 0.330 | 0.291 | 0.666 | 12.9 | 5/100 | Worst prompt on 4B: captions are twice as long as human ones. |
| 2026-12-17 | 4B | P2 | 0.468 | 0.120 | 0.403 | 0.558 | 0.764 | 7.0 | 2/100 | Clearly better than 2B and language switching is rare; grammar mistakes remain. |
| 2026-12-17 | 4B | P3 | 0.483 | 0.121 | 0.414 | 0.570 | 0.770 | 7.1 | 1/100 | About equal to P2; no word-for-word copies of the example found. |
| 2026-12-17 | 4B | P4 | 0.479 | 0.137 | 0.422 | 0.628 | 0.770 | 7.0 | 1/100 | Highest CIDEr, but its lead over P2 and P3 could still be luck. |

## Prompt confirmation (dev split only)

Qwen/Qwen3-VL-4B-Instruct on the other 900 dev photos (`--skip 100`), same settings as above.
Human level on these photos: BLEU-4 0.227, CIDEr 1.115, BERTScore 0.817.
CIDEr differences (95% bootstrap range): P2-P3 -0.009 (-0.031 to +0.013), P2-P4 -0.010 (-0.033 to +0.013), P3-P4 -0.001 (-0.016 to +0.014).
BERTScore differences: P4-P2 +0.0066 (+0.0031 to +0.0105), P3-P2 +0.0047 (+0.0013 to +0.0084), P4-P3 +0.0020 (-0.0006 to +0.0044).
**Final prompt for Approach B: P4.**

| Date | Model | Prompt | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | 4B | P2 | 0.478 | 0.122 | 0.432 | 0.546 | 0.769 | 7.0 | 35/900 | Tied with P3 and P4 on CIDEr. |
| 2026-12-17 | 4B | P3 | 0.481 | 0.127 | 0.439 | 0.555 | 0.773 | 7.1 | 36/900 | Tied; the example brings no measurable gain. |
| 2026-12-17 | 4B | P4 | 0.490 | 0.128 | 0.441 | 0.556 | 0.775 | 6.9 | 31/900 | Highest on every score, but by tiny margins; its lead on the first 100 photos did not hold. |

## Final test results (1,000 test photos)

Human level: BLEU-4 0.249, CIDEr 1.133, BERTScore 0.819.

| Date | Approach | Model | Prompt | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | B: Zero-shot Arabic (direct) | 4B | P4 | 0.504 | 0.123 | 0.449 | 0.571 | 0.777 | 6.8 | 40/1000 | Final Approach B result; about half the human CIDEr. |
| 2026-12-17 | A (previous translator): Translate (English caption, then OPUS-MT) | 4B | E3 | 0.477 | 0.127 | 0.422 | 0.613 | 0.762 | 7.0 | 10/1000 | Final Approach A result; higher CIDEr than B but not clearly, lower BERTScore. |

## Approach A: English caption, then translation (dev split only)

Qwen/Qwen3-VL-4B-Instruct writes the English caption (first 100 dev photos, greedy). Prompts E1, E2 and E3 are in `prompts.py`.
Translators are in `translate.py`: OPUS-MT and NLLB use 4 beams, Qwen is greedy.
For comparison, Approach B (P4) on the same photos: CIDEr 0.628, BERTScore 0.770.

| Date | Prompt | Translator | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | E1 | OPUS-MT | 0.295 | 0.050 | 0.323 | 0.158 | 0.653 | 18.3 | 7/100 | Far too long. |
| 2026-12-17 | E1 | NLLB 1.3B | 0.272 | 0.038 | 0.302 | 0.165 | 0.657 | 17.3 | 1/100 | Far too long. |
| 2026-12-17 | E1 | Qwen 4B | 0.268 | 0.028 | 0.291 | 0.122 | 0.637 | 17.6 | 17/100 | Far too long; many language switches. |
| 2026-12-17 | E2 | OPUS-MT | 0.368 | 0.077 | 0.359 | 0.423 | 0.709 | 9.4 | 1/100 | Tied with the other translators on CIDEr. |
| 2026-12-17 | E2 | NLLB 1.3B | 0.359 | 0.070 | 0.341 | 0.436 | 0.717 | 9.4 | 0/100 | Highest CIDEr of the six, still clearly below Approach B. |
| 2026-12-17 | E2 | Qwen 4B | 0.380 | 0.068 | 0.358 | 0.401 | 0.704 | 9.5 | 5/100 | No extra model, but some language switches. |
| 2026-12-17 | E3 | OPUS-MT | 0.443 | 0.106 | 0.402 | 0.622 | 0.758 | 7.0 | 1/100 | E2 with "fewer than 8 words"; tied with Approach B on these photos. |
| 2026-12-17 | E3 | NLLB 1.3B | 0.395 | 0.083 | 0.360 | 0.516 | 0.758 | 7.1 | 0/100 | Better than E2; same BERTScore as OPUS-MT. |
| 2026-12-17 | E3 | Qwen 4B | 0.444 | 0.089 | 0.388 | 0.528 | 0.741 | 7.3 | 2/100 | Better than E2; lowest BERTScore of the E3 runs. |

### Confirmation on the other 900 dev photos

Same settings, `--skip 100`. Approach B (P4) on the same photos: CIDEr 0.556, BERTScore 0.775.
CIDEr differences (95% bootstrap range): OPUS-NLLB +0.073 (+0.040 to +0.110), OPUS-Qwen +0.133 (+0.092 to +0.176), OPUS-B +0.066 (+0.016 to +0.115).
**Final setup for Approach A until 2026-12-30: E3 + OPUS-MT** (now: E3 + TranslateGemma 12B, see the last section).

| Date | Prompt | Translator | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | E3 | OPUS-MT | 0.476 | 0.129 | 0.423 | 0.622 | 0.761 | 7.0 | 8/900 | Best CIDEr, clear lead; beats Approach B on CIDEr but not on BERTScore. |
| 2026-12-17 | E3 | NLLB 1.3B | 0.433 | 0.104 | 0.387 | 0.548 | 0.765 | 7.0 | 1/900 | Slightly better BERTScore than OPUS-MT. |
| 2026-12-17 | E3 | Qwen 4B | 0.446 | 0.098 | 0.400 | 0.489 | 0.733 | 7.2 | 62/900 | Clearly the weakest translator; many language switches. |

## Approach C: LoRA trial (train photos only)

2026-12-17: `train_lora.py --trial --epochs 10`, Qwen/Qwen3-VL-4B-Instruct, prompt P4, 20 train photos (100 captions), rank 16, lr 1e-4.
Loss 2.658 to 0.517; on the same 20 photos, CIDEr went from 0.934 to 2.549. 1.54 s per update.
Note: training works. This is not a result on new photos.

## Approach C: LoRA fine-tuning (1,000 dev photos)

`run_approach_c.sh`: Qwen/Qwen3-VL-4B-Instruct, prompt P4, rank 16, lr 1e-4, 8 captions per update, 3 epochs.
Human level on these photos: BLEU-4 0.225, CIDEr 1.100, BERTScore 0.817.

| Date | Method | Version (epoch) | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | C: LoRA fine-tuning (25% of data) | 1 | 0.700 | 0.319 | 0.582 | 1.161 | 0.840 | 5.5 | 1/1000 | Already about double the CIDEr of A and B. |
| 2026-12-17 | C: LoRA fine-tuning (25% of data) | 2 | 0.709 | 0.336 | 0.594 | 1.220 | 0.842 | 5.6 | 1/1000 | Tied with version 3. |
| 2026-12-17 | C: LoRA fine-tuning (25% of data) | 3 | 0.713 | 0.343 | 0.595 | 1.222 | 0.843 | 5.6 | 4/1000 | Best dev CIDEr: the version we keep. Training took 72 minutes. |
| 2026-12-17 | C: LoRA fine-tuning (50% of data) | 1 | 0.702 | 0.330 | 0.585 | 1.174 | 0.840 | 5.5 | 0/1000 | Below the best 25% version. |
| 2026-12-17 | C: LoRA fine-tuning (50% of data) | 2 | 0.719 | 0.352 | 0.604 | 1.254 | 0.848 | 5.5 | 2/1000 | Higher CIDEr than 25%, but not clearly. |
| 2026-12-17 | C: LoRA fine-tuning (50% of data) | 3 | 0.726 | 0.362 | 0.608 | 1.292 | 0.848 | 5.6 | 1/1000 | Best dev CIDEr: the version we keep. Clearly better than 25% (+0.070). |
| 2026-12-18 | C: LoRA fine-tuning (100% of data) | 1 | 0.724 | 0.361 | 0.602 | 1.264 | 0.846 | 5.5 | 1/1000 | Below the best 50% version. |
| 2026-12-18 | C: LoRA fine-tuning (100% of data) | 2 | 0.748 | 0.386 | 0.617 | 1.346 | 0.851 | 5.5 | 1/1000 | Tied with version 3. |
| 2026-12-18 | C: LoRA fine-tuning (100% of data) | 3 | 0.749 | 0.395 | 0.623 | 1.383 | 0.854 | 5.6 | 3/1000 | Best dev CIDEr: the version we keep. Clearly better than 50% (+0.091). Training took 4 h 50 min. |

## Final test results: Approach C (1,000 test photos)

Version 3 of each run, prompt P4, run once. A and B test results are in "Final test results" above.

| Date | Method | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 0.715 | 0.339 | 0.606 | 1.248 | 0.847 | 5.6 | 0/1000 | More than double A and B (+0.635 over A). |
| 2026-12-18 | C: LoRA fine-tuning (50% of data) | 0.735 | 0.358 | 0.619 | 1.315 | 0.853 | 5.5 | 0/1000 | Clearly better than 25% (+0.067). |
| 2026-12-18 | C: LoRA fine-tuning (100% of data) | 0.754 | 0.390 | 0.630 | 1.398 | 0.859 | 5.5 | 2/1000 | Best method. Clearly better than 50% (+0.083). |

## Ablation: LoRA rank (25% of data, 1,000 dev photos)

`scripts/run_rank_ablation.sh`: same settings as the 25% run, only rank changes (alpha = 2 x rank). Rank 16 is the existing run.
Adapters: `checkpoints/lora25_r8`, `checkpoints/lora25` (rank 16), `checkpoints/lora25_r32`, `checkpoints/lora25_r64`.
No difference between ranks is statistically clear (see FINDINGS.md 3.14).

| Date | Method | Rank (alpha) | Version | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 8 (16) | 1 | 0.672 | 0.296 | 0.577 | 1.094 | 0.834 | 5.8 | 1/1000 | 5.9 M trainable, 19.8 GB, 72 min. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 8 (16) | 2 | 0.687 | 0.305 | 0.581 | 1.152 | 0.835 | 5.7 | 1/1000 | |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 8 (16) | 3 | 0.701 | 0.326 | 0.589 | 1.181 | 0.839 | 5.7 | 1/1000 | Best version of rank 8. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 32 (64) | 1 | 0.705 | 0.335 | 0.584 | 1.178 | 0.838 | 5.7 | 1/1000 | 23.6 M trainable, 19.9 GB, 72 min. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 32 (64) | 2 | 0.718 | 0.338 | 0.592 | 1.211 | 0.842 | 5.5 | 0/1000 | Best version of rank 32. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 32 (64) | 3 | 0.704 | 0.331 | 0.591 | 1.196 | 0.841 | 5.6 | 7/1000 | Slightly below epoch 2 (not clear). |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 64 (128) | 1 | 0.685 | 0.327 | 0.561 | 1.091 | 0.830 | 4.9 | 1/1000 | 47.2 M trainable, 20.3 GB, 73 min. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 64 (128) | 2 | 0.707 | 0.333 | 0.595 | 1.214 | 0.843 | 5.7 | 3/1000 | Best version of rank 64. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 64 (128) | 3 | 0.704 | 0.330 | 0.595 | 1.203 | 0.843 | 5.7 | 7/1000 | Slightly below epoch 2 (not clear). |

## Test scores against machine-translated (MT) references (1,000 test photos, 3 MT captions per photo)

Same test captions as above, scored against the older MT Arabic captions instead of Rev. CIDEr against Rev in brackets.

| Date | Method | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr (Rev) | BERTScore | Note |
|---|---|---|---|---|---|---|---|
| 2026-12-18 | A (previous translator): Translate (English caption, then OPUS-MT) | 0.450 | 0.110 | 0.366 | 0.613 (0.613) | 0.736 | No drop: MT refs favour MT wording. |
| 2026-12-18 | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 0.428 | 0.078 | 0.352 | 0.458 (0.571) | 0.736 | Lowest with both sets. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | 0.508 | 0.154 | 0.432 | 0.761 (1.248) | 0.774 | |
| 2026-12-18 | C: LoRA fine-tuning (50% of data) | 0.522 | 0.161 | 0.436 | 0.777 (1.315) | 0.777 | |
| 2026-12-18 | C: LoRA fine-tuning (100% of data) | 0.530 | 0.173 | 0.445 | 0.836 (1.398) | 0.780 | Still best; same ranking as Rev. |

## Error analysis (100 random test photos, seed 0; blind AI labels: 2 labellers + judge)

Labels per caption against the photo only (`results/eval_sample/LABEL_GUIDE.md`). Agreement before the judge: Cohen's kappa 0.66 to 0.95.

| Date | Method | Hallucination | Wrong action | Wrong attribute | Grammar (strict / lenient) | Dialect or foreign | Any error | Note |
|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | A (previous translator): Translate (English caption, then OPUS-MT) | 1% | 4% | 3% | 41% / 38% | 3% | 49% | Sees well, translation breaks the Arabic. |
| 2026-12-18 | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 10% | 8% | 4% | 21% / 19% | 6% | 36% | Better Arabic, more visual mistakes. |
| 2026-12-18 | C: LoRA fine-tuning (100% of data) | 1% | 3% | 0% | 15% / 2% | 2% | 18% | Fewest errors; grammar errors are missing case endings copied from Rev. |

## Approach B with a second model: AIN-7B (MBZUAI/AIN, based on Qwen2-VL-7B)

Same protocol as Qwen: prompt chosen on the first 100 dev photos, then all 1,000 dev photos, then test once. Greedy, 60 new tokens, batch 8.

| Date | Method | Split | Prompt | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | B: Zero-shot Arabic (AIN-7B) | dev (first 100) | P1 | | | | 0.518 | | | | |
| 2026-12-18 | B: Zero-shot Arabic (AIN-7B) | dev (first 100) | P2 | | | | 0.369 | | | | |
| 2026-12-18 | B: Zero-shot Arabic (AIN-7B) | dev (first 100) | P4 | | | | 0.530 | | | | Chosen. Qwen-4B P4 on the same photos: 0.628. |
| 2026-12-18 | B: Zero-shot Arabic (AIN-7B) | dev (1,000) | P4 | | | | 0.512 | | | | |
| 2026-12-18 | B: Zero-shot Arabic (AIN-7B) | test (1,000) | P4 | 0.424 | 0.105 | 0.424 | 0.486 | 0.743 | 10.2 | 6/1000 | Clearly below Qwen-4B B (CIDEr -0.085) and A; long captions, fluent Arabic. MT refs: CIDEr 0.452. |

## Ablation: image resolution (no training, 1,000 dev photos)

`scripts/run_resolution_ablation.sh`: prompt P4, greedy, 60 new tokens, batch 8; only the image size given to the model changes. C uses the existing 25% adapter (`checkpoints/lora25/epoch3`), trained at the default size. Tokens = image tokens for a 500x375 photo. Default rows are the existing files (`dev1000_P4_4B.csv`, `dev1000_C25_e3.csv`). Before the runs, the edited `caption_batch.py` reproduced 16/16 saved captions exactly without the new flags.

| Date | Method | Image size (tokens) | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-18 | B: Zero-shot Arabic (direct) | low, max 50,176 px (48) | 0.475 | 0.125 | 0.422 | 0.523 | 0.772 | 6.8 | 21/1000 | Clearly below default (-0.030, -0.059 to -0.001). 2 min 53 s. |
| 2026-12-18 | B: Zero-shot Arabic (direct) | mid, max 100,352 px (88) | 0.495 | 0.130 | 0.443 | 0.557 | 0.776 | 6.8 | 29/1000 | Tied with default (+0.003). 3 min 05 s. |
| 2026-12-17 | B: Zero-shot Arabic (direct) | default, own size (192) | 0.489 | 0.129 | 0.439 | 0.554 | 0.775 | 6.9 | 32/1000 | Existing result. |
| 2026-12-18 | B: Zero-shot Arabic (direct) | high, min 750,000 px, 2x enlarged (768) | 0.502 | 0.137 | 0.449 | 0.586 | 0.778 | 6.8 | 28/1000 | Clearly above default (+0.032, +0.009 to +0.056). 6 min 22 s. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | low (48) | 0.677 | 0.304 | 0.563 | 1.100 | 0.832 | 5.6 | 2/1000 | Clearly below default (-0.122, -0.175 to -0.075). 2 min 31 s. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | mid (88) | 0.701 | 0.328 | 0.593 | 1.193 | 0.840 | 5.7 | 2/1000 | Below default, not clearly (-0.029, -0.074 to +0.011). 2 min 46 s. |
| 2026-12-17 | C: LoRA fine-tuning (25% of data) | default (192) | 0.713 | 0.343 | 0.595 | 1.222 | 0.843 | 5.6 | 4/1000 | Existing result (version 3). About 3 min 10 s. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | high, 2x enlarged (768) | 0.724 | 0.347 | 0.608 | 1.270 | 0.846 | 5.6 | 3/1000 | Clearly above default (+0.048, +0.007 to +0.089), with no retraining. 5 min 56 s. |

## Ablation: decoding, greedy against beam search (no training, 1,000 dev photos)

`scripts/run_beam_ablation.sh`: prompt P4, default image size, 60 new tokens, batch 8; only `--num-beams` changes. C uses the existing 25% adapter (`checkpoints/lora25/epoch3`). Greedy rows are existing results. Without the flag, the edited `caption_batch.py` reproduced 16/16 saved captions exactly.

| Date | Method | Decoding | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-17 | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | greedy | 0.489 | 0.129 | 0.439 | 0.554 | 0.775 | 6.9 | 32/1000 | Existing result. |
| 2026-12-18 | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | beam 3 | 0.503 | 0.142 | 0.449 | 0.594 | 0.781 | 7.0 | 38/1000 | Clearly above greedy (+0.040, +0.019 to +0.060). 5 min 36 s. |
| 2026-12-18 | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | beam 5 | 0.503 | 0.140 | 0.448 | 0.595 | 0.781 | 7.0 | 38/1000 | Clearly above greedy (+0.041, +0.020 to +0.063); tied with beam 3. 7 min 24 s. |
| 2026-12-17 | C: LoRA fine-tuning (25% of data) | greedy | 0.713 | 0.343 | 0.595 | 1.222 | 0.843 | 5.6 | 4/1000 | Existing result (version 3). About 3 min 10 s. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | beam 3 | 0.718 | 0.359 | 0.609 | 1.281 | 0.848 | 5.9 | 1/1000 | Clearly above greedy (+0.059, +0.019 to +0.099). 5 min 22 s. |
| 2026-12-18 | C: LoRA fine-tuning (25% of data) | beam 5 | 0.711 | 0.353 | 0.609 | 1.289 | 0.848 | 6.1 | 1/1000 | Clearly above greedy (+0.067, +0.025 to +0.108); tied with beam 3. 7 min 18 s. |

## Approach A with a new translator: TranslateGemma 12B replaces OPUS-MT (2026-12-30)

The translator was fixed in advance (FINDINGS.md 3.21), whatever its scores, but after the OPUS-MT test results were known. English captions unchanged (prompt E3).
`translate.py --translator gemma`: `google/translategemma-12b-it`, source `en`, target `ar`, bfloat16 (not 8-bit), greedy, 128 new tokens, batch 16, NVIDIA L40S. Test run once (2 min 22 s of translation).
OPUS-MT rows below are re-scored from the saved files; they match the earlier results.

| Date | Method | Split and references | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-30 | A: Translate (English caption, then TranslateGemma 12B) | dev (1,000), Rev | 0.471 | 0.119 | 0.436 | 0.618 | 0.763 | 7.9 | 1/1000 | Tied with the previous translator: CIDEr +0.003 (-0.030 to +0.036), not clear. |
| 2026-12-17 | A (previous translator): Translate (English caption, then OPUS-MT) | dev (1,000), Rev | 0.472 | 0.127 | 0.421 | 0.615 | 0.761 | 7.0 | 9/1000 | |
| 2026-12-30 | A: Translate (English caption, then TranslateGemma 12B) | dev (last 900), Rev | 0.474 | 0.121 | 0.439 | 0.628 | 0.763 | 7.9 | 1/900 | Above NLLB on CIDEr +0.080 (+0.041 to +0.115); tied with OPUS-MT. |
| 2026-12-30 | **A: Translate (English caption, then TranslateGemma 12B)** | **test (1,000), Rev** | 0.465 | 0.120 | 0.434 | 0.591 | 0.765 | 7.9 | 1/1000 | **Official Approach A result.** Tied with the previous translator: CIDEr -0.023 (-0.058 to +0.013), not clear. |
| 2026-12-17 | A (previous translator): Translate (English caption, then OPUS-MT) | test (1,000), Rev | 0.477 | 0.127 | 0.422 | 0.613 | 0.762 | 7.0 | 10/1000 | |
| 2026-12-30 | A: Translate (English caption, then TranslateGemma 12B) | test (1,000), MT | 0.411 | 0.094 | 0.362 | 0.553 | 0.736 | 7.9 | 1/1000 | Clearly below the previous translator on CIDEr: -0.060 (-0.097 to -0.025). |
| 2026-12-18 | A (previous translator): Translate (English caption, then OPUS-MT) | test (1,000), MT | 0.450 | 0.110 | 0.366 | 0.613 | 0.736 | 7.0 | 10/1000 | |

### Extra check: every method against references 1-4 only, like the human row (test)

`scripts/compare_test.py --human-check`. The scores against all 5 references stay the main results.

| Date | Method | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | CIDEr minus human (95% range) |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-30 | Human (caption 0) | 0.629 | 0.249 | 0.546 | 1.133 | 0.819 | 6.6 | 0/1000 |  |
| 2026-12-30 | A: Translate (English caption, then TranslateGemma 12B) | 0.427 | 0.098 | 0.409 | 0.585 | 0.756 | 7.9 | 1/1000 | -0.548 (-0.605 to -0.483) |
| 2026-12-30 | A (previous translator): Translate (English caption, then OPUS-MT) | 0.440 | 0.107 | 0.401 | 0.616 | 0.754 | 7.0 | 10/1000 | -0.517 (-0.577 to -0.451) |
| 2026-12-30 | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 0.473 | 0.104 | 0.427 | 0.573 | 0.770 | 6.8 | 40/1000 | -0.560 (-0.621 to -0.502) |
| 2026-12-30 | B: Zero-shot Arabic (AIN-7B) | 0.387 | 0.085 | 0.400 | 0.477 | 0.734 | 10.2 | 6/1000 | -0.656 (-0.712 to -0.601) |
| 2026-12-30 | C: LoRA fine-tuning (25% of data) | 0.675 | 0.305 | 0.581 | 1.284 | 0.839 | 5.6 | 0/1000 | +0.151 (+0.079 to +0.229) |
| 2026-12-30 | C: LoRA fine-tuning (50% of data) | 0.694 | 0.323 | 0.592 | 1.350 | 0.845 | 5.5 | 0/1000 | +0.217 (+0.140 to +0.294) |
| 2026-12-30 | C: LoRA fine-tuning (100% of data) | 0.716 | 0.350 | 0.605 | 1.436 | 0.850 | 5.5 | 2/1000 | +0.303 (+0.225 to +0.382) |

### Blind error labels again, with the new A captions (same 100 photos; 2 fresh AI labellers + judge)

`results/eval_sample_v2/`. Kappa before the judge 0.79 to 1.00. All three methods were labelled again; compare methods inside this table, not with the older one.

| Date | Method | Hallucination | Wrong action | Wrong attribute | Grammar (strict / lenient) | Dialect or foreign | Any visual | Any error | Note |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-30 | A: Translate (English caption, then TranslateGemma 12B) | 1% | 4% | 6% | 15% / 9% | 0% | 11% | 23% | Grammar far better than with OPUS-MT (41% / 38%). |
| 2026-12-30 | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 9% | 16% | 6% | 24% / 22% | 5% | 27% | 43% | Same captions as before; these labellers were stricter on actions. |
| 2026-12-30 | C: LoRA fine-tuning (100% of data) | 1% | 3% | 0% | 15% / 2% | 2% | 3% | 19% | Clearly fewer visual errors than A; any error not clearly different from A. |

### Human evaluation (one question per photo, 100 test photos, blind)

| Date | Rater | A: Translate (TranslateGemma 12B) | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | C: LoRA fine-tuning (100% of data) | About the same | Note |
|---|---|---|---|---|---|---|
| 2026-12-30 | M (project author) | 47% (38-57) | 21% (14-29) | 30% (22-39) | 2% (0-5) | A clearly above B; A against C not clear (+17 points, 0 to 34). One rater only. |
| 2026-12-30 | R2 (project author) | 52% | 21% | 24% | 3% | A clearly above C (+28 points, 12 to 44) and B. Fast answers (median 3 s). |
| 2026-12-30 | M and R2 together | 50% (42-57) | 21% (15-28) | 27% (20-35) | 2% (0-6) | A clearly above C (+22.5, 8.5 to 36.5) and B. Same pick on 64 of 100 photos, alpha 0.44. |

### Check of the AI error labels by a person (20 of 300 captions)

| Date | Checked by | Same view on error or no error | Error missed by the AI | AI error judged acceptable | Note |
|---|---|---|---|---|---|
| 2026-12-30 | Project author | 14 of 20 | 2 | 4 | All 4 were case-ending-only errors. Without those, any error is A 17%, B 42%, C100 7%; C100 clearly better than A (-10, -19 to -1). |

## Approach C with other training captions: Gemma 4 31B as teacher, and the longest existing caption (2026-12-31)

Each new model is trained on **one** caption for each of the 6,000 train photos. Everything else is as in the 100% run (Qwen3-VL-4B, P4, rank 16,
3 epochs, batch 4 x 2), so 2,250 updates and about 60 min on an A10G. Plan and meaning: FINDINGS.md 3.22. Files: `results/teacher_*.csv`, `run_teacher_c.sh`.

Dev (1,000 photos, Rev references):

| Date | Method | Version | BLEU-4 | CIDEr | BERTScore | Avg words | Note |
|---|---|---|---|---|---|---|---|
| 2026-12-31 | C: LoRA fine-tuning (longest existing captions) | 1 | 0.238 | 0.962 | 0.805 | 7.8 | |
| 2026-12-31 | C: LoRA fine-tuning (longest existing captions) | 2 | 0.256 | 1.038 | 0.812 | 7.8 | |
| 2026-12-31 | C: LoRA fine-tuning (longest existing captions) | 3 | 0.267 | 1.079 | 0.815 | 7.8 | Best dev CIDEr: kept. |
| 2026-12-31 | C: LoRA fine-tuning (Gemma captions) | 1 | 0.093 | 0.401 | 0.734 | 10.6 | |
| 2026-12-31 | C: LoRA fine-tuning (Gemma captions) | 2 | 0.101 | 0.421 | 0.734 | 10.7 | |
| 2026-12-31 | C: LoRA fine-tuning (Gemma captions) | 3 | 0.100 | 0.423 | 0.736 | 10.6 | Best dev CIDEr: kept. |

Test (1,000 photos, run once):

| Date | Method | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | CIDEr (MT refs) | BERTScore (MT refs) | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-31 | C: LoRA fine-tuning (Gemma captions) | 0.389 | 0.096 | 0.392 | 0.411 | 0.736 | 0.353 | 0.704 | 10.6 | 10/1000 |
| 2026-12-31 | C: LoRA fine-tuning (longest existing captions) | 0.635 | 0.273 | 0.572 | 1.094 | 0.820 | 0.790 | 0.767 | 7.8 | 1/1000 |
| 2026-12-18 | C: LoRA fine-tuning (100% of data), for comparison | 0.754 | 0.390 | 0.630 | 1.398 | 0.859 | 0.836 | 0.780 | 5.5 | 2/1000 |

Note: Gemma-trained C is clearly the lowest of A, B (Qwen) and all C models on CIDEr and BERTScore, with both reference sets. The people's choice below says the opposite.

Human evaluation (the main measure; one question per photo, 100 new test photos, blind):

| Date | Rater | A: Translate (TranslateGemma 12B) | C: LoRA fine-tuning (100% of data) | C: LoRA fine-tuning (Gemma captions) | About the same | Note |
|---|---|---|---|---|---|---|
| 2026-12-31 | M (project author) | 31% | 17% | 38% | 14% | Gemma-trained C clearly above C100 (+21, 7 to 35). |
| 2026-12-31 | R2 (project author) | 41% | 14% | 45% | 0% | Same (+31, 17 to 45). Very fast: median 1.8 s between answers. |
| 2026-12-31 | Both | 36% (28-44) | 16% (11-20) | 42% (34-49) | 7% (4-10) | Gemma-trained C minus C100: +26 (15.5 to 36.5), clear. Minus A: +5.5 (-9 to 19.5), not clear. Same answer on 47 of 100, alpha 0.21. |

Mistakes in the same 300 captions (blind AI labels, two labellers and a judge; share of captions, 95% range):

| Date | Method | Any visual mistake | Grammar | Any mistake | Any mistake, without endings only | Note |
|---|---|---|---|---|---|---|
| 2026-12-31 | A: Translate (TranslateGemma 12B) | 12% (6-18) | 19% (11-27) | 28% (20-37) | 22% | |
| 2026-12-31 | C: LoRA fine-tuning (100% of data) | 8% (3-14) | 21% (13-29) | 26% (18-35) | 17% | No clear difference from A. |
| 2026-12-31 | C: LoRA fine-tuning (Gemma captions) | 23% (15-31) | 23% (15-31) | 43% (33-52) | 42% | Picked most by people, but clearly more mistakes than C100 (+17, 5 to 28) and A (+15, 1 to 29). |

Person's check of 20 of these AI labels (2026-12-31, project author, answered before seeing the AI): accepted 10 of 12 marked mistakes, found a mistake in 4 of 8 captions marked as correct. The rates above are probably too low, and the gap between the methods is not confirmed by people.

Second check, 60 captions the AI called correct (2026-12-31, project author): 8 missed mistakes (A 5 of 20, Gemma-trained C 3 of 20, C100 0 of 20). Corrected mistake rates from both checks:

| Date | Method | AI rate | Corrected rate (95% range) | Note |
|---|---|---|---|---|
| 2026-12-31 | A: Translate (TranslateGemma 12B) | 28% | 43% (29-58) | 33% without fine points of wording |
| 2026-12-31 | C: LoRA fine-tuning (100% of data) | 26% | 25% (16-38) | Fewest mistakes |
| 2026-12-31 | C: LoRA fine-tuning (Gemma captions) | 43% | 48% (33-61) | Clearly more than C100 (+23, 7 to 36); against A not clear (+5, -13 to 22) |

## Rule change: a missing accusative ending is not an error (2026-12-31)

Same labels, new counting (`--ignore-missing-endings`, FINDINGS.md 3.21b). Only C100 changes.

| Date | Method | Any error, first sample | Any error, second sample (corrected) | Note |
|---|---|---|---|---|
| 2026-12-31 | A: Translate (TranslateGemma 12B) | 23% | 28% (45%) | |
| 2026-12-31 | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 43% | - | |
| 2026-12-31 | C: LoRA fine-tuning (100% of data) | 7% (was 19%) | 17% (19%) | First sample: now clearly fewer than A |
| 2026-12-31 | C: LoRA fine-tuning (Gemma captions) | - | 43% (51%) | |

## Second rule change: tanween on a colour word is not an error (2026-12-31)

Same labels, new counting (`--accept-endings`, FINDINGS.md 3.21c). Only A changes. These are the reported rates.

| Date | Method | Any error, first sample | Any error, second sample (corrected) | Note |
|---|---|---|---|---|
| 2026-12-31 | A: Translate (TranslateGemma 12B) | 17% (was 23%) | 22% (40%) | First sample: C100 still clearly fewer (-10, -19 to -1) |
| 2026-12-31 | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 43% | - | |
| 2026-12-31 | C: LoRA fine-tuning (100% of data) | 7% | 17% (19%) | |
| 2026-12-31 | C: LoRA fine-tuning (Gemma captions) | - | 43% (50%) | Against A: clear by AI labels, not clear after correction |

## Ablation: LoRA layers (25% of data, 1,000 dev photos)

`scripts/run_layers_ablation.sh`: same settings as the 25% run (rank 16), LoRA also on the MLP layers.

| Date | Method | Layers | Epoch | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | Note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-31 | C: LoRA fine-tuning (25% of data) | attention + MLP | 1 | 0.713 | 0.327 | 0.588 | 1.164 | 0.842 | 5.3 | 1/1000 | |
| 2026-12-31 | C: LoRA fine-tuning (25% of data) | attention + MLP | 2 | 0.713 | 0.338 | 0.600 | 1.244 | 0.846 | 5.7 | 2/1000 | |
| 2026-12-31 | C: LoRA fine-tuning (25% of data) | attention + MLP | 3 | 0.719 | 0.349 | 0.604 | 1.264 | 0.849 | 5.6 | 5/1000 | Best. Against attention only (1.222, 0.843): CIDEr not clear, BERTScore clear |

## Last human evaluation: four methods (FINDINGS.md 3.25)

100 new test photos, "which caption is the best?". Three raters with equal weight; M is an author (not in the original plan).

| Date | Rater | A: Translate (TranslateGemma 12B) | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | C: LoRA fine-tuning (100% of data) | C: LoRA fine-tuning (Gemma captions) | Same | Note |
|---|---|---|---|---|---|---|---|
| 2026-12-31 | M (author) | 14% | 5% | 12% | 48% | 21% | |
| 2026-12-31 | R3 (outside) | 21% | 7% | 14% | 34% | 24% | |
| 2026-12-31 | R4 (outside) | 27% | 14% | 24% | 35% | 0% | |
| 2026-12-31 | All three | 21% | 9% | 17% | 39% | 15% | Gemma-trained C against A +18.3 (9 to 27.7), clear; outside raters only +10.5 (-0.5 to 21), not clear; alpha 0.08 |

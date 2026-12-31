# Findings: notes for the final report

What we learned and the evidence for it. The log of every run is in [EXPERIMENTS.md](EXPERIMENTS.md).

**Status (2026-12-30):** Approach A now uses TranslateGemma 12B instead of OPUS-MT (see 3.21): test CIDEr 0.591, BERTScore 0.765, a tie with OPUS-MT (0.613, 0.762), but far fewer grammar errors (9% against 40%, rule of 3.21c). Sections about A before 3.21 describe the previous translator. Human evaluation: two raters clearly prefer A (50%) to C (27%), although C has much higher scores, see 3.17. The final evaluation of all four methods is in 3.25.

**Status (2026-12-17, older):** All approaches are finished and scored on the test set (see section 2, Final test results). Best result: LoRA fine-tuning on 100% of the data, CIDEr 1.398 on test. Ablation of LoRA rank finished (see 3.14): rank makes no clear difference. Still to do: manual rating.

## 1. Setup

- **Task:** one short Arabic caption per photo, zero-shot (no training on our data).
- **Photos:** first 100 dev photos, sorted by name, to develop the prompts; the other 900 dev photos to choose between them. No test photos were used to compare prompts or models.
- **References:** 5 human captions per photo (Flickr8k-Rev).
- **Models:** Qwen3-VL-2B-Instruct and Qwen3-VL-4B-Instruct.
- **Generation:** greedy decoding, at most 60 new tokens, batch size 8, bfloat16.
- **Hardware and software:** NVIDIA A10G (24 GB), PyTorch 2.14.1, Transformers 5.27.1.

### Prompts

| Name | Content |
|---|---|
| P1 | Basic: one short sentence in Modern Standard Arabic |
| P2 | Detailed: under 12 words; who/what, action, place; clear colours; nothing that is not in the photo |
| P3 | P2 + one example caption (a man in a red shirt riding a bicycle in the street) |
| P4 | P3 + "use Arabic words only" |

The exact Arabic text is in `PROMPTS` in `prompts.py`.

### Metrics

- **CIDEr** is the main score. BLEU and ROUGE-L are also reported. All use normalized Arabic.
- **BERTScore** measures meaning, with AraBERT v02 (layer 9, F1). A caption with no Arabic scores 0.
  - Check on 1,000 dev photos: human captions scored 0.817 for the right photo and 0.629 for a wrong photo.
    The right one won on 97.7% of photos. So about 0.63 is the "wrong caption" level, not 0.
- **Non-Arabic count:** captions with at least one letter outside the Arabic alphabet.
- **Paired bootstrap:** photos are re-picked 1,000 times to see whether a CIDEr difference could be luck.
  A 95% range that includes 0 means there is no clear winner.
- **Human row:** human caption 0 scored against the other 4. The models are scored against 5,
  so the human scores are slightly underestimated in comparison.

## 2. Results (100 dev photos)

| Model | Prompt | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | No Arabic at all |
|---|---|---|---|---|---|---|---|---|---|
| 2B | P1 | 0.390 | 0.092 | 0.339 | 0.374 | 0.673 | 7.7 | 15 | 7 |
| 2B | P2 | 0.391 | 0.072 | 0.329 | 0.348 | 0.705 | 7.2 | 17 | 3 |
| 2B | P3 | 0.408 | 0.083 | 0.331 | 0.370 | 0.709 | 6.5 | 12 | 4 |
| 2B | P4 | 0.392 | 0.070 | 0.336 | 0.343 | 0.725 | 6.8 | 13 | 1 |
| 4B | P1 | 0.325 | 0.071 | 0.330 | 0.291 | 0.666 | 12.9 | 5 | 3 |
| 4B | P2 | 0.468 | 0.120 | 0.403 | 0.558 | 0.764 | 7.0 | 2 | 0 |
| 4B | P3 | 0.483 | 0.121 | 0.414 | 0.570 | 0.770 | 7.1 | 1 | 0 |
| 4B | P4 | 0.479 | 0.137 | 0.422 | 0.628 | 0.770 | 7.0 | 1 | 0 |
| Human | - | 0.614 | 0.195 | 0.528 | 1.019 | 0.815 | 6.4 | 0 | 0 |

### Confirmation on the other 900 dev photos (4B)

These photos played no part in writing the prompts, so they are the fairer comparison.

| Prompt | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | No Arabic at all |
|---|---|---|---|---|---|---|---|---|
| P2 | 0.478 | 0.122 | 0.432 | 0.546 | 0.769 | 7.0 | 35/900 | 1 |
| P3 | 0.481 | 0.127 | 0.439 | 0.555 | 0.773 | 7.1 | 36/900 | 0 |
| P4 | 0.490 | 0.128 | 0.441 | 0.556 | 0.775 | 6.9 | 31/900 | 0 |
| Human | 0.629 | 0.227 | 0.543 | 1.115 | 0.817 | 6.8 | 0/900 | 0 |

### Final Approach B result (1,000 test photos)

Prompt P4 with the 4B model, run once after the prompt and model were chosen on dev.

| | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | No Arabic at all |
|---|---|---|---|---|---|---|---|---|---|---|
| Approach B | 0.504 | 0.331 | 0.203 | 0.123 | 0.449 | 0.571 | 0.777 | 6.8 | 40/1000 | 1 |
| Human | 0.629 | 0.477 | 0.350 | 0.249 | 0.546 | 1.133 | 0.819 | 6.6 | 0/1000 | 0 |

- Approach B reaches about half the human CIDEr and half the human BLEU-4.
- The scores are close to those on the 900 dev photos (CIDEr 0.556), so choosing the prompt on dev did not give an
  over-optimistic picture.
- 4% of captions still contain non-Arabic letters, for example "板" (board) and "ترampoline".

### Final test results: all methods (1,000 test photos)

Each method was set up on dev only and run once on test. All use Qwen3-VL-4B-Instruct.
**Exception:** the translator of A was changed on 2026-12-30, after the OPUS-MT test results were known (see 3.21). A also uses a separate 12B translator.
C models: version 3 (best on dev) of each run, prompt P4.

| Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 0.465 | 0.303 | 0.190 | 0.120 | 0.434 | 0.591 | 0.765 | 7.9 | 1/1000 |
| A (previous translator): Translate (English caption, then OPUS-MT) | 0.477 | 0.312 | 0.198 | 0.127 | 0.422 | 0.613 | 0.762 | 7.0 | 10/1000 |
| B: Zero-shot Arabic (direct) | 0.504 | 0.331 | 0.203 | 0.123 | 0.449 | 0.571 | 0.777 | 6.8 | 40/1000 |
| C: LoRA fine-tuning (25% of data) | 0.715 | 0.574 | 0.446 | 0.339 | 0.606 | 1.248 | 0.847 | 5.6 | 0/1000 |
| C: LoRA fine-tuning (50% of data) | 0.735 | 0.596 | 0.467 | 0.358 | 0.619 | 1.315 | 0.853 | 5.5 | 0/1000 |
| C: LoRA fine-tuning (100% of data) | 0.754 | 0.624 | 0.499 | 0.390 | 0.630 | 1.398 | 0.859 | 5.5 | 2/1000 |
| Human (1 caption against the other 4) | 0.629 | 0.477 | 0.350 | 0.249 | 0.546 | 1.133 | 0.819 | 6.6 | 0/1000 |

| Difference | CIDEr (95% range) | BERTScore (95% range) |
|---|---|---|
| C 25% - A | +0.658 (+0.592 to +0.721) | +0.083 (+0.076 to +0.088) |
| C 100% - A | +0.807 (+0.743 to +0.875) | +0.094 (+0.088 to +0.100) |
| C 25% - B | +0.677 (+0.613 to +0.743) | +0.071 (+0.064 to +0.077) |
| C 50% - C 25% | +0.067 (+0.018 to +0.116) | +0.006 (+0.001 to +0.011) |
| C 100% - C 50% | +0.083 (+0.033 to +0.135) | +0.006 (+0.002 to +0.010) |
| A - B | +0.019 (-0.024 to +0.063), not clear | -0.012 (-0.017 to -0.006) |
| A - A (previous translator) | -0.023 (-0.058 to +0.013), not clear | +0.003 (-0.001 to +0.007), not clear |
| *A (previous translator) - B* | +0.042 (-0.004 to +0.090), not clear | -0.015 (-0.020 to -0.009) |

- **Fine-tuning is clearly best**, even with 25% of the data: it more than doubles CIDEr compared with A and B.
- **Every step up in data is a clear gain on test**, on both CIDEr and BERTScore, but each gain is small compared with the first jump.
- **A and B: no overall winner on the scores** (A higher on CIDEr, not clearly; B clearly higher on BERTScore). In the blind error labels, A has clearly fewer errors than B (3.21).
- **Test scores are close to dev scores** for every method (C 100%: dev 1.383, test 1.398), so choosing settings on dev did not inflate the results.
- **C scores above the human row, which does not mean it writes better than people:** it is scored against 5 captions instead of 4
  and has learned this dataset's short style. Its captions are shorter (5.5 words against 6.6) and can miss details:
  for photo 510531976 the human describes a boy dancing in front of a colourful wall, B says the same, and C 100% says
  "صبي يقف على يديه بينما يراقبه صبي آخر" (a boy standing on his hands while another boy watches).

### A and B on test (1,000 test photos): OLD section, previous translator (OPUS-MT)

*Kept as a record. The current comparison is in the table above and in 3.21.*

Each setup was chosen on dev and run once. A = prompt E3 + OPUS-MT. B = prompt P4. Both use the 4B model.

| | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|---|
| A (previous translator): Translate (English caption, then OPUS-MT) | 0.477 | 0.312 | 0.198 | 0.127 | 0.422 | 0.613 | 0.762 | 7.0 | 10/1000 |
| B: Zero-shot Arabic (direct) | 0.504 | 0.331 | 0.203 | 0.123 | 0.449 | 0.571 | 0.777 | 6.8 | 40/1000 |

| Difference A - B | Value | 95% range | Clear? |
|---|---|---|---|
| CIDEr | +0.042 | -0.004 to +0.090 | No (A wins 97% of re-picks) |
| BERTScore | -0.0146 | -0.0201 to -0.0090 | Yes, B is better |

- **There is no overall winner.** A is higher on CIDEr, but not clearly. B is clearly better on BERTScore, and higher on BLEU-1 and ROUGE-L.
- The pattern matches the 900 dev photos, where A's CIDEr lead was a little larger (+0.066) and clear.
- **Typical mistakes of A come from translation:** "Golden retriever holds toy in grass" became "المسترد الذهبي يحمل لعبة في العشب"
  (the breed name translated word by word), and "Two boxers fight in a ring" became "اثنين من الملاكمين القتال في الحلبة" (a noun instead of a verb).
- **Typical mistakes of B come from writing Arabic directly:** non-Arabic words (4% of captions, against 1% for A) and wrong details.

## 3. Findings

### 3.1 The larger model is clearly better, if the prompt is detailed

CIDEr change from 2B to 4B, with the same prompt and photos:

| Prompt | Change | 95% range |
|---|---|---|
| P1 | -0.083 | -0.152 to -0.011 |
| P2 | +0.210 | +0.103 to +0.314 |
| P3 | +0.200 | +0.090 to +0.311 |
| P4 | +0.285 | +0.165 to +0.414 |

**Decision:** 4B is the main model for approaches A, B and C, so that differences come from the method, not the model.

### 3.2 The best prompt depends on the model

- **On 2B**, no prompt clearly wins: every 95% range includes 0.
- **On 4B**, P1 is clearly the worst. P2, P3 and P4 beat it by 0.268 to 0.338 CIDEr, and none of the ranges include 0.
- **On 4B, P2, P3 and P4 are tied on CIDEr.** P4's lead on the first 100 photos almost disappeared on the other 900:

| CIDEr difference | First 100 photos | Other 900 photos |
|---|---|---|
| P4 - P2 | +0.070 (-0.001 to +0.148) | +0.010 (-0.013 to +0.033) |
| P4 - P3 | +0.058 (-0.022 to +0.129) | +0.001 (-0.014 to +0.016) |

**Lesson:** a lead on 100 photos, especially the photos used to write the prompt, can be misleading.
Once a prompt is detailed and sets a word limit, adding an example or an "Arabic only" sentence made no measurable difference to CIDEr on 4B.

BERTScore separates them slightly (900 photos, same bootstrap method):

| BERTScore difference | Value | 95% range |
|---|---|---|
| P4 - P2 | +0.0066 | +0.0031 to +0.0105 |
| P3 - P2 | +0.0047 | +0.0013 to +0.0084 |
| P4 - P3 | +0.0020 | -0.0006 to +0.0044 |

P3 and P4 are slightly better than P2 in meaning, but the gap is tiny.
Moving from 2B to 4B with P2 raised BERTScore by 0.059 on the first 100 photos.

**Decision: P4 is the final prompt for Approach B.** It was highest on every score on the 900 photos and had the
fewest non-Arabic captions.

**Change of plan, to report openly:** before this run, the rule was that a CIDEr tie would be decided by rating about
30 photos by hand. After seeing the results we dropped that step, because 30 photos probably could not separate
such close prompts. The manual rating will be used to compare approaches A, B and C instead.

### 3.3 Caption length probably explains much of P1's low score on 4B

P1 only asks for a "short" sentence, and 4B writes 12.9 words on average; humans write 6.4.
P2-P4 give a word limit and average about 7 words.
P1's long captions are not always wrong. Example (1350811702), with more detail than the human caption:

- Human: صبي صغير يلقي سنارة الصيد الخاص به قبالة رصيف الميناء
- 4B, P1: طفل يقف على جسر ويُلقي خطًا صيدًا في البحر بينما يجلس الآخرون بجانبه.

So the scores partly measure similarity to the short human style, not only correctness.

### 3.4 The 2B model often switches language

12 to 17 of its 100 captions contain Chinese, English or other non-Arabic letters.

| Type | Example |
|---|---|
| Whole caption in Chinese | 两名男孩在阳光明媚的户外水池中玩耍。 (two boys playing in a sunny outdoor pool) |
| Chinese word inside Arabic | رجل ي攀岩 على حجر صخري. (攀岩 = climbing) |
| English word inside Arabic | فتاة ت cycles في الشارع. |
| Mixed inside one word | ساكسophone |

- The Chinese caption above fits its photo, so the model can understand a photo and still fail to write in Arabic.
- The same ideas cause trouble again and again (climbing, little girl, saxophone), which suggests gaps in Arabic vocabulary.
  This is our interpretation; we have not tested it.
- An explicit "Arabic words only" instruction did not fix it: 12 captions with P3, 13 with P4.
- With P2-P4, the 4B model does this much less: 1-2% of the first 100 photos and 3-4% of the other 900.
  Examples from the 900: ترampoline, "لadies", and 板 (board).
- The count is slightly strict: it includes captions that quote text, such as "WCA" on a vest or a "Long Wharf" sign.

### 3.5 An example in the prompt can be copied

The example in P3 and P4 is a man in a red shirt riding a bicycle in the street.

- **Photo of a boxing match (1991806812), 2B with P3:** رجل يرتدي قميصا أزرق يركب دراجة في الشارع.
- **Photo of a motorcycle on rocky ground (143552829), 2B with P3 and P4:** the example, word for word.
- **"Street" (شارع) on 2B:** 12 captions with P3 and 12 with P4, against 5 with P2.
  A human caption also mentions a street for only 3 (P3) and 4 (P4) of those photos.
- **On 4B** this is much weaker: "street" appears in 4 captions with P3 and P4, against 2 with P2, with no exact copies.
  On the other 900 photos there were also no exact copies, and "street" was similar for all three (P2 39, P3 41, P4 44).

### 3.6 Remaining weaknesses of 4B

These are what LoRA fine-tuning (Approach C) could improve. Examples are from P2:

| Problem | Example | Comment |
|---|---|---|
| Grammar (gender) | مرأة ترتدي زيًا أحمر يقف على شارع. | Should be امرأة and تقف |
| Grammar (case) | كلبين يركضان في عشبة خضراء. | Should be كلبان |
| Wrong detail | طفلة خضراء تمشي على الرصيف. | Her clothes are green, not the girl |
| Strange wording | كلب أسود يجري على الشاطئ بجانب ورق البحر. | "Sea paper" |

On the 900 photos, its best CIDEr (0.556, P4) is about half the human score (1.115).

### 3.7 Approach A, first results: longer translated captions score below Approach B

First 100 dev photos. The 4B model writes an English caption, then a translator turns it into Arabic.
E1 is a basic English prompt (like P1). E2 is the English version of P4.

| Prompt | Translator | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|
| E1 | OPUS-MT | 0.295 | 0.050 | 0.323 | 0.158 | 0.653 | 18.3 | 7 |
| E1 | NLLB 1.3B | 0.272 | 0.038 | 0.302 | 0.165 | 0.657 | 17.3 | 1 |
| E1 | Qwen3-VL-4B | 0.268 | 0.028 | 0.291 | 0.122 | 0.637 | 17.6 | 17 |
| E2 | OPUS-MT | 0.368 | 0.077 | 0.359 | 0.423 | 0.709 | 9.4 | 1 |
| E2 | NLLB 1.3B | 0.359 | 0.070 | 0.341 | 0.436 | 0.717 | 9.4 | 0 |
| E2 | Qwen3-VL-4B | 0.380 | 0.068 | 0.358 | 0.401 | 0.704 | 9.5 | 5 |
| *Approach B, P4* | - | 0.479 | 0.137 | 0.422 | 0.628 | 0.770 | 7.0 | 1 |

- **The prompt matters more than the translator.** E2 beats E1 clearly with every translator. With E2, the three translators are tied on CIDEr.
- **All six combinations score clearly below Approach B** (CIDEr difference 0.192 to 0.507; no 95% range includes 0).
- **Length is a possible cause (tested in 3.8).** E2 gives 9.4 Arabic words on average, against 7.0 for P4 and 6.4 for humans,
  although both prompts have the same 12-word limit.
- **Lower scores do not prove worse captions.** For photo 1350811702 (a boy fishing), E2 with NLLB says he is fishing,
  while P4 wrongly says he is running. A manual check is needed to compare correctness.
- **Translators add their own mistakes:** "string instruments" became "الآلات اللاسلكية" (wireless instruments) with NLLB, and
  "black and tan" became "أسود وأسود" (black and black).
- **Qwen switches language when translating too** (5 captions with E2), for example "القوس彩色" for "rainbow".

Settings: OPUS-MT = Helsinki-NLP/opus-mt-tc-big-en-ar (CC-BY 4.0), NLLB = facebook/nllb-200-distilled-1.3B
(CC-BY-NC 4.0), both with beam search (4 beams). Qwen uses greedy decoding.

### 3.8 A shorter English prompt closes most of the gap with Approach B

E3 is E2 with one change: "fewer than 8 words" instead of 12. Same 100 dev photos.

| Prompt | Translator | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|
| E3 | OPUS-MT | 0.443 | 0.106 | 0.402 | 0.622 | 0.758 | 7.0 | 1 |
| E3 | NLLB 1.3B | 0.395 | 0.083 | 0.360 | 0.516 | 0.758 | 7.1 | 0 |
| E3 | Qwen3-VL-4B | 0.444 | 0.089 | 0.388 | 0.528 | 0.741 | 7.3 | 2 |
| *Approach B, P4* | - | 0.479 | 0.137 | 0.422 | 0.628 | 0.770 | 7.0 | 1 |

| CIDEr change from E2 to E3 | Value | 95% range |
|---|---|---|
| OPUS-MT | +0.199 | +0.089 to +0.326 |
| NLLB 1.3B | +0.080 | +0.003 to +0.169 |
| Qwen3-VL-4B | +0.128 | +0.060 to +0.206 |

- **The word limit alone raised CIDEr with every translator.** Caption length strongly affects these scores,
  so approaches should be compared at similar lengths.
- **At equal length (about 7 words), Approach A with OPUS-MT is tied with Approach B on these photos**
  (B - A = +0.006 CIDEr, 95% range -0.164 to +0.179). The range is wide, so we repeated it on the other 900 photos (3.9).
- **Translators are not clearly separated on these 100 photos:** OPUS-MT leads NLLB by 0.106 CIDEr (-0.014 to +0.228), with equal BERTScore.
- **Shorter captions lose some detail.** 45 of the 100 English captions still have 8 words or more.
- **Flaw in E2 and E3:** we called E2 the English version of P4, but its example sentence has 13 words, more than its own
  12-word limit. The Arabic example in P4 has only 8 words. This may have made the English captions longer.

### 3.9 Approach A on the other 900 dev photos: OPUS-MT is the best of the first three translators

*OPUS-MT was replaced by TranslateGemma 12B on 2026-12-30 (3.21). This section is the original comparison.*

Prompt E3, not changed after the first 100 photos.

| System | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic | No Arabic at all |
|---|---|---|---|---|---|---|---|---|
| E3 + OPUS-MT | 0.476 | 0.129 | 0.423 | 0.622 | 0.761 | 7.0 | 8/900 | 0 |
| E3 + NLLB 1.3B | 0.433 | 0.104 | 0.387 | 0.548 | 0.765 | 7.0 | 1/900 | 0 |
| E3 + Qwen3-VL-4B | 0.446 | 0.098 | 0.400 | 0.489 | 0.733 | 7.2 | 62/900 | 7 |
| *Approach B, P4* | 0.490 | 0.128 | 0.441 | 0.556 | 0.775 | 6.9 | 31/900 | 0 |

| Difference | CIDEr (95% range) | BERTScore (95% range) |
|---|---|---|
| OPUS-MT - NLLB | +0.073 (+0.040 to +0.110) | -0.0043 (-0.0080 to -0.0008) |
| OPUS-MT - Qwen | +0.133 (+0.092 to +0.176) | +0.0282 (+0.0220 to +0.0349) |
| OPUS-MT - Approach B | +0.066 (+0.016 to +0.115) | -0.0143 (-0.0200 to -0.0085) |

**Decision: Approach A uses E3 + OPUS-MT.** The rule was set before any Approach A results: the highest CIDEr wins if its
lead is clear. NLLB is slightly better on BERTScore, but the gap is tiny.

- **The metrics disagree about A and B.** A is better on CIDEr. B is better on BERTScore, and also higher on BLEU-1 and ROUGE-L.
  BLEU-4 is equal. Neither approach is simply "better", so the manual check is important.
- **Qwen is the weakest translator of its own captions.** It switches language in 62 captions and sometimes repeats a phrase until the limit.
  It scores below Approach B, where the same model writes Arabic directly. So going through English helps only with a dedicated translator.
- **Translation mistakes remain in Approach A.** "الأطفال مزلجة في حقل ثلجي" ("children sled in a snowy field") uses the noun
  "a sled" where a verb is needed.

### 3.10 Approach C: training setup and 20-photo trial

| Setting | Value |
|---|---|
| Model and prompt | Qwen3-VL-4B-Instruct, prompt P4 (same as Approach B) |
| Training data | Rev captions of train photos, all 5 per photo; 25% / 50% / 100% = 1,500 / 3,000 / 6,000 photos, each set inside the next |
| LoRA | Rank 16, alpha 32, dropout 0.05, attention layers of the language part only; the vision part is frozen |
| Trained numbers | 11.8 million of 4.45 billion (0.27%) |
| Optimizer | AdamW, learning rate 1e-4, 5% warmup then cosine decay, weight decay 0.01 |
| Update size | 8 captions (2 batches of 4), bfloat16 |
| Leakage check | The script stops if any official dev or test photo is in the training data |

**Trial: can the model learn 20 train photos (10 epochs)?** Yes.

| On the same 20 photos | Before | After |
|---|---|---|
| Average training loss (first and last epoch) | 2.658 | 0.517 |
| BLEU-4 | 0.226 | 0.760 |
| CIDEr | 0.934 | 2.549 |

These are photos the model was trained on, so this only shows that training works. It says nothing about new photos.

**Memory:** 8 captions at once ran out of memory on the 24 GB GPU. With 4 at once, scores computed only for the caption,
and PyTorch's `expandable_segments` setting, a worst-case test (largest photos, longest captions) used 18.8 GB.

### 3.11 Approach C with 25% of the data: fine-tuning roughly doubles CIDEr (dev)

All rows use the same 1,000 dev photos. A version is the model saved after that many passes through its 1,500 training photos.

| Method | Setup | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|
| A (previous translator): Translate (English caption, then OPUS-MT) | E3 | 0.472 | 0.127 | 0.421 | 0.615 | 0.761 | 7.0 | 9/1000 |
| B: Zero-shot Arabic (direct) | P4 | 0.489 | 0.129 | 0.439 | 0.554 | 0.775 | 6.9 | 32/1000 |
| C: LoRA fine-tuning (25% of data) | P4, version 1 | 0.700 | 0.319 | 0.582 | 1.161 | 0.840 | 5.5 | 1/1000 |
| C: LoRA fine-tuning (25% of data) | P4, version 2 | 0.709 | 0.336 | 0.594 | 1.220 | 0.842 | 5.6 | 1/1000 |
| C: LoRA fine-tuning (25% of data) | P4, version 3 | 0.713 | 0.343 | 0.595 | 1.222 | 0.843 | 5.6 | 4/1000 |
| Human (1 caption against the other 4) | - | 0.628 | 0.225 | 0.542 | 1.100 | 0.817 | 6.7 | 0/1000 |

- **Version 3 is kept:** it has the highest dev CIDEr. It is tied with version 2 (difference 0.002, 95% range -0.034 to +0.037)
  and clearly better than version 1 (+0.061, 95% range +0.012 to +0.109).
- **Fine-tuning clearly beats translation:** C version 2 minus A = +0.605 CIDEr (95% range +0.540 to +0.673).
- **Language switching almost disappears:** 4 captions in 1,000, against 32 for zero-shot Arabic.
- **C scores above the human row, but this does not mean it writes better than people.** It is scored against 5 captions instead of 4,
  and it has learned the typical wording of this dataset, which these metrics reward.
- **The captions are shorter (5.6 words, humans 6.7) and sometimes less specific.** For photo 1388970365 (three dogs in a field),
  A and B both say "ثلاثة كلاب" (three dogs), while all versions of C only say "كلاب" (dogs).

### 3.12 Approach C with 50% of the data: a small but clear gain over 25% (dev)

Same 1,000 dev photos. Trained on 3,000 photos, which include the 1,500 photos of the 25% run.

| Method | Setup | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|
| C: LoRA fine-tuning (25% of data) | P4, version 3 (best) | 0.713 | 0.343 | 0.595 | 1.222 | 0.843 | 5.6 | 4/1000 |
| C: LoRA fine-tuning (50% of data) | P4, version 1 | 0.702 | 0.330 | 0.585 | 1.174 | 0.840 | 5.5 | 0/1000 |
| C: LoRA fine-tuning (50% of data) | P4, version 2 | 0.719 | 0.352 | 0.604 | 1.254 | 0.848 | 5.5 | 2/1000 |
| C: LoRA fine-tuning (50% of data) | P4, version 3 (best) | 0.726 | 0.362 | 0.608 | 1.292 | 0.848 | 5.6 | 1/1000 |

| Best 50% version - best 25% version | Value | 95% range |
|---|---|---|
| CIDEr | +0.070 | +0.022 to +0.114 |
| BERTScore | +0.0048 | +0.0003 to +0.0088 |

- **Doubling the data helps, but far less than starting to fine-tune.** Going from no training (zero-shot) to 25% added 0.668 CIDEr;
  going from 25% to 50% added 0.070.
- **More data also means more updates.** With 3 passes each, the 50% run makes twice as many updates as the 25% run,
  so the gain comes from both together.
- **The best version is the last one in both runs.** A fourth pass might help a little more; we keep 3 for all runs so they stay comparable.

### 3.13 Approach C with 100% of the data: the best model, with smaller gains each time (dev)

Same 1,000 dev photos. Trained on all 6,000 train photos (30,000 captions); training took 4 hours 50 minutes.

| Method | Setup | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|
| A (previous translator): Translate (English caption, then OPUS-MT) | E3 | 0.472 | 0.127 | 0.421 | 0.615 | 0.761 | 7.0 | 9/1000 |
| B: Zero-shot Arabic (direct) | P4 | 0.489 | 0.129 | 0.439 | 0.554 | 0.775 | 6.9 | 32/1000 |
| C: LoRA fine-tuning (25% of data) | version 3 | 0.713 | 0.343 | 0.595 | 1.222 | 0.843 | 5.6 | 4/1000 |
| C: LoRA fine-tuning (50% of data) | version 3 | 0.726 | 0.362 | 0.608 | 1.292 | 0.848 | 5.6 | 1/1000 |
| C: LoRA fine-tuning (100% of data) | version 1 | 0.724 | 0.361 | 0.602 | 1.264 | 0.846 | 5.5 | 1/1000 |
| C: LoRA fine-tuning (100% of data) | version 2 | 0.748 | 0.386 | 0.617 | 1.346 | 0.851 | 5.5 | 1/1000 |
| C: LoRA fine-tuning (100% of data) | version 3 (best) | 0.749 | 0.395 | 0.623 | 1.383 | 0.854 | 5.6 | 3/1000 |
| Human (1 caption against the other 4) | - | 0.628 | 0.225 | 0.542 | 1.100 | 0.817 | 6.7 | 0/1000 |

| CIDEr difference (best versions) | Value | 95% range |
|---|---|---|
| 100% - 50% | +0.091 | +0.040 to +0.139 |
| 100% - 25% | +0.161 | +0.104 to +0.212 |
| 100%: version 3 - version 2 | +0.037 | -0.004 to +0.078 |

**Learning curve (best dev CIDEr):** no training 0.554, 25% 1.222, 50% 1.292, 100% 1.383.
Each doubling of the data adds a clear but small gain (+0.070, then +0.091); the first 25% gives by far the most.

- As with 25% and 50%, the last version scores highest, but here it is not clearly better than version 2.
- The three models often write the same caption, and the shared mistakes remain. For photo 3710050559 the human caption is
  "طفل يبكي في الحديقة" (a child crying in the garden); all three say "طفل يجلس على العشب" (a child sitting on the grass).

### 3.14 Ablation: LoRA rank (25% of the data, dev only)

**Question.** Does a larger LoRA adapter (higher rank) give better captions? The rank sets how many numbers the adapter
can learn; the course brief asks for an ablation of the fine-tuning strategy.

**Setup.** Only the rank changes: 8, 16, 32 and 64, with alpha always 2 x rank. Everything else is identical to the main
25% run: the same 1,500 train photos (7,500 captions), learning rate 1e-4, 3 epochs, 8 captions per update, attention
layers of the language part only, default image resolution, prompt P4, greedy decoding. Rank 16 is the existing 25% run,
reused, not retrained. As in the main runs, each rank keeps the version (epoch) with the best dev CIDEr.
All scores are on the 1,000 dev photos; the test photos were not used.

| Method | Rank (alpha) | Trainable numbers | Best version | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C: LoRA fine-tuning (25% of data) | 8 (16) | 5.9 M (0.13%) | 3 | 0.701 | 0.559 | 0.431 | 0.326 | 0.589 | 1.181 | 0.839 | 5.7 | 1/1000 |
| C: LoRA fine-tuning (25% of data) | 16 (32) | 11.8 M (0.27%) | 3 | 0.713 | 0.578 | 0.449 | 0.343 | 0.595 | 1.222 | 0.843 | 5.6 | 4/1000 |
| C: LoRA fine-tuning (25% of data) | 32 (64) | 23.6 M (0.53%) | 2 | 0.718 | 0.577 | 0.448 | 0.338 | 0.592 | 1.211 | 0.842 | 5.5 | 0/1000 |
| C: LoRA fine-tuning (25% of data) | 64 (128) | 47.2 M (1.05%) | 2 | 0.707 | 0.567 | 0.438 | 0.333 | 0.595 | 1.214 | 0.843 | 5.7 | 3/1000 |

**Could the differences be luck?** Paired bootstrap on the 1,000 dev photos (1,000 re-picks):

| Comparison | CIDEr difference (95% range) | BERTScore difference (95% range) | Clear? |
|---|---|---|---|
| Rank 16 - rank 8 | +0.041 (-0.002 to +0.081) | +0.0040 (-0.0000 to +0.0081) | No (borderline) |
| Rank 32 - rank 8 | +0.030 (-0.016 to +0.075) | +0.0029 (-0.0012 to +0.0071) | No |
| Rank 64 - rank 8 | +0.032 (-0.017 to +0.080) | +0.0039 (-0.0002 to +0.0080) | No |
| Rank 32 - rank 16 | -0.011 (-0.055 to +0.030) | -0.0011 (-0.0051 to +0.0029) | No |
| Rank 64 - rank 16 | -0.008 (-0.053 to +0.035) | -0.0002 (-0.0045 to +0.0038) | No |
| Rank 64 - rank 32 | +0.002 (-0.047 to +0.047) | +0.0009 (-0.0035 to +0.0049) | No |

**Training fit and cost:**

| Rank | Training loss, epochs 1 / 2 / 3 | Peak GPU memory | Training time |
|---|---|---|---|
| 8 | 1.288 / 0.981 / 0.874 | 19.8 GB | 72 min |
| 16 | 1.251 / 0.930 / 0.797 | 19.7 GB | 72 min |
| 32 | 1.213 / 0.878 / 0.714 | 19.9 GB | 72 min |
| 64 | 1.181 / 0.829 / 0.627 | 20.3 GB | 73 min |

**Interpretation (plain language).**

- **The size of the adapter does not clearly matter.** All four ranks score within 0.041 CIDEr and 0.004 BERTScore of each
  other, and none of the six differences is statistically clear. We cannot claim that any rank is better than another.
- **Rank 16, our default, has the highest dev CIDEr.** The only near-significant gap is rank 16 over rank 8
  (it wins 97% of re-picks), so the smallest adapter may be slightly too small, but this is not proven.
- **A bigger adapter fits the training captions better, but not the new photos.** Training loss falls steadily with rank
  (0.874 to 0.627), while dev scores stay flat. Ranks 32 and 64 also peak at epoch 2 and drop slightly at epoch 3
  (not a clear drop: -0.016 and -0.011 CIDEr). This is consistent with mild overfitting: the extra capacity is spent on
  memorising the 1,500 training photos rather than on describing new ones.
- **Rank costs almost nothing here.** Time and memory are nearly the same for all ranks, because the frozen 4-billion-number
  model dominates both. Only the adapter file grows (about 24 MB at rank 8 to 190 MB at rank 64).
- **Practical conclusion:** with this amount of data, a small adapter (rank 16) is enough; the amount of training data
  matters far more (3.12 to 3.13) than the size of the adapter.
- Often the ranks write the same caption: on 119 of the 1,000 photos all four produce the identical sentence.

**Limits of this ablation.**
- One training run per rank (one seed). The bootstrap only covers which photos were scored, not training randomness.
  Changing the rank also changes the random start of the adapter and the order of the training captions
  (both come from the same random-number stream), so part of the small differences may be training noise.
- Only 25% of the data; with more data a larger rank might help more.
- Alpha grows with rank (alpha = 2 x rank), as in the main runs; other alpha choices were not tested.
- The best version of each rank was chosen on the same dev photos it is scored on, which slightly favours every rank equally.
- Six comparisons were made, which raises the chance that one looks clear by luck; none did.

Decisions made during this ablation: kept rank 16 as the existing run instead of retraining it; added rank 64 (asked for
during the run) and restarted the run from scratch so all new ranks ran in one pass (a first rank-8 attempt was stopped
after 275 updates and set aside in `checkpoints/aborted/`); added a `--max-steps` option to `train_lora.py` for 20-step
smoke tests (it does not change full runs).

Files: `results/ablation_rank.csv` (best version per rank, with adapter path, parameters, memory and time),
`results/ablation_rank_all_versions.csv` (every version), `results/ablation_rank_significance.csv`,
`results/ablation_rank_run.log`, script `scripts/run_rank_ablation.sh`.

### 3.15 Scores against the machine-translated references (test)

*Approach A here is the previous translator (OPUS-MT). For the new one, and what changes, see 3.21: "A loses nothing" no longer holds.*

The project brief asks us to keep machine-translated (MT) references apart from human-checked ones. So far every score used
the 5 Flickr8k-Rev captions per photo. Here we score the same test captions again, against the 3 older MT captions per photo
(Arabic Flickr8k, ElJundi et al. 2020), and report both. Nothing was re-generated; only the references change.

| Method | References | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr | BERTScore |
|---|---|---|---|---|---|---|
| A (previous translator): Translate (English caption, then OPUS-MT) | Rev (5) | 0.477 | 0.127 | 0.422 | 0.613 | 0.762 |
| A (previous translator): Translate (English caption, then OPUS-MT) | MT (3) | 0.450 | 0.110 | 0.366 | 0.613 | 0.736 |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | Rev (5) | 0.504 | 0.123 | 0.449 | 0.571 | 0.777 |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | MT (3) | 0.428 | 0.078 | 0.352 | 0.458 | 0.736 |
| C: LoRA fine-tuning (25% of data) | Rev (5) | 0.715 | 0.339 | 0.606 | 1.248 | 0.847 |
| C: LoRA fine-tuning (25% of data) | MT (3) | 0.508 | 0.154 | 0.432 | 0.761 | 0.774 |
| C: LoRA fine-tuning (50% of data) | Rev (5) | 0.735 | 0.358 | 0.619 | 1.315 | 0.853 |
| C: LoRA fine-tuning (50% of data) | MT (3) | 0.522 | 0.161 | 0.436 | 0.777 | 0.777 |
| C: LoRA fine-tuning (100% of data) | Rev (5) | 0.754 | 0.390 | 0.630 | 1.398 | 0.859 |
| C: LoRA fine-tuning (100% of data) | MT (3) | 0.530 | 0.173 | 0.445 | 0.836 | 0.780 |

What this shows:
- **The ranking does not change.** With either reference set, CIDEr goes C100 > C50 > C25 > A > B.
- **Approach A loses nothing on MT references** (CIDEr 0.613 with both), while B and C lose a lot. This fits the idea that MT
  references share wording with machine translation, which is exactly what Approach A produces.
- **C drops the most** (1.398 to 0.836). C was trained on Rev captions, so it learned Rev's short style and words. It still wins,
  but by less: its lead over A shrinks from +0.78 to +0.22 CIDEr.
- Scores against 3 references are naturally lower than against 5, so compare methods within one reference set, not across sets.
- The two sets overlap: 932 of the 3,000 MT test captions are identical to a Rev caption of the same photo after normalization.

For the report: give the Rev scores as the main result (human-checked, 5 per photo) and this table as a robustness check.
Files: `results/test_scores_rev_vs_mt.csv`, script `scripts/score_mt_refs.py`.

### 3.16 Error analysis: what kind of mistakes each method makes (100 test photos, blind labels): OLD labels, previous translator

*Approach A here is the previous translator (OPUS-MT). All 300 captions were labelled again with the new A captions: see 3.21.*

**Setup.**
- Sample: 100 random test photos (seed 0, `scripts/make_eval_sample.py`). Each photo has the final captions of A, B and C100, shuffled under neutral ids. The key is kept in a separate file.
- Labels: one 0/1 label per caption for each of five error types, defined in `results/eval_sample/LABEL_GUIDE.md`. The labels are judged against the photo only, without references.
- **The labellers are AI, not people.** Two labellers (Claude subagents) each looked at every photo independently. Neither saw the key, the references or the other's labels. A third (the judge, also blind) settled the 39 captions where they disagreed. The human check is the separate human evaluation (3.17).
- Agreement before the judge:

| Error type | % agree | Cohen's kappa |
|---|---|---|
| hallucination | 99.0 | 0.86 |
| wrong action | 99.3 | 0.93 |
| wrong attribute | 98.0 | 0.66 |
| grammar | 90.3 | 0.73 |
| dialect or foreign | 99.7 | 0.95 |

- Most grammar disagreements came from one rule: whether a missing accusative ending ("يرتدي قميص أحمر" for "قميصًا أحمر") counts as an error. The guide says it does. So we report grammar two ways: strict, and lenient (not counting captions whose only problem is case endings).

**Results** (share of captions with the error, 95% bootstrap interval over photos):

| Method | Hallucinated object | Wrong action | Wrong attribute | Grammar (strict) | Grammar (lenient) | Dialect / foreign | Any visual error | Any error |
|---|---|---|---|---|---|---|---|---|
| A (previous translator): Translate (English caption, then OPUS-MT) | 1% (0-3) | 4% (1-8) | 3% (0-6) | 41% (31-51) | 38% (28-48) | 3% (0-7) | 8% (3-14) | 49% (40-59) |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 10% (5-16) | 8% (3-14) | 4% (1-8) | 21% (13-29) | 19% (11-27) | 6% (2-11) | 19% (11-27) | 36% (27-45) |
| C: LoRA fine-tuning (100% of data) | 1% (0-3) | 3% (0-7) | 0% (0-0) | 15% (8-23) | 2% (0-5) | 2% (0-6) | 3% (0-7) | 18% (11-26) |

Paired differences on the same photos (percentage points, 95% interval):

| Comparison | Any visual error | Grammar (strict) | Grammar (lenient) | Any error |
|---|---|---|---|---|
| C100 minus A | -5 (-11 to 0) | -26 (-37 to -13) | -36 (-46 to -26) | -31 (-43 to -19) |
| C100 minus B | -16 (-24 to -9) | -6 (-17 to +4) | -17 (-26 to -8) | -18 (-30 to -6) |
| A minus B | -11 (-20 to -2) | +20 (+8 to +32) | +19 (+7 to +31) | +13 (+1 to +25) |

**What we learned.**
- **A and B fail in opposite ways.**
  - A sees the photo well: only 8% of its captions have a visual error, because the English caption is accurate. But 41% have a grammar or wording error, introduced by translation. Typical cases are calques ("شخص في الأسود" for "person in black", "يقفز بعد لعبة" for "jumps after a toy"), wrong word senses ("يعمل" for "runs", "تسخير" for "harness") and leftover English ("wetsuit", "a").
  - B writes better Arabic but sees worse: 19% of its captions have a visual error. It names objects that are not there ("قطعة طعام" for a stick, "حبل قفز" for a parachute) and gets actions wrong ("يسبحان" for paddling a canoe). It also mixes in scripts: Chinese ("ت下滑") and English ("Surfboard", "لadies").
- **C100 has the fewest errors of every kind.** It has only 3% visual errors and 18% captions with any error, half of B and about a third of A.
- **C100's grammar errors are almost all a habit copied from its training data.** 13 of its 15 grammar errors are only a missing accusative ending. The Rev training captions write "يرتدي قميص …" without the ending 930 times, and with it only 132 times. On the 1,000 test photos, C100 writes it without the ending 42 times and with it 3 times; A does so 31 vs 39 times, B 19 vs 36. Fine-tuning learned the references' style, including this slip.
- The automatic checks on all 1,000 test captions agree with this:

| Method | Captions with Latin letters | With other non-Arabic letters (e.g. Chinese) |
|---|---|---|
| A | 10 | 0 |
| B | 17 | 23 |
| C100 | 0 | 2 |

  No method gave empty captions, and repeated words are rare (at most 2).
- **For the report:** the error analysis explains the metric gap. A and B score about the same CIDEr for different reasons: A loses on wording, B on visual accuracy. C wins on both.

Files: `results/eval_sample/` (blind items, key, guide, labels_r1, labels_r2, labels_final with the judge's notes), `results/error_analysis_labels.csv`, `results/error_analysis_auto.csv`, script `scripts/error_analysis.py`.

### 3.17 Human evaluation: two raters prefer translation (A), against the metrics

*Updated on 2026-12-30: the page now shows the new A captions and asks one question per photo. The first result is at the end of this section.*

- **Same 100 test photos and the same blind captions as 3.16**, so the AI labels can be compared with people's judgements.
- **Rating page:** a Claude artifact, "Arabic caption check", with the photos inside the page. It shows one photo at a time with its three captions in random order. Raters never see which method wrote which caption.
- **Three questions per photo (first page; one question since 2026-12-30, see below).** The user asked for no scoring, and the same few questions for every photo. A first version with 4 yes/no questions for each caption (13 answers per photo) was too heavy. The rater answers each question by picking a caption number, or "about the same":
  1. Which caption matches the photo best? (visual accuracy)
  2. Which caption has the best, most natural Arabic? (fluency)
  3. Which caption mentions the most important things in the photo? (relevance)
- **Question 3 changed on 2026-12-18**, before any rater started: it was "which caption would you pick overall". The brief asks for visual accuracy, fluency and relevance, so the three questions now match it one to one. The page's storage version moved to v3, so earlier test answers do not mix in.
- **Why choosing is easier than scoring:** comparing three captions side by side is quicker and more consistent than giving each caption a grade. All 100 photos take about 15 to 20 minutes. The cost is that we learn which method wins, not by how much.
- **Storage:** each rater's answers are stored under their own account. Raters cannot see each other's answers; only the owner can read them all.
- **Analysis** (`human_eval/analyze.py`):
  - For each question, the share of answers that picked each method or "same", with a 95% bootstrap interval over photos.
  - Agreement between raters: Krippendorff's alpha (nominal) and the raw percentage of pairwise agreement.
- Plan: about 3 native Arabic speakers, each answering all 100 photos.
- **New page version (2026-12-30):** `human_eval/build_site.py` now uses `results/eval_sample_v2/` (new A captions). The storage moved to v4 (new browser key, new collection `answers_v4`), so old answers cannot mix in. Live at the same link since 2026-12-30, with one question per photo (see below).
- **Answers on the old page exist and are kept apart** (`human_eval/answers_old_version/`): one rater, all 100 photos, 2026-12-30. The project owner's account also has 36 photos in the page's database. They compare the OPUS-MT captions, so they do not count for the new version. That rater gave the same answer to all three questions on 99 of 100 photos: the questions may need a short instruction to answer each one separately.
- **Old-page answers are not used (decided 2026-12-30).** Only answers from the current page count: they are the only ones about the current A captions. The first rater was asked to rate again. The old files stay in `human_eval/answers_old_version/` as a record; the reports mention that they exist but not their numbers.
- **One question per photo (changed 2026-12-30, before the new page went live):** "What is the best caption for this photo?" (`best`). A short hint asks raters to think about the match with the photo, correct and natural Arabic, and the most important things. Why: it is quicker, and the first rater gave the same answer to all three questions on 99 of 100 photos. The cost: the new answers give one overall preference and cannot show accuracy, fluency and relevance separately. The first rater's three-question answers stay as they are; `human_eval/analyze.py` reads both kinds of file, but not mixed together.
- **First result with the new A captions (rater M, one of the two project authors, 100 photos, 2026-12-30, blind):**

  | Method | Picked as best (95% range) |
  |---|---|
  | A: Translate (English caption, then TranslateGemma 12B) | 47% (38-57) |
  | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 21% (14-29) |
  | C: LoRA fine-tuning (100% of data) | 30% (22-39) |
  | About the same | 2% (0-5) |

  - A minus B: +26 points (11 to 41), clear. A minus C: +17 (0 to 34), touches zero, so **not clear**. C minus B: +9 (-5 to 22), not clear.
  - This goes against the metrics, where C is far ahead of A (CIDEr 1.398 against 0.591), but fits the error labels, where A and C are close.
  - One rater, who knows the project and may recognise a style.
- **Two raters (R2 added 2026-12-30; R2 is the other project author and had also rated the old page):**

  | Method | Rater M | Rater R2 | Both (95% range) |
  |---|---|---|---|
  | A: Translate (English caption, then TranslateGemma 12B) | 47% | 52% | 50% (42-57) |
  | B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 21% | 21% | 21% (15-28) |
  | C: LoRA fine-tuning (100% of data) | 30% | 24% | 27% (20-35) |
  | About the same | 2% | 3% | 2% (0-6) |

  - Both together (`scripts/human_eval_pairs.py`): A minus C +22.5 points (8.5 to 36.5), **clear**; A minus B +28.5 (15.5 to 41), clear; C minus B +6 (-5.5 to 17.5), not clear. R2 alone: A minus C +28 (12 to 44), clear.
  - Agreement: same answer on 64 of 100 photos, Krippendorff's alpha 0.44 (moderate).
  - **People and metrics disagree:** CIDEr and BERTScore put C far ahead of A. Possible reason (not tested): A says more. Mean words on these photos: A 8.2, B 6.8, C 5.6. On the 62 photos where the AI labels found no error in A or C, M picked A 31 and C 16, R2 picked A 36 and C 9.
  - **Limits:** two raters only, and both are authors of this project, so neither is an independent rater. R2 answered fast: median 3 seconds between answers (M: 11), 51 of 100 under 3 seconds, mostly in groups of ten with pauses of 1.5 to 3 minutes. R2 may have looked at the photos first and entered the answers after; we have not confirmed this. The agreement with M is far above chance, so the answers are not random.

### 3.18 A second model for Approach B: AIN-7B (Arabic-focused, 7B) is not better than Qwen3-VL-4B

**Why:** to see whether B is weak because of our model, or because asking directly is weak in general. AIN-7B (`MBZUAI/AIN`, MIT licence) is a 7B model built for Arabic on top of Qwen2-VL-7B.
**Same protocol as for Qwen:** the prompt is chosen on dev, then the 1,000 test photos are run once. Decoding is the same: greedy, 60 new tokens, batch 8, first line kept. Script: `scripts/run_ain.sh`.

- **Prompt choice** (first 100 dev photos, CIDEr): P1 0.518, P2 0.369, P4 **0.530** (chosen). On all 1,000 dev photos, P4 scores CIDEr 0.512.
  - Qwen-4B with P4 on the same first 100 dev photos scored 0.628.
  - The prompt that suits one model does not always suit another: P2 is much worse for AIN.
- **Test results** (1,000 photos, Rev references; MT references in brackets):

| Method | BLEU-4 | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|
| A (previous translator): Translate (English caption, then OPUS-MT) | 0.127 | 0.613 (0.613) | 0.762 | 7.0 | 10 |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 0.123 | 0.571 (0.458) | 0.777 | 6.8 | 40 |
| B: Zero-shot Arabic (AIN-7B) | 0.105 | 0.486 (0.452) | 0.743 | 10.2 | 6 |

- **Paired bootstrap** (1,000 re-picks of the test photos):
  - AIN minus Qwen-4B: CIDEr -0.085 (-0.121 to -0.047); BERTScore -0.034 (-0.040 to -0.029). AIN wins 0% of the re-picks, so it is **clearly lower**.
  - AIN minus A: CIDEr -0.128 (-0.171 to -0.087). Clearly lower.
- **Why it scores lower: length and style, not bad Arabic.**
  - AIN's captions have 10 words on average (median 10; 104 of them are longer than 12). Rev's captions have about 6. AIN adds details that are often correct but not in the references, for example "صبي صغير يرتدي قميصا أزرق يجلس على إطار سيارة في حديقة" where the reference is "صبي يركب أرجوحة الإطارات".
  - Its Arabic reads well. It writes the accusative ending that C drops ("قميصا أزرق"), and only 6 captions contain non-Arabic letters, against 40 for Qwen (for example "م качل" and "бокс" in Cyrillic).
  - Against the longer MT references (7.4 words), AIN almost ties with Qwen: CIDEr 0.452 vs 0.458. That supports the length explanation.
- **For the report:**
  - A bigger model built for Arabic does not fix zero-shot captioning on this benchmark. Zero-shot models write in their own style, while the metrics reward the references' short style.
  - This is the same reason fine-tuning (C) wins so clearly: it learns that style. It also shows that the scores measure "matches Flickr8k-Rev's style" as much as "is a good caption".
  - The human evaluation (3.17) does not include AIN. If AIN were added, it would show whether people prefer its longer captions.

Files: `results/dev100_{P1,P2,P4}_AIN.csv`, `results/dev1000_P4_AIN.csv`, `results/test_B_P4_AIN.csv`, `results/ain_run.log`, `scripts/compare_test.py`.

### 3.19 Ablation: image resolution (dev only, no training): more image tokens help, fewer hurt

- **Setup.** Same model, prompt and decoding; only the image size given to Qwen changes. A 500x375 photo becomes 48 (low), 88 (mid), 192 (default, the photo's own size) or 768 image tokens (high: the photo enlarged 2x per side). Tested with B (no training) and with C 25% (adapter trained at the default size). 1,000 dev photos; paired bootstrap on CIDEr.
- **Results (dev CIDEr, low / mid / default / high):**
  - B: 0.523 / 0.557 / 0.554 / **0.586**
  - C 25%: 1.100 / 1.193 / 1.222 / **1.270**
- **Fewer tokens hurt.** Low is clearly below default for both (B -0.030, C -0.122). Mid is close to default (B +0.003; C -0.029, not clear).
- **More tokens help, even with no new detail.** Enlarging the photo 2x adds no information, yet high is clearly above default: B +0.032 (+0.009 to +0.056), C +0.048 (+0.007 to +0.089). The model seems to see small things better when each object covers more tokens. Example (C): "كلب بني يعض لعبة" (a brown dog bites a toy) at default becomes "كلب يعض لعبة بيضاء" (a dog bites a white toy) at high; the human caption mentions both colours, so the gain is not uniform.
- **The fine-tuned model is more sensitive** to resolution than the zero-shot one (low costs C four times as much CIDEr as B), even though it was trained only at the default size.
- **Cost:** high takes about 1.9-2x the captioning time (6 min against about 3 min for 1,000 photos) and more GPU memory; low saves little time (2.5-2.9 min), because decoding, not the image, takes most of the time.
- **Not done:** training at the high size, and the 50% / 100% adapters or test. The final test results keep the default size, as decided before test; this is a dev-only ablation. Training and testing at the high size is the natural next step.

Files: `scripts/run_resolution_ablation.sh`, `results/dev1000_res_{B,C25}_{low,mid,high}.csv`, `results/dev1000_P4_4B.csv` (the existing B dev captions joined into one file), `results/ablation_resolution_{B,C25}.txt`, `results/ablation_resolution_run.log`.

### 3.20 Ablation: greedy decoding against beam search (dev only, no training): beam search helps

- **Setup.** Only the decoding changes: greedy (used in every other Qwen run), 3 beams or 5 beams. B, and C with the existing 25% adapter; 1,000 dev photos; paired bootstrap on CIDEr.
- **Results (dev CIDEr, greedy / 3 beams / 5 beams):**
  - B: Zero-shot Arabic (Qwen3-VL-4B, P4): 0.554 / 0.594 / 0.595
  - C: LoRA fine-tuning (25% of data): 1.222 / 1.281 / 1.289
- **Beam search is clearly better than greedy for both.** 3 beams: B +0.040 (+0.019 to +0.060), C +0.059 (+0.019 to +0.099). BERTScore rises by about 0.005 for both.
- **3 beams are enough.** 5 against 3 is not clear for either (B +0.001, C +0.009), and takes longer.
- **Captions did not get shorter**: C goes from 5.6 to 5.9 words (3 beams). About half the captions are unchanged (B 482, C 420 of 1,000 with 3 beams).
- **It does not stop language switching:** B has 38 captions with non-Arabic letters, against 32 with greedy.
- **Cost:** about 1.7x the captioning time with 3 beams and 2.3x with 5 (C; greedy takes about 3 min 10 s).
- **For the report:** the test results stay greedy, as fixed before test. The gain is similar for B and C, so greedy does not explain C's lead. Approach A's translator already used 4 beams (its English captions were greedy), so A had a small advantage here, not a handicap.
- **Not done:** beam search combined with the larger image size, so we do not know whether the two gains add up.

Files: `scripts/run_beam_ablation.sh`, `results/dev1000_beam_{B,C25}_{b3,b5}.csv`, `results/ablation_beam_{B,C25}.txt`, `results/ablation_beam_run.log`.

### 3.21 Change of translator for Approach A: TranslateGemma 12B replaces OPUS-MT

**Decision, written on 2026-12-30 before any TranslateGemma run:**
- TranslateGemma 12B (`google/translategemma-12b-it`) is the official Approach A translator from now on, **whatever its scores are**.
- **Reason:** the error analysis (3.16) found that Approach A's main weakness is translation grammar.
- **The OPUS-MT test results were already known when this was decided** (test CIDEr 0.613, BERTScore 0.762, and the error labels in 3.16). So this change was not made blind to test, and the report must say so.
- Unchanged: the English captions (prompt E3), and all captions and scores of Approaches B and C.
- The OPUS-MT files and scores are kept as "A (previous translator)".
- Settings are frozen after a 20-caption technical check on dev, before any score is seen. The test set is run once.

**Settings, frozen on 2026-12-30 after the 20-caption check and before any score:**
- Exact model version `d1b225e1caa17f1ddc7e62065d8637d0923f34e2`, in **bfloat16** (not 8-bit), on an L40S GPU with 46 GB. It used 25 GB of GPU memory.
- Prompt: the model's own chat template, source `en`, target `ar`. The template lists `ar` and 27 country codes (`ar-EG`, `ar-SA`, ...), all named only "Arabic". We use `ar` because it is not tied to a country. The template has no code that says "Modern Standard Arabic", so this is our choice, not a guarantee.
- Greedy decoding, at most 128 new tokens, batch size 16, first line kept (same clean-up as the other translators).
- The check found nothing to fix: no empty, cut-off or badly formatted output (longest answer 25 tokens).

**Dev results** (OPUS-MT was first reproduced from the saved files: CIDEr 0.615, BERTScore 0.761, exact match):

| Method | Photos | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | dev, 1,000 | 0.471 | 0.308 | 0.195 | 0.119 | 0.436 | 0.618 | 0.763 | 7.9 | 1/1000 |
| A (previous translator): Translate (English caption, then OPUS-MT) | dev, 1,000 | 0.472 | 0.314 | 0.202 | 0.127 | 0.421 | 0.615 | 0.761 | 7.0 | 9/1000 |
| A: Translate (English caption, then TranslateGemma 12B) | dev, last 900 | 0.474 | 0.312 | 0.197 | 0.121 | 0.439 | 0.628 | 0.763 | 7.9 | 1/900 |
| A (previous translator): Translate (English caption, then OPUS-MT) | dev, last 900 | 0.476 | 0.317 | 0.205 | 0.129 | 0.423 | 0.622 | 0.761 | 7.0 | 8/900 |
| Translate (NLLB-200 1.3B) | dev, last 900 | 0.433 | 0.282 | 0.176 | 0.104 | 0.387 | 0.548 | 0.765 | 7.0 | 1/900 |
| Translate (Qwen3-VL-4B, text only) | dev, last 900 | 0.446 | 0.282 | 0.167 | 0.098 | 0.400 | 0.489 | 0.733 | 7.2 | 62/900 |

- On dev, new and previous translator are tied: CIDEr +0.003 (-0.030 to +0.036), not clear; BERTScore +0.002 (-0.002 to +0.007), not clear.
- On the 900 photos, TranslateGemma is clearly above NLLB on CIDEr (+0.080 (+0.041 to +0.115)) and tied on BERTScore (-0.002 (-0.006 to +0.002), not clear).

**Test results** (run once; Rev, 5 references; the main result):

| Method | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | CIDEr | BERTScore | Avg words | Non-Arabic |
|---|---|---|---|---|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 0.465 | 0.303 | 0.190 | 0.120 | 0.434 | 0.591 | 0.765 | 7.9 | 1/1000 |
| A (previous translator): Translate (English caption, then OPUS-MT) | 0.477 | 0.312 | 0.198 | 0.127 | 0.422 | 0.613 | 0.762 | 7.0 | 10/1000 |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 0.504 | 0.331 | 0.203 | 0.123 | 0.449 | 0.571 | 0.777 | 6.8 | 40/1000 |
| B: Zero-shot Arabic (AIN-7B) | 0.424 | 0.278 | 0.172 | 0.105 | 0.424 | 0.486 | 0.743 | 10.2 | 6/1000 |
| C: LoRA fine-tuning (25% of data) | 0.715 | 0.574 | 0.446 | 0.339 | 0.606 | 1.248 | 0.847 | 5.6 | 0/1000 |
| C: LoRA fine-tuning (50% of data) | 0.735 | 0.596 | 0.467 | 0.358 | 0.619 | 1.315 | 0.853 | 5.5 | 0/1000 |
| C: LoRA fine-tuning (100% of data) | 0.754 | 0.624 | 0.499 | 0.390 | 0.630 | 1.398 | 0.859 | 5.5 | 2/1000 |

| New A minus ... (test) | CIDEr, Rev | BERTScore, Rev | CIDEr, MT refs | BERTScore, MT refs |
|---|---|---|---|---|
| A (previous translator): Translate (English caption, then OPUS-MT) | -0.023 (-0.058 to +0.013), not clear | +0.003 (-0.001 to +0.007), not clear | -0.060 (-0.097 to -0.025) | +0.000 (-0.004 to +0.004), not clear |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | +0.019 (-0.024 to +0.063), not clear | -0.012 (-0.017 to -0.006) | +0.095 (+0.052 to +0.134) | -0.000 (-0.005 to +0.005), not clear |
| B: Zero-shot Arabic (AIN-7B) | +0.105 (+0.069 to +0.142) | +0.022 (+0.017 to +0.027) | +0.101 (+0.065 to +0.137) | +0.021 (+0.016 to +0.026) |
| C: LoRA fine-tuning (25% of data) | -0.658 (-0.721 to -0.592) | -0.083 (-0.088 to -0.076) | -0.208 (-0.262 to -0.149) | -0.038 (-0.044 to -0.032) |
| C: LoRA fine-tuning (50% of data) | -0.724 (-0.789 to -0.661) | -0.088 (-0.094 to -0.082) | -0.225 (-0.276 to -0.173) | -0.041 (-0.046 to -0.035) |
| C: LoRA fine-tuning (100% of data) | -0.807 (-0.875 to -0.743) | -0.094 (-0.100 to -0.088) | -0.283 (-0.333 to -0.230) | -0.044 (-0.049 to -0.038) |

- **The new translator does not improve the scores.** On Rev it is tied with OPUS-MT on CIDEr and BERTScore. The point values disagree: CIDEr, BLEU-1 and BLEU-4 are lower, BERTScore and ROUGE-L are higher.
- **Against the MT references it is clearly worse on CIDEr** (-0.060 (-0.097 to -0.025)) and tied on BERTScore. We expected the opposite bias (both the MT references and TranslateGemma come from Google), but no advantage is visible.
- **A and B still have no overall winner.** On Rev, CIDEr does not separate them (+0.019 (-0.024 to +0.063), not clear), while BERTScore clearly favours B (-0.012 (-0.017 to -0.006)). On MT references A is clearly higher on CIDEr and tied on BERTScore.
- **C is still far ahead of A.** C100 minus A: +0.807 (+0.743 to +0.875) CIDEr on Rev, +0.283 (+0.230 to +0.333) on MT references.
- **"A loses nothing on MT references" is no longer true.** New A goes from 0.591 (Rev) to 0.553 (MT). It still drops less than B and C.
- **Likely reason for the lower word-overlap scores: longer, fuller sentences.** New A writes 7.9 words per caption against 7.0 (Rev references: about 6). It spells things out: "يرتدي" (wears) and its forms appear in 444 captions against 124 before, and "اللون" (the colour) in 66 against 18. Longer captions share a smaller part of their words with the short references. We did not test this explanation separately.
- Only 1 of its 1,000 test captions contains non-Arabic letters (OPUS-MT: 10).

**Fair comparison with the human row** (extra check; `compare_test.py --human-check`). The human row scores caption 0 against references 1-4, but models were scored against all 5. Here every method is scored against references 1-4 only:

| Method | CIDEr | BERTScore | CIDEr minus human | BERTScore minus human |
|---|---|---|---|---|
| Human (caption 0) | 1.133 | 0.819 |  |  |
| A: Translate (English caption, then TranslateGemma 12B) | 0.585 | 0.756 | -0.548 (-0.605 to -0.483) | -0.063 (-0.069 to -0.057) |
| A (previous translator): Translate (English caption, then OPUS-MT) | 0.616 | 0.754 | -0.517 (-0.577 to -0.451) | -0.065 (-0.072 to -0.058) |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 0.573 | 0.770 | -0.560 (-0.621 to -0.502) | -0.049 (-0.055 to -0.043) |
| B: Zero-shot Arabic (AIN-7B) | 0.477 | 0.734 | -0.656 (-0.712 to -0.601) | -0.086 (-0.091 to -0.080) |
| C: LoRA fine-tuning (25% of data) | 1.284 | 0.839 | +0.151 (+0.079 to +0.229) | +0.020 (+0.013 to +0.027) |
| C: LoRA fine-tuning (50% of data) | 1.350 | 0.845 | +0.217 (+0.140 to +0.294) | +0.025 (+0.019 to +0.032) |
| C: LoRA fine-tuning (100% of data) | 1.436 | 0.850 | +0.303 (+0.225 to +0.382) | +0.031 (+0.025 to +0.037) |

- All three C models stay clearly above the human row, so the different number of references was not the reason. A and B stay clearly below it.
- With 4 references, C's CIDEr goes **up** slightly (C100 1.398 to 1.436), not down. CIDEr averages over the references and re-weights words for each reference set, so fewer references do not always mean lower CIDEr. BLEU, ROUGE-L and BERTScore do go down.
- This still does not mean C writes better captions than people: it has learned the style of these references.

**Error labels for the new captions** (`results/eval_sample_v2/`; same 100 photos, same order, same B and C captions; all 300 captions labelled again).
Two fresh AI labellers and a blind AI judge used the same guide. Each worked in a folder with only the guide, the captions and the photos. The project's CLAUDE.md, the memory index and recent commit titles were loaded for them automatically; these name the approaches but do not say which system wrote a caption. The judge settled 20 captions (39 last time).

| Error type | % agree | Cohen's kappa |
|---|---|---|
| hallucination | 98.3 | 0.79 |
| wrong action | 98.7 | 0.90 |
| wrong attribute | 99.0 | 0.87 |
| grammar | 96.7 | 0.89 |
| dialect or foreign | 100.0 | 1.00 |

Share of captions with the error (95% bootstrap interval over photos):

| Method | Hallucinated object | Wrong action | Wrong attribute | Grammar (strict) | Grammar (lenient) | Dialect / foreign | Any visual error | Any error |
|---|---|---|---|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 1% (0-3) | 4% (1-8) | 6% (2-11) | 15% (9-22) | 9% (4-15) | 0% (0-0) | 11% (6-17) | 23% (15-32) |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 9% (4-15) | 16% (9-24) | 6% (2-11) | 24% (16-32) | 22% (14-30) | 5% (1-10) | 27% (19-36) | 43% (34-52) |
| C: LoRA fine-tuning (100% of data) | 1% (0-3) | 3% (0-7) | 0% (0-0) | 15% (8-23) | 2% (0-5) | 2% (0-6) | 3% (0-7) | 19% (12-27) |

Paired differences on the same photos (percentage points, 95% interval):

| Comparison | Any visual error | Grammar (strict) | Grammar (lenient) | Any error |
|---|---|---|---|---|
| C100 minus A | -8 (-15 to -1) | +0 (-10 to +9), not clear | -7 (-13 to -1) | -4 (-15 to +7), not clear |
| C100 minus B | -24 (-33 to -16) | -9 (-20 to +2), not clear | -20 (-29 to -11) | -24 (-36 to -13) |
| A minus B | -16 (-25 to -7) | -9 (-18 to +1), not clear | -13 (-23 to -4) | -20 (-31 to -11) |

Automatic checks on all 1,000 test captions:

| Method | Latin letters | Other non-Arabic letters | Empty | Repeated word | Mean words |
|---|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 1 | 0 | 0 | 1 | 7.9 |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 17 | 23 | 0 | 2 | 6.8 |
| C: LoRA fine-tuning (100% of data) | 0 | 2 | 0 | 0 | 5.5 |

**What changed in the conclusions:**
- **The new translator fixes most of A's grammar.** Strict grammar errors fall from 41% to 15% (-26 points, -37 to -14, same photos), and captions with any error from 49% to 23% (-26, -38 to -14). The change is far larger than the drift between the two labelling rounds (below).
- **CIDEr and BERTScore did not notice.** They call the two translators a tie. This is the clearest example in the project that these scores do not measure grammar.
- **C is no longer clearly better than A on "any error"**: 19% against 23% (-4, -15 to +7). Strict grammar is equal (15% each). C is still clearly better on visual errors (3% against 11%) and on lenient grammar (2% against 9%).
- **A now makes clearly fewer errors than B**: any error -20 points, visual -16, lenient grammar -13. Strict grammar is not clear (-9, -18 to +1). The scores disagree with this: BERTScore clearly favours B.
- **"A and B fail in opposite ways" no longer holds.** B is now behind A on what it sees and not ahead on Arabic.
- **What is left in A's grammar:** 6 of the 15 are a wrong ending on a colour word ("قميصًا أزرقًا" for "أزرق"). Others are literal phrases ("يستقل موجة", boards a wave) and agreement slips ("يجلس امرأتان"). On all 1,000 test captions, 60 have such a colour ending (OPUS-MT: 1).
- **Some of A's visual errors start in the English caption or are added in translation.** Added: "red-collared jacket" became a red jacket; "float on a river" became swimming; "bends down with pug" became carrying it.

**A person checked 20 of the 300 labels (2026-12-30, project author M; `scripts/label_check_summary.py`).** 18 random captions (6 per method, half with an AI-marked error) plus one of each rare type; method hidden, the AI's answer visible.
- On whether the caption has an error, the person agreed with the AI on 14 of 20 (12 "agree"; in 067-2 and 076-1 they said "disagree" but kept the AI's ticks and described a further problem).
- **Missed by the AI: 2 of 9** captions marked as correct had a visual error (070-2: the ball is in the dog's mouth, not beside it; 055-2: the child is being sprayed, not playing in the water).
- **Rejected: 4 of 11** captions marked as wrong (003-3, 021-1, 040-3, 043-2). They left the AI's ticks but wrote that the wording is also acceptable. These are exactly the four captions in the sample with `case_only` = 1. 040-3 also had a "table instead of deck" error; the note calls the whole description acceptable.
- **This matters for A against C.** Without case-ending-only grammar errors, "any error" is A 17%, B 42%, C 7%: C minus A -10 points (-19 to -1), **clear**; with the strict rule it is 19% against 23%, not clear. Strict MSA does require these endings, so we report both. The labels were not changed.
- Limits: one person, a small sample with many errors by design, and seeing the AI's answer can make agreement more likely.

**The two labelling rounds are not identical.** On the same C captions, the "any error" label agrees for 99 of 100. On the same B captions it agrees for 93 of 100, and the new labellers were stricter: B's wrong actions went from 8% to 16%, any error from 36% to 43%. So compare methods inside one round, not across rounds. Only A's change is large enough to stand out.

**Correction of an earlier count (3.16).** The "with and without ending" counts there included "سترة" and "قبعة", which do not normally show this ending in writing. Counting only "قميص" (`scripts/count_case_endings.py`): Rev training captions 446 without and 132 with; test captions of C100 21 and 3, new A 0 and 78, previous A 1 and 39, B 0 and 36. The conclusion about C stays (it copies the habit from Rev), but A and B do **not** share it.

**Limits of this change:**
- The translator was changed after the OPUS-MT test results were known.
- TranslateGemma has 12B parameters, so A (4B + 12B) is much larger than B and C (4B).
- It ran in bfloat16, not 8-bit. It is greedy, while OPUS-MT used 4 beams, so the two translators did not have equal decoding.
- The MT references came from Google Translate, and TranslateGemma is also from Google, so that comparison could favour it. In fact it scored lower than OPUS-MT there.
- The error labels come from AI, not people.
- The GPU was an L40S; the English captions were made earlier on an A10G. `caption.py --method A` on the L40S gave the saved result for 7 of 8 photos. For the eighth, Qwen wrote a different English caption. So greedy decoding is repeatable on one GPU type, but not always across types.

Files: `results/*_gemma12b.csv`, `results/gemma_*.csv` (scores and bootstrap), `results/eval_sample_v2/`, `results/error_analysis_v2_*.csv`, `results/case_endings.csv`.

### 3.21b Rule change: a missing accusative ending is not an error (2026-12-31)

**The project author decided that a missing ending ("قميص أحمر" for "قميصًا أحمر") is not an error**: the meaning is clear and the Rev references often omit it. A wrong ending ("أزرقًا", subject "كلبين", "فوق طفلاً") stays an error.
The decision came after seeing the results, and strict MSA requires the ending, so the numbers with the original rule stay in 3.21 and 3.22 and are named in the reports.

This changes only C100: the ending was the only grammar problem in 13 of its captions (first sample) and 12 (second sample). A, B and the Gemma-trained C have none; their ending problems are wrong endings.
It is not the same as `grammar_lenient`, which ignores wrong endings too.

| Method | Sample | Grammar | Any error | Any error, original rule |
|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | first | 15% | 23% | 23% |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | first | 24% | 43% | 43% |
| C: LoRA fine-tuning (100% of data) | first | 2% | 7% (2-13) | 19% |
| A: Translate (English caption, then TranslateGemma 12B) | second | 19% | 28%, corrected 45% (30-60) | 28%, corrected 43% |
| C: LoRA fine-tuning (100% of data) | second | 9% | 17%, corrected 19% (11-31) | 26%, corrected 25% |
| C: LoRA fine-tuning (Gemma captions) | second | 23% | 43%, corrected 51% (36-63) | 43%, corrected 48% |

- **First sample: C100 now makes clearly fewer errors than A** (-16 points, -27 to -6) and B (-36, -46 to -26). With the original rule, C100 against A was not clear (-4, -15 to +7).
- **Second sample: Gemma-trained C makes clearly more errors than C100** (+26, 15 to 36; corrected +32, 15 to 45). Against A: +15 (1 to 29) by the AI labels, not clear after correction (+6, -13 to 23).
- **Second sample, A against C100:** not clear by the AI labels (C100 -11, -22 to 0), clear after correction (A +26, 8 to 42; without fine points +20, 5 to 34).
- **Raters and errors:** Gemma-trained C was picked on 23% of the 43 photos where its caption had an error and 55% of the other 57 (-32 points, -45 to -19).
- The corrected rates for A and the Gemma-trained C move a little because one rejected AI mark was a missing ending, so the share of accepted marks is now 9 of 10.
- With OPUS-MT, 1 of A's 41 grammar errors was only a missing ending (now 40%).

Files: `scripts/missing_endings.py`, `results/missing_ending_only.csv`, `results/error_analysis_{v2,v3_teacher}_rule_*.csv`; option `--ignore-missing-endings` in `error_analysis.py`, `choice_vs_mistakes.py` and `corrected_mistake_rates.py`. The label files are unchanged.

### 3.21c Second rule change: tanween on a colour word is not an error (2026-12-31)

**The project author decided that "قميصًا أزرقًا" (for "قميصًا أزرق") is not an error either**: the meaning is clear. Formal grammar does not allow it (these colour words take no tanween), and the decision came after seeing the results, so the reports say what changes if it is counted.
Other wrong endings ("كلبين يلعبان", "فوق طفلاً") stay errors. **These are the reported rates now**; 3.21b is kept as a record.

This changes only A: it was the only grammar problem in 6 of its captions (first sample) and 7 (second). B, C100, the Gemma-trained C and A with OPUS-MT have none.

| Method | Sample | Grammar | Any error | Any error if both kinds of endings are counted |
|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | first | 9% | 17% (10-24) | 23% |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | first | 24% | 43% (34-52) | 43% |
| C: LoRA fine-tuning (100% of data) | first | 2% | 7% (2-13) | 19% |
| A: Translate (English caption, then TranslateGemma 12B) | second | 12% | 22%, corrected 40% (26-56) | 28%, corrected 43% |
| C: LoRA fine-tuning (100% of data) | second | 9% | 17%, corrected 19% (10-31) | 26%, corrected 25% |
| C: LoRA fine-tuning (Gemma captions) | second | 23% | 43%, corrected 50% (35-63) | 43%, corrected 48% |

- **First sample:** C100 still makes clearly fewer errors than A (-10 points, -19 to -1; grammar -7, -13 to -1). A makes clearly fewer than B (-26, -37 to -16), now also in grammar (-15, -24 to -6).
- **Second sample, corrected:** Gemma-trained C against C100 +32 (15 to 44), clear; against A +10 (-9 to 27), not clear; A against C100 +21 (3 to 38), clear (without fine points +15, 0.2 to 29, only just).
- **Second sample, AI labels only:** Gemma-trained C against A +21 (8 to 33), clear; C100 against A not clear (any error -5, -16 to 5; grammar -3, -11 to 5).
- **The person's check:** 8 of 9 AI marks accepted (one accepted mark was tanween on a colour word and is no longer a mark); 12 errors found in 71 unmarked captions.
- **Translator, first sample photos:** grammar errors 40% with OPUS-MT, 9% with TranslateGemma (-31, -42 to -20); any error 48% and 17%.

Files: `scripts/colour_tanween.py`, `results/colour_tanween_only.csv`, `results/error_analysis_{v2,v3_teacher}_rule2_*.csv`; option `--accept-endings` in the same three scripts. The label files and the older results are unchanged.

### 3.22 New experiment: training captions written by a stronger model (done)

**Question:** do people prefer Approach C if it learns from better training captions?

**Plan, written on 2026-12-30 before training and before any result:**
- **Teacher:** Gemma 4 31B (`google.gemma-4-31b`, Amazon Bedrock, Apache 2.0) writes 1 new Arabic caption for each of the 6,000 train photos. It sees the photo and the prompt only. No dev or test photo is used.
- **Training:** one new LoRA model, same settings as C100 (Qwen3-VL-4B, rank 16, P4, 3 epochs). The version is chosen on dev; test is run once.
- **Control, added on 2026-12-30 before any training result:** a second new model with the same settings, trained on the longest of the 5 existing (Rev) captions of each photo (`scripts/longest_captions.py`). Both new models see 1 caption for each of the same 6,000 photos, so the captions are the only difference between them. The longest captions have 8.3 words on average (all Rev captions: 6.1).
- **Main measure:** people's choice between the new C and the current C100, on 100 new test photos. The page also shows A.
- **Also reported, even if worse:** CIDEr, BERTScore and mistakes. CIDEr may fall, because the references are short and in the style of the old training captions.
- **Limits:** C100 saw 5 captions per photo (30,000) and the new models see 1 (6,000). So new C against C100 compares two complete recipes. New C against the control is the fair test of the captions, but the teacher's are still longer, so length and quality are not fully separated. Approach A's translator is also a Gemma model, so the writing styles may be similar.

**Why we tried this (checks on existing captions):**
- The Rev training captions are short (6.1 words on average), and C100 writes 5.5 words. A's captions have 7.9.
- A's advantage in people's votes grows with how much longer its caption is (correlation 0.26 over the 100 rated photos, 95% range 0.06 to 0.43). On the 18 photos where A is not longer than C, the votes were C 16, A 13. This is a pattern, not proof.
- A was not held to the word limit: the English prompt asks for fewer than 8 words (406 of 1,000 test captions have 8 or more) and the translator has no limit. B and C100 stay under their limit of 12 words (0 and 3 of 1,000 over it).

**Teacher captions:** 6,000 captions, 10.7 words on average, $0.47 in total. 7 had broken words (for example Russian letters inside an Arabic word) and were asked again (`scripts/fix_teacher_captions.py`). All were checked by rules; only a sample was read for meaning.

**Test scores (1,000 photos, run once, Rev references):**

| Method | CIDEr | BERTScore | Avg words |
|---|---|---|---|
| C: LoRA fine-tuning (Gemma captions) | 0.411 | 0.736 | 10.6 |
| C: LoRA fine-tuning (longest existing captions) | 1.094 | 0.820 | 7.8 |
| C: LoRA fine-tuning (100% of data) | 1.398 | 0.859 | 5.5 |
| A: Translate (English caption, then TranslateGemma 12B) | 0.591 | 0.765 | 7.9 |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 0.571 | 0.777 | 6.8 |

- **On the automatic scores, Gemma's captions made C clearly worse.** Gemma-trained C minus the control: CIDEr -0.683 (95% range -0.736 to -0.631), BERTScore -0.083 (-0.089 to -0.078). Minus C100: CIDEr -0.987 (-1.051 to -0.925).
- **It is also clearly below A and B**, the untrained model: CIDEr -0.180 (-0.219 to -0.142) and -0.161 (-0.196 to -0.126). The MT references give the same picture (0.353, against 0.553 for A and 0.458 for B).
- **What the low score can and cannot tell us.** The model learned Gemma's style: 10.6 words, against about 6 in the references. CIDEr punishes extra words and other wording, even when they are correct. BERTScore is lower too, but it also compares with the short references. So the scores show that the captions are far from the references. They do not show whether the captions are wrong, or whether people like them.
- **The control is clearly below C100 on Rev** (CIDEr -0.304, -0.361 to -0.246) and only slightly below it on the MT references, which are longer (-0.046, -0.094 to -0.001). It had 1 caption per photo instead of 5, and longer ones; we cannot separate the two.
- **Style:** Gemma-trained C uses 2,093 different words on test, C100 809 and the control 922. It mentions wearing something in 99 of 1,000 captions (control 433, C100 177).
- **Non-Arabic letters:** 10 of 1,000 captions of Gemma-trained C (C100 2). The teacher itself quotes English signs.

- **Extra detail is sometimes right, sometimes wrong** (an informal look by Claude at 12 dev photos, not a measured rate). Right: "كلب بني يقفز في الهواء فوق عشب أخضر بجانب جدار حجري"
  (C100: "كلب بني يقفز في الهواء"). Wrong: a woman drinking from a cup became "تقرأ ورقة بيضاء"; a boy lying on his stomach became "على ظهره"; a sign was misspelled. A longer caption has more chances to be wrong.

**Main measure: people's choice (2026-12-31).** 100 test photos that were not in the first evaluation, blind, captions in random order, the same two raters (M and R2, the two project authors):

| Method | M | R2 | Both (95% range over photos) |
|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 31% | 41% | 36% (28-44) |
| C: LoRA fine-tuning (100% of data) | 17% | 14% | 16% (11-20) |
| C: LoRA fine-tuning (Gemma captions) | 38% | 45% | 42% (34-49) |
| About the same | 14% | 0% | 7% (4-10) |

- **Yes: people prefer C when it learns from Gemma's captions.** It was picked clearly more often than C100: +26 points (95% range 15.5 to 36.5). This is clear for each rater alone too (M +21, 7 to 35; R2 +31, 17 to 45).
- **Its difference from A is not clear:** +5.5 points (-9 to 19.5). C100 is again clearly below A (-20.5, -30.5 to -10.5). So the new captions closed the gap to translation, without a separate 12B translator when captioning.
- **People and metrics disagree completely here.** The model people picked most often has the lowest CIDEr and BERTScore (0.411 and 0.736); the one they picked least has the highest (1.398 and 0.859). On this task, these scores with short references should not decide which model is best.
- **Why? Probably detail, but not proven.** Average words on these photos: Gemma-trained C 10.6, A 7.9, C100 5.4. Raters did not judge the control, so we cannot say how much comes from longer captions and how much from better writing.
- **Weak points.** Only two raters. They agree less than before (47 of 100 photos, alpha 0.21; first evaluation 64 and 0.44). R2 took 1.8 seconds between answers (median; M 13), too short to compare three captions with a photo carefully, and may miss wrong details. Both raters are project authors and may recognise the long captions.
  The main result does not depend on R2: it is clear for M alone.
- Files: `human_eval/answers_teacher/`.

**Mistakes in the same 300 captions (2026-12-31).** Same method as 3.21: two AI labellers (Claude) working separately, a third AI settled the 28 captions where they disagreed. Share of captions with each mistake (95% range):

| Method | Not in the photo | Wrong action | Wrong detail | Any visual mistake | Grammar | Grammar, without endings only | Any mistake | Any mistake, without endings only |
|---|---|---|---|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 3% | 4% | 6% | 12% (6-18) | 19% (11-27) | 12% (6-19) | 28% (20-37) | 22% |
| C: LoRA fine-tuning (100% of data) | 3% | 4% | 1% | 8% (3-14) | 21% (13-29) | 9% (4-15) | 26% (18-35) | 17% |
| C: LoRA fine-tuning (Gemma captions) | 10% | 8% | 5% | 23% (15-31) | 23% (15-31) | 22% (14-30) | 43% (33-52) | 42% |

- **The version people picked most often also makes the most mistakes.** Any mistake: +17 points against C100 (95% range 5 to 28) and +15 against A (1 to 29). Visual mistakes: +15 (5 to 24) and +11 (1 to 21). All clear, but the ranges against A almost reach 0.
- **Without captions whose only problem is an ending, the gap is larger:** +25 against C100 (14 to 35) and +20 against A (7 to 33).
- **It stopped making the ending mistakes** of the Rev captions (1 caption with only an ending problem; C100 12, A 7), but it makes heavier wording mistakes: wrong agreement, and words that make no sense ("مدينة ملاكمة", "طائر قرش", "بينما يمر بهموم").
- **C100 against A: no clear difference** on any of these measures.
- **Part of the reason may be length:** a longer caption has more chances to be wrong. It has 2.2 visual mistakes per 100 words, A 1.7 and C100 1.5 (small counts, not tested).
- **Raters did not simply ignore mistakes** (`scripts/choice_vs_mistakes.py`; we thought of this check after seeing the results). They picked the Gemma-trained C on 24% of the 42 photos where its caption had a mistake (endings not counted) and on 54% of the other 58: -30.5 points (-44 to -16). Both raters show this, R2 too.
- **How to read it:** the captions are liked more when they are right, and by the AI labels they are wrong too often. For a user who needs correct captions (for example a blind person), we have no evidence that this version is better than C100 or A.
- **Agreement of the two labellers:** kappa 0.86 (not in the photo), 0.76 (action), 0.69 (detail), 0.89 (grammar).
- **Limits:** AI labels; a person checked 20 of them (next paragraph). The labellers did not see which method wrote a caption, but this project's instruction file with the general results was loaded for them automatically, and the long captions are easy to recognise. Compare rates only inside this table, not with 3.21: other photos and another labelling run.
- Files: `results/eval_sample_v3_teacher/labels_*.csv`, `results/error_analysis_v3_teacher_*.csv`.

**A person checked 20 of these labels (2026-12-31, project author M; `scripts/label_check_teacher_summary.py`).** Random captions, method hidden: 12 where the AI marked a mistake and 8 where it marked none. This time the person answered before seeing the AI's answer.
- **Before seeing the AI's answer,** the person agreed with it on whether there is a mistake in 13 of 20.
- **The AI's marks are mostly right:** after seeing the reasons, the person accepted 10 of 12. The two rejected are both grammar: "ثلاث نساء يقفون" (007-1, masculine verb for women) and a missing ending (044-3, `case_only`).
- **The AI missed mistakes: the person found one in 4 of the 8 captions it marked as correct.** 092-2: two people "walking", but one is sitting. 093-2: a dog "chasing" cows that stand still. 067-3: "some" people hold a sign, the person says one. 008-2: "on a tyre" for a tyre swing; by our guide this may be only a missing detail.
- **The AI is not consistent:** in photo 092 it marked "two people standing" as wrong because one sits, but accepted "two people walking" from another method.
- **What this means:** the true mistake rates are probably higher than in the table for every method. If the AI misses as many mistakes in all methods, the gap between the Gemma-trained C and the others is also much smaller than 15 to 17 points (a rough calculation with these small counts gives about 5). So "makes more mistakes" was at this point a result of the AI labels only (see the second check below).
- **By method** the numbers are too small to compare: missed in 2 of 4 (Gemma-trained C), 1 of 2 (A), 1 of 2 (C100). The labels were not changed. One person, who knows the project.

**A second check: 60 more captions the AI called correct (2026-12-31, same person; `scripts/corrected_mistake_rates.py`).** 20 random captions per method, method hidden, 60 different photos. The person found a mistake in 8: A 5, Gemma-trained C 3, C100 0. This is fewer than the 4 of 8 in the first check. Both checks are random, so together: 12 of 68 (18%).

Mistake rates corrected with both checks (AI marks accepted: 10 of 12; missed mistakes per method; 95% range includes the small size of the checks):

| Method | AI rate | Missed by the AI | Corrected rate | Corrected, without fine points |
|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 28% | 6 of 22 | 43% (29-58) | 33% (21-48) |
| C: LoRA fine-tuning (100% of data) | 26% | 1 of 22 | 25% (16-38) | 22% (13-33) |
| C: LoRA fine-tuning (Gemma captions) | 43% | 5 of 24 | 48% (33-61) | 45% (31-59) |

- **Confirmed: the Gemma-trained C makes more mistakes than C100:** +23 points (7 to 36), clear with and without the fine points.
- **Not confirmed: more mistakes than A.** +5 points (-13 to 22), not clear; without fine points +12 (-5 to 28), also not clear. The AI labels alone said +15, clear. The AI seems to miss more mistakes in A's captions.
- **A against C100 depends on strictness:** +18 (1 to 34), clear, with every mistake the person named; +11 (-3 to 25), not clear, without fine points.
- **"Fine points"** are 5 of the 12 found mistakes where the person's note is about a small difference in wording ("ocean or sea", "a blouse, not a shirt", "not literally a tunnel"). Claude marked these, after seeing the answers. By our guide small vagueness is not a mistake, so both versions are given.
- **C100 makes the fewest mistakes, but people pick it least.** Its captions are short (5.4 words) and say little that can be wrong ("رجل يقف في الشارع").
- **Limits:** one person, who knows the project and knew that the AI had called all 60 correct. They took about 8 seconds per caption (25 in the first check), so some mistakes may still be missed, more likely in the long captions. Only 12 AI marks were checked, so one acceptance rate is used for all methods.

**Trial on 30 train photos:** the first prompt had the grammar example "يرتدي قميصًا أحمر", and 23 of 30 captions described clothes. Without the example, and with a request for neutral wording, it was 1 of 30. An example in a prompt can steer the content, not only the grammar. "High" thinking was about 10 times dearer and many answers were cut off, so "low" is used.

### 3.23 Ablation: LoRA on the attention and MLP layers (25% of the data, dev only)

**Question:** all adapters so far change only the attention layers (`q/k/v/o_proj`) of the language model. Does adding its MLP layers help? Same settings as the 25% run (rank 16, alpha 32, 3 epochs); `train_lora.py --layers attention+mlp`.

| Method | Layers (rank) | Best epoch | Trained numbers | CIDEr | BLEU-4 | ROUGE-L | BERTScore | Loss, last epoch used | Peak memory | Training time |
|---|---|---|---|---|---|---|---|---|---|---|
| C: LoRA fine-tuning (25% of data) | attention (16) | 3 | 11.8 M (0.27%) | 1.222 | 0.343 | 0.595 | 0.843 | 0.797 | 19.7 GB | 72 min |
| C: LoRA fine-tuning (25% of data) | attention + MLP (16) | 3 | 33.0 M (0.74%) | 1.264 | 0.349 | 0.604 | 0.849 | 0.626 | 22.9 GB | 86 min |

- **Small gain, and the metrics disagree on whether it is clear.** Against attention only at rank 16: CIDEr +0.042 (-0.011 to +0.092), not clear; BERTScore +0.006 (+0.001 to +0.010), clear but small.
- Against attention only at rank 64, which trains more numbers (47.2 M): CIDEr +0.050 (+0.002 to +0.104) and BERTScore +0.006, both clear, CIDEr only just. So where the adapter sits may matter more than its size.
- Dev CIDEr still rose at epoch 3 (1.164, 1.244, 1.264).
- **Limits:** one seed, 25% of the data, dev only; best epoch chosen on the same photos; six comparisons. Not used for any test result. It was not trained on 100% of the data.
- Files: `results/ablation_layers.csv`, `results/ablation_layers_significance.csv`, `results/ablation_layers_run.log`, `scripts/run_layers_ablation.sh`, `scripts/ablation_layers_score.py`.

### 3.24 What the review of the report showed (2026-12-31)

Three AI reviewers read the short report and every point was checked against the raw files. The tables were right; these statements were not, so do not repeat them:

- **LoRA rank was not chosen on dev.** Rank 16 was fixed in advance. The rank, image-size, beam-search and layer tests on dev came after the test run. Only the prompts, the first translator and the epoch were chosen on dev.
- **The gain from more data does not shrink with each doubling:** test CIDEr +0.067 (25% to 50%), then +0.083 (50% to 100%), both clear. Both are small next to the first 25%.
- **People's order is not the opposite of CIDEr's.** Only A and C100 change places; B is last in both.
- **"Level with A" was too strong** for the Gemma-trained C: the difference is not clear, which is not the same as equal.
- **People's choice depends on the translator.** With the OPUS-MT captions, R2 alone picked C100 on 62% and A on 13% of the photos (old page, three questions); with TranslateGemma captions, 24% and 52%. One rater and a different page, so this is a hint, not a test. The old answers still do not count as results.
- **MSA consistency:** 40 of 1,000 B captions have non-Arabic letters (one is entirely Chinese), C100 only 2. C100 learned dialect words from the Rev captions: "النطيطة" (trampoline) is in 88 train captions and 5 C100 test captions.

## 4. Limits to mention in the report

- The 2B results and P1 use only 100 photos: a small sample, and the first 100 by name, not a random one.
- P4 was written after seeing the 2B results on these same photos. That is why we compared P2-P4 again on the other 900.
- The bootstrap keeps CIDEr's word weights fixed, so its ranges are approximate.
- CIDEr depends on the set of photos scored. Do not compare these values with the test-set human score (1.133).
- **The Arabic references are partly translated from English, which may favour Approach A.**
  - The older Arabic Flickr8k (3 captions per photo) was made by machine-translating the English captions (ElJundi et al., 2020).
    Flickr8k-Rev (Alsayed et al., 2023) extended it to 5 captions per photo and had native speakers validate them.
  - Our own check on 2,000 Rev captions (train, dev and unused photos): 18% are identical to a machine-translated caption of the same
    photo after normalization, and 33% are at least 80% similar. For a different photo, none are that similar.
  - We have not measured how much this helps Approach A. The manual check does not depend on the references, so it helps here.
  - Sources: https://www.scitepress.org/Papers/2020/88812/88812.pdf and
    https://www.sciencedirect.com/science/article/pii/S131915782300304X (seen only in search results; read both papers before citing).
- BLEU and CIDEr reward similar wording, and BERTScore can miss wrong details such as colours. A manual check is still needed.
- Early 2B trial runs used a few test photos with P1, only to check that the code worked. They were not used for any decision.
- **Approach A's translator was changed after its test results were known**, and it is a 12B model, so A is much larger than B and C. All limits of this change are listed at the end of 3.21.
- **The error labels in 3.16, 3.21 and 3.22 come from AI labellers (Claude), not people.** They agree well with each other, but they could share the same blind spots. The project author checked 20 of them (3.21): 4 case-ending errors were judged acceptable and 2 visual errors had been missed. In a second check of 20 (3.22), answering before seeing the AI's label, they found a mistake in 4 of 8 captions the AI had marked as correct, so the AI rates are probably too low. In 60 more captions marked as correct they found 8 mistakes; corrected rates are in 3.22. Also, the human evaluation (3.17) is the independent check. The sample is 100 photos, so the intervals are wide (about ±8 points).

## 5. Next steps

1. Add at least one more rater who does not know the project (3.17): the two done so far are both project authors.
2. Train attention + MLP adapters (3.23) on 100% of the data, if there is time.
3. Gemma-trained C (3.22) is liked but makes more mistakes than C100: try cleaner teacher captions (for example a second model that checks each caption against the photo), and add raters. Have people rate the longest-caption control, to separate length from writing.

### 3.25 Last human evaluation: all four methods, outside raters and one author (done 2026-12-31)

**Plan, written on 2026-12-31 before any answer:**
- **Why:** the first two evaluations used different photos and different methods, so their numbers cannot be compared, and both raters are authors of the project.
- **Photos:** 100 new test photos, none rated before (`python scripts/make_eval_sample.py --final`, seed 0, `results/eval_sample_v4_final/`).
- **Captions:** the final test captions of A (TranslateGemma), B (Qwen3-VL-4B), C100 and C trained on Gemma captions, in random order, method hidden. Nothing was generated or trained again. No photo has two identical captions.
- **Question:** the same as before: which caption is the best for this photo, or "about the same".
- **Raters:** at least three Arabic speakers who are not authors. They are not told which methods are compared or what we expect. The two authors do not rate. Only raters who finish all 100 photos count, and every finished rater counts, whatever the answers. Target date: 2027-01-08.
- **Main comparison:** C trained on Gemma captions against A. The other five pairs are secondary. "Clear" = the 95% bootstrap range over photos excludes 0 (10,000 resamples, seed 0).
- **We report the result whatever it is,** with agreement (Krippendorff's alpha) and each rater's own numbers. The first two evaluations stay in the report and are not pooled with this one.
- **Limits known now:** a difference of about 5 points (as in 3.22) is too small to be clear with 100 photos. With four captions, similar ones can share the votes: A and the Gemma-trained C both write longer captions.

Commands: `python human_eval/build_site.py --final`; then `python human_eval/analyze.py human_eval/answers_final/rater_*.csv --key results/eval_sample_v4_final/key.csv --out human_eval/answers_final/summary.csv` and `python scripts/human_eval_pairs.py --final human_eval/answers_final/rater_*.csv`.

**Result (2026-12-31): three raters, equal weight.** R3 and R4 are from outside the project; M is an author.

**Change from the plan:** the plan said that authors do not rate. M rated anyway, and after seeing the results with and without M, the author decided to count M like the others. This changes the main comparison (below), so reports must say who the raters were.

| Method | M (author) | R3 (outside) | R4 (outside) | All three (95% range over photos) | Outside raters only |
|---|---|---|---|---|---|
| A: Translate (English caption, then TranslateGemma 12B) | 14% | 21% | 27% | 21% (16-26) | 24% (18-30) |
| B: Zero-shot Arabic (Qwen3-VL-4B, P4) | 5% | 7% | 14% | 9% (5-13) | 10% (6-16) |
| C: LoRA fine-tuning (100% of data) | 12% | 14% | 24% | 17% (12-21) | 19% (14-24) |
| C: LoRA fine-tuning (Gemma captions) | 48% | 34% | 35% | 39% (33-44) | 34% (28-40) |
| About the same | 21% | 24% | 0% | 15% (11-19) | 12% (8-16) |

| Comparison (points, 95% range) | All three | Outside raters only |
|---|---|---|
| Gemma-trained C minus A (main) | +18.3 (9.0 to 27.7), clear | +10.5 (-0.5 to 21.0), not clear |
| Gemma-trained C minus C100 | +22.3 (13.7 to 30.7), clear | +15.5 (5.5 to 25.5), clear |
| Gemma-trained C minus B | +30.3 (22.7 to 38.0), clear | +24.0 (15.5 to 32.5), clear |
| A minus C100 | +4.0 (-3.7 to 12.0), not clear | +5.0 (-4.5 to 14.5), not clear |
| A minus B | +12.0 (5.7 to 18.7), clear | +13.5 (5.5 to 22.0), clear |
| C100 minus B | +8.0 (2.0 to 14.0), clear | +8.5 (1.0 to 16.0), clear |

- **Gemma-trained C is picked most by every rater.** Only its lead over A depends on counting the author.
- **A is no longer clearly preferred to C100**, unlike in the first two evaluations. Other photos, other raters and a fourth caption that shares A's longer style may all play a part.
- **Low agreement:** Krippendorff's alpha 0.08; pairs of raters gave the same answer on 24 to 35 of 100 photos (22 to 26 expected by chance). Which caption is best for one photo is mostly personal taste; the totals are more stable than single answers.

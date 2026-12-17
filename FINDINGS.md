# Findings: notes for the final report

What we learned and the evidence for it. The log of every run is in [EXPERIMENTS.md](EXPERIMENTS.md).

**Status (2026-12-17):** Approach B prompt selection is in progress. Approaches A and C have not started.
No final test-set results exist yet.

## 1. Setup

- **Task:** one short Arabic caption per photo, zero-shot (no training on our data).
- **Photos:** first 100 dev photos, sorted by name. No test photos were used to compare prompts or models.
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

The exact Arabic text is in `PROMPTS` in `caption_batch.py`.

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
- **On 4B, P4 scores highest but is not a proven winner:**
  - P4 - P2 = +0.070 (95% range -0.001 to +0.148)
  - P4 - P3 = +0.058 (95% range -0.022 to +0.129)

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
- With P2-P4, the 4B model does this in only 1 or 2 captions.
- The count is slightly strict: one 4B P1 caption was counted only because it quotes "WCA", the text on a vest.

### 3.5 An example in the prompt can be copied

The example in P3 and P4 is a man in a red shirt riding a bicycle in the street.

- **Photo of a boxing match (1991806812), 2B with P3:** رجل يرتدي قميصا أزرق يركب دراجة في الشارع.
- **Photo of a motorcycle on rocky ground (143552829), 2B with P3 and P4:** the example, word for word.
- **"Street" (شارع) on 2B:** 12 captions with P3 and 12 with P4, against 5 with P2.
  A human caption also mentions a street for only 3 (P3) and 4 (P4) of those photos.
- **On 4B** this is much weaker: "street" appears in 4 captions with P3 and P4, against 2 with P2, with no exact copies.

### 3.6 Remaining weaknesses of 4B

These are what LoRA fine-tuning (Approach C) could improve. Examples are from P2:

| Problem | Example | Comment |
|---|---|---|
| Grammar (gender) | مرأة ترتدي زيًا أحمر يقف على شارع. | Should be امرأة and تقف |
| Grammar (case) | كلبين يركضان في عشبة خضراء. | Should be كلبان |
| Wrong detail | طفلة خضراء تمشي على الرصيف. | Her clothes are green, not the girl |
| Strange wording | كلب أسود يجري على الشاطئ بجانب ورق البحر. | "Sea paper" |

Its best CIDEr (0.628, P4) is about 60% of the human score (1.019).

## 4. Limits to mention in the report

- 100 photos is a small sample, and they are the first 100 by name, not a random sample.
- P4 was written after seeing the 2B results on these same photos. The final choice should use other dev photos.
- The bootstrap keeps CIDEr's word weights fixed, so its ranges are approximate.
- CIDEr depends on the set of photos scored. Do not compare these values with the test-set human score (1.133).
- BLEU and CIDEr reward similar wording, and BERTScore can miss wrong details such as colours. A manual check is still needed.
- Early 2B trial runs used a few test photos with P1, only to check that the code worked. They were not used for any decision.

## 5. Next steps

1. Compare P2, P3 and P4 on 4B with the other 900 dev photos, and choose the final prompt.
2. Rate about 30 photos by hand, without knowing which prompt wrote each caption.
3. Run the chosen prompt once on the 1,000 test photos.
4. Approach A: also choose its English prompt on dev, so the comparison with B is fair.
5. Approach C: check that LoRA training of 4B fits in GPU memory before the full runs.

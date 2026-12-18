# Data description

Notes for the "research question and data" part of the report. Numbers were counted from `data/processed/captions.csv`
unless a source is given.

## 1. The four parts we use

| Part | What it is | Who wrote it | Size | Where we got it | Licence / terms |
|---|---|---|---|---|---|
| Flickr8k images | 8,091 everyday photos from Flickr (people, dogs, sports) | Flickr users | 2.2 GB of JPEGs | The common mirror `jbrownlee/Datasets` (`Flickr8k_Dataset.zip`, `Flickr8k_text.zip`), first released by Hodosh et al. (2013) | Research use only. The photos stay under their owners' copyright and Flickr's terms; the dataset was handed out for research through a request form. We do not redistribute them (they are git-ignored). |
| English Flickr8k captions | 5 English captions per photo, plus the official 6,000 / 1,000 / 1,000 split files | Crowd workers, in English | 40,460 captions | Same zip (`Flickr8k.token.txt`, `Flickr_8k.*Images.txt`) | Same as above; cite Hodosh et al. (2013). |
| Arabic Flickr8k ("MT") | 3 Arabic captions per photo | Machine translation of the English captions (Google Translate), partly corrected by people (ElJundi et al., 2020) | 24,273 captions | GitHub `ObeidaElJundi/Arabic-Image-Captioning`, file `Flickr8k.arabic.full.txt` | **No licence file in the repository** (checked with the GitHub API on 2026-12-18). Treat as research use with citation; ask the authors before redistributing. |
| Flickr8k-Rev ("Rev") | 5 Arabic captions per photo | Revised and validated by native Arabic speakers, starting from translations of the English captions (Alsayed et al., 2023) | 40,455 captions | GitHub `AshwagAlsayed/aic-flickr8k-rev`, file `data/Flickr8k_text/flickr8k-rev.txt` | **CC0 1.0** (public domain dedication; confirmed with the GitHub API). |

How we use them:
- **Rev** is the training data for Approach C and the main set of references for scoring.
- **MT** is a second set of references, scored separately (FINDINGS 3.15). It is never mixed with Rev.
- **English** captions are used only to check the data; Approach A writes its own English caption with the model.
- **Split:** always the official Flickr8k split (6,000 train, 1,000 dev, 1,000 test; 91 photos are in no split).
  `prepare_data.py` checks that no photo is in two splits, and `train_lora.py` checks again that no dev or test photo
  is in the training set.

| Captions | Train | Dev | Test | Unused | Per photo |
|---|---|---|---|---|---|
| Rev | 30,000 | 5,000 | 5,000 | 455 | 5 (all 8,091 photos) |
| MT | 18,000 | 3,000 | 3,000 | 273 | 3 (all 8,091 photos) |

## 2. Quality check

Method: we read 25 random training captions from each Arabic set next to the English caption with the same number
(`random_state=7`), and counted a few simple signals over all captions.

| Signal (all captions) | Rev | MT |
|---|---|---|
| Average words | 6.1 | 7.4 |
| Shortest / longest (words) | 2 / 19 | 1 / 26 |
| Captions with Latin letters (English words left in) | 0 | 38 |
| Uses the word-for-word "اثنين من" ("two of") | 0.1% | 3.7% |
| Captions with diacritics (tashkeel) | 1,769 (4.4%) | 1,418 (5.8%) |
| Same caption twice for one photo | 65 | 83 |

What we saw when reading:

**Rev** reads as natural Modern Standard Arabic, short and plain.
- It often **drops detail** from the English: "A shirtless man jumps in a sunny forest" became "صبي يقفز في الغابة"
  (a boy jumps in the forest), and "A race dog numbered six is midair" became "كلب يركض في مضمار".
- Some captions **do not follow the English at all** ("رجل يعانق امرأة في متجر" for "a man with glasses is standing next
  to a woman"). This suggests the writers sometimes looked at the photo, but it can also add details no one else saw.
- A few **word and grammar slips**: "يسحب بقرتان" (should be بقرتين), "طوق أحمر" (collar) for a red headband,
  "تحت ظل الشمس" for "under a sunshade".
- No English words left in.

**MT** keeps more detail but often sounds translated.
- **Word-for-word phrasing**: "اثنين من الكلاب", "يلعب الأطفال في لعبة كرة القدم".
- **Broken meaning** where the English was idiomatic: "swim meet" became "للسباحة يجتمع", and
  "blocking another man" became "يجلبون الخصم".
- **English words left in** (38 captions), e.g. "Mohawk", "Pyranha".
- Some captions are good, fluent Arabic. The corrections by people are visible but not complete.

## 3. Caveats for the report

1. **Rev is corrected translation, not independent Arabic writing.** It started from the English captions. After
   normalization, 18% of Rev captions on dev are identical to an MT caption of the same photo, and 33% are at least
   80% similar. On test, 932 of the 3,000 MT captions are identical to a Rev caption. So both reference sets carry some
   translation wording, which may favour Approach A (translate). Our results show the effect is real but small for the
   ranking: A loses nothing on MT references while B and C drop, but the order of methods stays the same (FINDINGS 3.15).
2. **Style, not only content.** Rev captions are short (6.1 words). A model fine-tuned on Rev (Approach C) learns that
   length, which also helps n-gram scores against Rev. This is part of why C's lead shrinks on MT references.
3. **Cultural range.** Flickr8k photos are mostly from the US and Europe (dogs, snow, baseball). Results may not carry
   over to photos of Arab daily life. A test on ImageEval 2025 (Arabic-written captions) would check this but is out of
   scope.
4. **MT is "machine-translated" in the brief's sense**; Rev is the closest we have to human-written references. We
   report both, and never mix them.

- **Photos shown to human raters.** The human-evaluation page (FINDINGS 3.17) shows 100 test photos, resized to 640 px. Only invited raters can open it, and it is used only for this research evaluation. The photos are not on GitHub (`human_eval/site/img/` is git-ignored).

## 4. Citations

- M. Hodosh, P. Young, J. Hockenmaier (2013). Framing Image Description as a Ranking Task: Data, Models and Evaluation
  Metrics. JAIR 47, 853-899.
- O. ElJundi, M. Dhaybi, K. Mokadam, H. Hajj, D. Asmar (2020). Resources and End-to-End Neural Network Models for Arabic
  Image Captioning. VISAPP. https://www.scitepress.org/Papers/2020/88812/88812.pdf
- A. Alsayed et al. (2023). Flickr8k-Rev, Journal of King Saud University - Computer and Information Sciences.
  https://www.sciencedirect.com/science/article/pii/S131915782300304X

Check the author lists and titles against the papers before the final report (they were taken from search results).

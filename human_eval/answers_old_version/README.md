# Human answers collected on the OLD rating page

These raters saw Approach A captions from the **previous translator (OPUS-MT)**
(`results/eval_sample/`, key in `results/eval_sample/key.csv`).
Never mix them with answers from the new page (`results/eval_sample_v2/`, TranslateGemma captions):
the raters picked the best of three captions, so changing A can change every answer.

- `rater_2026-12-30.csv`: one rater, all 100 photos, no rater code. The three questions got the same answer on 99 of 100 photos.
- `summary.csv`: made with `human_eval/analyze.py`. One rater only, so no agreement score is possible.

**Not used in the results** (decided 2026-12-30): only answers from the current page count (`human_eval/answers/`). Kept as a record.

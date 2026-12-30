# Human answers from the current rating page

One question per photo ("What is the best caption for this photo?"), Approach A captions by TranslateGemma 12B
(`results/eval_sample_v2/`). Do not mix with `human_eval/answers_old_version/` (OPUS-MT captions).

- `rater_M_2026-12-30.csv`: all 100 photos. Rater M is the project author, who did not see the methods but knows the project.
- `summary.csv`, `summary_agreement.csv`: made with `human_eval/analyze.py`. Rater M only.
- `rater_R2_2026-12-30.csv`: all 100 photos, sent as a text file (no code typed on the page). R2 had also rated the old page.
- `summary_2raters.csv`, `summary_2raters_agreement.csv`: both raters together.

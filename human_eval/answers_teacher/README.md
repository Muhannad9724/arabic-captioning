# Answers for the second rating page (FINDINGS.md 3.22)

100 test photos that were not in the first evaluation. Three captions per photo in random order, method hidden:
A (TranslateGemma 12B), C100 (LoRA, 100% of data) and Cteacher (LoRA trained on captions by Gemma 4 31B).
One question: which caption is the best? Key: `results/eval_sample_v3_teacher/key.csv`.

- `rater_M_2026-12-31.csv`: the project author. `rater_R2_2026-12-31.csv`: the same second person as in the first evaluation.
  R2 left the code field empty; the code was added when the file was saved. Nothing else was changed.
- `summary_*.csv`: made with `human_eval/analyze.py` (commands in the main README, step 7).

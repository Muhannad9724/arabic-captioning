# LoRA rank ablation: summary (2026-12-18)

## What ran
- Ranks 8, 32 and 64 trained on the 25% setup (1,500 train photos), each with a 20-step smoke test first.
  Rank 16 is the existing 25% run, reused. Only the rank changed; alpha = 2 x rank as before.
- Every saved version (epochs 1-3) of each new rank captioned the 1,000 **dev** photos. No test photos were used.
- Scored with every metric of the main table: BLEU-1 to 4, ROUGE-L, CIDEr, BERTScore, average words, non-Arabic count,
  and the paired bootstrap. (The main table has no other metric, such as an AI judge or machine-translated references.)
- Started 05:34 UTC in tmux session `ablation`, finished 09:43 UTC (3 x 72 min training + 30 min captions + scoring).

## Results (best version per rank, dev)

| Rank (alpha) | Trainable | CIDEr | BLEU-4 | BERTScore | Peak GPU | Time | Adapter |
|---|---|---|---|---|---|---|---|
| 8 (16) | 5.9 M | 1.181 | 0.326 | 0.839 | 19.8 GB | 72 min | checkpoints/lora25_r8/epoch3 |
| 16 (32) | 11.8 M | 1.222 | 0.343 | 0.843 | 19.7 GB | 72 min | checkpoints/lora25/epoch3 |
| 32 (64) | 23.6 M | 1.211 | 0.338 | 0.842 | 19.9 GB | 72 min | checkpoints/lora25_r32/epoch2 |
| 64 (128) | 47.2 M | 1.214 | 0.333 | 0.843 | 20.3 GB | 73 min | checkpoints/lora25_r64/epoch2 |

**No difference between ranks is statistically clear** (all six 95% ranges include 0). Rank 16 is highest; rank 16 vs 8
is borderline (+0.041 CIDEr, range -0.002 to +0.081). Larger ranks fit the training data better (lower loss) but not the
dev photos, and ranks 32 and 64 peak at epoch 2. Full table and plain-language interpretation: FINDINGS.md section 3.14.

## Decisions I made
- Rank 16 reused from the existing run, not retrained.
- Kept the best-dev-CIDEr version for each rank, the same rule as the main runs.
- Added `--max-steps` to `train_lora.py` for the smoke tests (no effect on full runs) and logged the trainable-parameter count.
- After you asked for rank 64, I restarted the whole run so ranks 8, 32 and 64 ran in one pass. The first rank-8 attempt
  (stopped at update 275, nothing saved) is in `checkpoints/aborted/`, not deleted.
- Did not run `sudo shutdown`, as you asked; the machine stopped itself when idle and was restarted at 12:12 UTC.

## Problems
- None in the runs: all smoke tests passed, no memory errors. My progress alerts stopped each time this chat restarted,
  but the tmux run was not affected.

## Files
- Results: `results/ablation_rank.csv`, `results/ablation_rank_all_versions.csv`, `results/ablation_rank_significance.csv`,
  `results/ablation_rank_run.log`, `results/dev1000_C25_r{8,32,64}_e{1,2,3}.csv`
- Code: `scripts/run_rank_ablation.sh`, `scripts/ablation_score.py`, `train_lora.py`
- Detailed logs (not on GitHub): `checkpoints/logs/ablation/`

## Backup
`~/backup_for_laptop.tar.gz` was rebuilt (415 MB, 83 files): the best adapters of the 25%, 50% and 100% runs and of
ranks 8, 32 and 64, their `training.json`, `results/`, EXPERIMENTS.md and FINDINGS.md.
SHA-256 starts `2BEAA4BB`, ends `6FC697C744`. (This backup section was added after the archive was built.)
Copy it from PowerShell on your laptop:
`scp dl-project:~/backup_for_laptop.tar.gz "$HOME\Downloads\backup_for_laptop.tar.gz"`
then check with `Get-FileHash "$HOME\Downloads\backup_for_laptop.tar.gz"`.

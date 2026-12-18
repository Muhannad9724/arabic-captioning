#!/bin/bash
# LoRA rank ablation on the 25% setup (DEV split only).
# Only the rank changes (alpha = 2 x rank, as in the existing rank-16 run); every other setting is the default
# used by the existing 25% run. Rank 16 is that existing run and is reused, not retrained.
# Final set: rank 8, 16, 32 and 64.
# Steps: smoke test for each new rank -> full training -> dev captions -> scoring -> results/ablation_rank.csv.
# Finished steps are skipped if the script is started again. Nothing existing is overwritten.
set -uo pipefail
cd "$(dirname "$0")/.."
LOGDIR=checkpoints/logs/ablation
RUNLOG=results/ablation_rank_run.log
mkdir -p $LOGDIR
log() { echo "$(date '+%F %T') $*" | tee -a $RUNLOG; }
fail() { log "ERROR: $*"; log "STOPPED"; exit 1; }
NEW_RANKS="8 32 64"

[ -f checkpoints/lora25/training.json ] || fail "the existing rank-16 run (checkpoints/lora25) is missing"
log "START rank ablation, new ranks: $NEW_RANKS (rank 16 = existing checkpoints/lora25)"

# 1. Smoke tests: 20 updates on the real 25% data, for every new rank, before any long run.
for r in $NEW_RANKS; do
    out=checkpoints/smoke_r$r
    [ -f $out/training.json ] && { log "smoke test rank $r: already done"; continue; }
    [ -e $out ] && fail "$out exists from an unfinished smoke test; look at it, then move it away"
    log "smoke test rank $r"
    python train_lora.py --percent 25 --rank $r --max-steps 20 --out $out > $LOGDIR/smoke_r$r.log 2>&1 \
        || { tail -20 $LOGDIR/smoke_r$r.log >> $RUNLOG; fail "smoke test for rank $r failed (see above and $LOGDIR/smoke_r$r.log)"; }
    grep -E "trainable params|Smoke test|Done\." $LOGDIR/smoke_r$r.log | tee -a $RUNLOG
done

# 2. Full training: same command as the existing 25% run, only --rank differs.
for r in $NEW_RANKS; do
    out=checkpoints/lora25_r$r
    [ -f $out/training.json ] && { log "training rank $r: already done"; continue; }
    [ -e $out ] && fail "$out exists from an unfinished run; look at it, then move it away"
    log "training rank $r"
    python train_lora.py --percent 25 --rank $r --epochs 3 --out $out > $LOGDIR/train_r$r.log 2>&1 \
        || { tail -20 $LOGDIR/train_r$r.log >> $RUNLOG; fail "training rank $r failed"; }
    grep -E "trainable params|Epoch .* done|Done\." $LOGDIR/train_r$r.log | tee -a $RUNLOG
done

# 3. Dev captions for every saved version, same prompt and decoding as the main runs.
for r in $NEW_RANKS; do
    for e in 1 2 3; do
        out=results/dev1000_C25_r${r}_e$e.csv
        if [ -f $out ] && [ $(wc -l < $out) -eq 1001 ]; then log "dev captions rank $r epoch $e: already done"; continue; fi
        log "dev captions rank $r epoch $e"
        python caption_batch.py --prompt P4 --adapter checkpoints/lora25_r$r/epoch$e --split dev --out $out \
            > $LOGDIR/dev_r${r}_e$e.log 2>&1 || fail "dev captions rank $r epoch $e failed"
    done
done

# 4. Score all ranks (8, 16, 32, 64) with every metric of the main table.
log "scoring"
python scripts/ablation_score.py > $LOGDIR/score.log 2>&1 || { tail -20 $LOGDIR/score.log >> $RUNLOG; fail "scoring failed"; }
grep -vE "^\{|Warning|pynvml|LOAD REPORT|UNEXPECTED|^Key|^---|^Notes|Loading weights" $LOGDIR/score.log | tee -a $RUNLOG
log "ALL DONE"

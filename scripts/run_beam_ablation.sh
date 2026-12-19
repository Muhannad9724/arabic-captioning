#!/bin/bash
# Decoding ablation: greedy (all other runs) against beam search with 3 and 5 beams. DEV split only, no training.
# Only the decoding changes: prompt P4, default image size, at most 60 new tokens, batch 8.
# Two models: B (Qwen3-VL-4B, no adapter) and C 25% (checkpoints/lora25/epoch3).
# Greedy rows are the existing files (dev1000_P4_4B.csv, dev1000_C25_e3.csv), reused.
# Finished steps are skipped if the script is started again. Nothing existing is overwritten.
set -uo pipefail
cd "$(dirname "$0")/.."
LOGDIR=checkpoints/logs/beam; RUNLOG=results/ablation_beam_run.log; mkdir -p $LOGDIR
log() { echo "$(date '+%F %T') $*" | tee -a $RUNLOG; }
fail() { log "ERROR: $*"; log "STOPPED"; exit 1; }
ADAPTER=checkpoints/lora25/epoch3
[ -d $ADAPTER ] || fail "$ADAPTER is missing"
log "START beam-search ablation"

# 0. Check: without --num-beams, the edited caption_batch.py gives exactly the saved (greedy) captions.
chk=$LOGDIR/check_default_dev16.csv; rm -f $chk
python caption_batch.py --prompt P4 --split dev --limit 16 --out $chk > $LOGDIR/check.log 2>&1 || fail "check run failed"
python - <<EOF || fail "default captions changed: stop and look"
import pandas as pd
a = pd.read_csv("$chk"); b = pd.read_csv("results/dev1000_P4_4B.csv").head(16)
assert list(a.image) == list(b.image) and list(a.caption) == list(b.caption), "different captions"
print("check passed: 16/16 captions identical to the saved B dev captions")
EOF
log "check passed: default (greedy) behaviour unchanged"

run() {  # name beams
    name=$1; beams=$2
    out=results/dev1000_beam_${name}.csv
    if [ -f $out ] && [ $(wc -l < $out) -eq 1001 ]; then log "$name: already done"; return; fi
    extra=""; [[ $name == C25_* ]] && extra="--adapter $ADAPTER"
    log "$name: start (--num-beams $beams $extra)"
    python caption_batch.py --prompt P4 --split dev $extra --num-beams $beams --out $out > $LOGDIR/$name.log 2>&1 \
        || { tail -20 $LOGDIR/$name.log >> $RUNLOG; fail "$name failed"; }
    log "$name: done, $(grep -o 'Batches: 100%[^]]*]' $LOGDIR/$name.log | tail -1)"
}
for m in B C25; do
    run ${m}_b3 3
    run ${m}_b5 5
done
log "ALL DONE"

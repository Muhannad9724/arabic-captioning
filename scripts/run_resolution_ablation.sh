#!/bin/bash
# Image-resolution ablation (DEV split only, no training).
# Only the image size given to the model changes; prompt P4, greedy decoding, batch 8 as everywhere.
# Two models: B (Qwen3-VL-4B, no adapter) and C 25% (checkpoints/lora25/epoch3, trained at the default size).
# Sizes (a 500x375 Flickr8k photo becomes this many image tokens):
#   low   --max-pixels 50176    ->  48 tokens
#   mid   --max-pixels 100352   ->  88 tokens
#   default (no flag)           -> 192 tokens  (existing files, reused: dev1000_P4_4B.csv, dev1000_C25_e3.csv)
#   high  --min-pixels 750000   -> 768 tokens  (photo enlarged 2x per side: more tokens, no new detail)
# Finished steps are skipped if the script is started again. Nothing existing is overwritten.
set -uo pipefail
cd "$(dirname "$0")/.."
LOGDIR=checkpoints/logs/resolution; RUNLOG=results/ablation_resolution_run.log; mkdir -p $LOGDIR
log() { echo "$(date '+%F %T') $*" | tee -a $RUNLOG; }
fail() { log "ERROR: $*"; log "STOPPED"; exit 1; }
ADAPTER=checkpoints/lora25/epoch3
[ -d $ADAPTER ] || fail "$ADAPTER is missing"
log "START resolution ablation"

# 0. Check: without the new flags, the edited caption_batch.py gives exactly the saved captions.
chk=$LOGDIR/check_default_dev16.csv; rm -f $chk
python caption_batch.py --prompt P4 --split dev --limit 16 --out $chk > $LOGDIR/check.log 2>&1 || fail "check run failed"
python - <<EOF || fail "default captions changed: stop and look"
import pandas as pd
a = pd.read_csv("$chk"); b = pd.read_csv("results/dev1000_P4_4B.csv").head(16)
assert list(a.image) == list(b.image) and list(a.caption) == list(b.caption), "different captions"
print("check passed: 16/16 captions identical to the saved B dev captions")
EOF
log "check passed: default behaviour unchanged"

run() {  # name flags... ; model chosen by name prefix
    name=$1; shift
    out=results/dev1000_res_${name}.csv
    if [ -f $out ] && [ $(wc -l < $out) -eq 1001 ]; then log "$name: already done"; return; fi
    extra=""; [[ $name == C25_* ]] && extra="--adapter $ADAPTER"
    log "$name: start ($* $extra)"
    python caption_batch.py --prompt P4 --split dev $extra "$@" --out $out > $LOGDIR/$name.log 2>&1 \
        || { tail -20 $LOGDIR/$name.log >> $RUNLOG; fail "$name failed"; }
    log "$name: done, $(grep -o 'Batches: 100%[^]]*]' $LOGDIR/$name.log | tail -1)"
}
for m in B C25; do
    run ${m}_low  --max-pixels 50176
    run ${m}_mid  --max-pixels 100352
    run ${m}_high --min-pixels 750000
done
log "ALL DONE"

#!/bin/bash
# Approach B with a second multilingual model: AIN-7B (MBZUAI, Arabic-focused, based on Qwen2-VL-7B), no training.
# 1. smoke test on 4 dev photos  2. choose the prompt on the first 100 dev photos (P1, P2, P4; highest CIDEr wins)
# 3. chosen prompt on all 1,000 dev photos  4. chosen prompt once on the 1,000 test photos.
# Same decoding as Approach B with Qwen: greedy, at most 60 new tokens, batch size 8.
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=MBZUAI/AIN
LOGDIR=checkpoints/logs/ain; RUNLOG=results/ain_run.log; mkdir -p $LOGDIR
log() { echo "$(date '+%F %T') $*" | tee -a $RUNLOG; }
fail() { log "ERROR: $*"; exit 1; }
cap() {  # prompt split out extra...
    python caption_batch.py --model $MODEL --prompt "$1" --split "$2" --out "$3" "${@:4}" > $LOGDIR/$(basename "$3" .csv).log 2>&1 \
        || { tail -20 $LOGDIR/$(basename "$3" .csv).log >> $RUNLOG; fail "captioning $3 failed"; }
}
log "START AIN-7B"
smoke=checkpoints/logs/ain/smoke_dev4.csv; rm -f $smoke
cap P4 dev $smoke --limit 4; cat $smoke | tee -a $RUNLOG
for p in P1 P2 P4; do
    out=results/dev100_${p}_AIN.csv
    [ -f $out ] && [ $(wc -l < $out) -eq 101 ] || { log "dev100 $p"; cap $p dev $out --limit 100; }
    python evaluate.py --pred $out --ref rev --split dev --limit 100 | tee -a $RUNLOG
done
best=$(for p in P1 P2 P4; do echo "$p $(python evaluate.py --pred results/dev100_${p}_AIN.csv --ref rev --split dev --limit 100 | awk '/CIDEr/{print $2}')"; done | sort -k2 -gr | head -1 | cut -d' ' -f1)
log "chosen prompt for AIN (highest CIDEr on the first 100 dev photos): $best"
out=results/dev1000_${best}_AIN.csv
[ -f $out ] && [ $(wc -l < $out) -eq 1001 ] || { log "dev1000 $best"; cap $best dev $out; }
python evaluate.py --pred $out --ref rev --split dev | tee -a $RUNLOG
out=results/test_B_${best}_AIN.csv
[ -f $out ] && [ $(wc -l < $out) -eq 1001 ] || { log "test $best"; cap $best test $out; }
python evaluate.py --pred $out --ref rev --split test | tee -a $RUNLOG
log "ALL DONE"

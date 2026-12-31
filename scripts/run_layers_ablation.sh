#!/bin/bash
# LoRA layers ablation on the 25% setup (DEV split only): attention + MLP layers instead of attention only.
# Only the layers change; every other setting is the default used by the existing 25% run (rank 16, reused, not retrained).
# Finished steps are skipped if the script is started again. Nothing existing is overwritten.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH=/opt/pytorch/bin:$PATH
LOGDIR=checkpoints/logs/ablation_layers
RUNLOG=results/ablation_layers_run.log
NAME=lora25_attn_mlp
mkdir -p $LOGDIR
log() { echo "$(date '+%F %T') $*" | tee -a $RUNLOG; }
fail() { log "ERROR: $*"; log "STOPPED"; exit 1; }
nvidia-smi > /dev/null 2>&1 || fail "no GPU found"
[ -f checkpoints/lora25/training.json ] || fail "the existing attention-only run (checkpoints/lora25) is missing"

# 1. Smoke test: 20 updates, to check memory and loss before the long run.
if [ ! -f checkpoints/smoke_attn_mlp/training.json ]; then
    [ -e checkpoints/smoke_attn_mlp ] && fail "checkpoints/smoke_attn_mlp is unfinished; look at it, then move it away"
    log "smoke test"
    python train_lora.py --percent 25 --layers attention+mlp --max-steps 20 --out checkpoints/smoke_attn_mlp > $LOGDIR/smoke.log 2>&1 \
        || { tail -20 $LOGDIR/smoke.log >> $RUNLOG; fail "smoke test failed"; }
    grep -E "trainable params|Smoke test|Done\." $LOGDIR/smoke.log | tee -a $RUNLOG
fi
# 2. Full training.
if [ ! -f checkpoints/$NAME/training.json ]; then
    [ -e checkpoints/$NAME ] && fail "checkpoints/$NAME is unfinished; look at it, then move it away"
    log "training"
    python train_lora.py --percent 25 --layers attention+mlp --epochs 3 --out checkpoints/$NAME > $LOGDIR/train.log 2>&1 \
        || { tail -20 $LOGDIR/train.log >> $RUNLOG; fail "training failed"; }
    grep -E "trainable params|Epoch .* done|Done\." $LOGDIR/train.log | tee -a $RUNLOG
fi
# 3. Dev captions and scores for each saved version.
for e in 1 2 3; do
    out=results/dev1000_C25_attn_mlp_e$e.csv
    if [ ! -f $out ] || [ $(wc -l < $out) -ne 1001 ]; then
        log "dev captions epoch $e"
        python caption_batch.py --prompt P4 --adapter checkpoints/$NAME/epoch$e --split dev --out $out > $LOGDIR/dev_e$e.log 2>&1 \
            || fail "dev captions epoch $e failed"
    fi
    python evaluate.py --pred $out --ref rev --split dev | tee -a $RUNLOG
done
log "ALL DONE"

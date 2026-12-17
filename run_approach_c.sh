#!/bin/bash
# Approach C: train on 25%, 50% and 100% of the train photos, then caption and score
# the 1,000 DEV photos with each saved version. Test photos are not used here.
# Finished steps are skipped if the script is started again.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p checkpoints/logs
for pct in 25 50 100; do
    dir=checkpoints/lora$pct
    if [ ! -f $dir/training.json ]; then
        echo "$(date '+%F %T') training on $pct%"
        python train_lora.py --percent $pct --epochs 3 --out $dir > checkpoints/logs/train$pct.log 2>&1
    fi
    for epoch in 1 2 3; do
        out=results/dev1000_C${pct}_e$epoch.csv
        echo "$(date '+%F %T') dev captions: $pct%, epoch $epoch"
        python caption_batch.py --prompt P4 --adapter $dir/epoch$epoch --split dev --out $out \
            > checkpoints/logs/dev${pct}_e$epoch.log 2>&1
        python evaluate.py --pred $out --ref rev --split dev
    done
    echo "$(date '+%F %T') FINISHED $pct%"
done
echo "ALL DONE"

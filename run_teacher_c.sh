#!/bin/bash
# Two new Approach C models (FINDINGS.md 3.22), each trained on ONE caption for each of the 6,000 train photos:
#   teacher = captions written by Gemma 4 31B;  longest = the longest of the 5 Rev captions (the control)
# Then caption and score the 1,000 DEV photos with each saved version. Test photos are not used here.
# Finished steps are skipped if the script is started again.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/opt/pytorch/bin:$PATH
mkdir -p checkpoints/logs
declare -A file=([teacher]=results/teacher_gemma4_31b_prompt2_train.csv [longest]=results/longest_rev_train.csv)
for name in longest teacher; do
    dir=checkpoints/lora_$name
    if [ ! -f $dir/training.json ]; then
        echo "$(date '+%F %T') training: $name"
        python train_lora.py --captions ${file[$name]} --epochs 3 --out $dir > checkpoints/logs/train_$name.log 2>&1
    fi
done
for name in longest teacher; do
    for epoch in 1 2 3; do
        out=results/dev1000_C${name}_e$epoch.csv
        echo "$(date '+%F %T') dev captions: $name, epoch $epoch"
        python caption_batch.py --prompt P4 --adapter checkpoints/lora_$name/epoch$epoch --split dev --out $out > checkpoints/logs/dev_${name}_e$epoch.log 2>&1
        python evaluate.py --pred $out --ref rev --split dev
    done
done
echo "ALL DONE"

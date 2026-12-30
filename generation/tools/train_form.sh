set -eu
out="$1"
test ! -e "$out"
mkdir -p "$out"
python -m bach.distill --inputs runs/songbook/inputs --teachers runs/long-scores-a runs/long-scores-b --out "$out/long-form"
python -m bach.counterpoint --inputs runs/songbook/inputs --teachers runs/long-scores-a runs/long-scores-b \
    --split "$out/long-form/index.json" --out "$out/long-pairs" --studies 0
python -m bach.open_data --data runs/counterpoint runs/zh-pairs "$out/long-pairs" --out "$out/sections"
python -m bach.train --data "$out/sections" --init runs/multilingual/epoch_03.pt --out "$out/model" \
    --epochs 4 --budget 5120 --lr 0.000032 --warmup 52 --report 50 --validate 180 --checkpoint-every 4

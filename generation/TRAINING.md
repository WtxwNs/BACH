# Training the BACH score generator

[BACH home](../README.md) · [中文入门](../README.zh-CN.md) · [Choose a checkpoint](README.md#checkpoints) · [Hugging Face](https://huggingface.co/WtxwNs/BACH)

[Prepare training data](#prepare-training-data) · [English and Mandarin lyrics](#english-and-mandarin-lyrics) · [Additional Mandarin songs](#additional-mandarin-songs) · [Long songs](#long-songs) · [Train and export](#train-and-export)

The [generation guide](README.md) explains how to use the released checkpoints directly. To train a new model, start in `BACH/generation` with Python 3.12, CUDA PyTorch 2.8 and `aria2c` available. The batch sizes below are for an A800 with 80 GB of memory. Use a fresh output directory for each step.

The measure decoder has 32 layers, 24 attention heads and a hidden size of 1,536. A three-layer character decoder with a hidden size of 384 produces the two streams within a patch. It predicts each accompaniment character and conditions the corresponding vocal character on it. Patches contain up to 16 characters per stream. Empty patches keep the two parts together when a measure requires more characters on one staff.

## Prepare training data

The symbolic pretraining set contains 98,304 automatically constructed studies and 512 validation examples. The subsequent steps use generated lyrics and candidate scores. Qwen3 writes the lyrics and YuE2 supplies ABC candidates. The filters check meter, chords, section order and completeness. Each distillation directory contains an `index.json` recording the resulting split.

```bash
python -m pip install -e . -r requirements.in
source env.sh
python tools/fetch_weights.py --repos Qwen/Qwen3-4B-Instruct-2507 m-a-p/YuE2-3B
python -m nltk.downloader -d models/nltk_data cmudict averaged_perceptron_tagger
python -m bach.data --out runs/studies
```

### English and Mandarin lyrics

```bash
python -m bach.lyrics --language mixed --start 96 --count 2112 --out runs/words-b
python -m bach.teacher --inputs runs/words-b --out runs/teacher-a --count 352 --batch 32 --limit 2060
python -m bach.teacher --inputs runs/words-b --out runs/teacher-b --start 352 --batch 64 --limit 2688
python -m bach.distill --inputs runs/words-b --teachers runs/teacher-a runs/teacher-b --out runs/conditioned
python -m bach.counterpoint --out runs/counterpoint
```

### Additional Mandarin songs

The second lyric pass reuses the saved text and extracts additional tagged stanzas. The exclusion list prevents repeated teacher sampling for inputs that already have scores.

```bash
python -m bach.lyrics --language Mandarin --start 4000 --count 1536 --out runs/words-zh
python -m bach.lyrics --responses runs/words-zh/samples.jsonl --expand-chinese --out runs/expanded-zh
python -m bach.teacher --inputs runs/words-zh --out runs/teacher-zh --batch 96 --limit 2500
python -m bach.teacher --inputs runs/expanded-zh --exclude runs/words-zh --out runs/additional-zh --batch 112 --limit 2624
python -m bach.distill --inputs runs/expanded-zh --teachers runs/teacher-zh runs/additional-zh --out runs/zh-scores
python -m bach.counterpoint --inputs runs/expanded-zh --teachers runs/teacher-zh runs/additional-zh --split runs/zh-scores/index.json --studies 0 --out runs/zh-pairs
```

### Long songs

```bash
python -m bach.songbook --out runs/songbook
python -m bach.teacher --inputs runs/songbook/inputs --out runs/long-scores-a --count 216 --batch 72 --limit 3736 --temperature .73
python -m bach.teacher --inputs runs/songbook/inputs --out runs/long-scores-b --start 216 --batch 97 --limit 3736 --temperature .73
```

## Train and export

The five stages cover symbolic pretraining, conditioning on lyrics, paired parts, additional Mandarin supervision and section endings. The paired stage starts at epoch 8 of lyric conditioning. The final [training script](tools/train_form.sh) filters long songs, constructs paired examples and removes the remaining-length feature so the model learns when to close a section.

```bash
python -m bach.train --data runs/studies --out runs/pretrain --epochs 2 --budget 4352 --lr .00024 --warmup 180 --report 50 --validate 600
python -m bach.train --data runs/conditioned --extra runs/studies --extra-count 192 --init runs/pretrain/epoch_02.pt --out runs/lyrics_fit --epochs 12 --budget 4096 --lr .000035 --warmup 30 --report 25 --validate 100 --checkpoint-every 4
python -m bach.train --data runs/counterpoint --init runs/lyrics_fit/epoch_08.pt --out runs/duet --epochs 4 --budget 4352 --lr .000038 --warmup 40 --report 50 --validate 135 --checkpoint-every 2
python -m bach.train --data runs/zh-pairs --extra runs/counterpoint --extra-count 1700 --init runs/duet/epoch_04.pt --out runs/multilingual --epochs 3 --budget 4352 --lr .000021 --warmup 36 --report 50 --validate 150 --checkpoint-every 3
bash tools/train_form.sh runs/phrases
python tools/export_bach.py --runs runs --out runs/export
```

In the released run, the three filters retained 681, 1,093 and 286 scores respectively. The last stage used 5,756 training and 206 validation sequences over 755 optimization steps. Sampling, hardware and dependency versions can affect regenerated data and results. The training data here come from this reproduction and differ from the corpus used for the paper.

The exporter reloads each file and compares its architecture, keys, dtypes and tensor values with the training checkpoint. It writes a new manifest alongside the weights. To generate a score with your new final model, pass `--checkpoint runs/export/model.safetensors --open-form` to `python -m bach.generate`. The [published manifest](checkpoints.json) records file sizes, checksums and training steps for the [six released checkpoints](https://huggingface.co/WtxwNs/BACH/tree/main).

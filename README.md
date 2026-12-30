<p align="right"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>

<h1 align="center">BACH</h1>
<p align="center"><strong>Bar-level AI Composing Helper</strong> · ICASSP 2026</p>
<p align="center">
  Turn Mandarin or English lyrics into a vocal melody and accompaniment.<br>
  Edit a single bar, export MIDI, or hear the score performed.
</p>
<p align="center">
  <a href="https://colab.research.google.com/github/WtxwNs/BACH/blob/main/generation/quickstart.ipynb"><img alt="Open the CPU notebook in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="https://huggingface.co/WtxwNs/BACH"><img alt="Hugging Face model · 958M parameters" src="https://img.shields.io/badge/Hugging%20Face-958M-ffcc4d?logo=huggingface&amp;logoColor=ffcc4d&amp;labelColor=253243"></a>
  <a href="https://arxiv.org/abs/2508.01394"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-2508.01394-b43b4b?logo=arxiv&amp;logoColor=white&amp;labelColor=253243"></a>
  <a href="https://github.com/WtxwNs/BACH/releases/tag/score-v1.0"><img alt="Release with 41 songs and scores" src="https://img.shields.io/badge/Release-41%20songs-16776d?logo=github&amp;logoColor=white&amp;labelColor=253243"></a>
</p>
<p align="center">
  <a href="#listen">Listen</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="generation/README.md#studio-vocals">Vocals</a> ·
  <a href="#edit-a-bar">Edit a bar</a> ·
  <a href="generation/TRAINING.md">Training</a> ·
  <a href="#citation">Citation</a>
</p>

## Listen

**Start at the chorus of 楼顶的海.** At 0:48, the first chorus opens with “我们在楼顶看海”. Compare [the studio mix](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/rooftop/studio.mp3#t=48) and [the YuE2 take](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/rooftop/yue2.mp3#t=48) while following [bars 21–32](generation/examples/rooftop/score.abc#L32-L44).

| Song and lyrics | Full recordings | Editable score |
| :--- | :--- | :--- |
| [楼顶的海](generation/examples/rooftop/lyrics.txt) · Folk | [▶ Studio](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/rooftop/studio.mp3) · [▶ YuE2](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/rooftop/yue2.mp3) | [ABC](generation/examples/rooftop/score.abc) · [MIDI](https://raw.githubusercontent.com/WtxwNs/BACH/score-v1.0/generation/examples/rooftop/score.mid) |
| [Keep the Change](generation/examples/market/lyrics.txt) · Funk | [▶ Studio](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/market/studio.mp3) · [▶ YuE2](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/market/yue2.mp3) | [ABC](generation/examples/market/score.abc) · [MIDI](https://raw.githubusercontent.com/WtxwNs/BACH/score-v1.0/generation/examples/market/score.mid) |
| [借我一把吉他](generation/examples/win_fast/lyrics.txt) · Rock | [▶ Studio](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/win_fast/studio.mp3) | [ABC](generation/examples/win_fast/score.abc) · [MIDI](https://raw.githubusercontent.com/WtxwNs/BACH/score-v1.0/generation/examples/win_fast/score.mid) |

**Studio** pairs a SoulX-Singer vocal with a FluidSynth arrangement. **YuE2** performs the same ABC score as an ensemble.

[**Download all 41 songs and scores**](https://github.com/WtxwNs/BACH/releases/download/score-v1.0/BACH-songs.zip) · 343 MB ZIP with lyrics, ABC, MIDI and 39 alternate YuE2 performances.

## Quick start

**In your browser** · [Open the CPU notebook](https://colab.research.google.com/github/WtxwNs/BACH/blob/main/generation/quickstart.ipynb) to change four lines of lyrics, preview the melody and download the score. The [same notebook](generation/quickstart.ipynb) runs locally in Jupyter.

**On your computer** · The commands below assume Python 3.12 and CUDA PyTorch 2.8 on a BF16-capable NVIDIA GPU. For a fresh environment, follow the [Linux setup](generation/README.md#setup), [Windows setup](generation/README.md#windows) or [CPU instructions](generation/README.md#cpu).

```bash
git clone https://github.com/WtxwNs/BACH.git
cd BACH/generation
python -m pip install -e . "huggingface-hub==0.36.2"
python tools/fetch_bach.py
python -m bach.generate --song songs/rooftop.json --out runs/first --open-form --fast --score-only
```

The downloader verifies the [1.92 GB composer](https://huggingface.co/WtxwNs/BACH/resolve/main/model.safetensors). This is the only checkpoint needed for the score. Open **`runs/first/song/score.mid`** in a sequencer or edit **`score.abc`** in a text editor. Choose a new `--out` directory for each run.

| I want to… | Start here |
| :--- | :--- |
| Compose from my own lyrics | [Song format](generation/README.md#your-own-lyrics) · [English template](generation/songs/two_stops.json) · [Mandarin template](generation/songs/rooftop.json) |
| Hear the score I just made | [Add a singer and backing](generation/README.md#studio-vocals) · [Record with YuE2](generation/README.md#yue2-performance) |
| Start from a one-line idea | [Write lyrics with Qwen3 and render a song](generation/README.md#prompt-to-song) |
| Choose or train a model | [Six checkpoints](generation/README.md#checkpoints) · [Training recipe](generation/TRAINING.md) · [Run times](generation/README.md#examples) |

## Edit a bar

Try this after installing the package in `BACH/generation`. The [example edit](generation/edits/rooftop.json) gives the instrumental melody a one-bar rest at the start of the chorus. It works on the [bundled score](generation/examples/rooftop/) without downloading weights.

```bash
python -m bach.edit --source examples/rooftop --changes edits/rooftop.json --out runs/bar21
```

Open `runs/bar21/score.mid` and compare it with the original. [Bar 21](generation/examples/rooftop/alignment.json#L324-L345) still carries the syllables “我 / 们 / 在”. The file `runs/bar21/edit.json` records which measures changed and whether the vocal notes and chords stayed the same. [Learn to edit ABC and reuse a recorded vocal](generation/README.md#edit-a-score).

## How BACH works

<p align="center">
  <a href="fig/tokenpair.pdf"><img src="tokenpair.png" width="82%" alt="BACH groups vocal and accompaniment tokens into paired patches within each bar."></a>
</p>

| Part of the method | Implementation |
| :--- | :--- |
| **Bar-level patches** | [Split the two ABC parts](generation/bach/patches.py) into paired fragments of up to 16 characters each. |
| **Dual-NTP** | [Predict the two streams](generation/bach/model.py) with the accompaniment character conditioning the vocal prediction. |
| **Chain-of-Score** | [Track sections and choose endings](generation/bach/form.py) as the lyrics progress. Repeated sections can reuse earlier music. |

The [958M weights](https://huggingface.co/WtxwNs/BACH) were trained for this reproduction. The paper used a different corpus and VOCALOID. See the [architecture figure](fig/model.pdf), [training data recipe](generation/TRAINING.md#prepare-training-data) and [renderer credits](generation/README.md#credits).

## Citation

[*Via Score to Performance: Efficient Human-Controllable Long Song Generation with Bar-Level Symbolic Notation*](https://arxiv.org/abs/2508.01394) · [IEEE ICASSP 2026](https://doi.org/10.1109/ICASSP55912.2026.11463956)

<details>
<summary>Copy BibTeX</summary>

```bibtex
@INPROCEEDINGS{11463956,
  author={Wang, Tongxi and Yu, Yang and Wang, Qing and Qian, Junlang},
  booktitle={ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  title={Via Score to Performance: Efficient Human-Controllable Long Song Generation with Bar-Level Symbolic Notation},
  year={2026},
  pages={4856-4860},
  doi={10.1109/ICASSP55912.2026.11463956}
}
```

</details>

[Generation guide](generation/README.md) · [Source code](generation/bach/) · [Troubleshooting](generation/README.md#troubleshooting) · [Report an issue](https://github.com/WtxwNs/BACH/issues) · [Earlier codec tools](code/README.md) · [Original example](example.mp3)

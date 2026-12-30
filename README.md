
<div align="right">
  <details>
    <summary >🌐 Language</summary>
    <div>
      <div align="center">
        <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=en">English</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=zh-CN">简体中文</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=zh-TW">繁體中文</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=ja">日本語</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=ko">한국어</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=hi">हिन्दी</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=th">ไทย</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=fr">Français</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=de">Deutsch</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=es">Español</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=it">Italiano</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=ru">Русский</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=pt">Português</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=nl">Nederlands</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=pl">Polski</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=ar">العربية</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=fa">فارسی</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=tr">Türkçe</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=vi">Tiếng Việt</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=id">Bahasa Indonesia</a>
        | <a href="https://openaitx.github.io/view.html?user=WtxwNs&project=BACH&lang=as">অসমীয়া</a>
      </div>
    </div>
  </details>

</div>

<p align="center">
  <img src="https://raw.githubusercontent.com/WtxwNs/BACH/main/tokenpair.png" width="85%"/>
  <br><br>
  <i>Watch how BACH turns raw tokens into structured music—step by step.</i>
</p>

# BACH: Bar-level AI Composing Helper  

<p align="center">
  <a href="https://arxiv.org/abs/2508.01394">
    <img src="https://img.shields.io/badge/arXiv-2508.01394-b31b1b.svg" alt="arXiv"/>
  </a>
  <img src="https://img.shields.io/github/repo-size/WtxwNs/BACH" alt="Repo Size"/>
  <img src="https://img.shields.io/github/stars/WtxwNs/BACH?style=social" alt="Stars"/>
</p>

> *Via Score to Performance: Efficient Human-Controllable Long Song Generation with Bar-Level Symbolic Notation*
>
> ICASSP 2026 · [Paper](https://arxiv.org/abs/2508.01394) · [DOI](https://doi.org/10.1109/ICASSP55912.2026.11463956)

---

## Compose and perform a song

[Generation guide](generation/README.md) · [Model weights](https://huggingface.co/WtxwNs/BACH) · [Source](generation/bach) · [Download 41 songs and scores](https://github.com/WtxwNs/BACH/releases/download/score-v1.0/BACH-songs.zip)

BACH turns sectioned lyrics into a vocal melody and an instrumental part, one measure at a time. Edit the ABC score, export MIDI or render the parts separately. The [generation directory](generation/) contains a working reproduction of the method with newly trained 958M-parameter checkpoints.

| Song | Separate tracks mixed | YuE2 performance | Editable score |
| --- | --- | --- | --- |
| 楼顶的海 | [Listen](generation/examples/rooftop/studio.mp3) | [Listen](generation/examples/rooftop/yue2.mp3) | [ABC](generation/examples/rooftop/score.abc) · [MIDI](generation/examples/rooftop/score.mid) |
| Keep the Change | [Listen](generation/examples/market/studio.mp3) | [Listen](generation/examples/market/yue2.mp3) | [ABC](generation/examples/market/score.abc) · [MIDI](generation/examples/market/score.mid) |
| 借我一把吉他 | [Listen](generation/examples/win_fast/studio.mp3) | — | [ABC](generation/examples/win_fast/score.abc) · [MIDI](generation/examples/win_fast/score.mid) |

The vocal synthesizer for the separate-track examples is SoulX-Singer. FluidSynth plays the arranged MIDI accompaniment. For the alternate performances, YuE2 receives the same completed ABC. The audio samples and run times in this release come from these newly trained checkpoints. The original paper used its own training corpus and VOCALOID.

---

## Repository
| Path | Description |
|------|-------------|
| [generation/](generation/) | Lyrics, training, score generation, rendering and editing |
| [generation/examples/](generation/examples/) | Complete songs, MIDI, ABC, timestamps and decoding records |
| [code/](code/) | Earlier codec-based utilities |
| [example.mp3](example.mp3) | Original example song |
| [fig/](fig/) | Architecture figures |

---

## Score model


| Component | Key idea |
|-----------|----------|
| **Dual-NTP** | Predict `{vocal_patch, accomp_patch}` jointly every step |
| **Chain-of-Score** | Section tags `[START:Chorus] ... [END:Chorus]` for long coherence |
| **Bar-stream patch** | 16-char non-overlapping patches per bar |

---

## Earlier codec utilities

The tools under `code/` have separate dependencies and tests. To generate songs with the score model, follow the [generation guide](generation/README.md).

```bash
git clone https://github.com/WtxwNs/BACH.git
cd BACH

# Inspect the available inference options without loading a model.
python code/inference/infer.py --help

# Run dependency-free helper regression tests.
python -m unittest discover -s tests -v
```

The helper/CLI/shell tests use the standard library. Installing NumPy
also enables array-based stage-two and pitch-chunk regression tests;
those tests are skipped when NumPy is unavailable.

The earlier inference utilities use `code/requirements.txt` and require
separate `xcodec_mini_infer` modules and codec assets. Their fine-tuning
scripts depend on external `scripts/train_lora.py` and `core/tokenizer`
components.

Use only trusted model assets. Inference accepts the supported
`SoundStream` generator and loads tensor checkpoints with PyTorch's
restricted weights-only loader. Legacy pickled model objects are not
loaded automatically.

The pitch evaluator accepts explicit paths instead of machine-specific
directories; inspect its options with
`python code/evals/pitch_range/main.py --help`. Actual pitch extraction
still needs librosa, RMVPE, and its model checkpoint.

## 📎 Citation

```bibtex
@INPROCEEDINGS{11463956,
  author={Wang, Tongxi and Yu, Yang and Wang, Qing and Qian, Junlang},
  booktitle={ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)}, 
  title={Via Score to Performance: Efficient Human-Controllable Long Song Generation with Bar-Level Symbolic Notation}, 
  year={2026},
  volume={},
  number={},
  pages={4856-4860},
  doi={10.1109/ICASSP55912.2026.11463956}
}
```

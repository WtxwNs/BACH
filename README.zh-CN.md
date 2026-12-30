<p align="right"><a href="README.md">English</a> · <strong>简体中文</strong></p>

<h1 align="center">BACH</h1>
<p align="center"><strong>Bar-level AI Composing Helper</strong> · ICASSP 2026</p>
<p align="center">
  输入中文或英文歌词，逐小节写出人声旋律和器乐声部。<br>
  可以单独改写一个小节、导出 MIDI，也可以让歌手按谱演唱。
</p>
<p align="center">
  <a href="https://colab.research.google.com/github/WtxwNs/BACH/blob/main/generation/quickstart.ipynb"><img alt="在 Colab 打开 CPU 示例" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="https://huggingface.co/WtxwNs/BACH"><img alt="Hugging Face 主模型，9.58 亿参数" src="https://img.shields.io/badge/Hugging%20Face-958M-ffcc4d?logo=huggingface&amp;logoColor=ffcc4d&amp;labelColor=253243"></a>
  <a href="https://arxiv.org/abs/2508.01394"><img alt="arXiv 论文" src="https://img.shields.io/badge/arXiv-2508.01394-b43b4b?logo=arxiv&amp;logoColor=white&amp;labelColor=253243"></a>
  <a href="https://github.com/WtxwNs/BACH/releases/tag/score-v1.0"><img alt="下载 41 首歌曲及乐谱" src="https://img.shields.io/badge/Release-41%20songs-16776d?logo=github&amp;logoColor=white&amp;labelColor=253243"></a>
</p>
<p align="center">
  <a href="#试听">试听</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#按谱演唱">按谱演唱</a> ·
  <a href="#改写一个小节">改写一个小节</a> ·
  <a href="generation/TRAINING.md">训练方法</a> ·
  <a href="#论文引用">论文引用</a>
</p>

## 试听

**从《楼顶的海》的副歌听起。** 第 48 秒，歌手唱出“我们在楼顶看海”。打开[第 21 至 32 小节的乐谱](generation/examples/rooftop/score.abc#L32-L44)，听听[分轨合成版](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/rooftop/studio.mp3#t=48)和 [YuE2 演唱版](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/rooftop/yue2.mp3#t=48)如何处理同一句歌词。

| 歌名与歌词 | 完整录音 | 可编辑乐谱 |
| :--- | :--- | :--- |
| [楼顶的海](generation/examples/rooftop/lyrics.txt) · 民谣 | [▶ 分轨合成](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/rooftop/studio.mp3) · [▶ YuE2](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/rooftop/yue2.mp3) | [ABC](generation/examples/rooftop/score.abc) · [MIDI](https://raw.githubusercontent.com/WtxwNs/BACH/score-v1.0/generation/examples/rooftop/score.mid) |
| [Keep the Change](generation/examples/market/lyrics.txt) · 放克 | [▶ 分轨合成](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/market/studio.mp3) · [▶ YuE2](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/market/yue2.mp3) | [ABC](generation/examples/market/score.abc) · [MIDI](https://raw.githubusercontent.com/WtxwNs/BACH/score-v1.0/generation/examples/market/score.mid) |
| [借我一把吉他](generation/examples/win_fast/lyrics.txt) · 摇滚 | [▶ 分轨合成](https://cdn.jsdelivr.net/gh/WtxwNs/BACH@score-v1.0/generation/examples/win_fast/studio.mp3) | [ABC](generation/examples/win_fast/score.abc) · [MIDI](https://raw.githubusercontent.com/WtxwNs/BACH/score-v1.0/generation/examples/win_fast/score.mid) |

分轨合成版由 SoulX-Singer 合成人声，FluidSynth 演奏 MIDI 伴奏。YuE2 根据同一份 ABC 乐谱生成完整录音。

[**下载全部 41 首歌曲和乐谱**](https://github.com/WtxwNs/BACH/releases/download/score-v1.0/BACH-songs.zip) · 压缩包约 343 MB，包含歌词、ABC、MIDI 和 39 首作品的 YuE2 演唱版。

## 快速开始

**在浏览器里试用**　打开 [Colab 笔记本](https://colab.research.google.com/github/WtxwNs/BACH/blob/main/generation/quickstart.ipynb)，选择 CPU 环境，按顺序执行各个单元。第三步可以改写四行歌词，第四步可以试听旋律并下载乐谱。[本地 Jupyter](generation/quickstart.ipynb) 也可以运行同一份笔记本。

**在本机生成整首乐谱**　以下命令需要 Python 3.12、CUDA 版 PyTorch 2.8 和支持 BF16 的 NVIDIA 显卡。首次安装请查看 [Linux 环境设置](generation/README.md#setup)、[Windows 环境设置](generation/README.md#windows)或 [CPU 使用说明](generation/README.md#cpu)。

```bash
git clone https://github.com/WtxwNs/BACH.git
cd BACH/generation
python -m pip install -e . "huggingface-hub==0.36.2"
python tools/fetch_bach.py
python -m bach.generate --song songs/rooftop.json --out runs/first --open-form --fast --score-only
```

生成乐谱只需下载 [1.92 GB 主模型](https://huggingface.co/WtxwNs/BACH/resolve/main/model.safetensors)。程序会校验文件的 SHA-256。打开 **`runs/first/song/score.mid`** 试听编曲，用文本编辑器打开同一目录的 **`score.abc`** 修改音符。每次生成请指定新的 `--out` 目录。

<details>
<summary>使用 CPU 作曲，或者通过浏览器下载权重</summary>

已经安装 CPU 版 PyTorch 的用户可以执行上面的前四行命令，最后一行使用下面的参数。

```bash
python -m bach.generate --song songs/rooftop.json --out runs/first --open-form --score-only --device cpu --candidates 8 --guidance 1
```

可以用浏览器下载 [model.safetensors](https://huggingface.co/WtxwNs/BACH/resolve/main/model.safetensors)，保存到 `BACH/generation/models/BACH/model.safetensors`。在 `BACH/generation` 执行 `python tools/fetch_bach.py` 校验文件。安装了 `aria2c` 的用户也可以执行 `python tools/fetch_bach.py --direct` 分段下载并断点续传。

</details>

## 按谱演唱

完成[音频环境安装](generation/README.md#audio-setup)后，在 Linux 的 `BACH/generation` 目录执行以下命令。它们沿用刚才写出的乐谱，分别生成伴奏和人声，再合成歌曲。

```bash
python -m bach.midi runs/first/song
python -m bach.studio runs/first/song --voice runs/voices/lantern
```

成品位于 `runs/first/song/studio/listen.mp3`。同一目录还保留了原始人声 `dry.flac` 和立体声混音 `mix.flac`。

| 想做什么 | 从这里开始 |
| :--- | :--- |
| 使用自己的歌词 | [中文模板](generation/songs/rooftop.json) · [英文模板](generation/songs/two_stops.json) · [歌词格式](generation/README.md#your-own-lyrics) |
| 根据一句话写歌 | [使用 Qwen3 作词并生成演唱](generation/README.md#prompt-to-song) |
| 用同一份谱生成另一种演唱 | [使用 YuE2 录制](generation/README.md#yue2-performance) |
| 在 Windows 上运行 | [环境设置和 PowerShell 命令](generation/README.md#windows) |
| 选择模型或重新训练 | [六份权重的用途](generation/README.md#checkpoints) · [训练步骤](generation/TRAINING.md) · [实测耗时](generation/README.md#examples) |

## 改写一个小节

安装 Python 依赖后，可以直接编辑[仓库内的《楼顶的海》](generation/examples/rooftop/)，无需下载权重。[这份修改文件](generation/edits/rooftop.json)让器乐旋律在副歌开头休止一个小节。请在 `BACH/generation` 执行以下命令。

```bash
python -m bach.edit --source examples/rooftop --changes edits/rooftop.json --out runs/bar21
```

打开 `runs/bar21/score.mid` 听第 21 小节。[“我、们、在”三个字](generation/examples/rooftop/alignment.json#L324-L345)仍在原来的位置。查看 `runs/bar21/edit.json` 可以确认改动范围，以及人声音符和和弦是否保持原样。[编辑 ABC 并复用已有的人声录音](generation/README.md#edit-a-score)。

## 模型原理

<p align="center">
  <a href="fig/tokenpair.pdf"><img src="tokenpair.png" width="82%" alt="BACH 在每个小节内将人声和伴奏的 ABC 字符片段配对。"></a>
</p>

| 论文方法 | 代码实现 |
| :--- | :--- |
| **小节内分片** | [将两个声部的 ABC 字符分组](generation/bach/patches.py)，每个片段最多包含 16 个字符。 |
| **Dual-NTP** | [联合预测两个声部](generation/bach/model.py)，以当前的伴奏字符为条件预测人声字符。 |
| **Chain-of-Score** | [记录段落位置并判断何时收束](generation/bach/form.py)，再次出现的相同段落可以沿用前面的音乐。 |

公开的 [9.58 亿参数模型](https://huggingface.co/WtxwNs/BACH)来自本次复现训练。论文实验使用了另一套语料和 VOCALOID。可查阅[模型结构图](fig/model.pdf)、[训练数据制备方法](generation/TRAINING.md#prepare-training-data)和[演唱工具说明](generation/README.md#credits)。

## 论文引用

[*Via Score to Performance: Efficient Human-Controllable Long Song Generation with Bar-Level Symbolic Notation*](https://arxiv.org/abs/2508.01394) · [IEEE ICASSP 2026](https://doi.org/10.1109/ICASSP55912.2026.11463956) · [复制 BibTeX](README.md#citation)

[生成指南](generation/README.md) · [源代码](generation/bach/) · [常见问题](generation/README.md#troubleshooting) · [提交问题](https://github.com/WtxwNs/BACH/issues) · [早期编解码工具](code/README.md) · [原始音频示例](example.mp3)

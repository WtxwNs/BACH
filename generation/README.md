# Compose, edit and perform a song

[BACH home](../README.md) · [中文入门](../README.zh-CN.md) · [Listen](../README.md#listen) · [CPU notebook](quickstart.ipynb) · [Hugging Face](https://huggingface.co/WtxwNs/BACH) · [Training](TRAINING.md)

| Start with | What to do | What you get |
| :--- | :--- | :--- |
| Four lines of lyrics | [Open Colab](https://colab.research.google.com/github/WtxwNs/BACH/blob/main/generation/quickstart.ipynb) | A chorus, two MIDI previews and a ZIP |
| Your own song | [Install](#setup) and [fill in a template](#your-own-lyrics) | Vocal and instrumental parts in ABC and MIDI |
| A generated score | [Add studio vocals](#studio-vocals) or [record with YuE2](#yue2-performance) | A sung performance of the same music |
| A short idea | [Start from a prompt](#prompt-to-song) | Lyrics, score and a studio mix |
| The example on GitHub | [Edit bar 21](#edit-a-score) | A new MIDI file with one measure changed |

[Windows](#windows) · [Output files](#outputs) · [Checkpoint guide](#checkpoints) · [Example timings](#examples) · [Troubleshooting](#troubleshooting)

## Setup

Use Python 3.12. Start in the directory where you want to keep the repository. On Linux, create an environment with the commands below. For PowerShell, use the [Windows instructions](#windows).

```bash
git clone https://github.com/WtxwNs/BACH.git
cd BACH/generation
python3.12 -m venv .venv
source .venv/bin/activate
```

Run the remaining commands from **`BACH/generation`**. Choose the PyTorch build for your machine. Both paths install the composer and verify the [1.92 GB checkpoint](https://huggingface.co/WtxwNs/BACH/resolve/main/model.safetensors) against the [SHA-256 manifest](checkpoints.json).

### CUDA

Use a BF16-capable NVIDIA GPU. This example uses the [PyTorch 2.8 CUDA 12.8 wheels](https://pytorch.org/get-started/previous-versions/). If you already have a compatible PyTorch installation, start at the second line.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . "huggingface-hub==0.36.2"
python tools/fetch_bach.py
```

Continue to [Generate a score](#generate-a-score). If you followed the quick start on the homepage, your score is ready for [studio vocals](#studio-vocals).

### CPU

For a short example, try the [chorus notebook](quickstart.ipynb). To write the full song locally, run these commands in the Python environment created in [Setup](#setup).

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . "huggingface-hub==0.36.2"
python tools/fetch_bach.py
python -m bach.generate --song songs/rooftop.json --out runs/first --open-form --score-only --device cpu --candidates 8 --guidance 1
```

Open **`runs/first/song/score.mid`** in a sequencer or [edit the score](#edit-a-score). The CPU path accepts a lyrics file and writes the score. Prompt writing and vocal synthesis require CUDA.

## Generate a score

With [CUDA installed](#cuda), compose from the lyrics in [楼顶的海](songs/rooftop.json). Use a fresh `--out` directory for each composition. The main checkpoint uses `--open-form` to choose section endings.

```bash
python -m bach.generate --song songs/rooftop.json --out runs/first --open-form --fast --score-only
```

**Open `runs/first/song/score.mid`** to hear the melody and backing together. The same directory contains `score.abc` for editing and `backing.mid` for the instrumental parts. Both CPU and CUDA scores can be checked with the same command.

```bash
python -m bach.check --score-only runs/first/song
```

### Your own lyrics

Copy [the Mandarin template](songs/rooftop.json) or [the English template](songs/two_stops.json) to `songs/mine.json`. Replace the lyrics, then use `--song songs/mine.json --out runs/mine` in your generation command.

| Field | How to fill it in |
| :--- | :--- |
| `title`, `style`, `genre` | Give the song a name. Describe the voice, language and instruments in `style`. Choose a [supported genre](bach/score.py) such as `folk` or `funk`. |
| `bpm`, `tonic`, `minor` | Set a tempo from 40 to 220. Use the relative major for a minor key. For example, `"tonic": "C", "minor": true` gives A minor. |
| `sections` | Each vocal section has a `label` and a `lines` array with one string per lyric line. For an instrumental intro, interlude or outro, supply a positive `bars` count. |
| `word_phrasing` | Set to `true` to take word boundaries into account when dividing the lyrics into measures. |

The score uses 4/4 time and one chord per bar. Allow two bars per line by default, with up to eight syllables per bar. With `--open-form`, the [section decoder](bach/form.py) can choose 4, 8 or 12 bars for an instrumental section and add a two- or four-bar transition after a sung section.

Write numbers as you sing them. For English words outside the pronunciation dictionary, install the phonetic resources once.

```bash
python -m nltk.downloader -d models/nltk_data cmudict averaged_perceptron_tagger
```

## Audio setup

Use the same [CUDA environment](#cuda). On Ubuntu, install FluidSynth and its General MIDI soundfont, then the Python audio dependencies. Run `source env.sh` again when you start a new shell in this directory.

```bash
sudo apt-get install aria2 fluidsynth fluid-soundfont-gm ffmpeg libsndfile1
python -m pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.in
source env.sh
python -m nltk.downloader -d models/nltk_data cmudict averaged_perceptron_tagger
```

The examples use `/usr/share/sounds/sf2/FluidR3_GM.sf2`. Pass `--soundfont path/to/file.sf2` to the command that renders the backing to use another instrument bank. The [weight downloader](tools/fetch_weights.py) retrieves the requested audio or text models from ModelScope and checks each file.

## Studio vocals

After [audio setup](#audio-setup), render the score in `runs/first/song`. FluidSynth plays the backing. [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) sings the vocal part.

```bash
python tools/fetch_weights.py --repos Soul-AILab/SoulX-Singer
python -m bach.midi runs/first/song
python -m bach.studio runs/first/song --voice runs/voices/lantern
```

Play **`runs/first/song/studio/listen.mp3`**. In the same folder, `dry.flac` is the isolated vocal and `mix.flac` is the stereo master. The bundled [lantern](runs/voices/lantern/) and [chair](runs/voices/chair/) references come from original model-generated performances. Try `lantern` for Mandarin or `chair` for English. Use `--octave -1` to lower only the singer by an octave.

<details>
<summary>Compose and sing a new song in one command</summary>

With the studio model installed, you can go straight from a song file to a mix.

```bash
python -m bach.generate --song songs/rooftop.json --out runs/sung --open-form --fast --renderer studio --voice runs/voices/lantern
```

</details>

## Prompt to song

Complete [audio setup](#audio-setup) and download the [studio model](#studio-vocals). Add Qwen3 to write lyrics from a description. For Mandarin, use a Chinese prompt and the `lantern` voice.

```bash
python tools/fetch_weights.py --repos Qwen/Qwen3-4B-Instruct-2507
python -m bach.generate --prompt "Write an original folk song about a bicycle ride home after school" \
  --title "One More Hill" --genre folk --bpm 104 --tonic G \
  --out runs/hill --open-form --word-phrasing --fast \
  --renderer studio --voice runs/voices/chair
```

Read `runs/hill/song/lyrics.txt` and play `runs/hill/song/studio/listen.mp3`.

## YuE2 performance

After [audio setup](#audio-setup), use [YuE2](https://github.com/multimodal-art-projection/YuE) to perform the completed score. This command takes the existing **song directory** as input. It leaves the composition and any studio mix in place.

```bash
python tools/fetch_weights.py --repos m-a-p/YuE2-3B m-a-p/YuE2-Vae AI-ModelScope/whisper-large-v3-turbo
python -m bach.generate --record runs/first/song --renderer yue2
```

Play **`runs/first/song/listen.mp3`**. The pipeline uses Whisper to check the performance and torchaudio caches Demucs weights on first use. For a new song with both sets of models installed, use `--renderer both` in the [single-command example](#studio-vocals).

## Windows

Open PowerShell and create a Python 3.12 environment. Then follow the [CUDA](#cuda) or [CPU](#cpu) instructions above.

```powershell
git clone https://github.com/WtxwNs/BACH.git
Set-Location BACH/generation
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For vocals, install the PyTorch audio wheels and `requirements.in` from [Audio setup](#audio-setup). Put `aria2c.exe` and `fluidsynth.exe` on `PATH`. Save a General MIDI soundfont at `models/FluidR3/FluidR3_GM.sf2` or supply its actual path below. With the [CUDA score](#generate-a-score) in place, run these PowerShell commands.

```powershell
$env:TVM_FFI_DISABLE_TORCH_C_DLPACK = "1"
python tools/fetch_weights.py --repos Soul-AILab/SoulX-Singer
python -m nltk.downloader -d models/nltk_data cmudict averaged_perceptron_tagger
python -m bach.midi runs/first/song --soundfont models/FluidR3/FluidR3_GM.sf2
python -m bach.studio runs/first/song --voice runs/voices/lantern
```

The optional [local launcher](generate_local.py) uses offline model loading, word phrasing and the studio renderer. It expects FluidSynth in `models/FluidSynth/fluidsynth-v2.6.4-win10-x64-cpp11/bin` and the soundfont path above. Include `--open-form` to use the main checkpoint.

## Edit a score

**Try a one-bar edit.** With the Python package installed, use the [bundled score](examples/rooftop/) and [edit file](edits/rooftop.json). This exercise needs no model download.

```bash
python -m bach.edit --source examples/rooftop --changes edits/rooftop.json --out runs/bar21
```

The instrumental melody rests for bar 21. Compare `runs/bar21/score.mid` with the [original MIDI](examples/rooftop/score.mid) and inspect `runs/bar21/edit.json`. The output goes directly into `runs/bar21`.

**Keep a recorded vocal.** After [studio rendering](#studio-vocals), copy `runs/first/song/score.abc` to `my_edit.abc` and change the instrumental notes. Keep the key, meter, tempo, section labels, bar count and vocal part. Each measure needs one supported chord on the first beat of the Vocal staff.

```bash
python -m bach.edit --source runs/first/song --abc my_edit.abc --out runs/edited --reuse-studio
```

This verifies the dry vocal and renders a new backing. To change the vocal melody too, keep the syllable count in each bar and omit `--reuse-studio`. Then run `python -m bach.midi runs/edited` and `python -m bach.studio runs/edited --voice runs/voices/lantern`.

## Outputs

For `--out runs/first`, find the files below in **`runs/first/song/`**. The outer folder contains the command settings in `run.json` and timings in `timing.json`.

| File inside the song directory | Contents |
| --- | --- |
| `song.json`, `lyrics.txt` | The lyrics, form, tempo, key and style |
| `score.abc`, `score.mid`, `backing.mid` | Editable score, full arrangement and instrumental arrangement |
| `bars.json`, `alignment.json`, `chain.json` | Per-bar events, syllable positions and paired patches |
| `generation.json` | Checkpoint, decoding options, log probabilities and repeated sections |
| `studio/dry.flac`, `accompaniment.flac` | 24 kHz solo voice and stereo MIDI backing |
| `studio/mix.flac`, `studio/listen.mp3` | 48 kHz stereo master and listening copy |
| `listen.mp3`, `performance/audio.flac` | YuE2 performance in MP3 and FLAC |
| `remix/mix.flac` | Separated YuE2 vocal with a tempo-following backing |

## Checkpoints

| Checkpoint | Use | Download |
| :--- | :--- | :--- |
| **`phrases`** | Main composer with learned section endings. Use `--open-form`. | [model.safetensors](https://huggingface.co/WtxwNs/BACH/resolve/main/model.safetensors) |
| `multilingual`, `duet` | Fixed-length scores. The multilingual checkpoint adds Mandarin training. | [Stage files](https://huggingface.co/WtxwNs/BACH/tree/main/stages) |
| `lyrics`, `pretrain-02`, `pretrain-01` | Earlier training stages for studying how the model learned. | [Stage files](https://huggingface.co/WtxwNs/BACH/tree/main/stages) |

For a fixed-length Mandarin score, select the checkpoint explicitly and let the song file set the section lengths.

```bash
python tools/fetch_bach.py --stage multilingual
python -m bach.generate --song songs/rooftop.json --out runs/fixed --score-only \
  --joint-characters --predict-boundary --checkpoint models/BACH/stages/multilingual.safetensors
```

Use `python tools/fetch_bach.py --stage duet` for the other fixed-length model. See the [file sizes and hashes](checkpoints.json), [training data recipe](TRAINING.md#prepare-training-data) and [training commands](TRAINING.md#train-and-export). The released weights were trained for this reproduction. The paper used a different corpus and VOCALOID.

## Examples

| Song | Input | Bars | Studio mix | Time to studio mix | Hardware |
| --- | --- | ---: | ---: | ---: | --- |
| [楼顶的海](examples/rooftop/) | Sectioned lyrics | 92 | 220.80 s | [51.23 s](examples/rooftop/timing.json) | A800 80 GB |
| [Keep the Change](examples/market/) | English prompt | 84 | 176.85 s | [40.66 s](examples/market/timing.json) | A800 80 GB |
| [借我一把吉他](examples/win_fast/) | Mandarin prompt | 92 | 183.48 s | [57.34 s](examples/win_fast/timing.json) | RTX 5090 Laptop 24 GB |

These are individual runs. The times include model loading after the output directory is created. Extra YuE2 recordings run after the studio mix. The [published score](examples/rooftop/generation.json) and the quick start use different sampling settings, so the number of bars can vary.

[Listen to the three examples](../README.md#listen) · [Download 41 studio mixes, 39 YuE2 performances, lyrics and scores](https://github.com/WtxwNs/BACH/releases/download/score-v1.0/BACH-songs.zip)

## Troubleshooting

| Symptom | Next step |
| :--- | :--- |
| Download stalls or Hub metadata is unavailable | Install `aria2c` and run `python tools/fetch_bach.py --direct` for a resumable download. Or save [the main model](https://huggingface.co/WtxwNs/BACH/resolve/main/model.safetensors) to `models/BACH/model.safetensors` and run `python tools/fetch_bach.py` to check it. |
| Missing `stages/duet.safetensors` | Use `--open-form` with the [main checkpoint](#checkpoints). |
| `FileExistsError` | Choose a fresh `--out` for a composition or edit. For `--record`, choose a song without an existing YuE2 performance. |
| BF16 or CUDA unavailable | Use the full [CPU command](#cpu) for a score. |
| Missing `FluidR3_GM.sf2` | Check [audio setup](#audio-setup) or [Windows paths](#windows) and pass the file path with `--soundfont`. |
| A word sounds wrong | Inspect `alignment.json` against the written lyric. Weak syllables and characters with multiple pronunciations can affect timing and diction. |

For other problems, [open an issue](https://github.com/WtxwNs/BACH/issues) with your OS, Python and PyTorch versions, command and error message. Remove any private paths or credentials before posting.

## Credits

The [paper and citation](../README.md#citation) describe BACH. The external models are downloaded from their respective providers.

- [YuE2 source](third_party/yue2/) is based on revision `1116bea76032bee5668e5f097294d082fa0b84f0` with changes to ABC support and Windows attention. See the [code license](third_party/yue2/LICENSE), [model license](third_party/yue2/MODEL_LICENSE) and [third-party notices](third_party/yue2/THIRD_PARTY_NOTICES.md).
- [SoulX-Singer source](third_party/soulx/) is based on `e7cb72478bfd7fa67156db53bfc9a691cfcab314` with changes to bidirectional attention and note validation. See the [license](third_party/soulx/LICENSE).

[Back to setup](#setup) · [BACH home](../README.md)

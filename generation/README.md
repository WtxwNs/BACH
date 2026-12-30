# BACH song generation

[Listen to 楼顶的海](examples/rooftop/studio.mp3) · [Open its ABC](examples/rooftop/score.abc) · [Open its MIDI](examples/rooftop/score.mid) · [Download 41 songs and their scores](https://github.com/WtxwNs/BACH/releases/download/score-v1.0/BACH-songs.zip)

The BACH composer runs locally. Give it lyrics and a style and it produces a two-part ABC score, a multitrack MIDI file, a backing MIDI file and the position of each sung syllable. The audio pipeline uses the two parts independently. Qwen3 can write lyrics from a short prompt.

## Generate a score

Use Python 3.12. The commands below assume a CUDA-enabled PyTorch 2.8 installation. Run all commands from this directory after cloning.

```bash
git clone https://github.com/WtxwNs/BACH.git
cd BACH/generation
python -m pip install -e . "huggingface-hub>=0.36"
python tools/fetch_bach.py
python -m bach.generate --song songs/rooftop.json --out runs/roof --open-form --word-phrasing --fast --score-only
```

The download tool retrieves the final composer from [WtxwNs/BACH on Hugging Face](https://huggingface.co/WtxwNs/BACH) and checks its [SHA-256](checkpoints.json). The 1.92 GB file includes the model configuration. For CPU scoring, replace `--fast` with `--device cpu --candidates 8 --guidance 1`. The output is in `runs/roof/song/`. Choose a new `--out` directory each time.

If a proxy strips Hub metadata, install `aria2c` and run `python tools/fetch_bach.py --direct` for a resumable HTTPS download. You can also save [model.safetensors](https://huggingface.co/WtxwNs/BACH/resolve/main/model.safetensors) to `models/BACH/` in your browser and run `python tools/fetch_bach.py` to verify the local file.

## Render a complete song

For Linux with an NVIDIA GPU, install the audio dependencies in the same Python environment. The example uses the system FluidR3 GM soundfont. Other soundfonts can be selected with `--soundfont path/to/file.sf2`.

```bash
sudo apt-get install aria2 fluidsynth fluid-soundfont-gm ffmpeg libsndfile1
python -m pip install -r requirements.in
source env.sh
python tools/fetch_weights.py --repos Soul-AILab/SoulX-Singer Qwen/Qwen3-4B-Instruct-2507
python -m nltk.downloader -d models/nltk_data cmudict averaged_perceptron_tagger
python -m bach.generate --prompt "Write an original folk song about a bicycle ride home after school" --title "One More Hill" --genre folk --bpm 104 --tonic G --out runs/hill --open-form --word-phrasing --fast --renderer studio --voice runs/voices/chair
```

For Mandarin, use a Chinese prompt and the included `lantern` voice. For existing lyrics, use `--song` in place of the prompt and title. The score file specifies its own tempo, key and genre.

```bash
python -m bach.generate --song songs/rooftop.json --out runs/roof_sung --renderer studio --voice runs/voices/lantern --open-form --word-phrasing --fast
```

The `studio` renderer uses [SoulX-Singer](https://github.com/Soul-AILab/SoulX-Singer) for the isolated vocal and FluidSynth for the instrumental part. The short voice references in `runs/voices` come from original model-generated performances. The `--octave` option shifts only the singer. A value of `-1` lowers the melody by one octave.

For an optional [YuE2](https://github.com/multimodal-art-projection/YuE) recording of a completed score, install the additional models below. The Demucs weights are cached by torchaudio on first use. The two renderers can also run in the same generation command with `--renderer both`.

```bash
python tools/fetch_weights.py --repos m-a-p/YuE2-3B m-a-p/YuE2-Vae AI-ModelScope/whisper-large-v3-turbo
python -m bach.generate --record runs/roof_sung/song --renderer yue2
```

On Windows, the same `python -m bach.generate` commands work with FluidSynth on `PATH`, an explicit `--soundfont`, and CUDA PyTorch. Set `TVM_FFI_DISABLE_TORCH_C_DLPACK=1` before running the text model. The optional `generate_local.py` launcher expects FluidSynth in `models/FluidSynth/fluidsynth-v2.6.4-win10-x64-cpp11/bin` and `models/FluidR3/FluidR3_GM.sf2`. It uses offline model loading and enables fast decoding, word phrasing and the studio renderer.

## Files and edits

| File inside the song directory | Contents |
| --- | --- |
| `song.json`, `lyrics.txt` | The lyrics, form, tempo, key and style |
| `score.abc`, `score.mid`, `backing.mid` | Editable score, full arrangement and instrumental arrangement |
| `bars.json`, `alignment.json`, `chain.json` | Per-bar events, syllable positions and paired patches |
| `generation.json` | Checkpoint, decoding options, log probabilities and repeated sections |
| `studio/dry.flac`, `accompaniment.flac` | 24 kHz solo voice and stereo MIDI backing |
| `studio/mix.flac`, `studio/listen.mp3` | 48 kHz stereo master and listening copy |
| `performance/audio.flac`, `remix/mix.flac` | Optional ensemble recording and separated vocal with a tempo-following backing |

Copy `runs/roof_sung/song/score.abc` to `my_edit.abc` and change the instrumental notes. Keep the key, meter, tempo, section labels, bar count and original vocal part. Each bar needs one supported chord on its first beat in the Vocal staff. The following command reuses the dry vocal, renders the new backing and verifies the copied vocal.

```bash
python -m bach.edit --source runs/roof_sung/song --abc my_edit.abc --out runs/edited --reuse-studio
```

To change the vocal part, omit `--reuse-studio` and render the edited score with `python -m bach.midi runs/edited` followed by `python -m bach.studio runs/edited --voice runs/voices/lantern`. Preserve the number of syllables in each measure.

## Checkpoints and training

The main checkpoint predicts section endings with `--open-form`. For a fixed-length arrangement, `python tools/fetch_bach.py --stage multilingual duet` retrieves both fixed-length composers. Use `--joint-characters --predict-boundary --checkpoint models/BACH/stages/multilingual.safetensors` for Mandarin or choose `duet.safetensors`. The remaining checkpoints in the [manifest](checkpoints.json) are intermediate training snapshots.

[Training instructions](TRAINING.md) cover the model, data preparation and training stages. These are newly trained reproduction weights. The published paper's evaluation used a different corpus and VOCALOID. The examples here use the score grammar with 4/4 meter and one chord per bar. Pronunciation and timing can vary, particularly for weak syllables and polyphonic characters.

## Examples

| Song | Input | Bars | Studio mix | Time to studio mix | Hardware |
| --- | --- | ---: | ---: | ---: | --- |
| [楼顶的海](examples/rooftop/) | Sectioned lyrics | 92 | 220.80 s | [51.23 s](examples/rooftop/timing.json) | A800 80 GB |
| [Keep the Change](examples/market/) | English prompt | 84 | 176.85 s | [40.66 s](examples/market/timing.json) | A800 80 GB |
| [借我一把吉他](examples/win_fast/) | Mandarin prompt | 92 | 183.48 s | [57.34 s](examples/win_fast/timing.json) | RTX 5090 Laptop 24 GB |

These are individual runs, including model loading after the output directory is created. Extra YuE2 recordings run after the studio mix. The release archive contains 41 studio mixes, 39 alternate YuE2 performances, lyrics and scores. The examples directory includes the decoding records for the three tracks above.

## Credits

The [paper and citation](../README.md) describe the method. The adapted [YuE2 source](third_party/yue2/) is based on revision `1116bea76032bee5668e5f097294d082fa0b84f0` with changes to ABC support and Windows attention. The [SoulX-Singer source](third_party/soulx/) is based on `e7cb72478bfd7fa67156db53bfc9a691cfcab314` with changes to bidirectional attention and note validation. Upstream notices and licenses are included in those directories. The external models are downloaded from their respective providers.

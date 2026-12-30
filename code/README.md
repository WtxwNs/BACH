# Earlier codec tools

[BACH home](../README.md) · [Generate songs with BACH 958M](../generation/README.md) · [Model weights](https://huggingface.co/WtxwNs/BACH)

The codec experiments in this directory use separate dependencies and model files. Run these commands from the **repository root** to inspect the command-line options and run the helper tests.

```bash
python code/inference/infer.py --help
python -m unittest discover -s tests -v
python code/evals/pitch_range/main.py --help
```

The basic helper tests use the standard library. Installing NumPy also enables tests for array operations in the second stage and for pitch chunks.

| Task | Entry point | Additional requirements |
| :--- | :--- | :--- |
| Codec inference | [infer.py](inference/infer.py) | [Python dependencies](requirements.txt), `xcodec_mini_infer` modules and codec assets |
| Fine-tuning | [Scripts](finetune/) | External `scripts/train_lora.py` and `core/tokenizer` components |
| Pitch evaluation | [Pitch range](evals/pitch_range/main.py) | librosa, RMVPE and its checkpoint |

Use trusted model assets. The inference loader reads tensor checkpoints for the supported SoundStream generator through PyTorch's restricted weights-only loader. Keep the [score model checkpoints](../generation/README.md#checkpoints) in the generation project.

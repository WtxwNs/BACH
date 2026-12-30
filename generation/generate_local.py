import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parent
    os.chdir(root)
    work = root / ".work"
    work.mkdir(exist_ok=True)
    for name in ("TEMP", "TMP", "TMPDIR"):
        os.environ[name] = str(work)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TVM_FFI_DISABLE_TORCH_C_DLPACK"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["NUMBA_CACHE_DIR"] = str(work / "numba")
    os.environ["OMP_NUM_THREADS"] = "6"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["TORCH_HOME"] = str(root / "models/torch")
    folder = root / "models/FluidSynth/fluidsynth-v2.6.4-win10-x64-cpp11/bin"
    if "--score-only" not in sys.argv and not (folder / "fluidsynth.exe").is_file():
        raise FileNotFoundError(folder / "fluidsynth.exe")
    os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]
    from bach.generate import main as generate

    generate(["--renderer", "studio", "--predict-boundary", "--joint-characters", "--word-phrasing",
              "--soundfont", "models/FluidR3/FluidR3_GM.sf2", "--tonic", "G",
              "--temperature", "1.10", "--guidance", "1.16", *sys.argv[1:]], fast_cuda=True)


if __name__ == "__main__":
    main()

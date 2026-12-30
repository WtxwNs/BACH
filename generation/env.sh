set -eu
mkdir -p "$PWD/.work"
export PYTHONPATH="$PWD:$PWD/third_party/soulx:$PWD/third_party/yue2/src${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$PWD/.work"
export TORCH_HOME="$PWD/models/torch"
export NUMBA_CACHE_DIR="$PWD/.work/numba"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=2

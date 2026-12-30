import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]


def verify(path, item):
    if path.stat().st_size != item["bytes"]:
        raise ValueError(f"文件长度不符 {path}")
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != item["sha256"]:
        raise ValueError(f"权重校验未通过 {path}")
    print(item["stage"], path, sha, flush=True)


def main():
    manifest = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf8"))
    stages = {data["stage"]: name for name, data in manifest.items()}
    p = argparse.ArgumentParser(description="下载并校验 BACH 的 SafeTensors 权重")
    p.add_argument("--repo", default=(ROOT / "model-repo.txt").read_text(encoding="utf8").strip())
    p.add_argument("--stage", nargs="+", choices=list(stages), default=["phrases"])
    p.add_argument("--out", type=Path, default=ROOT / "models/BACH")
    args = p.parse_args()
    for stage in dict.fromkeys(args.stage):
        name = stages[stage]
        path = args.out / name
        if not path.exists():
            path = Path(hf_hub_download(repo_id=args.repo, filename=name, local_dir=args.out))
        verify(path, manifest[name])


if __name__ == "__main__":
    main()

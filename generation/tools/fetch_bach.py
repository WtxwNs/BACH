import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from huggingface_hub import hf_hub_download, hf_hub_url


ROOT = Path(__file__).resolve().parents[1]


def verify(path, item):
    if path.stat().st_size != item["bytes"]:
        raise ValueError(f"文件长度不符 {path}")
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if sha != item["sha256"]:
        raise ValueError(f"权重校验未通过 {path}")
    print(item["stage"], path, sha, flush=True)


def download_direct(repo, name, path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    subprocess.run([
        "aria2c", "--no-conf", "--continue=true", "--file-allocation=none",
        "--auto-file-renaming=false", "--summary-interval=30", "--show-console-readout=false",
        "--max-tries=6", "--retry-wait=3", "--timeout=90", "-x", "8", "-s", "8", "-k", "8M",
        "--checksum=sha-256=" + item["sha256"], "-d", str(part.parent), "-o", part.name,
        hf_hub_url(repo, name),
    ], check=True)
    part.rename(path)


def main():
    manifest = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf8"))
    stages = {data["stage"]: name for name, data in manifest.items()}
    p = argparse.ArgumentParser(description="下载并校验 BACH 的 SafeTensors 权重")
    p.add_argument("--repo", default=(ROOT / "model-repo.txt").read_text(encoding="utf8").strip())
    p.add_argument("--stage", nargs="+", choices=list(stages), default=["phrases"])
    p.add_argument("--out", type=Path, default=ROOT / "models/BACH")
    p.add_argument("--direct", action="store_true", help="使用 aria2c 从 Hugging Face 的公开地址分段下载")
    args = p.parse_args()
    for stage in dict.fromkeys(args.stage):
        name = stages[stage]
        path = args.out / name
        if not path.exists():
            if args.direct:
                download_direct(args.repo, name, path, manifest[name])
            else:
                path = Path(hf_hub_download(repo_id=args.repo, filename=name, local_dir=args.out))
        verify(path, manifest[name])


if __name__ == "__main__":
    main()

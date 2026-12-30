import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen


REPOS = ["m-a-p/YuE2-3B", "m-a-p/YuE2-Vae", "Qwen/Qwen3-4B-Instruct-2507",
         "AI-ModelScope/whisper-large-v3-turbo", "Soul-AILab/SoulX-Singer"]


def download(job):
    repo, info, target = job
    name = info["Path"]
    dst = target / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    sha = info["Sha256"]
    if not dst.exists() or dst.stat().st_size != info["Size"] or Path(f"{dst}.aria2").exists():
        url = f"https://modelscope.cn/models/{repo}/resolve/master/{name}"
        subprocess.run([
            "aria2c", "--file-allocation=none", "--continue=true", "--auto-file-renaming=false",
            "--summary-interval=15", "--show-console-readout=false", "--console-log-level=warn",
            "--max-tries=6", "--retry-wait=3", "-x", "12", "-s", "12", "-k", "8M",
            "-d", str(dst.parent), "-o", dst.name, url,
        ], check=True)
    with dst.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if dst.stat().st_size != info["Size"] or digest != sha.lower():
        raise ValueError(f"文件校验失败 {dst} {digest} {sha}")
    print(f"已校验 {dst} {digest}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repos", nargs="+", default=REPOS)
    parser.add_argument("--root", type=Path, default=Path("models"))
    args = parser.parse_args()
    jobs = []
    for repo in args.repos:
        url = f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
        with urlopen(url, timeout=30) as r:
            listing = json.load(r)["Data"]["Files"]
        target = args.root / repo.split("/")[-1]
        target.mkdir(parents=True, exist_ok=True)
        files = [f for f in listing if f["Type"] == "blob"
                 and ("/" not in f["Path"] or f["Path"].startswith("licenses/"))
                 and (f["Path"].endswith((".json", ".safetensors", ".tiktoken", ".txt", ".py"))
                      or f["Name"] in ("LICENSE", "MODEL_LICENSE", "THIRD_PARTY_NOTICES.md"))]
        if repo == "Soul-AILab/SoulX-Singer":
            entry, = [f for f in listing if f["Path"] == "model.pt"]
            if entry["Sha256"] != "447eaf41f91a6b6659d55e9ec3c9b809221724fb8592aebaec35a23751a5b500":
                raise ValueError("请核对歌声合成器的权重版本")
            files = [entry]
        elif not any(f["Name"].endswith(".safetensors") for f in files):
            raise ValueError(repo)
        (target.parent / f"{target.name}.manifest.json").write_text(
            json.dumps({"repo": repo, "files": files}, ensure_ascii=False, indent=2), encoding="utf8")
        jobs.extend((repo, f, target) for f in files)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(download, sorted(jobs, key=lambda j: -j[1]["Size"])))


if __name__ == "__main__":
    main()

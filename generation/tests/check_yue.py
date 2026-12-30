import argparse
import os
from pathlib import Path

import torch
from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.protocol import token_prefixes
from yue2.tokenization_yue2 import YuE2TextTokenizer

from bach.score import save_json
from bach.teacher import check_batch, prompt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/YuE2-3B"))
    p.add_argument("--out", type=Path, default=Path("results/yue-graph.json"))
    args = p.parse_args()
    tokenizer = YuE2TextTokenizer(args.model / "qwen.tiktoken")
    paths = [Path("songs") / name for name in ("rooftop.json", "one_more_reel.json", "postmark.json")]
    prefixes = [token_prefixes(prompt(path), tokenizer) for path in paths]
    model = YuE2ForCausalLM.from_pretrained(args.model, local_files_only=True,
                                           dtype=torch.bfloat16, low_cpu_mem_usage=True).cuda().eval()
    similarities = check_batch(model, prefixes)
    save_json(args.out, {"gpu": torch.cuda.get_device_name(), "cosine": similarities,
                         "attention": "sdpa" if os.name == "nt" else "flash",
                         "prefix_lengths": list(map(len, prefixes))})


if __name__ == "__main__":
    main()

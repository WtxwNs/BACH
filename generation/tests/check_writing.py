import argparse
from pathlib import Path

import torch

from bach.longform import instruction, load_author
from bach.score import read_json, save_json
from bach.writing_graph import WritingGraph


@torch.inference_mode()
def check(directory):
    tokenizer, model, _ = load_author(directory)
    briefs = read_json("prompts/longform.json")[:2]
    texts = [tokenizer.apply_chat_template(instruction(b), tokenize=False, add_generation_prompt=True)
             for b in briefs]
    inputs = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
    graph = WritingGraph(model, inputs, 780)
    raw = graph.first
    rows = [row[mask.bool()] for row, mask in zip(inputs.input_ids, inputs.attention_mask, strict=True)]
    if len(set(map(len, rows))) != len(rows):
        raise ValueError("需要不同长度的中英文输入")
    similarities = []
    for step in range(5):
        for i, ids in enumerate(rows):
            full = model(input_ids=ids[None], use_cache=False, logits_to_keep=1).logits[0, -1].float()
            similarity = torch.cosine_similarity(raw[i], full, dim=0).item()
            if not similarity > .999:
                raise ValueError((step, i, similarity))
            print(step, i, similarity, flush=True)
            similarities.append(similarity)
        if step < 4:
            token = raw.argmax(1, keepdim=True)
            rows = [torch.cat([ids, word]) for ids, word in zip(rows, token, strict=True)]
            raw = graph.step(token)
    return {"gpu": torch.cuda.get_device_name(), "cosine": similarities}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("results/writing-graph.json"))
    args = p.parse_args()
    save_json(args.out, check(args.models))

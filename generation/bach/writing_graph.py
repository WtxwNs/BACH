import torch
from transformers import RepetitionPenaltyLogitsProcessor, StaticCache


class WritingGraph:
    def __init__(self, model, inputs, limit):
        ids = inputs.input_ids
        if not ids.is_cuda or model.training or model.config.model_type != "qwen3":
            raise ValueError("作词加速需要在 CUDA 上使用 Qwen3 推理模型")
        self.model = model
        self.device = ids.device
        batch, length = ids.shape
        capacity = length + limit
        if capacity > model.config.max_position_embeddings:
            raise ValueError(capacity)
        self.cache = StaticCache(config=model.config, max_cache_len=capacity)
        self.steps = torch.arange(capacity, device=self.device)
        self.index = self.steps[length:length + 1].clone()
        self.token = ids[:, -1:].contiguous().clone()
        self.position = inputs.attention_mask.sum(-1, keepdim=True)
        self.padding = length - self.position
        self.remaining = limit
        # 左侧填充不参与注意力。不同长度的提示词各自使用从零开始的位置编码。
        visible = (self.steps[None, :] >= self.padding)[:, None, None, :]
        causal = self.steps[None, :] <= self.steps[:length, None]
        mask = visible & causal
        position = (self.steps[:length][None, :] - self.padding).clamp_min(0)
        self.first = self.predict(ids, position, self.steps[:length], mask)
        self.graph = None

    def predict(self, token, position, index, mask):
        result = self.model(input_ids=token, position_ids=position, cache_position=index,
                            attention_mask={"full_attention": mask}, past_key_values=self.cache,
                            use_cache=True, logits_to_keep=1)
        return result.logits[:, -1].float()

    def forward(self):
        valid = (self.steps[None, :] >= self.padding) & (self.steps[None, :] <= self.index)
        return self.predict(self.token, self.position, self.index, valid[:, None, None, :])

    def capture(self):
        # 预热只覆盖下一位置。实际采样前不会推进缓存位置。
        with torch.cuda.device(self.device):
            current = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.forward()
            current.wait_stream(stream)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.scores = self.forward()

    def step(self, token):
        if self.remaining <= 0 or token.shape != self.token.shape:
            raise ValueError((self.remaining, token.shape))
        self.token.copy_(token)
        if self.graph is None:
            self.capture()
        self.graph.replay()
        self.index.add_(1)
        self.position.add_(1)
        self.remaining -= 1
        return self.scores


@torch.inference_mode()
def decode(model, inputs, processor, tokenizer, limit=780):
    graph = WritingGraph(model, inputs, limit)
    raw = graph.first
    penalty = RepetitionPenaltyLogitsProcessor(1.04)
    batch, length = inputs.input_ids.shape
    ids = inputs.input_ids.new_full((batch, length + limit), tokenizer.pad_token_id)
    ids[:, :length] = inputs.input_ids
    done = torch.zeros(batch, device=ids.device, dtype=torch.bool)
    eos = torch.as_tensor(model.generation_config.eos_token_id, device=ids.device).view(1, -1)
    for n in range(limit):
        prefix = ids[:, :length + n]
        scores = processor(prefix, penalty(prefix, raw))
        values, order = scores.topk(35, dim=1)
        values.div_(.77)
        probs = values.softmax(dim=-1)
        values.masked_fill_(probs.cumsum(-1) - probs > .92, -torch.inf)
        selected = torch.multinomial(values.softmax(dim=-1), 1)
        token = order.gather(1, selected).masked_fill(done[:, None], tokenizer.pad_token_id)
        ids[:, length + n:length + n + 1] = token
        done |= (token == eos).any(1)
        if done.all().item() or n + 1 == limit:
            break
        raw = graph.step(token)
    return ids[:, length:length + n + 1], done.tolist()

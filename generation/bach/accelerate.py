import torch

from .compose import prepare
from .joint import decode_fragment, tables
from .patches import WIDTH


class CharacterGraph:
    def __init__(self, model, settings):
        weight = model.patch.weight
        if not settings.fast or weight.device.type != "cuda" or model.training:
            raise ValueError("字符解码加速需要处于评估状态的 CUDA 模型")
        self.settings = settings
        self.decoder = model.decoder
        self.batch = settings.candidates
        self.branches = 1 if settings.guidance == 1 else 2
        self.device = weight.device
        tables(self.device)
        self.graph = None
        self.histories = {}
        self.noise = torch.empty((WIDTH, 2, self.batch, 128), device=self.device)

    def context(self, model, trace, ctrl):
        # 仅在同一段内追加入选的片段。跨段时使用完整序列重建缓存。
        saved = self.histories.get(id(trace))
        size = len(trace.tokens)
        if saved is not None and size == saved[0] + 1 and trace.ctrl[-1] == saved[1]:
            token = torch.tensor([list(v) for v in trace.tokens[-1]], dtype=torch.long,
                                 device=self.device).view(1, 1, 2, WIDTH)
            condition = torch.tensor(ctrl, dtype=torch.long, device=self.device).view(1, 1, -1)
            cache = []
            hidden = model.encode(token, condition, past=saved[2], collect=cache)[:, 0]
        else:
            hidden, cache = prepare(model, trace, ctrl)
        self.histories[id(trace)] = size, ctrl, cache
        return hidden, cache

    def forward(self):
        return decode_fragment(self.decoder, self.settings, *self.inputs, noise=self.noise)

    def capture(self):
        # 所有输入都来自当前小节。预热、捕获和重放共用同一批采样噪声。
        with torch.cuda.device(self.device):
            current = torch.cuda.current_stream()
            warmup = torch.cuda.Stream()
            warmup.wait_stream(current)
            with torch.cuda.stream(warmup):
                for _ in range(2):
                    self.forward()
            current.wait_stream(warmup)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self.forward()

    @torch.inference_mode()
    def sample(self, h, node, needed, chord, gen):
        if len(h) != self.batch * self.branches:
            raise ValueError(h.shape)
        tensors = (h, node, needed, chord)
        self.noise.exponential_(generator=gen)
        if self.graph is None:
            self.inputs = tuple(x.contiguous().clone() for x in tensors)
            self.capture()
        else:
            for destination, source in zip(self.inputs, tensors, strict=True):
                destination.copy_(source)
        self.graph.replay()
        return self.output

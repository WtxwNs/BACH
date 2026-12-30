from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .data import NC, NT, N_AUX
from .patches import CTRL_SIZES, PITCHES, WIDTH
from .score import CHORDS


@dataclass(frozen=True)
class Config:
    dim: int = 1536
    layers: int = 32
    heads: int = 24
    inner: int = 4096
    char_dim: int = 384
    char_layers: int = 3
    char_heads: int = 6
    hashes: int = 16384
    memory: int = 4
    max_len: int = 2048


class Block(nn.Module):
    def __init__(self, dim, heads, inner, cross=False):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.in_norm = nn.RMSNorm(dim, eps=1e-5)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.cross = cross
        if cross:
            self.memory_norm = nn.RMSNorm(dim, eps=1e-5)
            self.q = nn.Linear(dim, dim, bias=False)
            self.kv = nn.Linear(dim, dim * 2, bias=False)
            self.proj = nn.Linear(dim, dim, bias=False)
        self.out_norm = nn.RMSNorm(dim, eps=1e-5)
        self.gate_up = nn.Linear(dim, inner * 2, bias=False)
        self.down = nn.Linear(inner, dim, bias=False)

    def forward(self, x, memory=None, past=None, collect=None):
        b, n, d = x.shape
        qkv = self.qkv(self.in_norm(x)).view(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        if past is not None:
            if n != 1:
                raise ValueError(n)
            k = torch.cat([past[0].expand(b, -1, -1, -1), k], dim=2)
            v = torch.cat([past[1].expand(b, -1, -1, -1), v], dim=2)
        if collect is not None:
            collect.append((k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.o(a.transpose(1, 2).reshape(b, n, d))
        if self.cross:
            q = self.q(self.memory_norm(x)).view(b, n, self.heads, self.head_dim).transpose(1, 2)
            if isinstance(memory, tuple):
                k, v = memory
            else:
                kv = self.kv(memory).view(b, -1, 2, self.heads, self.head_dim)
                k, v = kv.transpose(1, 3).unbind(2)
            a = F.scaled_dot_product_attention(q, k, v)
            x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        gate, up = self.gate_up(self.out_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class PairDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.char_dim
        self.slots = cfg.memory
        self.memory = nn.Linear(cfg.dim, d * self.slots, bias=False)
        self.vocal = nn.Embedding(257, d)
        self.accomp = nn.Embedding(257, d)
        self.pos = nn.Parameter(torch.empty(1, WIDTH, d))
        nn.init.normal_(self.pos, std=.025)
        self.blocks = nn.ModuleList(Block(d, cfg.char_heads, 8 * d // 3, cross=True)
                                    for _ in range(cfg.char_layers))
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.a_head = nn.Linear(d, 128, bias=False)
        self.current_a = nn.Embedding(128, d)
        self.v_head = nn.Sequential(nn.Linear(d, d, bias=False), nn.SiLU(), nn.Linear(d, 128, bias=False))

    def states(self, context, pairs):
        memory = self.memory(context).view(len(pairs), self.slots, -1)
        # 第 i 个字符只能看见前 i-1 对字符。当前的伴奏字符只用于条件人声概率。
        prev = F.pad(pairs[:, :, :-1], (1, 0), value=256)
        x = (self.vocal(prev[:, 0]) + self.accomp(prev[:, 1]) + self.pos).to(memory.dtype)
        x = x + memory[:, :1]
        for layer in self.blocks:
            x = layer(x, memory)
        return self.norm(x)

    def prepare_stream(self, context):
        memory = self.memory(context).view(len(context), self.slots, -1)
        keys = []
        for layer in self.blocks:
            kv = layer.kv(memory).view(len(context), self.slots, 2, layer.heads, layer.head_dim)
            keys.append(kv.transpose(1, 3).unbind(2))
        return memory[:, :1], keys

    def step(self, projected, previous, index, past):
        # 已知字符的自注意力与小节上下文的交叉注意力分别复用键和值。
        memory, keys = projected
        x = self.vocal(previous[:, 0]) + self.accomp(previous[:, 1]) + self.pos[0, index]
        x = x.unsqueeze(1).to(memory.dtype) + memory
        updated = []
        for i, block in enumerate(self.blocks):
            x = block(x, keys[i], None if past is None else past[i], updated)
        return self.norm(x)[:, 0], updated

    def forward(self, context, pairs):
        x = self.states(context, pairs)
        a = self.a_head(x)
        v = self.v_head(x + self.current_a(pairs[:, 1]).to(x.dtype))
        return v, a


def character_losses(logits, labels):
    valid = F.pad(labels[:, :-1].ne(0), (1, 0), value=True)
    loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction="none")
    return loss.view_as(labels) * valid, valid


class Bach(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.patch = nn.Linear(2 * WIDTH * 256, d, bias=False)
        self.rare = nn.Embedding(cfg.hashes, d)
        self.control = nn.Embedding(sum(CTRL_SIZES), d)
        self.position = nn.Embedding(cfg.max_len, d)
        self.register_buffer("columns", torch.tensor([0] + list(CTRL_SIZES[:-1])).cumsum(0))
        self.register_buffer("coeff", torch.tensor([pow(257 + 2 * i, i + 1, 2147483647)
                                                   for i in range(WIDTH)]))
        self.blocks = nn.ModuleList(Block(d, cfg.heads, cfg.inner) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.decoder = PairDecoder(cfg)
        self.chord = nn.Linear(d, len(CHORDS), bias=False)
        self.density = nn.Linear(d, 9, bias=False)
        self.pitches = nn.Linear(d, len(PITCHES) * 8, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=.035)
        for layer in self.blocks:
            for lin in (layer.o, layer.down):
                nn.init.normal_(lin.weight, std=1 / math.sqrt(2 * d * cfg.layers))

    def encode(self, prev, ctrl, past=None, collect=None):
        b, n = prev.shape[:2]
        offset = 0 if past is None else past[0][0].shape[2]
        if n + offset > self.cfg.max_len:
            raise ValueError(f"输入长度 {n + offset} 超出 {self.cfg.max_len}")
        onehot = F.one_hot(prev.reshape(b, n, NT), 256).flatten(2).to(self.patch.weight.dtype)
        x = self.patch(onehot)
        hashes = (prev * self.coeff).sum(-1).remainder(self.cfg.hashes)
        control = self.control(ctrl + self.columns).sum(-2) / math.sqrt(NC)
        positions = self.position.weight[offset:offset + n]
        x = x + (self.rare(hashes).sum(-2) * .35 + control + positions).to(x.dtype)
        for i, layer in enumerate(self.blocks):
            x = layer(x, past=None if past is None else past[i], collect=collect)
        return self.norm(x)

    def forward(self, batch, selected):
        tok = batch[:, :, :NT].reshape(*batch.shape[:2], 2, WIDTH)
        ctrl = batch[:, :, NT:NT + NC]
        h = self.encode(tok[:, :-1], ctrl[:, 1:]).flatten(0, 1).index_select(0, selected)
        rows = batch[:, 1:].flatten(0, 1).index_select(0, selected)
        y = rows[:, :NT].reshape(-1, 2, WIDTH)
        v, a = self.decoder(h, y)
        lv, mv = character_losses(v, y[:, 0])
        la, ma = character_losses(a, y[:, 1])
        ce_v = lv.sum() / mv.sum()
        ce_a = la.sum() / ma.sum()
        aux = rows[:, -N_AUX:] - 1
        chord = self.chord(h).float()
        pitch = self.pitches(h).view(-1, 8, len(PITCHES)).float()
        density = self.density(h).float()
        lc = F.cross_entropy(chord, aux[:, 0], ignore_index=-1)
        # 密度辅助任务的第八档包含八个及以上的音符，字符目标保留完整器乐声部。
        ld = F.cross_entropy(density, aux[:, 1].clamp_max(8), ignore_index=-1)
        lp = F.cross_entropy(pitch.flatten(0, 1), aux[:, 2:].flatten(), ignore_index=-1)
        loss = .5 * (ce_v + ce_a) + .055 * lc + .04 * lp + .015 * ld
        with torch.no_grad():
            va = ((v.argmax(-1) == y[:, 0]) & mv).sum() / mv.sum()
            aa = ((a.argmax(-1) == y[:, 1]) & ma).sum() / ma.sum()
            ca = (chord.argmax(-1) == aux[:, 0]).sum() / (aux[:, 0] >= 0).sum()
        return loss, torch.stack([loss.detach(), ce_v.detach(), ce_a.detach(), lc.detach(),
                                  lp.detach(), ld.detach(), va, aa, ca])

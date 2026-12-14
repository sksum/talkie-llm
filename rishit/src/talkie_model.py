"""Talkie with a key-value cache, batching and LoRA.

The architecture and tokenizer follow the official code (Apache-2.0):
https://github.com/talkie-lm/talkie. That version recomputes the whole prompt for every
token and cannot batch different prompts. tests/test_talkie_model.py checks that both versions
produce the same logits.
"""

import os
from pathlib import Path

import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tiktoken.load import load_tiktoken_bpe

CHECKPOINTS = {
    "talkie-1930": ("talkie-lm/talkie-1930-13b-base", "final.ckpt"),
    "talkie-web": ("talkie-lm/talkie-web-13b-base", "base.ckpt"),
}
CACHE = Path(os.environ.get("TALKIE_CACHE", Path(__file__).resolve().parent.parent / "checkpoints"))
MAX_LEN = 4096

_PATTERN = "|".join([
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
    r"""\p{N}{1,3}""", r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""", r"""\s*[\r\n]+""", r"""\s+(?!\S)""", r"""\s+""",
])


class Tokenizer:
    def __init__(self, vocab_path):
        eos = 65535
        ranks = {t: i for t, i in load_tiktoken_bpe(str(vocab_path)).items() if i < eos}
        self.enc = tiktoken.Encoding("talkie", pat_str=_PATTERN, mergeable_ranks=ranks,
                                     special_tokens={"<|endoftext|>": eos})
        self.eos_id = eos

    def encode(self, text):
        return self.enc.encode(text, disallowed_special=())

    def decode(self, ids):
        return self.enc.decode(ids)


class Gain(nn.Module):
    """A learned scale. The parameter name matches the official checkpoint."""

    def __init__(self, name, size=1):
        super().__init__()
        self.name = name
        self.register_parameter(name, nn.Parameter(torch.ones(size)))

    def forward(self, x):
        g = getattr(self, self.name).type_as(x)
        return x * (g.view(1, 1, -1, 1) if self.name == "head_g" else g)


def norm(x):
    return F.rms_norm(x, (x.shape[-1],))


def rotate(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos + x2 * sin, x2 * cos - x1 * sin], -1).type_as(x)


class Attention(nn.Module):
    def __init__(self, dim, n_head):
        super().__init__()
        self.n_head = n_head
        self.attn_query = nn.Linear(dim, dim, bias=False)
        self.attn_key = nn.Linear(dim, dim, bias=False)
        self.attn_value = nn.Linear(dim, dim, bias=False)
        self.attn_resid = nn.Linear(dim, dim, bias=False)
        self.head_gain = Gain("head_g", n_head)

    def forward(self, x, cos, sin, mask, cache, start):
        B, T, C = x.shape
        q, k, v = (f(x).view(B, T, self.n_head, -1)
                   for f in (self.attn_query, self.attn_key, self.attn_value))
        q = self.head_gain(norm(rotate(q, cos, sin))).transpose(1, 2)
        k = norm(rotate(k, cos, sin)).transpose(1, 2)
        v = v.transpose(1, 2)
        if cache is not None:
            cache[0][:, :, start:start + T] = k
            cache[1][:, :, start:start + T] = v
            k, v = cache[0][:, :, :start + T], cache[1][:, :, :start + T]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.attn_resid(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = round(8 / 3 * dim / 128) * 128
        self.mlp_gate = nn.Linear(dim, hidden, bias=False)
        self.mlp_linear = nn.Linear(dim, hidden, bias=False)
        self.mlp_resid = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.mlp_resid(F.silu(self.mlp_gate(x)) * self.mlp_linear(x))


class Block(nn.Module):
    def __init__(self, dim, n_head):
        super().__init__()
        self.attn, self.attn_gain = Attention(dim, n_head), Gain("a_g")
        self.mlp, self.mlp_gain = MLP(dim), Gain("a_g")
        self.embed_skip = Gain("a_g")

    def forward(self, e, x, *attention_args):
        x = x + self.attn_gain(self.attn(norm(x), *attention_args))
        x = x + self.mlp_gain(self.mlp(norm(x)))
        return x + self.embed_skip(e)


class Talkie(nn.Module):
    def __init__(self, vocab=65536, n_layer=40, n_head=40, dim=5120):
        super().__init__()
        self.n_head, self.head_dim = n_head, dim // n_head
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(Block(dim, n_head) for _ in range(n_layer))
        self.lm_head = nn.Parameter(torch.zeros(vocab, dim))
        self.lm_head_gain = Gain("w_g")
        self.rope = None

    def _rope(self, positions):
        if self.rope is None or self.rope[0].device != positions.device:
            freq = 1_000_000 ** (-torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
            angles = torch.outer(torch.arange(MAX_LEN, dtype=torch.float32), freq)
            # bfloat16, as in the official code
            self.rope = tuple(t.bfloat16().to(positions.device) for t in (angles.cos(), angles.sin()))
        return (t[positions].unsqueeze(2) for t in self.rope)

    def forward(self, ids, positions=None, mask=None, caches=None, start=0, last_only=False):
        if positions is None:
            positions = torch.arange(ids.shape[1], device=ids.device)[None]
        cos, sin = self._rope(positions)
        x = e = norm(self.embed(ids))
        for i, block in enumerate(self.blocks):
            x = block(e, x, cos, sin, mask, caches[i] if caches else None, start)
        if last_only:
            x = x[:, -1:]
        return F.linear(norm(x), self.lm_head_gain(self.lm_head)).float()

    @torch.no_grad()
    def generate(self, prompts, eos_id, max_new, finished=lambda new_ids: False):
        """Greedy decoding for a batch of token lists. Returns the new tokens for each."""
        device = self.lm_head.device
        B, P = len(prompts), max(map(len, prompts))
        ids = torch.full((B, P), eos_id, device=device)
        real = torch.ones(B, P + max_new, dtype=torch.bool, device=device)
        for i, p in enumerate(prompts):  # pad on the left
            ids[i, P - len(p):] = torch.tensor(p, device=device)
            real[i, :P - len(p)] = False
        positions = (real[:, :P].long().cumsum(1) - 1).clamp(min=0)
        causal = torch.ones(P, P, dtype=torch.bool, device=device).tril()
        # Padding may attend to itself; a row with nothing to attend to would give NaN.
        mask = (causal & real[:, None, :P]) | torch.eye(P, dtype=torch.bool, device=device)
        shape = (B, self.n_head, P + max_new, self.head_dim)
        caches = [tuple(torch.zeros(shape, device=device, dtype=self.lm_head.dtype) for _ in "kv")
                  for _ in self.blocks]
        out, done = [[] for _ in prompts], [False] * B
        logits = self(ids, positions, mask[:, None], caches, 0, last_only=True)
        for step in range(max_new):
            token = logits[:, -1].argmax(-1)
            for i, t in enumerate(token.tolist()):
                if not done[i]:
                    if t == eos_id:
                        done[i] = True
                    else:
                        out[i].append(t)
                        done[i] = finished(out[i])
            if all(done) or step == max_new - 1:
                break
            end = P + step + 1
            logits = self(token[:, None], positions[:, -1:] + step + 1, real[:, None, None, :end],
                          caches, end - 1)
        return out


class LoRA(nn.Module):
    """A frozen linear layer plus a trainable low-rank update."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        device = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=device))
        self.B = nn.Parameter(torch.empty(base.out_features, rank, device=device))
        self.reset()

    def reset(self):
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
            nn.init.zeros_(self.B)  # so the model starts out unchanged

    def forward(self, x):
        update = F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale
        return self.base(x) + update.to(x.dtype)


def add_lora(model, rank=16, alpha=32):
    """Freeze the model, put LoRA on every attention and MLP layer, return the LoRA layers."""
    model.requires_grad_(False)
    layers = {}
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                layers[f"{name}.{child_name}"] = lora = LoRA(child, rank, alpha)
                setattr(module, child_name, lora)
    return layers


def load_talkie(name, device="cuda"):
    """Returns (model, tokenizer). The first call downloads 53 GB and saves a 27 GB copy."""
    repo, filename = CHECKPOINTS[name]
    tokenizer = Tokenizer(hf_hub_download(repo, "vocab.txt"))
    small = CACHE / f"{name}-bf16.pt"
    if not small.exists():
        state = torch.load(hf_hub_download(repo, filename), map_location="cpu", mmap=True,
                           weights_only=True)
        state = state.get("model_state_dict", state.get("model", state))
        state = {k.replace("_orig_mod.", ""): v.to(torch.bfloat16) for k, v in state.items()}
        CACHE.mkdir(parents=True, exist_ok=True)
        torch.save(state, small.with_suffix(".tmp"))
        small.with_suffix(".tmp").rename(small)
        del state
    state = torch.load(small, map_location=device, mmap=True, weights_only=True)
    with torch.device("meta"):
        model = Talkie()
    model.load_state_dict(state, assign=True)
    return model.eval().requires_grad_(False), tokenizer

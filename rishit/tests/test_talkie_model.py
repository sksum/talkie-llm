"""Uses a tiny random talkie, so no download or GPU is needed."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from talkie_model import Talkie, add_lora
from train_lora import train


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = Talkie(vocab=64, n_layer=3, n_head=2, dim=256)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("_g"):
                p.uniform_(0.2, 1.0)
        m.lm_head.normal_()
    return m.eval()


def test_matches_official_code(model):
    official = pytest.importorskip("talkie.model", reason="official talkie package not installed")
    config = official.GPTConfig(vocab_size=64, n_layer=3, n_head=2, n_embd=256, head_dim=128)
    theirs = official.TalkieModel(config, torch.device("cpu"))
    theirs.load_state_dict(model.state_dict(), strict=True)
    ids = torch.randint(0, 64, (2, 50))
    with torch.no_grad():
        assert torch.allclose(theirs(ids), model(ids)[:, -1], atol=1e-4)


def test_cached_batched_generation_matches_plain(model):
    prompts = [torch.randint(0, 63, (n,)).tolist() for n in (3, 17, 9, 30)]
    batched = model.generate(prompts, eos_id=63, max_new=12)
    for prompt, got in zip(prompts, batched):
        ids = list(prompt)
        for _ in range(12):  # recompute everything each step, one prompt at a time
            with torch.no_grad():
                t = model(torch.tensor([ids]))[0, -1].argmax().item()
            if t == 63:
                break
            ids.append(t)
        assert got == ids[len(prompt):]


def test_lora_starts_unchanged_then_learns(model):
    ids = torch.randint(0, 64, (1, 20))
    before = model(ids)
    frozen = {n: p.clone() for n, p in model.named_parameters()}
    layers = add_lora(model, rank=4, alpha=8)
    assert len(layers) == 3 * 7
    assert torch.equal(before, model(ids))
    examples = [([1, 2, 3], [10, 11, 12, 63]), ([4, 5, 6, 7], [20, 21, 63])]
    losses = train(model, layers, examples, pad_id=63, lr=1e-2, min_steps=80)
    assert losses[-1] < 0.1 < losses[0]
    assert model.generate([p for p, _ in examples], 63, 6) == [c[:-1] for _, c in examples]
    after = {n.replace(".base", ""): p for n, p in model.named_parameters()}
    assert all(torch.equal(p, after[n]) for n, p in frozen.items())
    for layer in layers.values():
        layer.reset()
    assert torch.equal(before, model(ids))

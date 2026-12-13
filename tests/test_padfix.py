"""CPU proof that the padding bug is real and the padfix heals it.

Builds a tiny random-weight Talkie model from the real modeling code, then:
  A. UPSTREAM file: left-padded row's last-real-token logits != unpadded logits
     (demonstrates the bug at logit level).
  B. PADFIX file: with attention_mask + position_ids, they match to fp32 noise.
  C. PADFIX generate(): batched left-padded greedy == per-prompt greedy.
Run: python -m pytest tests/test_padfix.py -q  (needs torch+transformers, no GPU)
"""
import importlib.util
import pathlib
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

ROOT = pathlib.Path(__file__).resolve().parents[1]
TMP = pathlib.Path("/tmp/padfix_test")
TMP.mkdir(exist_ok=True)


def _load(name, path):
    path = pathlib.Path(path)
    text = path.read_text().replace("from .configuration_talkie", "from configuration_talkie")
    flat = path.with_name(path.stem + "_flat.py")
    flat.write_text(text)
    spec = importlib.util.spec_from_file_location(name, flat)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def files():
    up = TMP / "modeling_upstream.py"
    if not up.exists():
        import urllib.request
        urllib.request.urlretrieve(
            "https://huggingface.co/ricdomolm/talkie-1930-coder/resolve/main/modeling_talkie.py",
            up)
        urllib.request.urlretrieve(
            "https://huggingface.co/ricdomolm/talkie-1930-coder/resolve/main/configuration_talkie.py",
            TMP / "configuration_talkie.py")
    fixed = TMP / "modeling_padfix.py"
    subprocess.run([sys.executable, str(ROOT / "remote/patches/make_padfix.py"),
                    str(up), str(fixed)], check=True)
    sys.path.insert(0, str(TMP))
    return up, fixed


def _tiny(modfile):
    cfgmod = _load("configuration_talkie", TMP / "configuration_talkie.py")
    mod = _load(modfile.stem, modfile)
    cfg = cfgmod.TalkieConfig(vocab_size=512, hidden_size=64, intermediate_size=128,
                              num_hidden_layers=3, num_attention_heads=4, head_dim=16,
                              max_position_embeddings=256)
    torch.manual_seed(0)
    m = mod.TalkieForCausalLM(cfg).float().eval()
    with torch.no_grad():  # upstream inits lm_head to zeros -> logits all 0
        m.lm_head.normal_(0, 0.05)
    assert float(m.lm_head.abs().max()) > 0
    return m


def _prompts():
    g = torch.Generator().manual_seed(1)
    a = torch.randint(1, 500, (37,), generator=g).tolist()
    b = torch.randint(1, 500, (61,), generator=g).tolist()
    return a, b


def _batch(a, b):
    L = max(len(a), len(b))
    ids = torch.zeros(2, L, dtype=torch.long)
    attn = torch.zeros(2, L, dtype=torch.long)
    for i, t in enumerate((a, b)):
        ids[i, L - len(t):] = torch.tensor(t)
        attn[i, L - len(t):] = 1
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    return ids, attn, pos


def test_upstream_bug_is_real(files):
    up, _ = files
    m = _tiny(up)
    a, b = _prompts()
    ids, attn, pos = _batch(a, b)
    with torch.no_grad():
        solo = m(input_ids=torch.tensor([a])).logits[0, -1]
        # upstream prepare_inputs drops mask/positions; emulate generate():
        batched = m(input_ids=ids).logits[0, -1]
    diff = (solo - batched).abs().max().item()
    # Toy-scale distortion is small (~7e-3 here) but strictly nonzero; the
    # padfix drives it to ~0 (<1e-5). Magnitude on the trained 13B needs a
    # GPU A/B; mechanism is what this asserts.
    assert diff > 1e-4, f"expected a nonzero discrepancy, got {diff}"


def test_padfix_matches_solo_logits(files):
    _, fixed = files
    m = _tiny(fixed)
    a, b = _prompts()
    ids, attn, pos = _batch(a, b)
    with torch.no_grad():
        solo_a = m(input_ids=torch.tensor([a])).logits[0, -1]
        solo_b = m(input_ids=torch.tensor([b])).logits[0, -1]
        out = m(input_ids=ids, attention_mask=attn, position_ids=pos).logits
    diff_a = (solo_a - out[0, -1]).abs().max().item()
    diff_b = (solo_b - out[1, -1]).abs().max().item()
    assert diff_a < 1e-4, f"padded row A logits differ: {diff_a}"
    assert diff_b < 1e-4, f"row B (no padding) logits differ: {diff_b}"


def test_padfix_generate_batched_equals_solo(files):
    _, fixed = files
    m = _tiny(fixed)
    a, b = _prompts()
    ids, attn, _ = _batch(a, b)
    with torch.no_grad():
        g_solo_a = m.generate(input_ids=torch.tensor([a]), max_new_tokens=8,
                              do_sample=False, pad_token_id=0)[0, len(a):]
        g_solo_b = m.generate(input_ids=torch.tensor([b]), max_new_tokens=8,
                              do_sample=False, pad_token_id=0)[0, len(b):]
        g_batch = m.generate(input_ids=ids, attention_mask=attn, max_new_tokens=8,
                             do_sample=False, pad_token_id=0)[:, ids.shape[1]:]
    assert g_solo_a.tolist() == g_batch[0].tolist()
    assert g_solo_b.tolist() == g_batch[1].tolist()

#!/usr/bin/env python3
"""Produce modeling_talkie_padfix.py from the upstream modeling_talkie.py.

Three surgical edits, inference-path only:
  1. prepare_inputs_for_generation forwards attention_mask and builds position_ids.
  2. TalkieModel.forward builds a (B,1,S,S) boolean causal+padding mask when the
     2-D attention_mask contains zeros, and threads it to blocks as pad_mask.
  3. TalkieSelfAttention uses F.scaled_dot_product_attention with that mask
     (bypassing the hardcoded attention_mask=None) when pad_mask is given.
Everything else byte-identical. Training/FA paths untouched.
"""
import pathlib
import sys

src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/modeling_talkie.py")
dst = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else
                   pathlib.Path(__file__).parent / "modeling_talkie_padfix.py")
text = src.read_text()

# --- edit 1: prepare_inputs_for_generation ---
old1 = """    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}"""
new1 = """    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
        # PADFIX: forward the mask and derive positions so left-padded batches
        # get correct RoPE positions and padding is masked out of attention.
        out = {"input_ids": input_ids}
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids = position_ids.clamp(min=0)
            out["attention_mask"] = attention_mask
            out["position_ids"] = position_ids
        return out"""
assert text.count(old1) == 1
text = text.replace(old1, new1)

# --- edit 2: build pad_mask in TalkieModel.forward and thread it ---
old2 = """        # FlashAttention varlen path is for packed-sequence training only."""
new2 = """        # PADFIX: boolean keep-mask combining causality and key padding.
        pad_mask = None
        if (
            not self.training
            and attention_mask is not None
            and attention_mask.dim() == 2
            and bool((attention_mask == 0).any())
        ):
            keys = attention_mask[:, None, None, :].to(torch.bool)
            causal = torch.ones(
                seq_len, seq_len, dtype=torch.bool, device=device
            ).tril()[None, None]
            pad_mask = keys & causal

        # FlashAttention varlen path is for packed-sequence training only."""
assert text.count(old2) == 1
text = text.replace(old2, new2)

old2b = """                x = block(e_x, x, cos_sin, cu_seqlens, max_seqlen, **kwargs)"""
new2b = """                x = block(e_x, x, cos_sin, cu_seqlens, max_seqlen,
                          pad_mask=pad_mask, **kwargs)"""
assert text.count(old2b) == 1
text = text.replace(old2b, new2b)

# --- edit 3: use the mask in TalkieSelfAttention ---
old3 = """        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        **kwargs,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.size()"""
new3 = """        cu_seqlens: Optional[torch.Tensor] = None,
        max_seqlen: Optional[int] = None,
        pad_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.size()"""
assert text.count(old3) == 1
text = text.replace(old3, new3)

old3b = """            attn_impl = getattr(self.config, "_attn_implementation", "sdpa")"""
new3b = """            if pad_mask is not None:
                # PADFIX: explicit SDPA with causal+padding bool mask.
                y = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=pad_mask,
                    scale=self.scaling,
                )
                y = y.transpose(1, 2).contiguous().view(
                    bsz, seq_len, self.n_head * self.head_dim
                )
                return self.attn_resid(y)
            attn_impl = getattr(self.config, "_attn_implementation", "sdpa")"""
assert text.count(old3b) == 1
text = text.replace(old3b, new3b)

# DecoderLayer passes **kwargs to attn already; pad_mask rides along. But the
# checkpoint path omits kwargs -- inference-only fix, acceptable (training uses
# right-padded packed batches).
dst.write_text(text)
print("wrote", dst, len(text), "bytes")

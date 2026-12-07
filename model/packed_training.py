# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

"""Variable-length attention for training on a batch of independent robot sequences."""

import torch
from transformers.models.qwen3_vl import modeling_qwen3_vl


def configure_packed_training_kernels():
    from liger_kernel.ops.rope import LigerRopeFunction
    from liger_kernel.transformers import LigerRMSNorm, LigerSwiGLUMLP
    from liger_kernel.transformers.rope import liger_rotary_pos_emb_vision

    def text_rope(query, key, cos, sin, position_ids=None, unsqueeze_dim=1):
        return LigerRopeFunction.apply(query, key, cos, sin)

    modeling_qwen3_vl.Qwen3VLTextRMSNorm = LigerRMSNorm
    modeling_qwen3_vl.Qwen3VLTextMLP = LigerSwiGLUMLP
    modeling_qwen3_vl.apply_rotary_pos_emb = text_rope
    modeling_qwen3_vl.apply_rotary_pos_emb_vision = liger_rotary_pos_emb_vision


class PackedAttention:
    def __init__(self, valid):
        self.lengths = tuple(valid.sum(1).tolist())
        self.device = valid.device
        self.offsets = {}

    def bounds(self, lengths):
        if lengths not in self.offsets:
            counts = torch.tensor((0, *lengths), dtype=torch.int32, device=self.device)
            self.offsets[lengths] = (counts.cumsum(0, dtype=torch.int32), max(lengths))
        return self.offsets[lengths]

    def kwargs(self, q_lengths, k_lengths):
        q_offsets, q_max = self.bounds(q_lengths)
        k_offsets, k_max = self.bounds(k_lengths)
        return {
            "cu_seq_lens_q": q_offsets,
            "cu_seq_lens_k": k_offsets,
            "max_length_q": q_max,
            "max_length_k": k_max,
        }

    def attend(self, module, query, key, value, q_lengths, k_lengths, causal=False):
        kernel = modeling_qwen3_vl.ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
        output, _ = kernel(
            module,
            query,
            key,
            value,
            None,
            scaling=module.scaling,
            dropout=module.attention_dropout if module.training else 0.0,
            is_causal=causal,
            **self.kwargs(q_lengths, k_lengths),
        )
        return output

    def joint(self, module, prefix, suffix, num_state_tokens=1):
        pq, pk, pv = prefix
        sq, sk, sv = suffix
        batch = len(self.lengths)
        width = sq.shape[2] // batch
        prefix_out = self.attend(module, pq, pk, pv, self.lengths, self.lengths, causal=True)
        pk_parts, pv_parts = pk.split(self.lengths, dim=2), pv.split(self.lengths, dim=2)

        def token_slice(tensor, start, stop):
            return tensor.unflatten(2, (batch, width))[:, :, :, start:stop].flatten(2, 3)

        def interleave(prefixes, suffixes, end):
            pairs = zip(prefixes, suffixes.split(end, dim=2), strict=True)
            return torch.cat([torch.cat((prefix, suffix), dim=2) for prefix, suffix in pairs], dim=2)

        out = sq.new_zeros(batch, width, sq.shape[1], sq.shape[-1])
        for start, end in ((0, num_state_tokens), (num_state_tokens, width)):
            if start == end:
                continue
            queries = token_slice(sq, start, end)
            suffix_key = token_slice(sk, 0, end) if end < width else sk
            suffix_value = token_slice(sv, 0, end) if end < width else sv
            result = self.attend(
                module,
                queries,
                interleave(pk_parts, suffix_key, end),
                interleave(pv_parts, suffix_value, end),
                (end - start,) * batch,
                tuple(length + end for length in self.lengths),
            )
            out[:, start:end] = result.reshape(batch, end - start, sq.shape[1], sq.shape[-1])
        return prefix_out, out.flatten(0, 1).unsqueeze(0)


def expand_timesteps(value, token_count):
    batch = value.shape[0]
    sample = torch.arange(batch, device=value.device).repeat_interleave(token_count // batch)
    return value.index_select(0, sample)

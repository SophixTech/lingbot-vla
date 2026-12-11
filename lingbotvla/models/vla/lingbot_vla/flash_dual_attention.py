"""Two varlen FlashAttention calls for causal prefix + bidirectional actions."""
import torch
import torch.nn.functional as F


def prepare_dual_attention(pad_masks, prefix_state_len, use_dense=False, all_valid=None):
    """Pack valid positions once per forward; actions are known to be unpadded."""
    if use_dense:
        if all_valid is None:
            all_valid = bool(pad_masks.bool().all().item())
        if all_valid:
            return ("dense", prefix_state_len)
    batch, length = pad_masks.shape
    prefix_pad = pad_masks[:, :prefix_state_len].bool()
    full_pad = pad_masks.bool()
    prefix_indices = prefix_pad.reshape(-1).nonzero().flatten()
    full_indices = full_pad.reshape(-1).nonzero().flatten()
    prefix_cu = F.pad(prefix_pad.sum(dim=-1, dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))
    full_cu = F.pad(full_pad.sum(dim=-1, dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))
    action_len = length - prefix_state_len
    action_cu = torch.arange(batch + 1, device=pad_masks.device, dtype=torch.int32) * action_len
    return prefix_indices, full_indices, prefix_cu, full_cu, action_cu, prefix_state_len, length


def dual_flash_attention(query, key, value, metadata, attention_fn=None, dense_attention_fn=None):
    if isinstance(metadata[0], str) and metadata[0] == "dense":
        if dense_attention_fn is None:
            from flash_attn import flash_attn_func as dense_attention_fn
        split = metadata[1]
        q = query.to(torch.bfloat16)
        k = key.to(torch.bfloat16)
        v = value.to(torch.bfloat16)
        causal = dense_attention_fn(q[:, :split], k[:, :split], v[:, :split],
                                    dropout_p=0.0, causal=True)
        action = dense_attention_fn(q[:, split:], k, v, dropout_p=0.0, causal=False)
        out = torch.cat((causal, action), dim=1)
        return out.to(query.dtype).reshape(query.shape[0], query.shape[1], -1)
    if attention_fn is None:
        from flash_attn import flash_attn_varlen_func as attention_fn
    prefix_indices, full_indices, prefix_cu, full_cu, action_cu, split, length = metadata
    batch, _, heads, dim = query.shape
    kv_heads = key.shape[2]
    q = query.to(torch.bfloat16)
    k = key.to(torch.bfloat16)
    v = value.to(torch.bfloat16)
    q_prefix = q[:, :split].reshape(-1, heads, dim).index_select(0, prefix_indices)
    k_prefix = k[:, :split].reshape(-1, kv_heads, dim).index_select(0, prefix_indices)
    v_prefix = v[:, :split].reshape(-1, kv_heads, dim).index_select(0, prefix_indices)
    causal = attention_fn(q_prefix, k_prefix, v_prefix, prefix_cu, prefix_cu,
                          split, split, dropout_p=0.0, causal=True)
    prefix_output = causal.new_zeros((batch * split, heads, dim)).index_copy(0, prefix_indices, causal)
    full_k = k.reshape(-1, kv_heads, dim).index_select(0, full_indices)
    full_v = v.reshape(-1, kv_heads, dim).index_select(0, full_indices)
    action = attention_fn(q[:, split:].reshape(-1, heads, dim), full_k, full_v,
                          action_cu, full_cu, length - split, length,
                          dropout_p=0.0, causal=False)
    out = torch.cat((prefix_output.reshape(batch, split, heads, dim),
                     action.reshape(batch, length - split, heads, dim)), dim=1)
    return out.to(query.dtype).reshape(batch, length, heads * dim)

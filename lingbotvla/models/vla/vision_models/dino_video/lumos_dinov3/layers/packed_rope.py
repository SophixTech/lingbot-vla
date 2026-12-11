"""Pack frozen-teacher Q/K/V, retaining the eager FP32 rotary arithmetic."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack_rotary(QKV, SIN, COS, Q, K, V, count,
                 HEADS: tl.constexpr, DIM: tl.constexpr, SS0: tl.constexpr, SS1: tl.constexpr,
                 CS0: tl.constexpr, CS1: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    token = index // (HEADS * DIM)
    column = index % DIM
    row = token * (3 * HEADS * DIM) + ((index // DIM) % HEADS) * DIM
    partner = (column + DIM // 2) % DIM
    sine = tl.load(SIN + token * SS0 + column * SS1, mask=valid, other=0.)
    cosine = tl.load(COS + token * CS0 + column * CS1, mask=valid, other=0.)
    for i in tl.static_range(2):
        start = row + i * HEADS * DIM
        x = tl.load(QKV + start + column, mask=valid, other=0.).to(tl.float32)
        y = tl.load(QKV + start + partner, mask=valid, other=0.).to(tl.float32)
        rotated = x * cosine + tl.where(column < DIM // 2, -y, y) * sine
        # Round to nearest even explicitly, including midway values.
        bits = rotated.to(tl.uint32, bitcast=True)
        high = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        high = tl.where(rotated != rotated, 0x7fc0, high).to(tl.uint16)
        packed = high.to(tl.bfloat16, bitcast=True)
        if i == 0:
            tl.store(Q + index, packed, mask=valid)
        else:
            tl.store(K + index, packed, mask=valid)
    value = tl.load(QKV + row + 2 * HEADS * DIM + column, mask=valid, other=0.)
    tl.store(V + index, value, mask=valid)


def pack_rotary(qkv, sine, cosine):
    tokens, _, heads, dim = qkv.shape
    outputs = [qkv.new_empty((tokens, heads, dim)) for _ in range(3)]
    count = tokens * heads * dim
    _pack_rotary[(triton.cdiv(count, 256),)](
        qkv, sine, cosine, *outputs, count, heads, dim, *sine.stride(), *cosine.stride(),
        256, enable_fp_fusion=False,
    )
    return outputs

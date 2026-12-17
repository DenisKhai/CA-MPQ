"""Inference on row-major, little-endian packed weights (G128).

For single-token generation, accumulate directly from the packed matrix.
For prompt processing, unpack one projection at a time for cuBLAS. The
unpacking cost is included in both measurements. AWQ uses a scaled offset.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _weights(codes, scale, zero, idx, valid, B: tl.constexpr, AWQ: tl.constexpr):
    if B == 8:
        q = tl.load(codes + idx, valid, 0).to(tl.int32)
    elif B == 4:
        pair = tl.load(codes + idx // 2, valid, 0).to(tl.int32)
        q = (pair >> ((idx % 2) * 4)) & 15
    else:
        byte = (idx * B) // 8
        shift = (idx * B) % 8
        lo = tl.load(codes + byte, valid, 0).to(tl.int32)
        hi = tl.load(codes + byte + 1, valid & (shift + B > 8), 0).to(tl.int32)
        q = ((lo | (hi << 8)) >> shift) & ((1 << B) - 1)
    s = tl.load(scale + idx // 128, valid, 0).to(tl.float32)
    z = tl.load(zero + idx // 128, valid, 0).to(tl.float32)
    if AWQ:
        w = q.to(tl.float32) * s + z
    else:
        w = (q.to(tl.float32) - z) * s
    return w.to(tl.float16)


@triton.jit
def _gemv(x, codes, scale, zero, y, K: tl.constexpr, B: tl.constexpr, AWQ: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    accum = tl.full((BLOCK,), 0, tl.float32)
    for tile in range(tl.cdiv(K, BLOCK)):
        k = tile * BLOCK + tl.arange(0, BLOCK)
        valid = k < K
        a = tl.load(x + k, valid, 0).to(tl.float32)
        w = _weights(codes, scale, zero, row * K + k, valid, B, AWQ)
        accum += a * w.to(tl.float32)
    tl.store(y + row, tl.sum(accum, axis=0))


@triton.jit
def _dense(codes, scale, zero, out, B: tl.constexpr, AWQ: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + idx, _weights(codes, scale, zero, idx, idx >= 0, B, AWQ))


@triton.jit
def _lookup(ids, codes, scale, zero, out, K: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    row = tl.load(ids + token).to(tl.int32)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    w = _weights(codes, scale, zero, row * K + k, k < K, 8, False)
    tl.store(out + token * K + k, w, k < K)


class PackedLinear(torch.nn.Module):
    def __init__(self, codes, scales, zeros, bits, awq=False):
        super().__init__()
        self.out_features, groups = scales.shape
        self.in_features = groups * 128
        self.bits, self.awq = int(bits), awq
        count = self.in_features * self.out_features
        if (
            self.bits not in (3, 4, 5, 8)
            or count % 1024
            or count * bits >= 2**31
            or codes.numel() * 8 != count * bits
            or codes.dtype != torch.uint8
            or zeros.shape != scales.shape
            or scales.dtype != (torch.float16 if awq else torch.float32)
            or zeros.dtype != (torch.float16 if awq else torch.uint8)
            or not codes.is_cuda
            or not (codes.device == scales.device == zeros.device)
        ):
            raise ValueError("Invalid packed G128 matrix")
        for name, value in (("codes", codes), ("scales", scales), ("zeros", zeros)):
            self.register_buffer(name, value.contiguous())

    def dense(self):
        out = torch.empty(
            (self.out_features, self.in_features), dtype=torch.float16, device=self.codes.device
        )
        _dense[(out.numel() // 1024,)](self.codes, self.scales, self.zeros, out, self.bits, self.awq, 1024)
        return out

    def forward(self, x):
        if x.shape[-1] != self.in_features or x.dtype != torch.float16 or x.device != self.codes.device:
            raise ValueError("Packed linear expects colocated FP16 activations of the correct width")
        if x.numel() != self.in_features:
            return torch.nn.functional.linear(x, self.dense())
        y = torch.empty((*x.shape[:-1], self.out_features), device=x.device, dtype=x.dtype)
        _gemv[(self.out_features,)](
            x.contiguous(),
            self.codes,
            self.scales,
            self.zeros,
            y,
            self.in_features,
            self.bits,
            self.awq,
            4096,
            num_warps=4,
        )
        return y


class PackedEmbedding(PackedLinear):
    def forward(self, ids):
        if self.bits != 8 or self.awq or ids.device != self.codes.device or ids.dtype != torch.int64:
            raise ValueError("Expected Llama W8 embedding and colocated int64 indices")
        out = torch.empty((*ids.shape, self.in_features), dtype=torch.float16, device=ids.device)
        _lookup[(ids.numel(), triton.cdiv(self.in_features, 1024))](
            ids.contiguous(), self.codes, self.scales, self.zeros, out, self.in_features, 1024
        )
        return out

"""PyTorch integration: compile cache, custom ops and autograd.

Compile-time parameters (each distinct value compiles a new kernel): dtype,
filter size, stride, bias presence, tile configuration, index width and,
for the input gradient, the padding modulo the stride. Batch, channels,
spatial size and padding are runtime values, so a new image size reuses the
compiled kernel.
"""

import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from .configs import select_plan
from .kernels import MAX_FILTER, DepthwiseConvMma, DepthwiseWgradMma, MmaTile, WgradTile

_DTYPES = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}
_NCHW_CHANNELS_LAST = (3, 0, 2, 1)
# TMA needs 16-byte aligned base addresses and strides.
_TMA_ALIGN = 16
_OPTIONS = "--enable-tvm-ffi --divmod-semantics=python"


def _fake_activation(dtype, n, c, h, w, idx32):
    return make_fake_compact_tensor(
        dtype,
        (n, c, h, w),
        stride_order=_NCHW_CHANNELS_LAST,
        assumed_align=_TMA_ALIGN,
        use_32bit_stride=idx32,
    )


# Returns the positional-only tvm-ffi function, which skips the DSL's per-call
# keyword-argument wrapper.
@functools.cache
def _compile(
    kind: str,
    dtype: torch.dtype,
    kh,
    kw,
    sh,
    sw,
    has_bias,
    tile: MmaTile | WgradTile,
    idx32,
    pad_phase,
):
    cdt = _DTYPES[dtype]
    sym = cute.sym_int32 if idx32 else cute.sym_int64
    n, h, w, ho, wo = (sym() for _ in range(5))
    c = sym(divisibility=_TMA_ALIGN * 8 // cdt.width)
    x = _fake_activation(cdt, n, c, h, w, idx32)
    y = _fake_activation(cdt, n, c, ho, wo, idx32)
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    pad = (Int32(0), Int32(0))
    # The weight gradient is written unpadded, so its channels are their own size.
    wc = sym() if kind == "wgrad" else c
    wt = make_fake_compact_tensor(
        cdt, (wc, 1, kh, kw), stride_order=(3, 2, 1, 0), use_32bit_stride=idx32
    )
    b = make_fake_compact_tensor(cdt, (wc,), use_32bit_stride=idx32) if has_bias else None
    if kind == "wgrad":
        workspace = make_fake_compact_tensor(
            cutlass.Float32, (sym(),), use_32bit_stride=idx32, assumed_align=16
        )
        op = DepthwiseWgradMma(kh, kw, sh, sw, tile, has_bias)
        return cute.compile(
            op, x, y, wt, b, workspace, *pad, Int32(1), stream, options=_OPTIONS
        ).__tvm_ffi_object__()
    src, dst = (x, y) if kind == "fwd" else (y, x)
    op = DepthwiseConvMma(kh, kw, sh, sw, tile, kind == "dgrad", pad_phase)
    return cute.compile(
        op, src, wt, b, dst, *pad, Int32(1), stream, options=_OPTIONS
    ).__tvm_ffi_object__()


def _tma_ready(t: torch.Tensor, channels: int) -> torch.Tensor:
    """``t`` as a channels_last tensor TMA can read, zero padded to ``channels`` channels."""
    if t.shape[1] != channels:
        n, c, h, w = t.shape
        padded = _empty_like_nchw(t, (n, channels, h, w))
        padded[:, :c].copy_(t)
        padded[:, c:].zero_()
        return padded
    t = t.contiguous(memory_format=torch.channels_last)
    return t if t.data_ptr() % _TMA_ALIGN == 0 else t.clone(memory_format=torch.channels_last)


def _padded(v: torch.Tensor | None, channels: int) -> torch.Tensor | None:
    """A per-channel tensor (bias or weight) padded with zeros up to ``channels`` along dim 0."""
    if v is None or v.shape[0] == channels:
        return None if v is None else v.contiguous()
    return torch.cat([v, v.new_zeros((channels - v.shape[0], *v.shape[1:]))]).contiguous()


def _empty_like_nchw(ref: torch.Tensor, shape) -> torch.Tensor:
    return torch.empty(shape, dtype=ref.dtype, device=ref.device, memory_format=torch.channels_last)


def _out_size(size: int, k: int, s: int, pad_lo: int, pad_hi: int) -> int:
    return (size + pad_lo + pad_hi - k) // s + 1


def _out_shape(x, weight, stride, padding):
    pt, pl, pb, pr = padding
    n, c, h, w = x.shape
    kh, kw = weight.shape[-2:]
    return n, c, _out_size(h, kh, stride[0], pt, pb), _out_size(w, kw, stride[1], pl, pr)


class _Layer(NamedTuple):
    """Compiled kernel of one pass and what its launch needs.

    ``fn`` is None when the pass has nothing to compute. ``workspace`` is the
    size of the weight gradient's partial sums.
    """

    fn: Callable | None
    ctas: int
    x_shape: tuple
    y_shape: tuple
    workspace: int = 0


# Everything but the tensors' data is a function of these arguments, so each
# layer pays for planning, compilation and shape arithmetic once.
@functools.cache
def _layer(kind, x_shape, kernel, stride, padding, has_bias, dtype, device) -> _Layer:
    n, c, h, w = x_shape
    kh, kw = kernel
    pt, pl, pb, pr = padding
    cp = cute.round_up(c, _TMA_ALIGN // dtype.itemsize)
    x_shape = (n, cp, h, w)
    y_shape = (n, cp, _out_size(h, kh, stride[0], pt, pb), _out_size(w, kw, stride[1], pl, pr))
    if math.prod(x_shape) == 0 or math.prod(y_shape) == 0:
        return _Layer(None, 0, x_shape, y_shape)
    plan = select_plan(kind, x_shape, y_shape, kernel, stride, (pt, pl), device)
    workspace = 0
    if kind == "wgrad":
        geo = DepthwiseWgradMma(kh, kw, *stride, plan.tile, has_bias)
        workspace = geo.workspace_size(cp, plan.ctas)
    idx32 = max(math.prod(x_shape), math.prod(y_shape), workspace) < 2**31
    fn = _compile(kind, dtype, kh, kw, *stride, has_bias, plan.tile, idx32, plan.pad_phase)
    return _Layer(fn, plan.ctas, x_shape, y_shape, workspace)


def _unpadded(t: torch.Tensor, c: int) -> torch.Tensor:
    return t if t.shape[1] == c else t[:, :c].contiguous(memory_format=torch.channels_last)


# torch.library.custom_op costs several microseconds more per call than a plain
# Library op (pytorch/pytorch#139500), which matters next to kernels of 5 to 20 us.
_lib = torch.library.Library("dwconv_cute", "DEF")
_lib.define("forward(Tensor x, Tensor weight, Tensor? bias, int[] stride, int[] padding) -> Tensor")
_lib.define(
    "backward(Tensor grad_out, Tensor x, Tensor weight, int[] stride, int[] padding, "
    "bool need_input, bool need_weight, bool need_bias) -> Tensor[]"
)
_ops = torch.ops.dwconv_cute


def _forward(x, weight, bias, stride, padding):
    # The schema passes int[] as lists, and the _layer cache needs hashable keys.
    stride, padding = tuple(stride), tuple(padding)
    layer = _layer(
        "fwd", x.shape, weight.shape[2:], stride, padding, bias is not None, x.dtype, x.device
    )
    c, y_shape = x.shape[1], layer.y_shape
    if layer.fn is None:
        return _empty_like_nchw(x, (y_shape[0], c, *y_shape[2:]))
    cp = y_shape[1]
    y = _empty_like_nchw(x, y_shape)
    layer.fn(_tma_ready(x, cp), _padded(weight, cp), _padded(bias, cp), y, *padding[:2], layer.ctas)
    return _unpadded(y, c)


def _forward_fake(x, weight, bias, stride, padding):
    return _empty_like_nchw(x, _out_shape(x, weight, stride, padding))


def input_grad(grad_out, x, weight, stride, padding) -> torch.Tensor:
    """dL/dx for ``y = depthwise_conv2d(x, weight, stride=stride)`` with (t, l, b, r) padding."""
    layer = _layer("dgrad", x.shape, weight.shape[2:], stride, padding, False, x.dtype, x.device)
    if layer.fn is None:
        return _empty_like_nchw(x, x.shape).zero_()
    cp = layer.x_shape[1]
    grad_x = _empty_like_nchw(x, layer.x_shape)
    layer.fn(_tma_ready(grad_out, cp), _padded(weight, cp), None, grad_x, *padding[:2], layer.ctas)
    return _unpadded(grad_x, x.shape[1])


def weight_grad(grad_out, x, weight_shape, has_bias, stride, padding) -> list[torch.Tensor]:
    """[dL/dweight] or [dL/dweight, dL/dbias], accumulated in fp32."""
    c = x.shape[1]
    layer = _layer("wgrad", x.shape, weight_shape[2:], stride, padding, has_bias, x.dtype, x.device)
    dw = x.new_empty(weight_shape)
    db = x.new_empty(c) if has_bias else None
    grads = [dw] if db is None else [dw, db]
    if layer.fn is None:
        return [g.zero_() for g in grads]
    cp = layer.x_shape[1]
    layer.fn(
        _tma_ready(x, cp),
        _tma_ready(grad_out, cp),
        dw,
        db,
        torch.empty(layer.workspace, dtype=torch.float32, device=x.device),
        *padding[:2],
        layer.ctas,
    )
    return grads


def _backward(grad_out, x, weight, stride, padding, need_input, need_weight, need_bias):
    """Returns the requested grads in (input, weight, bias) order."""
    stride, padding = tuple(stride), tuple(padding)
    grads = []
    if need_input and need_weight:
        grad_out = _tma_ready(grad_out, cute.round_up(x.shape[1], _TMA_ALIGN // x.element_size()))
    if need_input:
        grads.append(input_grad(grad_out, x, weight, stride, padding))
    if need_weight:
        grads.extend(weight_grad(grad_out, x, weight.shape, need_bias, stride, padding))
    elif need_bias:
        grads.append(grad_out.sum((0, 2, 3), dtype=torch.float32).to(x.dtype))
    return grads


def _backward_fake(grad_out, x, weight, stride, padding, need_input, need_weight, need_bias):
    grads = []
    if need_input:
        grads.append(torch.empty_like(x, memory_format=torch.channels_last))
    if need_weight:
        grads.append(weight.new_empty(weight.shape))
    if need_bias:
        grads.append(weight.new_empty(weight.shape[0]))
    return grads


class _Autograd(torch.autograd.Function):
    """Autograd kernel of dwconv_cute::forward, registered at the dispatcher's Autograd key.

    Mirrors what torch.library.register_autograd generates, without its generic
    per-call argument handling.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, stride, padding):
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        ctx.stride, ctx.padding = stride, padding
        with torch._C._AutoDispatchBelowAutograd():
            return _ops.forward.default(x, weight, bias, stride, padding)

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        # Grad mode is on here only under create_graph=True, and the kernels
        # below autograd would drop the graph without an error.
        if torch.is_grad_enabled() and any(t.requires_grad for t in (grad_out, x, weight)):
            raise NotImplementedError("depthwise_conv2d does not support double backward")
        need = (*ctx.needs_input_grad[:2], ctx.has_bias and ctx.needs_input_grad[2])
        with torch._C._AutoDispatchBelowAutograd():
            grads = iter(_ops.backward.default(grad_out, x, weight, ctx.stride, ctx.padding, *need))
        grad_x, grad_w, grad_b = (next(grads) if n else None for n in need)
        return grad_x, grad_w, grad_b, None, None


_lib.impl("forward", _forward, "CUDA")
_lib.impl("backward", _backward, "CUDA")
_lib.impl("forward", _Autograd.apply, "Autograd")
torch.library.register_fake("dwconv_cute::forward", _forward_fake, lib=_lib)
torch.library.register_fake("dwconv_cute::backward", _backward_fake, lib=_lib)


@functools.cache
def _check_device(device: torch.device) -> None:
    if device.type != "cuda":
        raise ValueError("depthwise_conv2d requires CUDA tensors")
    if torch.cuda.get_device_capability(device) < (9, 0):
        raise NotImplementedError("depthwise_conv2d requires sm90 or newer (TMA)")


def _pair(v) -> tuple[int, int]:
    if isinstance(v, int):
        return (v, v)
    if len(v) != 2:
        raise ValueError(f"expected an int or a pair, got {v!r}")
    return int(v[0]), int(v[1])


def _resolve_padding(padding, kh: int, kw: int, stride) -> tuple[int, int, int, int]:
    """Return (top, left, bottom, right) padding with F.conv2d semantics."""
    if isinstance(padding, str):
        if padding == "valid":
            return (0, 0, 0, 0)
        if padding == "same":
            if stride != (1, 1):
                raise ValueError("padding='same' is not supported for strided convolutions")
            # Matches PyTorch: the extra element of an even filter goes at the end.
            return ((kh - 1) // 2, (kw - 1) // 2, kh // 2, kw // 2)
        raise ValueError(f"invalid padding string {padding!r}")
    ph, pw = _pair(padding)
    return (ph, pw, ph, pw)


def _hashable(v):
    return v if isinstance(v, int | str) else tuple(v)


@functools.cache
def _check_args(
    x_shape, w_shape, b_shape, x_dtype, w_dtype, b_dtype, stride, padding, dilation, groups
):
    """Validate the arguments of one layer and return its (stride, (t, l, b, r) padding)."""
    if len(x_shape) != 4:
        raise ValueError(f"expected a 4D (N, C, H, W) input, got shape {tuple(x_shape)}")
    c = x_shape[1]
    if groups != c or len(w_shape) != 4 or w_shape[:2] != (c, 1):
        raise ValueError(
            "depthwise_conv2d requires groups == C and weight (C, 1, KH, KW); "
            f"got groups={groups}, input {tuple(x_shape)}, weight {tuple(w_shape)}"
        )
    if _pair(dilation) != (1, 1):
        raise NotImplementedError("dilation > 1 is not supported")
    if x_dtype not in _DTYPES or w_dtype != x_dtype:
        raise TypeError(f"supported dtypes are {list(_DTYPES)}; got {x_dtype}, {w_dtype}")
    if b_shape is not None and (b_shape != (c,) or b_dtype != x_dtype):
        raise ValueError(f"bias must have shape ({c},) and dtype {x_dtype}")
    stride = _pair(stride)
    kh, kw = w_shape[-2:]
    if max(kh, kw) > MAX_FILTER:
        raise NotImplementedError(
            f"filters larger than {MAX_FILTER}x{MAX_FILTER} are not supported"
        )
    pads = _resolve_padding(padding, kh, kw, stride)
    if min(pads) < 0 or min(stride) < 1:
        raise ValueError("padding must be non-negative and stride positive")
    h, w = x_shape[-2:]
    pt, pl, pb, pr = pads
    if min(c, h, w, kh, kw) < 1 or h + pt + pb < kh or w + pl + pr < kw:
        raise ValueError("expected positive dimensions and a filter that fits the padded input")
    return stride, pads


def depthwise_conv2d(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int | tuple[int, int] = 1,
    padding: str | int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
    groups: int = 1,
) -> torch.Tensor:
    """Depthwise ``F.conv2d`` backed by CuTe DSL kernels.

    Takes the same arguments as :func:`torch.nn.functional.conv2d` restricted
    to the depthwise case: ``groups == C`` and ``weight`` of shape
    ``(C, 1, KH, KW)``. Supports bfloat16 and float16 CUDA tensors with fp32
    accumulation. The output is channels_last; inputs in other memory formats
    are converted first.
    """
    device = input.device
    _check_device(device)
    if torch.is_autocast_enabled(device.type):
        dtype = torch.get_autocast_dtype(device.type)
        input, weight = input.to(dtype), weight.to(dtype)
        bias = None if bias is None else bias.to(dtype)
    if weight.device != device or (bias is not None and bias.device != device):
        raise ValueError("input, weight and bias must be on the same CUDA device")
    shapes = (*input.shape, *weight.shape, *(() if bias is None else bias.shape))
    # Dynamo bypasses the cache anyway, and symbolic sizes are not hashable.
    cached = not torch.compiler.is_compiling() and all(type(d) is int for d in shapes)
    check = _check_args if cached else _check_args.__wrapped__
    stride, pads = check(
        input.shape,
        weight.shape,
        None if bias is None else bias.shape,
        input.dtype,
        weight.dtype,
        None if bias is None else bias.dtype,
        _hashable(stride),
        _hashable(padding),
        _hashable(dilation),
        groups,
    )
    return _ops.forward.default(input, weight, bias, stride, pads)

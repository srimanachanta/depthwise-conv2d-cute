import itertools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from depthwise_conv2d_cute import depthwise_conv2d
from depthwise_conv2d_cute.configs import select_kernel

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="needs an sm90+ GPU",
)

# bf16/fp16 outputs carry ~3 significant digits; inputs are exact in both.
_RTOL = {torch.bfloat16: 1e-2, torch.float16: 2e-3}


def _inputs(n, c, h, w, k, dtype, bias, kw=None):
    torch.manual_seed(0)
    x = torch.randn(n, c, h, w, device="cuda", dtype=dtype).to(memory_format=torch.channels_last)
    wt = torch.randn(c, 1, k, kw or k, device="cuda", dtype=dtype)
    b = torch.randn(c, device="cuda", dtype=dtype) if bias else None
    return x, wt, b


def _check(got, ref, dtype):
    err = (got.double() - ref).abs().max() / ref.abs().max()
    assert err < _RTOL[dtype], f"relative error {err:.2e}"


def _compare(x, wt, b, stride, padding):
    """Forward and every gradient against float64 F.conv2d."""
    c = x.shape[1]
    leaves = [t.detach().requires_grad_() for t in (x, wt, *([b] if b is not None else []))]
    refs = [t.detach().double().requires_grad_() for t in leaves]
    y = depthwise_conv2d(*leaves, stride=stride, padding=padding, groups=c)
    y_ref = F.conv2d(*refs, stride=stride, padding=padding, groups=c)
    assert y.shape == y_ref.shape
    assert y.is_contiguous(memory_format=torch.channels_last)
    grad = torch.randn_like(y)
    y.backward(grad)
    y_ref.backward(grad.double())
    _check(y, y_ref, x.dtype)
    for leaf, ref in zip(leaves, refs, strict=True):
        _check(leaf.grad, ref.grad, x.dtype)


# Depthwise layers of MobileNetV2, EfficientNet-B0 and ConvNeXt-T: (C, H, K, stride, bias).
NETWORK_LAYERS = [
    (32, 112, 3, 1, False),
    (96, 112, 3, 2, False),
    (144, 56, 3, 1, False),
    (144, 56, 3, 2, False),
    (192, 28, 3, 1, False),
    (384, 14, 3, 1, False),
    (576, 14, 3, 2, False),
    (960, 7, 3, 1, False),
    (144, 56, 5, 2, False),
    (240, 28, 5, 1, False),
    (672, 14, 5, 1, False),
    (672, 14, 5, 2, False),
    (1152, 7, 5, 1, False),
    (96, 56, 7, 1, True),
    (192, 28, 7, 1, True),
    (384, 14, 7, 1, True),
    (768, 7, 7, 1, True),
]


@pytest.mark.parametrize(("c", "h", "k", "stride", "bias"), NETWORK_LAYERS)
def test_network_layers(c, h, k, stride, bias):
    _compare(*_inputs(2, c, h, h, k, torch.bfloat16, bias), stride, k // 2)


@pytest.mark.parametrize(
    ("dtype", "k", "stride", "bias"),
    list(itertools.product([torch.bfloat16, torch.float16], [3, 5, 7], [1, 2], [False, True])),
)
def test_matches_conv2d(dtype, k, stride, bias):
    for shape in [(2, 96, 17, 23), (3, 40, 9, 6)]:
        _compare(*_inputs(*shape, k, dtype, bias), stride, k // 2)


@pytest.mark.parametrize("c", [3, 36])
def test_channels_not_a_multiple_of_eight(c):
    _compare(*_inputs(2, c, 11, 13, 3, torch.bfloat16, True), 1, 1)


@pytest.mark.parametrize(
    ("k", "kw", "stride", "padding"),
    [(4, 4, 1, "same"), (3, 3, 1, "valid"), (3, 5, (2, 1), (0, 3)), (5, 3, 3, 2), (3, 3, 1, 0)],
)
def test_padding_and_shapes(k, kw, stride, padding):
    _compare(*_inputs(2, 64, 15, 12, k, torch.bfloat16, False, kw=kw), stride, padding)


def test_unaligned_view():
    x, wt, b = _inputs(2, 72, 10, 10, 3, torch.bfloat16, True)
    _compare(x[:, 8:], wt[8:], b[8:], 1, 1)


def test_opcheck():
    x, wt, b = _inputs(2, 32, 9, 9, 3, torch.bfloat16, True)
    ops = torch.ops.dwconv_cute
    torch.library.opcheck(ops.forward, (x, wt, b, (1, 1), (1, 1, 1, 1)))
    g = torch.randn(2, 32, 9, 9, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last
    )
    torch.library.opcheck(ops.backward, (g, x, wt, (1, 1), (1, 1, 1, 1), True, True, True))


def test_torch_compile():
    x, wt, b = _inputs(2, 64, 14, 14, 3, torch.bfloat16, True)
    params = [t.requires_grad_() for t in (wt, b)]
    fn = torch.compile(
        lambda x, w, b: depthwise_conv2d(x, w, b, 1, 1, groups=64).float().square().sum(),
        fullgraph=True,
    )
    loss = fn(x, *params)
    loss.backward()
    ref = depthwise_conv2d(x, *[p.detach().requires_grad_() for p in params], 1, 1, groups=64)
    assert torch.allclose(loss, ref.float().square().sum(), rtol=1e-3)


def test_export_dynamic_batch():
    x, wt, b = _inputs(2, 32, 9, 9, 3, torch.bfloat16, True)

    class Layer(torch.nn.Module):
        def forward(self, x, w, b):
            return depthwise_conv2d(x, w, b, padding=1, groups=32)

    batch = torch.export.Dim("batch")
    ep = torch.export.export(Layer(), (x, wt, b), dynamic_shapes=({0: batch}, None, None))
    x3 = torch.cat([x, x[:1]]).contiguous(memory_format=torch.channels_last)
    assert torch.equal(ep.module()(x3, wt, b), depthwise_conv2d(x3, wt, b, padding=1, groups=32))


def test_autocast():
    x, wt, b = _inputs(2, 32, 9, 9, 3, torch.bfloat16, True)
    w32, b32 = wt.float().requires_grad_(), b.float().requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = depthwise_conv2d(x.float(), w32, b32, padding=1, groups=32)
        ref = F.conv2d(x.float(), w32, b32, padding=1, groups=32)
    assert y.dtype == ref.dtype == torch.bfloat16
    assert torch.equal(y, depthwise_conv2d(x, wt, b, padding=1, groups=32))
    y.float().sum().backward()
    assert w32.grad.dtype == torch.float32


def test_double_backward_raises():
    x, wt, _ = _inputs(2, 32, 9, 9, 3, torch.bfloat16, False)
    wt.requires_grad_()
    y = depthwise_conv2d(x, wt, padding=1, groups=32)
    with pytest.raises(NotImplementedError, match="double backward"):
        torch.autograd.grad(y.float().square().sum(), wt, create_graph=True)


def test_repeated_full_batch_grad():
    # A full batch makes every kernel reuse its pipeline stages many times, where a
    # missing synchronization shows up as an occasional wrong value.
    n, c, h = 64, 96, 112
    x = torch.zeros((n, c, h, h), device="cuda", dtype=torch.bfloat16)
    x = x.to(memory_format=torch.channels_last).requires_grad_()
    w = torch.randint(-2, 3, (c, 1, 3, 3), device=x.device, dtype=x.dtype)
    dy = torch.randint(-2, 3, (n, h // 2, h // 2, c), device=x.device, dtype=x.dtype)
    dy = dy.permute(0, 3, 1, 2)
    # Small integers keep every sum exact, so the gradient must match exactly.
    ref = torch.nn.grad.conv2d_input(x.shape, w.float(), dy.float(), 2, 1, groups=c)
    for _ in range(4):
        x.grad = None
        depthwise_conv2d(x, w, stride=2, padding=1, groups=c).backward(dy)
        assert torch.equal(x.grad, ref.to(x.dtype))


def test_cuda_graphs():
    # Graphs replayed in turn on another stream share no reduction state with each other
    # or with eager calls.
    cases = [
        _inputs(4, 96, 28, 28, 3, torch.bfloat16, True),
        _inputs(2, 40, 14, 14, 5, torch.bfloat16, True),
    ]
    leaves = [[t.requires_grad_() for t in case] for case in cases]

    def grads(x, wt, b):
        y = depthwise_conv2d(x, wt, b, padding=wt.shape[-1] // 2, groups=x.shape[1])
        return torch.autograd.grad(y.float().square().sum(), (x, wt, b))

    refs = [grads(*case) for case in leaves]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        grads(*leaves[0])
    graphs, outs = [], []
    for case in leaves:
        graphs.append(torch.cuda.CUDAGraph())
        with torch.cuda.graph(graphs[-1]):
            outs.append(grads(*case))
    for _ in range(3):
        with torch.cuda.stream(side):
            for graph in graphs:
                graph.replay()
        grads(*leaves[1])
        torch.cuda.synchronize()
        for out, ref in zip(outs, refs, strict=True):
            for got, want in zip(out, ref, strict=True):
                assert torch.equal(got, want)


@pytest.mark.parametrize(("k", "pad"), list(itertools.product([3, 5, 7, 9], [0, 1])))
def test_strided_input_grad_exact(k, pad):
    # Every output phase and both padding parities of a stride-2 input gradient,
    # on odd and even sizes; small integers keep the sums exact.
    c = 40
    w = torch.randint(-3, 4, (c, 1, k, k), device="cuda", dtype=torch.bfloat16)
    for h, wd in [(13, 16), (14, 11)]:
        x = torch.zeros((2, c, h, wd), device="cuda", dtype=torch.bfloat16)
        x = x.to(memory_format=torch.channels_last).requires_grad_()
        y = depthwise_conv2d(x, w, stride=2, padding=pad, groups=c)
        dy = torch.randint(-3, 4, y.shape, device="cuda", dtype=torch.bfloat16)
        y.backward(dy)
        ref = torch.nn.grad.conv2d_input(x.shape, w.float(), dy.float(), 2, pad, groups=c)
        assert torch.equal(x.grad, ref.to(x.dtype))


@pytest.mark.parametrize("need_input", [False, True])
def test_bias_without_weight_grad(need_input):
    x, w, b = _inputs(2, 13, 8, 9, 3, torch.float16, True)
    x.requires_grad_(need_input)
    y = depthwise_conv2d(x, w, b.requires_grad_(), padding=1, groups=13)
    dy = torch.randn(y.shape, dtype=x.dtype, device=x.device)
    y.backward(dy)
    assert torch.equal(b.grad, dy.float().sum((0, 2, 3)).half())
    assert (x.grad is not None) == need_input
    assert w.grad is None


def test_offset_and_noncompact_grads():
    x, w, b = _inputs(2, 16, 8, 9, 3, torch.float16, True)
    storage = x.new_empty(x.numel() + 1)
    shifted = storage[1:].as_strided(x.shape, x.stride()).copy_(x)
    assert shifted.data_ptr() % 16
    _compare(shifted, w.transpose(2, 3), b, 1, 1)


def test_invalid_launch():
    x, w, b = _inputs(1, 8, 2, 3, 3, torch.bfloat16, True)
    with pytest.raises(ValueError, match="padded input"):
        depthwise_conv2d(x, w, groups=8)
    with pytest.raises(ValueError, match="same CUDA device"):
        depthwise_conv2d(x, w, b.cpu(), padding=1, groups=8)
    x, w, _ = _inputs(1, 8, 20, 20, 17, torch.bfloat16, False)
    with pytest.raises(NotImplementedError, match="larger than"):
        depthwise_conv2d(x, w, groups=8)


@pytest.mark.parametrize(
    ("k", "kw", "stride"),
    [(9, 9, 2), (11, 11, 1), (13, 13, 2), (15, 15, 1), (1, 13, 1), (13, 1, 1)],
)
def test_large_filters(k, kw, stride):
    _compare(*_inputs(2, 64, 23, 23, k, torch.bfloat16, True, kw=kw), stride, (k // 2, kw // 2))


@pytest.mark.parametrize("stride", [(3, 3), (1, 4), (5, 2), (7, 7), (8, 8), (12, 1)])
def test_strides(stride):
    _compare(*_inputs(2, 40, 37, 29, 5, torch.bfloat16, True), stride, 2)


def test_input_grad_stride_limit():
    x, w, _ = _inputs(1, 32, 20, 20, 3, torch.bfloat16, False)
    y = depthwise_conv2d(x.requires_grad_(), w, stride=(1, 9), groups=32)
    with pytest.raises(NotImplementedError, match="stride above 8"):
        y.sum().backward()


@pytest.mark.parametrize(
    ("n", "c", "h", "w", "k"),
    [(1, 1, 1, 1, 1), (1, 4304, 3, 3, 3), (300, 8, 4, 4, 3), (1, 8, 3, 700, 3)],
)
def test_extreme_shapes(n, c, h, w, k):
    # One pixel, more channel tiles than SMs, and launches with many tiny or partial tiles.
    _compare(*_inputs(n, c, h, w, k, torch.bfloat16, True), 1, k // 2)


@pytest.mark.parametrize("stride", [1, 2])
def test_split_passes(stride, monkeypatch):
    # A long pass takes several launches. This DRAM is slow enough for a small pass to
    # need them, and no other test plans these shapes, as plans are cached.
    real = torch.cuda.get_device_properties(0)
    gpu = SimpleNamespace(
        shared_memory_per_block_optin=real.shared_memory_per_block_optin,
        multi_processor_count=real.multi_processor_count,
        memory_clock_rate=1 << 16,
        memory_bus_width=256,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: gpu)
    _compare(*_inputs(5, 72, 40, 33, 3, torch.bfloat16, True), stride, 1)


@pytest.mark.parametrize("smem", [101376, 232448])
def test_every_filter_has_a_kernel(smem):
    # The shared memory of a consumer GPU's SM and of an H100's.
    gpu = SimpleNamespace(
        shared_memory_per_block_optin=smem,
        multi_processor_count=70,
        memory_clock_rate=14001000,
        memory_bus_width=256,
    )
    for kind, k, s in itertools.product(("fwd", "dgrad", "wgrad"), range(1, 16), range(1, 5)):
        x, y = (16, 64, 56, 56), (16, 64, *((56 + k // 2 * 2 - k) // s + 1,) * 2)
        select_kernel(kind, x, y, (k, k), (s, s), (k // 2, k // 2), kind != "dgrad", gpu)

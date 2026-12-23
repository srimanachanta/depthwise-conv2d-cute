"""Benchmark the CuTe depthwise conv2d kernels against cuDNN and PyTorch's own kernels.

Each pass runs on channels_last tensors. The torch column is F.conv2d (or its
backward) with cuDNN disabled. Timing cycles through distinct inputs in a CUDA
graph to limit L2 reuse.

    python bench/bench.py [--suite all|mobilenet|efficientnet|convnext] [--batch 64]
"""

import argparse
import math
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from depthwise_conv2d_cute import depthwise_conv2d
from depthwise_conv2d_cute.ops import input_grad, weight_grad


@dataclass(frozen=True)
class Layer:
    model: str
    c: int
    hw: int
    k: int
    s: int

    @property
    def pad(self) -> int:
        return self.k // 2


SUITES = {
    "mobilenet": [
        Layer("mbv2", 32, 112, 3, 1),
        Layer("mbv2", 96, 112, 3, 2),
        Layer("mbv2", 144, 56, 3, 1),
        Layer("mbv2", 144, 56, 3, 2),
        Layer("mbv2", 192, 28, 3, 1),
        Layer("mbv2", 384, 14, 3, 1),
        Layer("mbv2", 576, 14, 3, 2),
        Layer("mbv2", 960, 7, 3, 1),
    ],
    "efficientnet": [
        Layer("effb0", 144, 56, 5, 2),
        Layer("effb0", 240, 28, 5, 1),
        Layer("effb0", 672, 14, 5, 1),
        Layer("effb0", 672, 14, 5, 2),
        Layer("effb0", 1152, 7, 5, 1),
    ],
    "convnext": [
        Layer("convnext", 96, 56, 7, 1),
        Layer("convnext", 192, 28, 7, 1),
        Layer("convnext", 384, 14, 7, 1),
        Layer("convnext", 768, 7, 7, 1),
    ],
}
SUITES["all"] = [layer for suite in SUITES.values() for layer in suite]


def working_set_count(activation_bytes: int) -> int:
    """Keep four L2 capacities between reuses, subject to a graph size limit."""
    count = 1 + math.ceil(4 * torch.cuda.get_device_properties(0).L2_cache_size / activation_bytes)
    if count > 64:
        print("# Small working set, results may include L2 reuse.")
    return min(64, count)


def graph_time_us(fn, sets: list, reps: int = 10, warmup_s: float = 0.2) -> float:
    """Median per-call device time of ``fn(*s)`` cycling over ``sets`` inside a CUDA graph."""
    calls = math.ceil(20 / len(sets)) * len(sets)
    for s in sets[:2]:
        fn(*s)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        # Holding every output keeps the graph pool from handing each call the
        # same (L2-resident) output buffer.
        outputs = []
        with torch.cuda.graph(graph, stream=stream):
            for i in range(calls):
                outputs.append(fn(*sets[i % len(sets)]))
    torch.cuda.synchronize()
    # Replay until the GPU has left its idle clocks.
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warmup_s:
        graph.replay()
        torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / calls)
    del graph, outputs
    return statistics.median(times)


def _native(fn):
    """``fn`` with cuDNN disabled, so PyTorch dispatches its own depthwise kernels."""

    def run(*args):
        with torch.backends.cudnn.flags(enabled=False):
            return fn(*args)

    return run


def run_layer(layer: Layer, n: int, dtype, bias: bool, which):
    c, hw, k, s, p = layer.c, layer.hw, layer.k, layer.s, layer.pad
    ho = (hw + 2 * p - k) // s + 1
    num_sets = working_set_count(n * c * (hw * hw + ho * ho) * dtype.itemsize)

    def make():
        x = torch.randn(n, c, hw, hw, device="cuda", dtype=dtype).to(
            memory_format=torch.channels_last
        )
        w = torch.randn(c, 1, k, k, device="cuda", dtype=dtype)
        b = torch.randn(c, device="cuda", dtype=dtype) if bias else None
        g = torch.randn(n, c, ho, ho, device="cuda", dtype=dtype).to(
            memory_format=torch.channels_last
        )
        return x, w, b, g

    def aten_backward(mask):
        return lambda x, w, b, g: torch.ops.aten.convolution_backward(
            g, x, w, [c] if mask[2] else None, (s, s), (p, p), (1, 1), False, (0, 0), c, mask
        )

    sets = [make() for _ in range(num_sets)]
    pads = (p, p, p, p)
    passes = {
        "fwd": (
            lambda x, w, b, g: depthwise_conv2d(x, w, b, s, p, groups=c),
            lambda x, w, b, g: F.conv2d(x, w, b, s, p, groups=c),
        ),
        "dgrad": (
            lambda x, w, b, g: input_grad(g, x, w, (s, s), pads),
            aten_backward((True, False, False)),
        ),
        "wgrad": (
            lambda x, w, b, g: weight_grad(g, x, w.shape, bias, (s, s), pads),
            aten_backward((False, True, bias)),
        ),
    }
    rows = []
    for name, (ours, ref) in passes.items():
        if name in which:
            times = [graph_time_us(fn, sets) for fn in (ours, ref, _native(ref))]
            rows.append((name, *times))
    del sets
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="all", choices=sorted(SUITES))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--bias", action="store_true")
    parser.add_argument("--passes", default="fwd,dgrad,wgrad")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    dtype = getattr(torch, args.dtype)
    torch.backends.cudnn.benchmark = True

    print(f"# {torch.cuda.get_device_name()}, batch {args.batch}, {args.dtype}, bias={args.bias}")
    print(
        f"{'layer':<26}{'pass':<7}{'ours us':>9}{'cudnn us':>10}{'torch us':>10}"
        f"{'vs cudnn':>10}{'vs torch':>10}"
    )
    passes = set(args.passes.split(","))
    for layer in SUITES[args.suite]:
        label = f"{layer.model} c{layer.c} {layer.hw}x{layer.hw} k{layer.k}s{layer.s}"
        for pname, ours, cudnn, native in run_layer(layer, args.batch, dtype, args.bias, passes):
            print(
                f"{label:<26}{pname:<7}{ours:>9.1f}{cudnn:>10.1f}{native:>10.1f}"
                f"{cudnn / ours:>9.2f}x{native / ours:>9.2f}x"
            )


if __name__ == "__main__":
    main()

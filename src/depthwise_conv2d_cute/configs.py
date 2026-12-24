"""Kernel selection.

The kernel depends on the problem shape only through its tile, so shapes that
pick the same tile share one compiled kernel. The constants are fitted to H100
and RTX 5070 Ti timings of the layers in ``bench/bench.py`` and of larger filters.
"""

import itertools
import math
from dataclasses import replace

import cutlass.cute as cute

from .kernels import ELT, MAX_INPUT_GRAD_STRIDE, ConvMma, WgradMma

# Pipeline barriers and alignment.
_SMEM_RESERVED = 1024
# Cost of a unit of a kernel's ``work`` per channel of the CTA, in the bytes an SM loads
# in the same time. Each unit also costs what 64 more channels would.
_LOAD_COST, _LOAD_CHANNELS = 10, 64
# Seconds a ring waits for a load, shared by the loads it has in flight.
_LATENCY = 0.4e-6
# CTAs drift apart as they run, and neighbours then fetch what they share twice. Limits
# that prevent it, in seconds of DRAM traffic at peak rate: one launch moves at most the
# first, since the next starts all CTAs together again, and the rings of all CTAs hold at
# most the second. A pass shorter than the third ends before they drift.
_MAX_LAUNCH_TIME = 125e-6
_MAX_FLIGHT_TIME = 3e-6
_MIN_DRIFT_TIME = 20e-6


def _candidates(kind: str, x_shape, y_shape, kernel, stride, padding, has_bias):
    """Every kernel to consider, with the (w, h, n) grid of its pixel tiles."""
    if kind == "wgrad":
        for tw, th in itertools.product(range(8, 65, 8), (2, 4, 8)):
            op = WgradMma(*kernel, *stride, has_bias, tw, th)
            yield op, op.pixel_tiles(x_shape, y_shape, padding[1])
        return
    transposed = kind == "dgrad"
    pad_phase = (padding[0] % stride[0], padding[1] % stride[1]) if transposed else (0, 0)
    # A second k16 step helps only where one does not reach all of a tile's columns.
    one = (transposed and stride[1] > 1) or 16 - kernel[1] >= 7 * stride[1]
    steps = (1,) if one else (1, 2)
    for shape in itertools.product((8, 4, 2, 1), (64, 32, 16, 8), (1, 2), steps):
        op = ConvMma(*kernel, *stride, has_bias, *shape, transposed=transposed, pad_phase=pad_phase)
        yield op, op.pixel_tiles(x_shape if transposed else y_shape)


def select_kernel(kind: str, x_shape, y_shape, kernel, stride, padding, has_bias: bool, gpu):
    """``(op, slots, launches)`` for ``kind`` (fwd, dgrad or wgrad).

    ``slots`` CTAs share each channel tile, and ``launches`` launches the pixel
    tiles. x is ``(N, C, H, W)``, y ``(N, C, Ho, Wo)``, ``padding`` (top, left)
    and ``gpu`` the properties torch reports for the device.
    """
    if kind == "dgrad" and stride[1] > MAX_INPUT_GRAD_STRIDE:
        raise NotImplementedError(f"input gradient with a stride above {MAX_INPUT_GRAD_STRIDE}")
    channels = x_shape[1]
    # Double data rate, and the clock is in kHz.
    bandwidth = 2e3 * gpu.memory_clock_rate * gpu.memory_bus_width / 8
    total = ELT * (math.prod(x_shape) + math.prod(y_shape))
    launches = cute.ceil_div(total, int(_MAX_LAUNCH_TIME * bandwidth))
    best = None
    for op, pixel_tiles in _candidates(kind, x_shape, y_shape, kernel, stride, padding, has_bias):
        smem = gpu.shared_memory_per_block_optin // op.per_sm - _SMEM_RESERVED - op.fixed_bytes
        stages = min(op.MAX_STAGES, smem // op.stage_bytes)
        if op.spills or stages < 2:
            continue
        tiles, ctas = math.prod(pixel_tiles), op.per_sm * gpu.multi_processor_count
        c_tiles = cute.ceil_div(channels, op.cta_c)
        run = cute.ceil_div(tiles, launches)
        slots = min(run, max(1, ctas // c_tiles))
        traffic = 1
        if total > _MIN_DRIFT_TIME * bandwidth:
            # DRAM time of one stage of all rings. A ring needs two stages, and the traffic
            # grows by as much as they exceed the limit.
            flight = total * slots / (tiles * bandwidth)
            stages = min(stages, max(2, int(_MAX_FLIGHT_TIME / flight)))
            traffic = max(1, stages * flight / _MAX_FLIGHT_TIME)
        # L2 reads whole 32-byte sectors, 16 channels of a pixel.
        loaded = op.stage_bytes * max(1, 16 // op.cta_c)
        # The consumers read one stage while the others load.
        wait = _LATENCY * bandwidth / ctas / (stages - 1)
        work = _LOAD_COST * (op.cta_c + _LOAD_CHANNELS) * op.work
        # A CTA waits one more tile for its first. CTAs beyond the SMs wait for a whole
        # round, and the CTAs of an SM share its rate.
        rounds = cute.ceil_div(run, slots) * cute.ceil_div(c_tiles, ctas) + 1
        cost = rounds * op.per_sm * (traffic * loaded + work + wait)
        if best is None or cost < best[0]:
            best = cost, replace(op, stages=stages), slots, launches
    if best is None:
        raise NotImplementedError(f"no {kind} tile fits a {kernel} filter with stride {stride}")
    return best[1:]

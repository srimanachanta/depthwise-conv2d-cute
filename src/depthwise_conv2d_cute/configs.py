"""Tile selection.

Every candidate tiling is scored with a small cost model and the cheapest
feasible one wins. The models reuse the kernels' own geometry, count the
work a tiling issues (including the work wasted on tile padding) and its
DRAM and L2 traffic. Shared memory and register limits constrain
feasibility. Their rates are fitted to H100 timings of every candidate on
the benchmark layers, for the ranking rather than absolute time.

The plan depends on the problem shape, but only through the tile it picks:
shapes that pick the same tile share one compiled kernel.
"""

import functools
import itertools
import math
from dataclasses import dataclass, replace

import cutlass.cute as cute
import torch

from .kernels import _ELT, MmaTile, WgradTile, _Toeplitz, _WgradGeometry

_SCHEDULERS = 4
_SMEM_RESERVED = 1024
# DRAM moves 64-byte blocks: a CTA reading fewer contiguous channel bytes
# per pixel wastes the rest of each block.
_DRAM_ACCESS_BYTES = 64


@dataclass(frozen=True)
class Device:
    sms: int
    smem_per_block: int
    clock_hz: float
    dram_bytes_per_s: float
    l2_bytes: int

    @staticmethod
    @functools.cache
    def get(index: int) -> "Device":
        p = torch.cuda.get_device_properties(index)
        return Device(
            sms=p.multi_processor_count,
            smem_per_block=p.shared_memory_per_block_optin,
            clock_hz=p.clock_rate * 1e3,
            dram_bytes_per_s=2 * p.memory_clock_rate * 1e3 * p.memory_bus_width / 8,
            l2_bytes=p.L2_cache_size,
        )


@dataclass(frozen=True)
class Problem:
    kind: str
    kh: int
    kw: int
    sh: int
    sw: int
    ph: int
    pw: int
    n: int
    c: int
    h: int
    w: int
    ho: int
    wo: int

    @property
    def pad_phase(self) -> tuple[int, int]:
        """Padding modulo the stride, (h, w), which the input gradient's kernel bakes in."""
        return (self.ph % self.sh, self.pw % self.sw) if self.kind == "dgrad" else (0, 0)

    @property
    def dram_bytes(self) -> int:
        """Bytes of the pass's input and output activations."""
        return self.n * self.c * _ELT * (self.h * self.w + self.ho * self.wo)


@dataclass(frozen=True)
class Plan:
    tile: MmaTile | WgradTile
    ctas: int
    pad_phase: tuple[int, int]


def _fit_stages(tile, geometry, smem_limit: int, max_stages: int, two_groups: bool, depth=None):
    """``geometry(tile)`` with the most stages that fit, preferring two consumer groups.

    A second group overlaps its math with the other's loads and epilogue.
    Each group needs two stages: one would serialize its loads and math.
    ``depth`` caps the stages per group.
    """
    for groups in (2, 1) if two_groups else (1,):
        most = max_stages if depth is None else min(max_stages, depth * groups)
        for stages in range(most // groups * groups, 2 * groups - 1, -groups):
            geo = geometry(replace(tile, stages=stages, groups=groups))
            if geo.smem_bytes() + _SMEM_RESERVED <= smem_limit:
                return geo
    return None


def _narrow(cta_c: int, pb: Problem, limit: int = _DRAM_ACCESS_BYTES) -> bool:
    """Whether a channel tile reads fewer bytes per pixel than ``limit`` and C allows."""
    return cta_c * _ELT < min(limit, pb.c * _ELT)


# Filter and accumulator registers a tensor-core consumer holds without
# spilling; calibrated on sm90 builds, where 7x7 filters with vr=2 spill.
_MMA_LIVE_REGS = 144
# Consumer warps per SM: two per scheduler leave each warp ~240 registers.
_MMA_WARPS = 8
_MMA_MAX_STAGES = 16
# A group's third stage costs 2 to 3% on H100 once a stage is this large,
# whatever the steps per worker. Smaller stages gain from depth when a worker
# runs many more steps than its ring holds.
_MMA_BIG_STAGE_BYTES = 56 * 1024
# The rest are fitted to H100 timings of every candidate on the benchmark layers,
# for the tile ranking rather than absolute time: the consumer issue rate, DRAM
# and L2 rates relative to peak DRAM, the cost of 64-byte instead of 128-byte
# pixels, and the share of the shorter of memory and math time that does not overlap.
_MMA_ISSUE = 0.3
_MMA_DRAM = 0.95
_MMA_L2 = 2.0
_MMA_NARROW_PIXEL = 1.1
_MMA_OVERLAP_LOSS = 0.5
# One store warp's TMA store rate relative to an SM's share of DRAM bandwidth,
# fitted to H100 timings of every candidate on the stride-2 input gradients;
# 0.7 to 0.8 rank those best and leave every other plan unchanged.
_MMA_STORE = 0.75


def _mma_instrs(geo: _Toeplitz) -> int:
    """Instructions one consumer warp issues per pixel tile, counted from sm90 SASS."""
    t = geo.tile
    hmma = t.cw * t.nwb * geo.k_groups * geo.kh * t.vr
    loads = geo.rows * 2 * geo.blocks
    stores = geo.phases * t.vr * t.nwb
    # Two moves assemble each A operand, each load needs three address
    # instructions and one permute per channel, and staging converts and
    # stores every output pair.
    return 3 * hmma + 4 * loads + geo.rows * geo.blocks * t.cw + stores * (2 * t.cw + 4) + 20


def _block_widths(pb: Problem) -> list[int]:
    """Output columns per block worth trying: eight, and for the forward pass the
    most whose input window fits each smaller count of k16 steps."""
    widths = {8}
    if pb.kind == "fwd":
        for k_groups in range(1, cute.ceil_div(7 * pb.sw + pb.kw, 16)):
            widths.add((16 * k_groups - pb.kw) // pb.sw + 1)
    return sorted(w for w in widths if w > 0)


def _mma_candidates(pb: Problem, smem_limit: int, narrow_ok: bool = False):
    transposed = pb.kind == "dgrad"
    # Transposed tiles start on whole dy columns.
    nwb = pb.sw // math.gcd(8, pb.sw) if transposed else 1

    def geometry(t):
        return _Toeplitz(pb.kh, pb.kw, pb.sh, pb.sw, t, transposed, pb.pad_phase)

    for nw in _block_widths(pb):

        def live(cw, vr, nw=nw):
            return geometry(MmaTile(nwb=nwb, cw=cw, cta_c=64, vr=vr, nw=nw)).live_regs()

        # The largest channel run per lane whose filter fragments fit beside the accumulators.
        cw = next((v for v in (8, 4, 2, 1) if live(v, 1) <= _MMA_LIVE_REGS), None)
        if cw is None:
            continue

        shapes = itertools.product((16, 32, 64), (1, 2, 4, 8), (1, 2), (1, 2, 4))
        for cta_c, pairs, vr, wtiles in shapes:
            warps = cta_c // cw
            if cta_c < cw or warps > _MMA_WARPS or live(cw, vr) > _MMA_LIVE_REGS:
                continue
            # Narrow channel runs need narrow tiles to keep within _MMA_WARPS.
            narrow_limit = min(_DRAM_ACCESS_BYTES, _MMA_WARPS * cw * _ELT)
            if not narrow_ok and _narrow(cta_c, pb, narrow_limit):
                continue
            t = MmaTile(nwb=nwb, pairs=pairs, cw=cw, cta_c=cta_c, wtiles=wtiles, vr=vr, nw=nw)
            big = math.prod(geometry(t).in_box) * _ELT >= _MMA_BIG_STAGE_BYTES
            two_groups = 2 * warps <= _MMA_WARPS
            geo = _fit_stages(
                t, geometry, smem_limit, _MMA_MAX_STAGES, two_groups, 2 if big else None
            )
            if geo is not None:
                yield geo


def _launch(geo, item_shape, pb: Problem, dev: Device):
    """(CTAs, channel tiles, workers per channel tile, steps per worker) of a tiling's launch."""
    ctas = geo.tile.launch_ctas(pb.c, math.prod(item_shape), dev.sms)
    return (ctas, *geo.tile.schedule(pb.c, ctas, item_shape)[:3])


def _mma_cost(geo: _Toeplitz, pb: Problem, dev: Device) -> tuple[float, int]:
    """Estimated seconds and CTAs for one tensor-core tiling."""
    t = geo.tile
    out_w, out_h = (pb.w, pb.h) if pb.kind == "dgrad" else (pb.wo, pb.ho)
    item_shape = geo.pixel_tiles(out_w, out_h, pb.n)
    items = math.prod(item_shape)
    ctas, ctiles, _, steps = _launch(geo, item_shape, pb, dev)
    # Both groups of an SM share its schedulers, and fewer warps hide less latency.
    issue = t.groups * steps * t.wtiles * t.warps * _mma_instrs(geo)
    issue /= min(1.0, t.groups * t.warps / _MMA_WARPS)
    stage_bytes = math.prod(geo.in_box) * _ELT
    narrow = _MMA_NARROW_PIXEL if t.cta_c * _ELT < 128 else 1.0
    dram = pb.dram_bytes / _MMA_DRAM
    l2 = ctiles * items * stage_bytes / _MMA_L2
    # A group's store warp drains one TMA store at a time, which caps its
    # output rate; this binds when the output outweighs the input.
    store = steps * t.wtiles * math.prod(geo.out_tile) * _ELT * dev.sms
    memory = max(narrow * max(dram, l2), store / _MMA_STORE) / dev.dram_bytes_per_s
    math_time = issue / (_SCHEDULERS * _MMA_ISSUE) / dev.clock_hz
    overlapped = max(memory, math_time) + _MMA_OVERLAP_LOSS * min(memory, math_time)
    # Every worker waits for its first stage, and the last step's math runs
    # after the last load, so few large steps expose more of both.
    startup = ctas * t.groups * stage_bytes / dev.dram_bytes_per_s
    return overlapped + startup + math_time / steps, ctas


# Fitted to H100 timings of every candidate on the benchmark layers, for the
# tile ranking rather than absolute time: DRAM's and L2's rates relative to
# peak DRAM, how much both slow down as the stages in flight fill L2, the
# cycles a shared memory wavefront takes, the seconds a stage's load takes at
# least, and the share of a step's math that runs after the last load.
_WGRAD_DRAM = 1.25
_WGRAD_L2 = 10.0
_WGRAD_IN_FLIGHT = 0.45
_WGRAD_WAVEFRONT = 0.28
_WGRAD_STAGE_LATENCY = 0.6e-6
_WGRAD_TAIL = 0.75
_WGRAD_MAX_STAGES = 4


def _wgrad_candidates(pb: Problem, smem_limit: int):
    def geometry(t):
        # The bias only adds a column to the partial sums, so it leaves the cost alone.
        return _WgradGeometry(pb.kh, pb.kw, pb.sh, pb.sw, t, has_bias=False)

    columns = geometry(WgradTile(8)).column_steps(pb.w, pb.wo, pb.pw)
    widths = range(8, min(cute.round_up(columns, 8), 128) + 1, 8)
    for cta_c, tw, th, tn in itertools.product((8, 16, 32), widths, (2, 4, 8), (1, 2, 4)):
        if _narrow(cta_c, pb):
            continue
        t = WgradTile(tw, th, tn, cta_c=cta_c)
        geo = _fit_stages(t, geometry, smem_limit, _WGRAD_MAX_STAGES, True)
        if geo is not None:
            yield geo


def _wgrad_cost(geo: _WgradGeometry, pb: Problem, dev: Device) -> tuple[float, int]:
    """Estimated seconds and CTAs for one weight gradient tiling."""
    t = geo.tile
    item_shape = geo.pixel_tiles(pb.w, pb.wo, pb.ho, pb.n, pb.pw)
    items = math.prod(item_shape)
    ctas, ctiles, slots, steps = _launch(geo, item_shape, pb, dev)
    stage_bytes = (math.prod(geo.in_box) + math.prod(geo.dy_box)) * _ELT
    in_flight = ctas * t.stages * stage_bytes / dev.l2_bytes
    memory = pb.dram_bytes / _WGRAD_DRAM + ctiles * items * stage_bytes / _WGRAD_L2
    memory *= (1 + _WGRAD_IN_FLIGHT * in_flight) / dev.dram_bytes_per_s
    # The launch ends with its busiest worker.
    memory *= steps * slots / items
    # An SM's groups share its shared memory, which bounds their math. A group
    # cannot take stages faster than its ring turns their loads around.
    step_math = t.groups * geo.stage_wavefronts() * _WGRAD_WAVEFRONT / dev.clock_hz
    step = max(step_math, _WGRAD_STAGE_LATENCY * t.groups / t.stages)
    return memory + steps * step + _WGRAD_TAIL * step_math, ctas


def _best(candidates, cost, pb: Problem, dev: Device) -> Plan:
    best, best_cost = None, math.inf
    for geo in candidates:
        seconds, ctas = cost(geo, pb, dev)
        if seconds < best_cost:
            best_cost, best = seconds, Plan(geo.tile, ctas, pb.pad_phase)
    if best is None:
        raise NotImplementedError(f"no tiling fits a {pb.kh}x{pb.kw} filter on this device")
    return best


@functools.cache
def _plan(pb: Problem, device_index: int) -> Plan:
    dev = Device.get(device_index)
    if pb.kind == "wgrad":
        return _best(_wgrad_candidates(pb, dev.smem_per_block), _wgrad_cost, pb, dev)
    # Strided K5 and K7 boxes leave no 64-byte tile within the ~100 KB of
    # shared memory of consumer GPUs, and narrower pixels beat no kernel.
    candidates = list(_mma_candidates(pb, dev.smem_per_block))
    candidates = candidates or _mma_candidates(pb, dev.smem_per_block, narrow_ok=True)
    return _best(candidates, _mma_cost, pb, dev)


def select_plan(kind: str, x_shape, y_shape, kernel, stride, padding, device) -> Plan:
    """Plan for ``kind`` (fwd, dgrad or wgrad) with x ``(N, C, H, W)`` and y ``(N, C, Ho, Wo)``."""
    n, c, h, w = x_shape
    pb = Problem(kind, *kernel, *stride, padding[0], padding[1], n, c, h, w, y_shape[2], y_shape[3])
    return _plan(pb, torch.device(device).index or 0)

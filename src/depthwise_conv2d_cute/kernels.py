"""CuTe DSL depthwise conv2d kernels for channels_last activations (sm90+).

Tensors arrive with their PyTorch logical shapes: activations ``(N, C, H, W)``
with channels_last strides and weights ``(C, 1, KH, KW)``. Kernels view
activations as ``(C, W, H, N)``, which is column-major in memory, so the
contiguous channel mode leads every layout and TMA box.

Every pass runs on tensor cores (``mma.sync`` m16n8k16 with fp32
accumulation) in a persistent, warp-specialized kernel. A producer streams
each work tile's input box (tile plus convolution halo) into a shared memory
ring with TMA, which zero fills whatever hangs over the tensor edge and so
implements the padding. Consumer groups take turns on the stages, and each
warp owns a run of a tile's channels. The convolution of one channel becomes
a matrix product against a banded (Toeplitz) matrix of the filter
(:class:`_Toeplitz`) or of dy (:class:`_WgradGeometry`).
"""

import itertools
import math
from dataclasses import dataclass
from typing import ClassVar

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float32, Int32, Uint16, Uint32
from cutlass.block import block_copy
from cutlass.cute.nvgpu import cpasync

_CONSUMER_BARRIER = 1
# Bytes per element: the m16n8k16 atom takes only 16-bit types.
_ELT = 2


@cute.jit
def _fetch_filter(
    mW, c_cta, n: cutlass.Constexpr, tidx, taps: cutlass.Constexpr, threads: cutlass.Constexpr
):
    """This thread's share of the taps starting at ``c_cta``, zero beyond the last channel."""
    total = cute.size(mW)
    gW = cute.make_tensor(mW.iterator, cute.make_layout(total))
    vals = cute.make_rmem_tensor((cute.ceil_div(n, threads),), mW.element_type)
    # Unrolled so every thread issues all its loads before the first store waits on one.
    for j in cutlass.range_constexpr(cute.ceil_div(n, threads)):
        g = c_cta * taps + tidx + j * threads
        vals[j] = mW.element_type(0)
        if g < total:
            vals[j] = gW[g]
    return vals


@cute.jit
def _put_filter(vals, sW, tidx, threads: cutlass.Constexpr):
    for j in cutlass.range_constexpr(cute.size(vals)):
        i = tidx + j * threads
        if i < cute.size(sW):
            sW[i] = vals[j]


@cute.jit
def _fetch_bias(mB, c0, n: cutlass.Constexpr):
    """fp32 bias of the ``n`` channels from ``c0`` on, zero without one or past the last channel."""
    rB = cute.make_rmem_tensor((n,), Float32)
    rB.fill(0.0)
    if cutlass.const_expr(mB is not None):
        for v in cutlass.range_constexpr(n):
            if c0 + v < mB.shape[0]:
                rB[v] = mB[c0 + v].to(Float32)
    return rB


def _cwhn(t: cute.Tensor) -> cute.Tensor:
    return cute.make_tensor(t.iterator, cute.select(t.layout, mode=[1, 3, 2, 0]))


def _block_at(t: cute.Tensor, origin: tuple, shape: tuple) -> cute.Tensor:
    """The ``shape`` block of ``t`` whose first element is at ``origin`` (which may be negative)."""
    return cute.local_tile(cute.domain_offset(origin, t), shape, (0,) * len(shape))


def _swizzle_bits(pixel_bytes: int) -> int:
    """TMA swizzle of a box whose inner (channel) mode spans ``pixel_bytes``: log2(span / 16)."""
    return {16: 0, 32: 1, 64: 2, 128: 3}[pixel_bytes]


def _make_tma(op, tensor: cute.Tensor, box: tuple, swizzle_bits: int = 0):
    """``(atom, tma_tensor)`` moving ``box`` tiles of a ``(C, W, H, N)`` tensor to or from smem."""
    swizzle = cute.make_swizzle(swizzle_bits, 4, 3)
    smem_layout = cute.make_composed_layout(swizzle, 0, cute.make_layout(box))
    return cpasync.make_tiled_tma_atom(op, tensor, smem_layout, box)


def _ring_strides(box: tuple, swizzle_bits: int = 0, split_images: bool = False):
    """(image, stage) element strides of a ring of ``(C, W, H, N)`` boxes.

    Stages start on the swizzle's period, which without a swizzle is the 128
    bytes a TMA address needs. With ``split_images`` every image does, so one
    TMA can fill each.
    """
    period = (128 << swizzle_bits) // _ELT
    image = math.prod(box[:3])
    if split_images:
        image = cute.round_up(image, period)
    return image, cute.round_up(image * box[3], period)


def _allocate_ring(
    smem, box: tuple, stages: int, dtype, swizzle_bits: int = 0, split_images: bool = False
) -> cute.Tensor:
    """``(*box, stages)`` smem tensor with the strides of :func:`_ring_strides`."""
    c, w, _, _ = box
    strides = (1, c, c * w, *_ring_strides(box, swizzle_bits, split_images))
    layout = cute.make_layout((*box, stages), stride=strides)
    swizzle = cute.make_swizzle(swizzle_bits, 4, 3)
    return smem.allocate_tensor(dtype, layout, 128 << swizzle_bits, swizzle)


def _unswizzled(ring: cute.Tensor):
    """Base pointer of a swizzled ring, for addresses swizzled by hand."""
    return cute.recast_ptr(ring.iterator, None, ring.element_type)


def _release(stage):
    """Hand a consumed stage back to the producer.

    The fence orders this thread's reads of the stage before the TMA writes
    that refill it, which belong to another (the async) proxy. Without it a
    refill can land under reads still in flight.
    """
    cute.arch.fence_view_async_shared()
    stage.release()


def _tma_copy(atom, src: cute.Tensor, dst: cute.Tensor, **kwargs):
    """Move one ``(C, W, H, N)`` box."""
    block_copy(atom, cute.group_modes(src, 0), cute.group_modes(dst, 0), **kwargs)


def _mma_atom(dtype):
    return cute.make_mma_atom(cute.nvgpu.warp.MmaF16BF16Op(dtype, Float32, (16, 8, 16)))


def _mma_lane():
    """``(p, q)`` of this thread in an m16n8k16.

    Its A and C fragments hold rows ``p`` and ``p + 8`` and its B fragment
    column ``p``. A and B hold k ``2q, 2q + 1`` of each k8 half, and C holds
    columns ``2q, 2q + 1``.
    """
    lane = cute.arch.lane_idx()
    return lane // 4, lane % 4


def _make_pipeline(stages: int, consumer_warps: int, dtype, *boxes):
    return pipeline.PipelineTmaAsync.create(
        num_stages=stages,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, consumer_warps),
        tx_count=sum(cute.size_in_bytes(dtype, cute.make_layout(box)) for box in boxes),
        # Counts one arrival per consumer warp, which is what release() signals.
        enable_multicast_signaling=True,
    )


# Registers of the TMA producer warpgroup; setmaxnreg hands the rest to the consumers.
_PRODUCER_REGS = 24
_REGS_PER_SM = 64 * 1024
# Output buffers per consumer group: a tile's TMA store reads one while the
# next tile is staged in the other.
_STORE_STAGES = 2


class _Groups:
    """Warp roles and work schedule shared by the tile classes.

    ``producer_warps`` warps feed stages to ``groups`` consumer groups, each
    of ``cta_c // cw`` warps owning ``cw`` channels of the stage. A worker
    (one group of one CTA) owns a channel tile and the pixel tiles of its
    slot: ``slot``, ``slot + slots``, ...
    """

    producer_warps: ClassVar[int]

    def _check_groups(self):
        assert self.cta_c in (8, 16, 32, 64)
        assert self.cw > 0
        assert self.cta_c % self.cw == 0
        assert self.groups > 0
        # Each group owns the stages it consumes. A stage shared by two groups
        # lets the one that runs ahead pass a full barrier's parity wait a
        # phase early.
        assert self.stages % self.groups == 0, "stages must be a multiple of groups"

    @property
    def warps(self) -> int:
        """Warps per consumer group."""
        return self.cta_c // self.cw

    @property
    def num_threads(self) -> int:
        """Consumer threads."""
        return 32 * self.warps * self.groups

    @property
    def threads(self) -> int:
        """Threads of a CTA."""
        return 32 * self.producer_warps + self.num_threads

    def launch_ctas(self, channels: int, items: int, sms: int) -> int:
        """CTAs of a persistent launch over ``items`` pixel tiles of each channel tile.

        At most one per SM or per worker's share of the work, and enough for
        every channel tile to have a worker.
        """
        ctiles = cute.ceil_div(channels, self.cta_c)
        ctas = min(sms, cute.ceil_div(ctiles * items, self.groups))
        return max(ctas, cute.ceil_div(ctiles, self.groups))

    def workers(self, channels, ctas):
        """(channel tiles, workers per channel tile) of a launch on ``ctas`` CTAs."""
        ctiles = cute.ceil_div(channels, self.cta_c)
        return ctiles, ctas * self.groups // ctiles

    def schedule(self, channels, ctas, item_shape):
        """(channel tiles, workers of each, steps per worker, ``item_shape``) of a launch."""
        ctiles, slots = self.workers(channels, ctas)
        return ctiles, slots, cute.ceil_div(math.prod(item_shape), slots), item_shape

    def worker(self, cta, group, ctiles, slots):
        """(channel tile, slot) of consumer group ``group`` of CTA ``cta``.

        CTAs past the last whole set of workers get slot ``slots``, which owns
        no pixel tiles, rather than wrapping to slot 0.
        """
        return cute.idx2crd(cta * self.groups + group, (ctiles, slots + 1))

    def pixel_tile(self, cta, group, k, schedule):
        """(channel tile, w, h, n) of step ``k`` of consumer group ``group`` of CTA ``cta``.

        A worker without a slot or past its last pixel tile gets one past the
        batch, where TMA clips stores and zero fills loads. idx2crd alone
        would wrap back to item zero.
        """
        ctiles, slots, _, item_shape = schedule
        tile_c, slot = self.worker(cta, group, ctiles, slots)
        item = slot + k * slots
        bw, bh, bn = cute.idx2crd(item, item_shape)
        valid = (slot < slots) & (item < math.prod(item_shape))
        return tile_c, bw, bh, cutlass.select_(valid, bn, item_shape[2])

    def launch(self, kernel, ctas, stream):
        """Launch ``kernel`` on ``ctas`` persistent CTAs, at most one per SM."""
        kernel.launch(
            grid=(ctas, 1, 1),
            block=(self.threads, 1, 1),
            max_number_threads=[self.threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )

    def consumer(self, warp, tidx):
        """(group, thread index in the group, first channel of the warp) of a consumer thread."""
        w = warp - self.producer_warps
        group = w // self.warps
        gtid = tidx - 32 * (self.producer_warps + group * self.warps)
        return group, gtid, cute.assume(w % self.warps * self.cw, divby=self.cw)


@dataclass(frozen=True)
class MmaTile(_Groups):
    """Warp tiling of the tensor-core forward and input gradient.

    Consumer groups take turns on the stages, so one group's epilogue and
    stalls overlap another's math. Each of a group's warps owns ``cw`` of the
    stage's ``cta_c`` channels over its whole pixel tile: ``nwb`` blocks of
    ``nw`` output columns by ``2 * pairs * vr`` rows in each of ``8 // pairs``
    images. A stage holds a row of ``wtiles`` such tiles, so neighbours share
    their halo in shared memory instead of each fetching it from L2.
    """

    nwb: int
    pairs: int = 8
    stages: int = 4
    cw: int = 8
    groups: int = 2
    cta_c: int = 32
    wtiles: int = 1
    vr: int = 1
    # Output columns of a block: an m16n8k16 has eight, and a strided forward
    # block that uses fewer can keep its input window within one k16 step.
    nw: int = 8

    # A warpgroup, so setmaxnreg can move its registers to the consumers.
    producer_warps: ClassVar[int] = 4

    def __post_init__(self):
        self._check_groups()
        assert self.pairs in (1, 2, 4, 8)
        # Warps 1 to 3 of the producer warpgroup each store one group's tiles.
        assert self.groups < 4
        assert 1 <= self.nw <= 8
        assert self.nw == 8 or self.nwb == 1, "a block after a narrow one starts off the k8 grid"

    @property
    def images(self) -> int:
        return 8 // self.pairs

    @property
    def consumer_regs(self) -> int | None:
        # Register redistribution requires whole warpgroups. Up to 256 threads
        # already have the full per-thread allowance without redistribution.
        if self.num_threads <= 128 or self.num_threads % 128:
            return None
        launch = _REGS_PER_SM // self.threads // 8 * 8
        spare = self.threads * launch - 32 * self.producer_warps * _PRODUCER_REGS
        return min(256, spare // self.num_threads // 8 * 8)


def _lane_pixels(t: MmaTile, rstep: int, box_w: int, box_h: int, u: int, kb: int, hi: int):
    """Box pixel each lane reads for input row ``u``, k8 block ``kb`` and column half ``hi``."""
    pixels = []
    for lane in range(32):
        p, q = divmod(lane, 4)
        n, pr = divmod(p, t.pairs)
        row = rstep * 2 * t.vr * pr + u
        pixels.append((n * box_h + row) * box_w + 8 * kb + q + 4 * hi)
    return pixels


def _smem_wavefronts(t: MmaTile, rstep: int, box_w: int, box_h: int) -> int:
    """Shared memory wavefronts of one warp's A-row load, swizzle and bank conflicts included."""
    pixel_bytes, load_bytes = t.cta_c * _ELT, t.cw * _ELT
    swz = _swizzle_bits(pixel_bytes)
    lanes_per_phase = 128 // load_bytes
    worst = 0
    for u, hi in ((0, 0), (1, 1)):
        addrs = [
            _swizzled(pix * pixel_bytes, swz)
            for pix in _lane_pixels(t, rstep, box_w, box_h, u, 0, hi)
        ]
        total = 0
        for ph in range(0, 32, lanes_per_phase):
            banks = {}
            for a in addrs[ph : ph + lanes_per_phase]:
                for b in range(a, a + load_bytes, 4):
                    banks.setdefault(b // 4 % 32, set()).add(b // 128)
            total += max(len(v) for v in banks.values())
        worst = max(worst, total)
    return worst


def _swizzled(addr: int, bits: int) -> int:
    # Swizzle<bits, 4, 3> on byte addresses: XOR the 16-byte chunk with the 128-byte row.
    return addr ^ (((addr >> 7) & ((1 << bits) - 1)) << 4)


class _Producer:
    """TMA producer warp of a persistent kernel.

    It fills one stage per step for each consumer group of its CTA, in the
    order the groups take their stages. ``_load_stage`` issues the TMA loads
    of a stage.
    """

    @cute.jit
    def _produce(self, pipe, schedule, atoms, loads):
        t = self.tile
        cta, _, _ = cute.arch.block_idx()
        for atom in atoms:
            cpasync.prefetch_descriptor(atom)
        prod = pipe.make_producer()
        for k in cutlass.range(schedule[2], unroll=1):
            for g in cutlass.range_constexpr(t.groups):
                tile_c, bw, bh, bn = t.pixel_tile(cta, g, k, schedule)
                stage = prod.acquire_and_advance()
                self._load_stage(stage, tile_c * t.cta_c, bw, bh, bn, *loads)
        prod.tail()


class _Toeplitz:
    """Geometry of the tensor-core form, shared by the kernel and the planner.

    For one channel and filter row ``i`` an 8-column block of output rows is
    a banded matrix product: ``y[h, o] += x[s*h + i, s*o + j] * w[i, j]``
    multiplies the 16 input columns a k16 step covers by ``B[k, o] = w[i, k - s*o]``.
    An ``m16n8k16`` takes 16 output rows: a lane holds two vertically adjacent
    ones, so the input rows it loads serve both. Its k-pair (2q, 2q+1) reads
    columns (q, q+4) of a pair of 4-column units, which spreads the warp's
    loads over the banks; ``B`` uses the same column order.

    The input gradient (``transposed``) is the transposed product: ``dx[X]``
    sums ``dy[(X + pad - j) / s] * w[j]`` over the taps ``j`` that divide
    evenly. Along columns, ``B[k, o]`` holds every tap of matching parity, and
    each output block's k16 window starts on a 4-column unit. Along rows, the
    output rows of one phase ``X % s`` take the same taps: a stride-1
    correlation over about ``kh / s`` dy rows per phase, all within one
    window. Tiles start on multiples of ``s``, so the taps of each phase
    depend only on ``pad_phase``, the padding modulo the stride, (h, w).
    """

    def __init__(self, kh, kw, sh, sw, tile: MmaTile, transposed=False, pad_phase=(0, 0)):
        self.kh, self.kw, self.sh, self.sw, self.tile = kh, kw, sh, sw, tile
        self.transposed, self.pad_phase = transposed, pad_phase
        self.taps = kh * kw
        nwb, nw = tile.nwb, tile.nw
        if transposed:
            assert nw == 8, "the input gradient's output blocks are whole k8 blocks"
            assert 8 * nwb % sw == 0, "output tiles start on whole dy columns"
            lh, lw = pad_phase
            # The first dy row and column any phase reads, relative to (X + pad) // s.
            self.row_lo, col_lo = -((kh - 1 - lh) // sh), -((kw - 1 - lw) // sw)
            self.phases, self.rstep = sh, 1
            self.window = (sh - 1 + lh) // sh - self.row_lo + 1
            # The k16 window of block wb starts this many columns past its 4-column unit.
            self.shifts = sorted({4 * (2 * wb % sw) for wb in range(nwb)})
            self.col_lo, self.col_off = col_lo, lw - sw * col_lo
            last = max((r + 7 + self.col_off) // sw for r in self.shifts)
            # dy columns between a stage's pixel tiles.
            self.span = 8 * nwb // sw
            self.width = (8 * nwb - 1 + lw) // sw - col_lo + 1
        else:
            self.phases, self.rstep, self.window = 1, sh, kh
            self.shifts = [0]
            last = (nw - 1) * sw + kw - 1
            # Input columns between a stage's pixel tiles.
            self.span = nw * sw * nwb
            self.width = self.span - sw + kw
        self.k_groups = cute.ceil_div(last + 1, 16)
        self.blocks = cute.ceil_div(self.start_unit(nwb - 1) + 4 * self.k_groups, 2)
        self.rows = self.window + self.rstep * (2 * tile.vr - 1)
        box_h = self.rstep * (2 * tile.pairs * tile.vr - 1) + self.window
        need = self.width + self.span * (tile.wtiles - 1)
        rs = self.rstep
        box_w = min(range(need, need + 4), key=lambda w: _smem_wavefronts(tile, rs, w, box_h))
        self.in_box = (tile.cta_c, box_w, box_h, tile.images)
        self.out_tile = (tile.cta_c, nw * nwb, self.phases * 2 * tile.pairs * tile.vr, tile.images)
        self.swizzle = _swizzle_bits(tile.cta_c * _ELT)

    def live_regs(self) -> int:
        """Filter fragment and accumulator registers of one consumer lane."""
        t = self.tile
        filters = 2 * self.kh * t.cw * self.k_groups * len(self.shifts)
        return filters + 4 * t.cw * t.vr * self.phases

    def start_unit(self, wb: int) -> int:
        """First 4-column input unit of output block ``wb``'s k16 window."""
        return 2 * wb // self.sw if self.transposed else 2 * self.sw * wb

    def shift(self, wb: int) -> int:
        """Index into ``shifts`` of output block ``wb``'s B fragments."""
        return self.shifts.index(4 * (2 * wb % self.sw)) if self.transposed else 0

    def row_taps(self, u: int):
        """(row pair, phase, filter row) of each product whose bottom rows read input row ``u``."""
        for j, ph in itertools.product(range(self.tile.vr), range(self.phases)):
            i = u - self.rstep * (2 * j + 1)
            if not 0 <= i < self.window:
                continue
            tap = ph + self.pad_phase[0] - self.sh * (i + self.row_lo) if self.transposed else i
            if 0 <= tap < self.kh:
                yield j, ph, tap

    def in_origin(self, out_w, out_h, pad_w, pad_h):
        """Input box origin (w, h) of the stage whose output starts at ``(out_w, out_h)``."""
        if self.transposed:
            in_w = out_w // self.sw + pad_w // self.sw + self.col_lo
            return in_w, out_h // self.sh + pad_h // self.sh + self.row_lo
        return out_w * self.sw - pad_w, out_h * self.sh - pad_h

    def smem_bytes(self) -> int:
        """Shared memory of the input ring, the output buffers and the filters."""
        t = self.tile
        _, in_stage = _ring_strides(self.in_box, self.swizzle)
        _, out_stage = _ring_strides(self.out_tile, self.swizzle)
        elements = t.stages * in_stage + _STORE_STAGES * t.groups * out_stage
        return (elements + t.cta_c * self.taps * t.groups) * _ELT

    def pixel_tiles(self, out_w, out_h, n):
        """(w, h, n) grid of stages covering ``n`` outputs of ``out_w`` by ``out_h``."""
        _, tw, th, tn = self.out_tile
        tw *= self.tile.wtiles
        return cute.ceil_div(out_w, tw), cute.ceil_div(out_h, th), cute.ceil_div(n, tn)


class DepthwiseConvMma(_Toeplitz, _Producer):
    """Forward pass on tensor cores, or the input gradient (``transposed``).

    Products are exact in fp32 and accumulate there. Structural zeros in the
    matrix product can propagate non-finite inputs beyond the convolution
    stencil.
    """

    @cute.jit
    def __call__(
        self,
        mIn: cute.Tensor,
        mW: cute.Tensor,
        mB: cute.Tensor | None,
        mOut: cute.Tensor,
        pad_h: Int32,
        pad_w: Int32,
        ctas: Int32,
        stream,
    ):
        assert not (self.transposed and mB is not None), "the input gradient has no bias"
        t = self.tile
        Out = _cwhn(mOut)
        load, store = cpasync.CopyBulkTensorTileG2SOp(), cpasync.CopyBulkTensorTileS2GOp()
        atom, tma_in = _make_tma(load, _cwhn(mIn), self.in_box, self.swizzle)
        out_atom, tma_out = _make_tma(store, Out, self.out_tile, self.swizzle)
        schedule = t.schedule(Out.shape[0], ctas, self.pixel_tiles(*Out.shape[1:]))
        kernel = self.kernel(atom, tma_in, out_atom, tma_out, mW, mB, pad_h, pad_w, schedule)
        t.launch(kernel, ctas, stream)

    @cute.kernel
    def kernel(
        self,
        atom: cute.CopyAtom,
        tma_in: cute.Tensor,
        out_atom: cute.CopyAtom,
        tma_out: cute.Tensor,
        mW: cute.Tensor,
        mB: cute.Tensor | None,
        pad_h: Int32,
        pad_w: Int32,
        schedule,
    ):
        t = self.tile
        ctiles, slots, _, _ = schedule
        dtype = mW.element_type
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        # Issued before the pipeline starts, so these loads are not queued behind the
        # first TMA loads of every CTA. Producer threads take group 0's coordinates,
        # which keeps their loads in bounds.
        group, gtid, c_off = t.consumer(cutlass.max(warp, t.producer_warps), tidx)
        gtid = cutlass.select_(warp < t.producer_warps, tidx, gtid)
        tile_c, _ = t.worker(cta, group, ctiles, slots)
        channel = tile_c * t.cta_c
        filt = _fetch_filter(mW, channel, t.cta_c * self.taps, gtid, self.taps, t.warps * 32)
        bias = _fetch_bias(mB, channel + c_off, t.cw)

        smem = cutlass.memory.SmemAllocator()
        ring = _allocate_ring(smem, self.in_box, t.stages, dtype, self.swizzle)
        # Like the input ring, group g owns every groups-th output buffer.
        sOut = _allocate_ring(smem, self.out_tile, _STORE_STAGES * t.groups, dtype, self.swizzle)
        sW = smem.allocate_tensor(dtype, cute.make_layout((t.cta_c * self.taps, t.groups)), 16)
        # A store warp, not a group barrier, waits for each tile's staging and its
        # store's reads, so a group's warps never wait on each other. Its barriers
        # are initialized by the input pipeline's creation below (defer_sync).
        outs = pipeline.PipelineAsync.create(
            num_stages=_STORE_STAGES * t.groups,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, t.warps),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
            defer_sync=True,
        )
        pipe = _make_pipeline(t.stages, t.warps, dtype, self.in_box)

        if warp < t.producer_warps:
            if cutlass.const_expr(t.consumer_regs is not None):
                cute.arch.setmaxregister_decrease(_PRODUCER_REGS)
            if warp == 0:
                self._produce(pipe, schedule, (atom,), (atom, tma_in, ring, pad_h, pad_w))
            elif warp <= t.groups:
                self._store(outs, out_atom, tma_out, sOut, warp - 1, schedule)
        else:
            if cutlass.const_expr(t.consumer_regs is not None):
                cute.arch.setmaxregister_increase(t.consumer_regs)
            self._consume(pipe, outs, ring, sOut, sW, filt, bias, group, gtid, c_off, schedule)

    def _load_stage(self, stage, c0, bw, bh, bn, atom, tma_in, ring, pad_h, pad_w):
        _, tw, th, tn = self.out_tile
        in_w, in_h = self.in_origin(bw * tw * self.tile.wtiles, bh * th, pad_w, pad_h)
        _tma_copy(
            atom,
            _block_at(tma_in, (c0, in_w, in_h, bn * tn), self.in_box),
            ring[None, None, None, None, stage.index],
            tma_bar_ptr=stage.barrier,
        )

    @cute.jit
    def _store(self, outs, out_atom, tma_out, sOut, group, schedule):
        """Store warp of consumer group ``group``: TMA-store each tile it stages."""
        t = self.tile
        _, tw, th, tn = self.out_tile
        cta, _, _ = cute.arch.block_idx()
        drain = outs.make_consumer()
        drain.advance(group)
        # One store at a time: a buffer goes back once its store has read it.
        stores = pipeline.PipelineTmaStore.create(
            num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp)
        )
        for k in cutlass.range(schedule[2], unroll=1):
            tile_c, bw, bh, bn = t.pixel_tile(cta, group, k, schedule)
            for b in cutlass.range(t.wtiles, unroll=1):
                staged = drain.wait()
                drain.advance(t.groups)
                origin = (tile_c * t.cta_c, (bw * t.wtiles + b) * tw, bh * th, bn * tn)
                _tma_copy(
                    out_atom,
                    sOut[None, None, None, None, staged.index],
                    _block_at(tma_out, origin, self.out_tile),
                )
                stores.producer_commit()
                stores.producer_acquire()
                staged.release()

    @cute.jit
    def _consume(self, pipe, outs, ring, sOut, sW, filt, bias, group, gtid, c_off, schedule):
        t = self.tile
        steps = schedule[2]
        dtype = sW.element_type
        group_sync = pipeline.NamedBarrier(_CONSUMER_BARRIER + group, t.warps * 32)
        p, q = _mma_lane()
        n_l, pr = p // t.pairs, p % t.pairs
        mma = _mma_atom(dtype)
        cons = pipe.make_consumer()
        cons.advance(group)
        fill = outs.make_producer()
        fill.advance(group)

        _put_filter(filt, sW[None, group], gtid, t.warps * 32)
        group_sync.wait_unaligned()
        # A B fragment (4, 1, 1) for every (k16 step, channel, filter row, window shift).
        rB = cute.make_rmem_tensor((4, 1, 1, self.k_groups, t.cw, self.kh, len(self.shifts)), dtype)
        self._build_filter(c_off, sW[None, group], p, q, rB)

        for _ in cutlass.range(steps, unroll=1):
            stage = cons.wait()
            cons.advance(t.groups)
            win = ring[None, None, None, None, stage.index]
            for b in cutlass.range(t.wtiles, unroll=1):
                # A C fragment (4, 1, 1) for every (k8 output block, channel, row pair, phase).
                acc = cute.make_rmem_tensor((4, 1, 1, t.nwb, t.cw, t.vr, self.phases), Float32)
                for c in cutlass.range_constexpr(t.cw):
                    acc[None, None, None, None, c, None, None].fill(bias[c])
                col0 = cute.assume(b * self.span, divby=self.span)
                # Channels at columns (q, q+4) of every (k8 block, input row).
                rX = cute.make_rmem_tensor((t.cw, 2, self.blocks, self.rows), dtype)
                for u in cutlass.range_constexpr(self.rows):
                    row_b = rX[None, None, None, u]
                    self._load_row(win, row_b, c_off, n_l, pr, q, u, col0)
                    for j, ph, tap in self.row_taps(u):
                        self._mma_row(
                            mma,
                            acc[None, None, None, None, None, j, ph],
                            rB[None, None, None, None, None, tap, None],
                            rX[None, None, None, u - self.rstep],
                            row_b,
                        )
                if b == t.wtiles - 1:
                    _release(stage)

                out = fill.acquire()
                fill.advance(t.groups)
                self._stage_out(sOut[None, None, None, None, out.index], acc, c_off, n_l, pr, q)
                # Orders the staging writes before the store warp's TMA reads them.
                cute.arch.fence_view_async_shared()
                out.commit()

    def _load_row(self, win, rX, c_off, n_l, pr, q, u, col0):
        """Fill ``rX``, a lane's ``(cw, 2, blocks)`` share of input row ``u``.

        The two pixels are columns (q, q+4) of a k8 block. The tile starts at
        column ``col0`` of the stage.
        """
        t = self.tile
        row = self.rstep * 2 * t.vr * pr + u
        for kb in range(self.blocks):
            for hi in range(2):
                # Columns beyond the stencil multiply structural zeros in B.
                offset = 8 * kb + 4 * hi
                if offset >= self.width:
                    rX[None, hi, kb].fill(0)
                    continue
                col = offset + q
                if offset + 4 > self.width:
                    col = cutlass.min(col, self.width - 1)
                src = _block_at(win, (c_off, col0 + col, row, n_l), (t.cw, 1, 1, 1))
                rX[None, hi, kb].store(src[None, 0, 0, 0].load())

    def _mma_row(self, mma, acc, rB, row_a, row_b):
        """One filter row: lanes' top output rows read ``row_a``, bottom ones ``row_b``."""
        for c in range(self.tile.cw):
            for wb in range(self.tile.nwb):
                for g in range(self.k_groups):
                    a = cute.make_rmem_tensor((8, 1, 1), row_a.element_type)
                    for v in range(8):
                        # The step's two k8 halves, each a pair of 4-column units.
                        unit = self.start_unit(wb) + 4 * g + 2 * (v // 4) + v % 2
                        a[v, 0, 0] = (row_a, row_b)[(v // 2) % 2][c, unit % 2, unit // 2]
                    y = acc[None, None, None, wb, c]
                    cute.gemm(mma, y, a, rB[None, None, None, g, c, self.shift(wb)], y)

    @cute.jit
    def _build_filter(self, c_off, sW, p, q, rB):
        t, taps, kh, kw = self.tile, self.taps, self.kh, self.kw
        # Keeping FP16 taps as scalars lets the compiler sink packing into the
        # pixel loop, doubling the live filter registers and spilling them.
        bits = cute.recast_tensor(sW, Uint16)
        packed = cute.recast_tensor(rB, Uint32)
        for i in cutlass.range_constexpr(kh):
            for c in cutlass.range_constexpr(t.cw):
                for g, v in itertools.product(range(self.k_groups), range(len(self.shifts))):
                    for pair in cutlass.range_constexpr(2):
                        word = Uint32(0)
                        for half in cutlass.range_constexpr(2):
                            k = 16 * g + 8 * pair + q + 4 * half
                            if cutlass.const_expr(self.transposed):
                                j = p + self.shifts[v] + self.col_off - self.sw * k
                            else:
                                j = k - self.sw * p
                            tap = i * kw + cutlass.max(0, cutlass.min(j, kw - 1))
                            tap = bits[(c_off + c) * taps + tap]
                            val = cutlass.select_((j >= 0) & (j < kw), tap, Uint16(0))
                            word = word | (Uint32(val) << (16 * half))
                        packed[pair, 0, 0, g, c, i, v] = word

    @cute.jit
    def _stage_out(self, sOut, acc, c_off, n_l, pr, q):
        """Write a lane's four pixels of every output block to ``sOut``, ``cw`` channels at a time.

        TMA clips the store at the tensor's edges, so only the columns a narrow
        block leaves out need a check.
        """
        t = self.tile
        for j, ph, wb, r, cc in itertools.product(
            range(t.vr), range(self.phases), range(t.nwb), range(2), range(2)
        ):
            frag = cute.make_rmem_tensor((t.cw,), sOut.element_type)
            for c in cutlass.range_constexpr(t.cw):
                frag[c] = acc[2 * r + cc, 0, 0, wb, c, j, ph].to(sOut.element_type)
            # Phases interleave: output row s * z + phase.
            row = self.phases * (2 * (t.vr * pr + j) + r) + ph
            col = 2 * q + cc
            dst = _block_at(sOut, (c_off, t.nw * wb + col, row, n_l), (t.cw, 1, 1, 1))
            if cutlass.const_expr(6 + cc < t.nw) or col < t.nw:
                dst[None, 0, 0, 0].store(frag.load())


@dataclass(frozen=True)
class WgradTile(_Groups):
    """Work tiling of the tensor-core weight gradient.

    A stage covers ``tw`` input column steps (``stride`` columns each) by
    ``th`` dy rows in each of ``tn`` images: the input box under those rows
    and the dy columns that pair with its columns.
    """

    tw: int
    th: int = 8
    tn: int = 1
    stages: int = 4
    cw: int = 8
    groups: int = 2
    cta_c: int = 32

    producer_warps: ClassVar[int] = 1

    def __post_init__(self):
        self._check_groups()
        assert self.th % 2 == 0, "a k16 step reads dy rows in pairs"
        assert self.tw % 8 == 0, "a k16 step reads eight input column steps"


# Filter rows are the rows of an m16n8k16, with one left for the bias gradient.
MAX_FILTER = 15
# Threads of a reduction CTA, and the partial sums a thread loads at once.
_REDUCE_THREADS = 256
_REDUCE_RUN = 8


class _WgradGeometry:
    """Geometry of the tensor-core weight gradient, shared by the kernel and the planner.

    For one channel, ``dw[i, j] = sum x[s*h + i - pad_h, s*o + j - pad_w] * dy[h, o]``
    over dy rows ``h`` and columns ``o``. Step ``t`` and phase ``f`` name input
    column ``s*t + f``, and ``n`` names the dy column ``o = t - n + shift`` that
    pairs with a step, so ``j = s*n + f - rho`` (``frame`` gives ``shift`` and
    ``rho``). An ``m16n8k16`` takes filter rows as M, ``n`` as N and two dy rows
    by eight ``t`` as K: the input rows are the A operand and a banded matrix
    of dy is B. The B fragments of a k8 block of ``t`` serve every phase. A row
    of ones in A past the filter rows yields the bias gradient.

    Tiles cover steps, which start at input column zero, so every k8 block
    holds input rather than padding. A tile's dy box reaches ``halo`` columns
    left of its steps for the band, and TMA's zero fill supplies the band
    outside dy.

    With an odd stride, input rows span an odd number of half swizzle periods
    (four pixels), so the eight filter rows of a load hit distinct banks.
    Every other stride (two rows of either box, eight pixels, an image slot,
    a stage) is whole periods, so a lane's swizzled addresses differ by plain
    offsets.
    """

    def __init__(self, kh, kw, sh, sw, tile: WgradTile, has_bias: bool):
        assert max(kh, kw) <= MAX_FILTER
        self.kh, self.kw, self.sh, self.sw, self.tile = kh, kw, sh, sw, tile
        self.has_bias = has_bias
        self.taps = kh * kw
        self.cols = self.taps + int(has_bias)
        # A worker's partial sums, padded to whole 16-byte vectors.
        self.partial = cute.round_up(tile.cta_c * self.cols, 4)
        self.phases = sw
        # Values of n with a tap, for the padding that needs the most.
        self.kwn = (kw + sw - 2) // sw + 1
        self.nblocks = cute.ceil_div(self.kwn, 8)
        self.blocks = tile.tw // 8
        # A lane of N column n reads dy from n columns left of its step.
        self.halo = 4 if self.kwn <= 5 else 8 * self.nblocks
        # Halves of M holding filter rows; with one, the bias row is constant.
        self.halves = 2 if kh > 8 else 1
        self.bias_row = 8 if self.halves == 1 else 15
        # An even stride's lanes share banks whatever the row offset, so the four
        # pixels that offset an odd stride's rows would only add traffic.
        self.in_box = (tile.cta_c, sw * tile.tw + 4 * (sw % 2), sh * (tile.th - 1) + kh, tile.tn)
        self.in_image = (*self.in_box[:3], 1)
        self.dy_box = (tile.cta_c, tile.tw + self.halo, tile.th, tile.tn)
        self.swizzle = _swizzle_bits(tile.cta_c * _ELT)
        # Each input image has its own TMA, so the lane offsets of one serve all.
        self.x_image, self.x_stage = _ring_strides(self.in_box, self.swizzle, split_images=True)
        _, self.dy_stage = _ring_strides(self.dy_box, self.swizzle)

    def frame(self, pad_w):
        """``(shift, skip, rho)`` of a launch with left padding ``pad_w``.

        N column ``shift`` pairs step ``t`` with dy column ``t``, which makes it
        the bias gradient's column: over a launch's steps it sums every dy
        column once. It has to lie in the first N block and within the halo,
        so wider padding moves the steps ``skip`` to the left, into the padding.
        ``rho`` is the tap of N column zero's first phase, negated.
        """
        lead = cute.ceil_div(pad_w, self.sw)
        shift = cutlass.min(lead, min(self.halo, 7))
        return shift, lead - shift, self.sw * lead - pad_w

    def column_steps(self, w, wo, pad_w):
        """Steps ``t`` of a launch: through the last input column and, for the bias, all of dy."""
        return cutlass.max(cute.ceil_div(w, self.sw) + self.frame(pad_w)[1], wo)

    def smem_bytes(self) -> int:
        """Shared memory of the input and dy rings."""
        return self.tile.stages * (self.x_stage + self.dy_stage) * _ELT

    def stage_wavefronts(self) -> int:
        """Shared memory wavefronts a consumer group spends on one stage."""
        t = self.tile
        dy_loads = 4 * (self.blocks + self.nblocks - 1)
        x_loads = 4 * self.blocks * self.phases * self.halves
        # A warp's 128-bit load takes four wavefronts.
        return 4 * t.warps * t.tn * t.th // 2 * (dy_loads + x_loads)

    def workspace_size(self, channels: int, ctas: int) -> int:
        """fp32 elements of the partial sums of a launch on ``ctas`` CTAs."""
        ctiles, slots = self.tile.workers(channels, ctas)
        return ctiles * slots * self.partial

    def pixel_tiles(self, w, wo, ho, n, pad_w):
        """(w, h, n) grid of stages covering ``n`` images ``w`` wide with ``wo`` by ``ho`` of dy."""
        t = self.tile
        steps = self.column_steps(w, wo, pad_w)
        return cute.ceil_div(steps, t.tw), cute.ceil_div(ho, t.th), cute.ceil_div(n, t.tn)


class DepthwiseWgradMma(_WgradGeometry, _Producer):
    """Weight (and bias) gradient on tensor cores.

    Each worker writes its fp32 partial sums to ``workspace``. A second kernel
    then adds every channel tile's partial sums in worker order and writes the
    gradients, so the result does not depend on which worker finishes first.
    One SM gathering a channel tile's sums would be bound by its own L2 traffic.
    """

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mDY: cute.Tensor,
        mDW: cute.Tensor,
        mDB: cute.Tensor | None,
        workspace: cute.Tensor,
        pad_h: Int32,
        pad_w: Int32,
        ctas: Int32,
        stream,
    ):
        t = self.tile
        X, DY = _cwhn(mX), _cwhn(mDY)
        load = cpasync.CopyBulkTensorTileG2SOp()
        x_atom, tma_x = _make_tma(load, X, self.in_image, self.swizzle)
        dy_atom, tma_dy = _make_tma(load, DY, self.dy_box, self.swizzle)
        item_shape = self.pixel_tiles(X.shape[1], *DY.shape[1:], pad_w)
        schedule = t.schedule(DY.shape[0], ctas, item_shape)
        loads = (x_atom, tma_x, dy_atom, tma_dy)
        kernel = self.kernel(*loads, workspace, pad_h, pad_w, schedule, DY.element_type)
        t.launch(kernel, ctas, stream)

        ctiles, slots, _, _ = schedule
        dw = cute.make_tensor(mDW.iterator, cute.make_layout(cute.size(mDW)))
        # A thread adds one run of a vector's partial sums, and a CTA holds whole vectors.
        run = _REDUCE_RUN * cute.ceil_div(slots, _REDUCE_THREADS * _REDUCE_RUN)
        runs = cute.ceil_div(slots, run)
        vectors = ctiles * (self.partial // 4)
        self.reduce(workspace, dw, mDB, (ctiles, slots, run, runs)).launch(
            grid=(cute.ceil_div(vectors, _REDUCE_THREADS // runs), 1, 1),
            block=(_REDUCE_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_atom: cute.CopyAtom,
        tma_x: cute.Tensor,
        dy_atom: cute.CopyAtom,
        tma_dy: cute.Tensor,
        workspace: cute.Tensor,
        pad_h: Int32,
        pad_w: Int32,
        schedule,
        dtype: cutlass.Constexpr,
    ):
        t = self.tile
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.memory.SmemAllocator()
        x_ring = _allocate_ring(smem, self.in_box, t.stages, dtype, self.swizzle, split_images=True)
        dy_ring = _allocate_ring(smem, self.dy_box, t.stages, dtype, self.swizzle)
        pipe = _make_pipeline(t.stages, t.warps, dtype, self.in_box, self.dy_box)
        if warp < t.producer_warps:
            loads = (x_atom, tma_x, dy_atom, tma_dy, x_ring, dy_ring, pad_h, pad_w)
            self._produce(pipe, schedule, (x_atom, dy_atom), loads)
        else:
            self._consume(pipe, x_ring, dy_ring, workspace, pad_w, warp, schedule)

    def _load_stage(
        self, stage, c0, bw, bh, bn, x_atom, tma_x, dy_atom, tma_dy, x_ring, dy_ring, pad_h, pad_w
    ):
        t = self.tile
        shift, skip, _ = self.frame(pad_w)
        t0, h0, n0 = bw * t.tw, bh * t.th, bn * t.tn
        x_stage = x_ring[None, None, None, None, stage.index]
        for n in range(t.tn):
            x_at = (c0, (t0 - skip) * self.sw, h0 * self.sh - pad_h, n0 + n)
            _tma_copy(
                x_atom,
                _block_at(tma_x, x_at, self.in_image),
                _block_at(x_stage, (0, 0, 0, n), self.in_image),
                tma_bar_ptr=stage.barrier,
            )
        _tma_copy(
            dy_atom,
            _block_at(tma_dy, (c0, t0 + shift - self.halo, h0, n0), self.dy_box),
            dy_ring[None, None, None, None, stage.index],
            tma_bar_ptr=stage.barrier,
        )

    @cute.jit
    def _consume(self, pipe, x_ring, dy_ring, workspace, pad_w, warp, schedule):
        t = self.tile
        ctiles, slots, steps, _ = schedule
        dtype = x_ring.element_type
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        group, _, c_off = t.consumer(warp, tidx)
        tile_c, slot = t.worker(cta, group, ctiles, slots)
        p, q = _mma_lane()
        mma = _mma_atom(dtype)
        cons = pipe.make_consumer()
        cons.advance(group)
        x_base, dy_base = (_unswizzled(ring) for ring in (x_ring, dy_ring))
        x_lane, dy_lane = self._lane_offsets(c_off, p, q)
        bias_lane = p == self.bias_row % 8
        ones = cutlass.select_(bias_lane, dtype(1.0 if self.has_bias else 0.0), dtype(0.0))

        # A C fragment (4, 1, 1) for every (channel, N block, phase).
        acc = cute.make_rmem_tensor((4, 1, 1, t.cw, self.nblocks, self.phases), Float32)
        acc.fill(0.0)
        for _ in cutlass.range(steps, unroll=1):
            stage = cons.wait()
            cons.advance(t.groups)
            xs = (x_base, stage.index * self.x_stage)
            dys = (dy_base, stage.index * self.dy_stage)
            for n in cutlass.range(t.tn, unroll=1):
                for h in cutlass.range(0, t.th, 2, unroll=1):
                    self._row_pair(mma, acc, xs, dys, x_lane, dy_lane, bias_lane, ones, n, h)
            _release(stage)

        if slot < slots:
            worker = tile_c * slots + slot
            self._store_partial(acc, workspace, worker, c_off, p, q, self.frame(pad_w))

    def _lane_offsets(self, c_off, p, q):
        """Swizzled element offsets of this lane's channel runs in stage 0, row pair 0, block 0.

        Returns the input's, per (dy row, column half, phase, filter row
        half), and dy's, per (dy row, column half). Row pairs, blocks, images
        and stages add whole swizzle periods to these, so a load costs one
        add. Indexing the swizzled rings instead swizzles every address in
        the loop, which is 3 to 6% slower at stride 1 on H100.
        """
        t, kh, sw = self.tile, self.kh, self.sw
        box_w, dy_w = self.in_box[1], self.dy_box[1]

        def swizzled(off):
            return cute.assume(_swizzled(off * _ELT, self.swizzle) // _ELT, divby=t.cw)

        def x_offset(e, hi, f, half):
            col = sw * (q + 4 * hi) + f
            row = self.sh * e + cutlass.min(p + 8 * half, kh - 1)
            return swizzled(c_off + (col + row * box_w) * t.cta_c)

        x_lane = [
            [
                [[x_offset(e, hi, f, half) for half in range(self.halves)] for f in range(sw)]
                for hi in range(2)
            ]
            for e in range(2)
        ]
        # N columns past the halo have no tap; their lanes read the halo's first column.
        col = self.halo - cutlass.min(p, self.halo) + q
        dy_lane = [
            [swizzled(c_off + (col + 4 * hi + e * dy_w) * t.cta_c) for hi in range(2)]
            for e in range(2)
        ]
        return x_lane, dy_lane

    def _load(self, stage, off):
        # One add to the aligned ring base keeps the vector's alignment provable.
        base, start = stage
        cw = self.tile.cw
        return cute.make_tensor(base + cute.assume(start + off, divby=cw), cute.make_layout(cw))

    def _load_band(self, dys, dy_lane, n, h, kb):
        """B fragments (4, 1, 1) of every channel for block ``kb`` of ``t``.

        They hold dy rows ``h, h + 1`` at box columns ``halo + 8 kb + q + 4 hi - p``.
        """
        t = self.tile
        row = t.cta_c * self.dy_box[1]
        b = cute.make_rmem_tensor((4, 1, 1, t.cw), dtype=dys[0].dtype)
        for e in range(2):
            for hi in range(2):
                off = dy_lane[e][hi] + (h + n * t.th) * row + 8 * kb * t.cta_c
                vals = cute.make_rmem_tensor((t.cw,), dys[0].dtype)
                vals.store(self._load(dys, off).load())
                # Element stores; a strided vector store into b spills.
                for c in range(t.cw):
                    b[2 * e + hi, 0, 0, c] = vals[c]
        return b

    def _load_input(self, xs, x_lane, n, h, kb, f):
        """Input elements of the A fragments of block ``kb`` and phase ``f``.

        Indexed (channel, column half, filter row half, dy row). Lanes of
        filter rows past the filter read its last row; those accumulator rows
        are never read.
        """
        t = self.tile
        xv = cute.make_rmem_tensor((t.cw, 2, 2, 2), xs[0].dtype)
        for e in range(2):
            for half in range(self.halves):
                for hi in range(2):
                    off = x_lane[e][hi][f][half] + self.sh * h * t.cta_c * self.in_box[1]
                    off += n * self.x_image + self.sw * 8 * kb * t.cta_c
                    xv[None, hi, half, e].store(self._load(xs, off).load())
        return xv

    def _a_fragment(self, xv, c, bias_lane, ones):
        """A fragment (8, 1, 1) of channel ``c``: the filter rows, then the bias row."""
        a = cute.make_rmem_tensor((8, 1, 1), xv.element_type)
        for v in range(8):
            hi, half, e = v % 2, (v // 2) % 2, v // 4
            if half == 0:
                a[v, 0, 0] = xv[c, hi, 0, e]
            elif self.halves == 1:
                a[v, 0, 0] = ones
            else:
                a[v, 0, 0] = cutlass.select_(bias_lane, ones, xv[c, hi, 1, e])
        return a

    def _row_pair(self, mma, acc, xs, dys, x_lane, dy_lane, bias_lane, ones, n, h):
        """Accumulate dy rows ``h, h + 1`` of image ``n`` against the input rows under them."""
        # N block nb of block kb pairs with the band of block kb - nb.
        b_prev = self._load_band(dys, dy_lane, n, h, -1) if self.nblocks == 2 else None
        for kb in range(self.blocks):
            b_cur = self._load_band(dys, dy_lane, n, h, kb)
            for f in range(self.phases):
                xv = self._load_input(xs, x_lane, n, h, kb, f)
                for c in range(self.tile.cw):
                    a = self._a_fragment(xv, c, bias_lane, ones)
                    for nb, b in enumerate((b_cur, b_prev)[: self.nblocks]):
                        y = acc[None, None, None, c, nb, f]
                        cute.gemm(mma, y, a, b[None, None, None, c], y)
            b_prev = b_cur

    @cute.jit
    def _store_partial(self, acc, workspace, worker, c_off, p, q, frame):
        """Write this warp's sums to the workspace as (column, channel)."""
        t, kh, kw, sw = self.tile, self.kh, self.kw, self.sw
        shift, _, rho = frame
        part = cute.make_tensor(
            workspace.iterator + worker * self.partial, cute.make_layout((self.cols, t.cta_c))
        )
        for f in cutlass.range_constexpr(self.phases):
            for nb in cutlass.range_constexpr(self.nblocks):
                for v in cutlass.range_constexpr(4):
                    i = p + 8 * (v // 2)
                    n = 8 * nb + 2 * q + v % 2
                    j = sw * n + f - rho
                    tap = (i < kh) & (j >= 0) & (j < kw)
                    col = i * kw + j
                    if cutlass.const_expr(self.has_bias and f == 0 and nb == 0):
                        bias = (i == self.bias_row) & (n == shift)
                        col = cutlass.select_(bias, self.taps, col)
                        tap = tap | bias
                    if tap:
                        for c in cutlass.range_constexpr(t.cw):
                            part[col, c_off + c] = acc[v, 0, 0, c, nb, f]

    @cute.kernel
    def reduce(self, workspace: cute.Tensor, dw: cute.Tensor, mDB: cute.Tensor | None, plan):
        """Add each channel tile's partial sums in worker order and write the gradients.

        Thread ``r`` of a 16-byte vector adds the sums of workers ``r * run`` on,
        and the vector's first thread then adds the runs in order. A warp waits
        on every load it adds, so a thread issues a run's loads before its adds
        and every load of the launch is in flight at once.
        """
        t, cols = self.tile, self.cols
        ctiles, slots, run, runs = plan
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        sums = smem.allocate_tensor(Float32, cute.make_layout((4, _REDUCE_THREADS)), 16)
        vec, r = tidx // runs, tidx % runs
        v = cta * (_REDUCE_THREADS // runs) + vec
        tile_c, v4 = v // (self.partial // 4), v % (self.partial // 4)
        live = (vec < _REDUCE_THREADS // runs) & (tile_c < ctiles)
        total = cute.make_rmem_tensor((4,), Float32)
        total.fill(0.0)
        if live:
            for first in cutlass.range(r * run, cutlass.min(slots, (r + 1) * run), _REDUCE_RUN):
                vals = cute.make_rmem_tensor((4, _REDUCE_RUN), Float32)
                for k in cutlass.range_constexpr(_REDUCE_RUN):
                    worker = tile_c * slots + cutlass.min(first + k, slots - 1)
                    off = cute.assume(worker * self.partial + 4 * v4, divby=4)
                    part = cute.make_tensor(workspace.iterator + off, cute.make_layout(4))
                    vals[None, k].store(part.load())
                for k in cutlass.range_constexpr(_REDUCE_RUN):
                    if first + k < slots:
                        total.store(total.load() + vals[None, k].load())
            sums[None, tidx].store(total.load())
        cute.arch.sync_threads()
        if live & (r == 0):
            for k in cutlass.range(1, runs, unroll=1):
                total.store(total.load() + sums[None, tidx + k].load())
            channels = cute.size(dw) // self.taps
            for e in cutlass.range_constexpr(4):
                idx = 4 * v4 + e
                col, c_l = idx % cols, idx // cols
                ch = tile_c * t.cta_c + c_l
                if (ch < channels) & (c_l < t.cta_c):
                    if col < self.taps:
                        dw[ch * self.taps + col] = total[e].to(dw.element_type)
                    elif cutlass.const_expr(mDB is not None):
                        mDB[ch] = total[e].to(dw.element_type)

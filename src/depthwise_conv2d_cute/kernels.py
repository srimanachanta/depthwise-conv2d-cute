"""CuTe DSL depthwise conv2d kernels for channels_last activations (sm90+).

Tensors arrive with their PyTorch logical shapes: activations ``(N, C, H, W)``
with channels_last strides and weights ``(C, 1, KH, KW)``. Kernels view
activations as ``(C, W, H, N)``, which is column-major in memory, so the
contiguous channel mode leads every layout and TMA box.

Every pass runs on tensor cores (``mma.sync`` m16n8k16 with fp32
accumulation). A CTA owns a tile of channels and works through pixel tiles of
it. One warp streams the input box of each pixel tile (the tile plus its
convolution halo) into a shared memory ring with TMA, which zero fills
whatever hangs over the tensor edge and so implements the padding. The CTA's
first warps, the consumers, split the channels. The convolution of one channel
becomes a matrix product against a banded (Toeplitz) matrix of the filter
(:class:`ConvMma`) or of dy (:class:`WgradMma`).
"""

import itertools
import math
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float32, Int32
from cutlass.block import block_copy
from cutlass.cute.nvgpu import cpasync

# Bytes per element: the m16n8k16 atom takes only 16-bit types.
ELT = 2


def _cwhn(t: cute.Tensor) -> cute.Tensor:
    return cute.make_tensor(t.iterator, cute.select(t.layout, mode=[1, 3, 2, 0]))


def _block_at(t: cute.Tensor, origin: tuple, shape: tuple) -> cute.Tensor:
    """The ``shape`` block of ``t`` whose first element is at ``origin`` (which may be negative)."""
    return cute.local_tile(cute.domain_offset(origin, t), shape, (0,) * len(shape))


def _swizzle_bits(box: tuple) -> int:
    """TMA swizzle of a box with 16, 32, 64 or 128 contiguous channel bytes per pixel."""
    return (box[0] * ELT).bit_length() - 5


def _make_tma(op, tensor: cute.Tensor, box: tuple):
    """``(atom, tma_tensor)`` moving ``box`` tiles of a ``(C, W, H, N)`` tensor to or from smem."""
    swizzle = cute.make_swizzle(_swizzle_bits(box), 4, 3)
    smem_layout = cute.make_composed_layout(swizzle, 0, cute.make_layout(box))
    return cpasync.make_tiled_tma_atom(op, tensor, smem_layout, box)


def _tma_copy(atom, src: cute.Tensor, dst: cute.Tensor, **kwargs):
    """Move one ``(C, W, H, N)`` box."""
    block_copy(atom, cute.group_modes(src, 0), cute.group_modes(dst, 0), **kwargs)


def _stage_stride(box: tuple) -> int:
    """Elements from one stage of an input ring to the next: an odd number of swizzle periods.

    An even number lets the compiler prove that the swizzle does not depend on
    the stage. It then hoists all addresses of a box out of the pixel loop,
    and 7x7 filters spill.
    """
    period = (128 << _swizzle_bits(box)) // ELT
    return (cute.ceil_div(math.prod(box), period) | 1) * period


def _allocate_ring(smem, box: tuple, stages: int, stride: int, dtype) -> cute.Tensor:
    """``(*box, stages)`` smem tensor with the swizzle of ``box``'s TMA."""
    c, w, h, _ = box
    layout = cute.make_layout((*box, stages), stride=(1, c, c * w, c * w * h, stride))
    bits = _swizzle_bits(box)
    return smem.allocate_tensor(dtype, layout, 128 << bits, cute.make_swizzle(bits, 4, 3))


def _make_pipeline(stages: int, consumers: int, *boxes):
    return pipeline.PipelineTmaAsync.create(
        num_stages=stages,
        producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
        consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, consumers),
        tx_count=ELT * sum(math.prod(box) for box in boxes),
        # Counts one arrival per consumer warp, which is what release() signals.
        enable_multicast_signaling=True,
    )


def _release(stage):
    """Hand a consumed stage back to the producer.

    The fence orders this thread's reads of the stage before the TMA writes
    that refill it, which belong to another (the async) proxy. Without it a
    refill can land under reads still in flight.
    """
    cute.arch.fence_view_async_shared()
    stage.release()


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


def _launch(kernel, grid, warps: int, per_sm: int, stream):
    kernel.launch(
        grid=grid,
        block=(32 * warps, 1, 1),
        max_number_threads=[32 * warps, 1, 1],
        # Caps the registers, so this many CTAs fit on an SM.
        min_blocks_per_mp=per_sm,
        stream=stream,
    )


def _pixel_range(pixel_tiles, launch, launches):
    """``(first, last, step)`` of the pixel tiles this CTA works through.

    Each launch covers one run of the pixel tiles. The CTAs of a channel tile
    take turns on them, so those that run together read neighbouring pixels
    and share their halos in L2.
    """
    _, slot, _ = cute.arch.block_idx()
    _, slots, _ = cute.arch.grid_dim()
    tiles = math.prod(pixel_tiles)
    run = cute.ceil_div(tiles, launches)
    return launch * run + slot, cutlass.min((launch + 1) * run, tiles), slots


# Registers a consumer lane needs besides the values it holds across a tile.
_SCRATCH_REGS = 72
# Output buffers: a tile's TMA store reads one while the next is staged in the other.
_STORE_STAGES = 2
# Tiles of the input gradient are at most an m16n8k16 wide and start on whole dy columns.
MAX_INPUT_GRAD_STRIDE = 8


@dataclass(unsafe_hash=True)
class ConvMma:
    """Forward pass on tensor cores, or the input gradient (``transposed``).

    For one channel and filter row ``i``, eight columns of output rows are a
    banded matrix product: ``y[h, o] += x[s*h + i, s*o + j] * w[i, j]``
    multiplies the 16 input columns of a k16 step by ``B[k, o] = w[i, k - s*o]``.
    A lane's k-pair (2q, 2q+1) reads columns (q, q+4), which spreads a warp's
    loads over the banks; ``B`` uses the same column order.

    Each lane pair holds ``2 * vr`` adjacent output rows, so the input rows it
    loads serve all of them, and the eight pairs are ``pairs`` runs of rows in
    each of ``8 // pairs`` images. Every consumer warp owns ``cw`` of the CTA's
    ``cta_c`` channels.

    The input gradient is the transposed product: ``dx[X]`` sums
    ``dy[(X + pad - j) / s] * w[j]`` over the taps ``j`` that divide evenly.
    Along columns, ``B[k, o]`` holds every tap of matching parity. Along rows,
    the output rows of one phase ``X % s`` take the same taps: a stride-1
    correlation over about ``kh / s`` dy rows per phase, all within one
    window. Tiles start on multiples of ``s``, so the taps of each phase
    depend only on ``pad_phase``, the padding modulo the stride, (h, w).

    Products are exact in fp32 and accumulate there. Structural zeros in the
    matrix product can propagate non-finite inputs beyond the convolution
    stencil.
    """

    MAX_STAGES = 8
    # CTAs an SM runs at once.
    per_sm = 1

    kh: int
    kw: int
    sh: int
    sw: int
    has_bias: bool
    pairs: int
    cta_c: int = 32
    vr: int = 1
    k_steps: int = 1
    stages: int = 2
    transposed: bool = False
    pad_phase: tuple[int, int] = (0, 0)

    def __post_init__(self):
        kh, kw, sh, sw, pairs, vr = self.kh, self.kw, self.sh, self.sw, self.pairs, self.vr
        self.taps = kh * kw
        # Tiles of a strided input gradient start on whole dy columns.
        whole = self.transposed and sw > 1
        self.nw = 8 // sw * sw if whole else min(8, (16 * self.k_steps - kw) // sw + 1)
        if self.transposed:
            lh, lw = self.pad_phase
            # The first dy row and column any phase reads, relative to (X + pad) // s.
            self.row_lo, self.col_lo = -((kh - 1 - lh) // sh), -((kw - 1 - lw) // sw)
            self.phases, self.rstep = sh, 1
            self.window = (sh - 1 + lh) // sh - self.row_lo + 1
            self.width = (self.nw - 1 + lw) // sw - self.col_lo + 1
        else:
            self.phases, self.rstep, self.window = 1, sh, kh
            self.width = (self.nw - 1) * sw + kw
        # Input rows a lane reads.
        self.rows = self.window + self.rstep * (2 * vr - 1)
        box_h = self.window + self.rstep * (2 * pairs * vr - 1)

        # Shared memory serves the lanes of a load in groups of at least eight, so lanes p and
        # p + 1 must not share banks. They do not if their pixels are half a swizzle period
        # (four pixels) apart. Take the smallest box in which row pairs ``gap`` apart, of one
        # image or of two, are.
        def spread(w, h, gap):
            rows = 2 * vr * self.rstep * gap if gap < pairs else h * (gap // pairs)
            return rows * w % 8 == 4

        sizes = range(self.width, self.width + 4), range(box_h, box_h + 4)
        boxes = [box for box in itertools.product(*sizes, (1, 2, 4)) if spread(*box)]
        best = min(boxes, key=lambda box: box[0] * box[1], default=(self.width, box_h, 1))
        box_w, box_h, self.gap = best
        self.in_box = (self.cta_c, box_w, box_h, 8 // pairs)
        self.out_box = (self.cta_c, self.nw, 2 * pairs * vr * self.phases, 8 // pairs)
        self.stage_bytes = ELT * _stage_stride(self.in_box)
        # Shared memory outside the ring: the output buffers and the filters.
        self.fixed_bytes = ELT * (_STORE_STAGES * math.prod(self.out_box) + self.cta_c * self.taps)
        # Shared memory loads of a lane per stage, and its matrix products, each worth four.
        loads = self.rows * cute.ceil_div(self.width, 4) * (1 if boxes else 2)
        self.work = loads + 4 * kh * vr * self.k_steps

        def registers(cw):
            # Filter fragments, accumulators and bias.
            held = 2 * kh * self.k_steps + 4 * vr * self.phases + self.has_bias
            return cw * held + _SCRATCH_REGS

        # Four consumers of up to eight channels, unless their registers spill.
        self.cw = min(8, self.cta_c // 4)
        if registers(self.cw) > 255:
            self.cw = self.cta_c // 8
        self.consumers = self.cta_c // self.cw
        self.spills = registers(self.cw) > (240 if self.consumers == 8 else 255)

    def pixel_tiles(self, out_shape):
        """(w, h, n) grid of pixel tiles covering an ``(N, C, H, W)`` output."""
        n, _, h, w = out_shape
        _, tw, th, tn = self.out_box
        return cute.ceil_div(w, tw), cute.ceil_div(h, th), cute.ceil_div(n, tn)

    def _row_taps(self, u: int):
        """(row pair, phase, filter row) of each product whose bottom rows read input row ``u``."""
        for j, ph in itertools.product(range(self.vr), range(self.phases)):
            i = u - self.rstep * (2 * j + 1)
            if not 0 <= i < self.window:
                continue
            tap = ph + self.pad_phase[0] - self.sh * (i + self.row_lo) if self.transposed else i
            if 0 <= tap < self.kh:
                yield j, ph, tap

    @cute.jit
    def __call__(
        self,
        mIn: cute.Tensor,
        mW: cute.Tensor,
        mB: cute.Tensor | None,
        mOut: cute.Tensor,
        pad_h: Int32,
        pad_w: Int32,
        slots: Int32,
        launches: Int32,
        stream,
    ):
        atom, tma_in = _make_tma(cpasync.CopyBulkTensorTileG2SOp(), _cwhn(mIn), self.in_box)
        out_atom, tma_out = _make_tma(cpasync.CopyBulkTensorTileS2GOp(), _cwhn(mOut), self.out_box)
        copies = atom, tma_in, out_atom, tma_out
        pixel_tiles = self.pixel_tiles(mOut.shape)
        grid = (cute.ceil_div(mOut.shape[1], self.cta_c), slots, 1)
        # Whole warpgroups, on which setmaxnreg acts.
        warps = cute.round_up(self.consumers + 2, 4)
        for launch in cutlass.range(launches):
            kernel = self.kernel(*copies, mW, mB, pad_h, pad_w, pixel_tiles, launch, launches)
            _launch(kernel, grid, warps, self.per_sm, stream)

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
        pixel_tiles,
        launch: Int32,
        launches: Int32,
    ):
        dtype = mW.element_type
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tile_c, _, _ = cute.arch.block_idx()
        c0 = tile_c * self.cta_c
        items = _pixel_range(pixel_tiles, launch, launches)

        smem = cutlass.memory.SmemAllocator()
        ring = _allocate_ring(smem, self.in_box, self.stages, _stage_stride(self.in_box), dtype)
        sOut = _allocate_ring(smem, self.out_box, _STORE_STAGES, math.prod(self.out_box), dtype)
        sW = smem.allocate_tensor(dtype, cute.make_layout((self.cta_c, self.taps)), 16)
        # The store warp, not a barrier among the consumers, waits for a tile's staging
        # and its store's reads. The input pipeline's creation initializes the barriers
        # of both (defer_sync).
        outs = pipeline.PipelineAsync.create(
            num_stages=_STORE_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp, self.consumers),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
            defer_sync=True,
        )
        pipe = _make_pipeline(self.stages, self.consumers, self.in_box)

        # Twelve warps launch with 168 registers a thread. The fragments of eight consumers
        # need more, so the TMA warpgroup hands them most of its own.
        if warp < self.consumers:
            if cutlass.const_expr(self.consumers == 8):
                cute.arch.setmaxregister_increase(240)
            self._consume(pipe, outs, ring, sOut, sW, mW, mB, c0, items)
        else:
            if cutlass.const_expr(self.consumers == 8):
                cute.arch.setmaxregister_decrease(24)
            if warp == self.consumers:
                self._load(pipe, atom, tma_in, ring, c0, pad_h, pad_w, pixel_tiles, items)
            elif warp == self.consumers + 1:
                self._store(outs, out_atom, tma_out, sOut, c0, pixel_tiles, items)

    @cute.jit
    def _load(self, pipe, atom, tma_in, ring, c0, pad_h, pad_w, pixel_tiles, items):
        """Load warp: fill a stage with the input box of each pixel tile."""
        _, tw, th, tn = self.out_box
        cpasync.prefetch_descriptor(atom)
        prod = pipe.make_producer()
        for item in cutlass.range(*items, unroll=1):
            bw, bh, bn = cute.idx2crd(item, pixel_tiles)
            if cutlass.const_expr(self.transposed):
                in_w = bw * tw // self.sw + pad_w // self.sw + self.col_lo
                in_h = bh * th // self.sh + pad_h // self.sh + self.row_lo
            else:
                in_w = bw * tw * self.sw - pad_w
                in_h = bh * th * self.sh - pad_h
            stage = prod.acquire_and_advance()
            _tma_copy(
                atom,
                _block_at(tma_in, (c0, in_w, in_h, bn * tn), self.in_box),
                ring[None, None, None, None, stage.index],
                tma_bar_ptr=stage.barrier,
            )
        prod.tail()

    @cute.jit
    def _store(self, outs, out_atom, tma_out, sOut, c0, pixel_tiles, items):
        """Store warp: TMA-store each tile the consumers stage."""
        _, tw, th, tn = self.out_box
        cpasync.prefetch_descriptor(out_atom)
        drain = outs.make_consumer()
        # One store at a time: a buffer goes back once its store has read it.
        stores = pipeline.PipelineTmaStore.create(
            num_stages=1, producer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp)
        )
        for item in cutlass.range(*items, unroll=1):
            bw, bh, bn = cute.idx2crd(item, pixel_tiles)
            staged = drain.wait_and_advance()
            _tma_copy(
                out_atom,
                sOut[None, None, None, None, staged.index],
                _block_at(tma_out, (c0, bw * tw, bh * th, bn * tn), self.out_box),
            )
            stores.producer_commit()
            stores.producer_acquire()
            staged.release()

    @cute.jit
    def _consume(self, pipe, outs, ring, sOut, sW, mW, mB, c0, items):
        cw, vr, dtype = self.cw, self.vr, mW.element_type
        tidx, _, _ = cute.arch.thread_idx()
        p, q = _mma_lane()
        # Lanes p and p + 1 of an even p take row pairs ``gap`` apart.
        gap = self.gap
        pair = p // (2 * gap) * 2 * gap + p % 2 * gap + p // 2 % gap
        n_l, pr = pair // self.pairs, pair % self.pairs
        c_off = cute.assume(tidx // 32 * cw, divby=cw)
        mma = _mma_atom(dtype)
        cons, fill = pipe.make_consumer(), outs.make_producer()

        # Channels past the last have zero input and TMA clips their output, so any
        # filter does for them.
        channel = cutlass.min(c0 + c_off, mW.shape[0] - cw)
        rB = self._filter_fragments(mW, sW, channel, c_off, p, q)
        bias = cute.make_rmem_tensor((cw,), Float32)
        for c in cutlass.range_constexpr(cw):
            bias[c] = mB[channel + c].to(Float32) if self.has_bias else Float32(0.0)

        for _ in cutlass.range(*items, unroll=1):
            stage = cons.wait_and_advance()
            win = ring[None, None, None, None, stage.index]
            # A C fragment (4, 1, 1) for every (channel, row pair, phase).
            acc = cute.make_rmem_tensor((4, 1, 1, cw, vr, self.phases), Float32)
            acc.fill(0.0)
            # Channels at every fourth column, from q on, of every input row.
            rX = cute.make_rmem_tensor((cw, 4 * self.k_steps, self.rows), dtype)
            # A product needs two rows ``rstep`` apart, so in this order two are live at a time.
            for first in cutlass.range_constexpr(self.rstep):
                for u in cutlass.range_constexpr(first, self.rows, self.rstep):
                    row = 2 * vr * self.rstep * pr + u
                    self._load_row(win, rX[None, None, u], c_off, q, row, n_l)
                    self._multiply(mma, acc, rX, rB, u)
            _release(stage)

            out = fill.acquire_and_advance()
            self._stage_out(sOut[None, None, None, None, out.index], acc, bias, c_off, n_l, pr, q)
            # Orders the staging writes before the store warp's TMA reads them.
            cute.arch.fence_view_async_shared()
            out.commit()

    def _filter_fragments(self, mW, sW, channel, c_off, p, q):
        """B fragments (4, 1, 1) of ``cw`` channels from ``channel`` on, for every filter row.

        The warp first transposes its filters in shared memory, so that a lane loads a tap
        of all its channels at once. One load per element delays the first tile of a 7x7
        launch by up to a microsecond.
        """
        cw, taps, dtype = self.cw, self.taps, mW.element_type
        filters = cute.make_tensor(
            mW.iterator + channel * taps, cute.make_layout((cw, taps), stride=(taps, 1))
        )
        last = cw * taps - 1
        share = [cutlass.min(e + cute.arch.lane_idx(), last) for e in range(0, last + 1, 32)]
        elements = [filters[idx % cw, idx // cw] for idx in share]
        for idx, element in zip(share, elements, strict=True):
            sW[c_off + idx % cw, idx // cw] = element
        cute.arch.sync_warp()

        zero = dtype(0.0)
        rB = cute.make_rmem_tensor((4, 1, 1, cw, self.kh, self.k_steps), dtype)
        for step, v in itertools.product(range(self.k_steps), range(4)):
            k = 16 * step + q + 8 * (v // 2) + 4 * (v % 2)
            if self.transposed:
                j = p + self.pad_phase[1] - self.sw * (k + self.col_lo)
            else:
                j = k - self.sw * p
            inside = (j >= 0) & (j < self.kw)
            for i in range(self.kh):
                tap = i * self.kw + cutlass.max(0, cutlass.min(j, self.kw - 1))
                vals = cute.make_rmem_tensor((cw,), dtype)
                vals.store(_block_at(sW, (c_off, tap), (cw, 1))[None, 0].load())
                for c in range(cw):
                    rB[v, 0, 0, c, i, step] = cutlass.select_(inside, vals[c], zero)
        return rB

    def _load_row(self, win, rX, c_off, q, row, n_l):
        """Fill ``rX``, a lane's share of one row of the input box."""
        for i in range(4 * self.k_steps):
            # Columns beyond the stencil multiply structural zeros in B.
            if 4 * i >= self.width:
                rX[None, i].fill(0)
                continue
            col = 4 * i + q
            if 4 * i + 4 > self.width:
                col = cutlass.min(col, self.width - 1)
            src = _block_at(win, (c_off, col, row, n_l), (self.cw, 1, 1, 1))
            rX[None, i].store(src[None, 0, 0, 0].load())

    def _multiply(self, mma, acc, rX, rB, u):
        """Accumulate the products whose bottom output rows read input row ``u``."""
        products = itertools.product(self._row_taps(u), range(self.cw), range(self.k_steps))
        for (j, ph, tap), c, step in products:
            a = cute.make_rmem_tensor((8, 1, 1), rX.element_type)
            for v in range(8):
                # Rows p of A are the top output rows, rstep above rows p + 8.
                top = self.rstep * (1 - v // 2 % 2)
                a[v, 0, 0] = rX[c, 4 * step + v // 4 * 2 + v % 2, u - top]
            y = acc[None, None, None, c, j, ph]
            cute.gemm(mma, y, a, rB[None, None, None, c, tap, step], y)

    @cute.jit
    def _stage_out(self, sOut, acc, bias, c_off, n_l, pr, q):
        """Write a lane's outputs to ``sOut``, ``cw`` channels at a time.

        Accumulators that start at the bias are all live from a tile's first product
        on, and 7x7 filters spill, so the bias comes last.

        TMA clips the store at the tensor's edges, so only the columns a narrow
        tile leaves out need a check.
        """
        cw, vr, dtype = self.cw, self.vr, sOut.element_type
        for j, ph, r, cc in itertools.product(range(vr), range(self.phases), range(2), range(2)):
            frag = cute.make_rmem_tensor((cw,), dtype)
            for c in cutlass.range_constexpr(cw):
                y = acc[2 * r + cc, 0, 0, c, j, ph]
                frag[c] = (y + bias[c] if self.has_bias else y).to(dtype)
            row = self.phases * (2 * (vr * pr + j) + r) + ph
            col = 2 * q + cc
            dst = _block_at(sOut, (c_off, col, row, n_l), (cw, 1, 1, 1))
            if cutlass.const_expr(6 + cc < self.nw) or col < self.nw:
                dst[None, 0, 0, 0].store(frag.load())


# Filter rows are the rows of an m16n8k16, with one left for the bias gradient.
MAX_FILTER = 15
# Threads of a reduction CTA, and the partial sums each of them adds.
_REDUCE_THREADS = 256
_REDUCE_RUN = 8


@dataclass(unsafe_hash=True)
class WgradMma:
    """Weight (and bias) gradient on tensor cores.

    For one channel, ``dw[i, j] = sum x[s*h + i - pad_h, s*o + j - pad_w] * dy[h, o]``
    over dy rows ``h`` and columns ``o``. Step ``t`` and phase ``f`` name input
    column ``s*t + f``, and ``n`` names the dy column ``o = t - n + shift`` that
    pairs with a step, so ``j = s*n + f - rho`` (``frame`` gives ``shift`` and
    ``rho``). An ``m16n8k16`` takes filter rows as M, ``n`` as N and two dy rows
    by eight ``t`` as K: the input rows are the A operand and a banded matrix
    of dy is B. The B fragments of a k8 block of ``t`` serve every phase. A row
    of ones in A past the filter rows yields the bias gradient.

    A pixel tile is ``tw`` steps by ``th`` dy rows. Steps start at input column
    zero, so every k8 block holds input rather than padding. A tile's dy box
    reaches ``halo`` columns left of its steps for the band, and TMA's zero
    fill supplies the band outside dy. Every consumer warp owns ``cw`` channels.

    Each CTA writes its fp32 partial sums to ``workspace``. A second kernel
    then adds every channel tile's partial sums in a fixed order and writes the
    gradients, so the result does not depend on which CTA finishes first.
    One SM gathering a channel tile's sums would be bound by its own L2 traffic.
    """

    CONSUMERS = 4
    # A deeper ring feeds the math no faster and lets the CTAs drift.
    MAX_STAGES = 3

    kh: int
    kw: int
    sh: int
    sw: int
    has_bias: bool
    tw: int
    th: int
    stages: int = 2

    def __post_init__(self):
        kh, kw, sh, sw, tw, th = self.kh, self.kw, self.sh, self.sw, self.tw, self.th
        assert max(kh, kw) <= MAX_FILTER
        assert tw % 8 == 0, "a k16 step reads eight input column steps"
        assert th % 2 == 0, "a k16 step reads dy rows in pairs"
        self.taps = kh * kw
        self.cols = self.taps + int(self.has_bias)
        self.phases = sw
        # Values of n with a tap, for the padding that needs the most.
        self.kwn = (kw + sw - 2) // sw + 1
        self.nblocks = cute.ceil_div(self.kwn, 8)
        self.blocks = tw // 8
        # A lane of N column n reads dy from n columns left of its step.
        self.halo = 4 if self.kwn <= 5 else 8 * self.nblocks
        # Halves of M holding filter rows; with one, the bias row is constant.
        self.halves = 2 if kh > 8 else 1
        self.bias_row = 8 if self.halves == 1 else 15

        def registers(cw):
            # Accumulators, dy fragments and input.
            held = 4 * self.nblocks * self.phases + 2 * self.nblocks + 2 * self.halves
            return cw * held + _SCRATCH_REGS

        # Consumers of eight channels, unless their registers spill.
        self.cw = next((cw for cw in (8, 4) if registers(cw) <= 255), 2)
        self.cta_c = self.CONSUMERS * self.cw
        # A CTA's partial sums, padded to whole 16-byte vectors.
        self.partial = cute.round_up(self.cta_c * self.cols, 4)
        # With an odd stride, rows an odd number of half swizzle periods (four
        # pixels) long put the eight filter rows of a load on distinct banks. An
        # even stride's lanes share banks whatever the row length.
        self.in_box = (self.cta_c, sw * tw + 4 * (sw % 2), sh * (th - 1) + kh, 1)
        self.dy_box = (self.cta_c, tw + self.halo, th, 1)
        self.stage_bytes = ELT * (_stage_stride(self.in_box) + _stage_stride(self.dy_box))
        self.fixed_bytes = 0
        bands = self.blocks + self.nblocks - 1
        self.work = 2 * th * (bands + self.blocks * self.phases * self.halves)
        # The math is bound by latency, which a second CTA hides, but it leaves a thread
        # 168 registers.
        self.per_sm = 2 if registers(self.cw) <= 168 else 1
        self.spills = registers(self.cw) > 255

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

    def workspace_size(self, channels, slots, launches) -> int:
        """fp32 elements of the partial sums of all CTAs."""
        return cute.ceil_div(channels, self.cta_c) * launches * slots * self.partial

    def pixel_tiles(self, x_shape, dy_shape, pad_w):
        """(w, h, n) grid of pixel tiles covering ``(N, C, H, W)`` tensors.

        Steps run through the last input column and, for the bias, all of dy.
        """
        n, _, ho, wo = dy_shape
        steps = cutlass.max(cute.ceil_div(x_shape[3], self.sw) + self.frame(pad_w)[1], wo)
        return cute.ceil_div(steps, self.tw), cute.ceil_div(ho, self.th), n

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
        slots: Int32,
        launches: Int32,
        stream,
    ):
        load = cpasync.CopyBulkTensorTileG2SOp()
        x_atom, tma_x = _make_tma(load, _cwhn(mX), self.in_box)
        dy_atom, tma_dy = _make_tma(load, _cwhn(mDY), self.dy_box)
        ctiles = cute.ceil_div(mDY.shape[1], self.cta_c)
        pixel_tiles = self.pixel_tiles(mX.shape, mDY.shape, pad_w)
        loads = (x_atom, tma_x, dy_atom, tma_dy)
        for launch in cutlass.range(launches):
            kernel = self.kernel(
                *loads, workspace, pad_h, pad_w, pixel_tiles, launch, launches, mDY.element_type
            )
            _launch(kernel, (ctiles, slots, 1), self.CONSUMERS + 1, self.per_sm, stream)

        dw = cute.make_tensor(mDW.iterator, cute.make_layout(cute.size(mDW)))
        workers = slots * launches
        # A CTA holds whole vectors.
        runs = cutlass.min(cute.ceil_div(workers, _REDUCE_RUN), _REDUCE_THREADS)
        vectors = ctiles * (self.partial // 4)
        self.reduce(workspace, dw, mDB, ctiles, workers, runs).launch(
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
        pixel_tiles,
        launch: Int32,
        launches: Int32,
        dtype: cutlass.Constexpr,
    ):
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        items = _pixel_range(pixel_tiles, launch, launches)
        smem = cutlass.memory.SmemAllocator()
        x_ring, dy_ring = (
            _allocate_ring(smem, box, self.stages, _stage_stride(box), dtype)
            for box in (self.in_box, self.dy_box)
        )
        pipe = _make_pipeline(self.stages, self.CONSUMERS, self.in_box, self.dy_box)
        if warp < self.CONSUMERS:
            tile_c, slot, _ = cute.arch.block_idx()
            _, slots, _ = cute.arch.grid_dim()
            worker = (tile_c * launches + launch) * slots + slot
            partial = cute.make_tensor(
                workspace.iterator + worker * self.partial,
                cute.make_layout((self.cols, self.cta_c)),
            )
            self._consume(pipe, x_ring, dy_ring, partial, pad_w, items)
        else:
            loads = (x_atom, tma_x, x_ring), (dy_atom, tma_dy, dy_ring)
            self._load(pipe, *loads, pad_h, pad_w, pixel_tiles, items)

    @cute.jit
    def _load(self, pipe, x_load, dy_load, pad_h, pad_w, pixel_tiles, items):
        """Load warp: fill a stage with the input and dy boxes of each pixel tile."""
        x_atom, tma_x, x_ring = x_load
        dy_atom, tma_dy, dy_ring = dy_load
        shift, skip, _ = self.frame(pad_w)
        tile_c, _, _ = cute.arch.block_idx()
        c0 = tile_c * self.cta_c
        cpasync.prefetch_descriptor(x_atom)
        cpasync.prefetch_descriptor(dy_atom)
        prod = pipe.make_producer()
        for item in cutlass.range(*items, unroll=1):
            bw, bh, n = cute.idx2crd(item, pixel_tiles)
            t0, h0 = bw * self.tw, bh * self.th
            stage = prod.acquire_and_advance()
            _tma_copy(
                x_atom,
                _block_at(tma_x, (c0, (t0 - skip) * self.sw, h0 * self.sh - pad_h, n), self.in_box),
                x_ring[None, None, None, None, stage.index],
                tma_bar_ptr=stage.barrier,
            )
            _tma_copy(
                dy_atom,
                _block_at(tma_dy, (c0, t0 + shift - self.halo, h0, n), self.dy_box),
                dy_ring[None, None, None, None, stage.index],
                tma_bar_ptr=stage.barrier,
            )
        prod.tail()

    @cute.jit
    def _consume(self, pipe, x_ring, dy_ring, partial, pad_w, items):
        cw, dtype = self.cw, x_ring.element_type
        tidx, _, _ = cute.arch.thread_idx()
        c_off = cute.assume(tidx // 32 * cw, divby=cw)
        p, q = _mma_lane()
        bias_lane = p == self.bias_row % 8
        ones = cutlass.select_(bias_lane, dtype(1.0 if self.has_bias else 0.0), dtype(0.0))
        cons = pipe.make_consumer()
        x_base, dy_base = (cute.recast_ptr(r.iterator, None, dtype) for r in (x_ring, dy_ring))

        # A C fragment (4, 1, 1) for every (channel, N block, phase).
        acc = cute.make_rmem_tensor((4, 1, 1, cw, self.nblocks, self.phases), Float32)
        acc.fill(0.0)
        for _ in cutlass.range(*items, unroll=1):
            stage = cons.wait_and_advance()
            xs = x_base, stage.index * _stage_stride(self.in_box)
            dys = dy_base, stage.index * _stage_stride(self.dy_box)
            for h in cutlass.range(0, self.th, 2, unroll=1):
                self._row_pair(acc, xs, dys, c_off, p, q, bias_lane, ones, h)
            _release(stage)
        self._store_partial(acc, partial, c_off, p, q, self.frame(pad_w))

    def _load_pixel(self, stage, box, c_off, pixel, step):
        """This lane's channels in pixel ``pixel + step`` of ``box``, both (column, row).

        Every ``step`` is a whole number of swizzle periods (eight pixels), so
        it moves the swizzled address by a plain offset. Swizzling just
        ``pixel``, which the pixel loops leave alone, takes the swizzle out of
        them. Indexing the ring instead costs 3 to 9% at stride 1 on H100.
        """
        (base, start), (c, w, _, _), cw = stage, box, self.cw
        off = c_off + (pixel[0] + pixel[1] * w) * c
        off = off ^ (((off >> 6) & ((1 << _swizzle_bits(box)) - 1)) << 3)
        off = cute.assume(off + (step[0] + step[1] * w) * c, divby=cw)
        run = cute.make_tensor(base + cute.assume(start + off, divby=cw), cute.make_layout(cw))
        vals = cute.make_rmem_tensor((cw,), base.dtype)
        vals.store(run.load())
        return vals

    def _load_band(self, dys, c_off, p, q, h, kb):
        """B fragments (4, 1, 1) of every channel for block ``kb`` of ``t``.

        They hold dy rows ``h, h + 1`` at box columns ``halo + 8 kb + q + 4 hi - p``.
        """
        b = cute.make_rmem_tensor((4, 1, 1, self.cw), dys[0].dtype)
        # N columns past the halo have no tap; their lanes read the halo's first column.
        col = self.halo - cutlass.min(p, self.halo) + q
        for e, hi in itertools.product(range(2), range(2)):
            vals = self._load_pixel(dys, self.dy_box, c_off, (col + 4 * hi, e), (8 * kb, h))
            # Element stores; a strided vector store into b spills.
            for c in range(self.cw):
                b[2 * e + hi, 0, 0, c] = vals[c]
        return b

    def _load_input(self, xs, c_off, p, q, h, kb, f):
        """Input elements of the A fragments of block ``kb`` and phase ``f``.

        Indexed (channel, column half, filter row half, dy row). Lanes of
        filter rows past the filter read its last row; those accumulator rows
        are never read.
        """
        xv = cute.make_rmem_tensor((self.cw, 2, 2, 2), xs[0].dtype)
        step = (8 * self.sw * kb, self.sh * h)
        for e, half, hi in itertools.product(range(2), range(self.halves), range(2)):
            row = self.sh * e + cutlass.min(p + 8 * half, self.kh - 1)
            pixel = self.sw * (4 * hi + q) + f, row
            vals = self._load_pixel(xs, self.in_box, c_off, pixel, step)
            xv[None, hi, half, e].store(vals.load())
        return xv

    def _a_fragment(self, xv, c, bias_lane, ones):
        """A fragment (8, 1, 1) of channel ``c``: the filter rows, then the bias row."""
        a = cute.make_rmem_tensor((8, 1, 1), xv.element_type)
        for v in range(8):
            hi, half, e = v % 2, v // 2 % 2, v // 4
            if half == 0:
                a[v, 0, 0] = xv[c, hi, 0, e]
            elif self.halves == 1:
                a[v, 0, 0] = ones
            else:
                a[v, 0, 0] = cutlass.select_(bias_lane, ones, xv[c, hi, 1, e])
        return a

    def _row_pair(self, acc, xs, dys, c_off, p, q, bias_lane, ones, h):
        """Accumulate dy rows ``h, h + 1`` against the input rows under them."""
        mma = _mma_atom(xs[0].dtype)
        # N block nb of block kb pairs with the band of block kb - nb.
        b_prev = self._load_band(dys, c_off, p, q, h, -1) if self.nblocks == 2 else None
        for kb in range(self.blocks):
            b_cur = self._load_band(dys, c_off, p, q, h, kb)
            for f in range(self.phases):
                xv = self._load_input(xs, c_off, p, q, h, kb, f)
                for c in range(self.cw):
                    a = self._a_fragment(xv, c, bias_lane, ones)
                    for nb, b in enumerate((b_cur, b_prev)[: self.nblocks]):
                        y = acc[None, None, None, c, nb, f]
                        cute.gemm(mma, y, a, b[None, None, None, c], y)
            b_prev = b_cur

    @cute.jit
    def _store_partial(self, acc, partial, c_off, p, q, frame):
        """Write this warp's sums to ``partial``, indexed (column, channel)."""
        kh, kw, sw = self.kh, self.kw, self.sw
        shift, _, rho = frame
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
                        for c in cutlass.range_constexpr(self.cw):
                            partial[col, c_off + c] = acc[v, 0, 0, c, nb, f]

    @cute.kernel
    def reduce(
        self,
        workspace: cute.Tensor,
        dw: cute.Tensor,
        mDB: cute.Tensor | None,
        ctiles: Int32,
        workers: Int32,
        runs: Int32,
    ):
        """Add the partial sums of each channel tile's ``workers`` and write the gradients.

        The threads of a 16-byte vector each add every ``runs``-th run of its
        workers, and the vector's first thread then adds the threads' sums in
        order. A warp waits on every load it adds, so a thread issues a run's
        loads before its adds.
        """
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
            for first in cutlass.range(r * _REDUCE_RUN, workers, runs * _REDUCE_RUN, unroll=1):
                vals = cute.make_rmem_tensor((4, _REDUCE_RUN), Float32)
                for k in cutlass.range_constexpr(_REDUCE_RUN):
                    worker = tile_c * workers + cutlass.min(first + k, workers - 1)
                    off = cute.assume(worker * self.partial + 4 * v4, divby=4)
                    partial = cute.make_tensor(workspace.iterator + off, cute.make_layout(4))
                    vals[None, k].store(partial.load())
                for k in cutlass.range_constexpr(_REDUCE_RUN):
                    if first + k < workers:
                        total.store(total.load() + vals[None, k].load())
            sums[None, tidx].store(total.load())
        cute.arch.sync_threads()
        if live & (r == 0):
            for k in cutlass.range(1, runs, unroll=1):
                total.store(total.load() + sums[None, tidx + k].load())
            channels = cute.size(dw) // self.taps
            for e in cutlass.range_constexpr(4):
                idx = 4 * v4 + e
                col, c_l = idx % self.cols, idx // self.cols
                ch = tile_c * self.cta_c + c_l
                if (ch < channels) & (c_l < self.cta_c):
                    if col < self.taps:
                        dw[ch * self.taps + col] = total[e].to(dw.element_type)
                    elif cutlass.const_expr(mDB is not None):
                        mDB[ch] = total[e].to(dw.element_type)

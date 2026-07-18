#!/usr/bin/env python3
"""STRIDE inference tool — the artifact that ports to C.

This is NOT the harness. The harness (`stride_harness.py`) is ground-truth
measuring equipment that already knows the answer. This module infers
descriptors from an address sequence with no reference knowledge:

  stage 1  s1_preprocess()       — marker clipping, pass split, scaffold
                                   filter
  stage 2  separate_streams()    — memory map from init-phase stores +
                                   fit-verified boundary repair (s2_* core)
  stage 3  recover_descriptor()  — base/dim/bound[]/stride[] from a temporal
                                   address sequence (innermost-first fit,
                                   minimum-dim collapse)
  stage 4  infer_reuse_dim()     — reuse_dim from address-equality replay
                                   detection + reuse-buffer capacity check
  stage 5  s5_select()           — size + structural filters, footprint
                                   slot rule, reuse-rank fallback
  stage 6  s6_check()            — streaming AGU-walk reconstruction check
  emitter  emit_words()          — version-1 L2 table (07_l2_table_format)

run_pipeline() chains all six; all stages are written C-shaped (fixed
capacities, integer-only, explicit loops, struct-like records,
arrays-in/arrays-out) so the C-on-FC port is a transcription; host
conveniences live in the thin wrappers and the check/gate drivers only.

Step-2 self-check (`python3 stride_infer.py --check`) runs stages 3+4 on the
oracle streams of all four kernels at MINI and SMALL and gates on:
  (1) AGU-walk equivalence of the recovered descriptor vs the reference, and
  (2) the reuse_dim=2 -> MAX_DIM capacity branch firing at SMALL on gemm/2mm.
Oracle streams are `agu_walk(reference)`; step 1 proved this is byte-identical
to the real BL trace subset for every programmed stream, so feeding it tests
the fitter on real-shaped sequences without re-deriving separation.
"""

import argparse
import sys

MAX_DIM = 3
REUSE_BUFFER_ELEMS = 2048   # se_bench.c reuse buffer capacity (32-bit words)


# ===========================================================================
# Descriptor container (fixed shape — mirrors the C struct field-for-field)
# ===========================================================================

class Desc:
    __slots__ = ("base", "dim", "bound", "stride",
                 "replay_candidates", "reuse_dim", "valid")

    def __init__(self):
        self.base = 0
        self.dim = 0
        self.bound = [0, 0, 0]
        self.stride = [0, 0, 0]
        self.replay_candidates = []
        self.reuse_dim = MAX_DIM
        self.valid = False

    def as_tuple(self):
        return (self.dim, tuple(self.bound), tuple(self.stride), self.reuse_dim)

    def __repr__(self):
        return (f"Desc(base=0x{self.base:08x} dim={self.dim} "
                f"bound={self.bound} stride={self.stride} "
                f"reuse_dim={self.reuse_dim})")


# ===========================================================================
# Stage 3 — descriptor recovery (C-shaped: explicit loops, integer-only)
# ===========================================================================

def _run_length(seq, i, step):
    """Length of the maximal run seq[i], seq[i+1], ... with constant +step."""
    n = len(seq)
    k = i + 1
    while k < n and seq[k] - seq[k - 1] == step:
        k += 1
    return k - i


def recover_descriptor(T):
    """Stage 3. T = temporal address sequence (ints, duplicates kept).
    Returns a Desc with reuse_dim still unset (MAX_DIM placeholder)."""
    d = Desc()
    n = len(T)
    if n == 0:
        return d
    d.base = T[0]

    # ---- Pass 1: innermost stride[0], bound[0] -----------------------------
    s0 = 0
    for i in range(n - 1):
        delta = T[i + 1] - T[i]
        if delta != 0:
            s0 = delta
            break
    if s0 == 0:
        # every address identical — degenerate single-point replay
        d.dim = 1
        d.bound = [n, 0, 0]
        d.stride = [0, 0, 0]
        d.valid = True
        return d

    b0 = _run_length(T, 0, s0)     # inner run length from the start
    if b0 == n:
        # fully contiguous — minimum-dim form is dim=1
        d.dim = 1
        d.bound = [n, 0, 0]
        d.stride = [s0, 0, 0]
        d.replay_candidates = []
        d.valid = True
        return d

    # ---- Pass 2: middle stride[1], bound[1] --------------------------------
    nblocks = n // b0
    # block starts every b0 transactions
    s1 = T[b0] - T[0]
    b1 = nblocks
    for k in range(2, nblocks + 1):
        if k == nblocks or (T[k * b0] - T[(k - 1) * b0]) != s1:
            b1 = k
            break
    # b1 = number of blocks in the level-1 group (nblocks if never deviates)
    if b1 == nblocks and (T[nblocks * b0 - b0] - T[nblocks * b0 - 2 * b0]
                          if nblocks >= 2 else s1) == s1:
        # confirm constant across every block
        const = True
        for k in range(1, nblocks):
            if T[k * b0] - T[(k - 1) * b0] != s1:
                const = False
                break
        if const:
            b1 = nblocks

    if b0 * b1 == n:
        # 2D fit. NOTE: the min-dim collapse is NOT applied here — it already
        # happened in pass 1. A fully contiguous walk never breaks its +s0 run,
        # so b0 == n fires and dim=1 returns above. A dim2->dim1 collapse guard
        # here (s1 == b0*s0) would be unreachable: b0 is the *maximal* +s0 run
        # from T[0], so the run stopped because T[b0]-T[b0-1] != s0; with
        # T[b0-1] = T[0]+(b0-1)*s0 that forces s1 != b0*s0. (Such a guard was
        # removed 2026-07-13 after being proven dead over 182k sequences.)
        d.dim = 2
        d.bound = [b0, b1, 0]
        d.stride = [s0, s1, 0]
        d.replay_candidates = [1] if s1 == 0 else []
        d.valid = True
        return d

    # ---- Pass 3: outer stride[2], bound[2] ---------------------------------
    sb = b0 * b1
    nsuper = n // sb
    s2 = T[sb] - T[0]
    b2 = nsuper
    for k in range(1, nsuper):
        if T[k * sb] - T[(k - 1) * sb] != s2:
            b2 = k
            break
    d.dim = 3
    d.bound = [b0, b1, b2]
    d.stride = [s0, s1, s2]
    d.replay_candidates = [j for j in (1, 2) if d.stride[j] == 0]
    d.valid = True
    return d


# ===========================================================================
# Stage 4 — reuse_dim inference (replay detection + capacity check)
# ===========================================================================

def infer_reuse_dim(d, T):
    """Stage 4. Sets d.reuse_dim in place and returns it."""
    if not d.replay_candidates:
        d.reuse_dim = MAX_DIM
        return d.reuse_dim

    for level in sorted(d.replay_candidates):     # innermost plausible first
        pass_size = 1
        for j in range(level):
            pass_size *= d.bound[j]
        if pass_size == 0 or 2 * pass_size > len(T):
            continue                              # not enough data; skip
        # address-by-address equality of the first two passes at this level
        identical = True
        for i in range(pass_size):
            if T[i] != T[pass_size + i]:
                identical = False
                break
        if identical:
            if pass_size <= REUSE_BUFFER_ELEMS:
                d.reuse_dim = level               # commit
            else:
                d.reuse_dim = MAX_DIM             # plane too big — refetch
            return d.reuse_dim

    d.reuse_dim = MAX_DIM
    return d.reuse_dim


def infer(T):
    """Convenience: stages 3+4 together."""
    d = recover_descriptor(T)
    if d.valid:
        infer_reuse_dim(d, T)
    return d


# ===========================================================================
# AGU walk (shared: stage-2 verify, stage-6 reconstruction, drivers)
# ===========================================================================

def agu_walk(dim, bound, stride, base=0):
    b0 = bound[0] or 1
    b1 = bound[1] or 1
    b2 = bound[2] or 1
    out = []
    for i2 in range(b2):
        for i1 in range(b1):
            a12 = base + i1 * stride[1] + i2 * stride[2]
            for i0 in range(b0):
                out.append(a12 + i0 * stride[0])
    return out


# ===========================================================================
# Stage 2 — stream separation (memory map + fit-verified boundary repair)
#
# Phase A builds a coarse memory map from the pre-window init stores
# (maximal +4 runs, stitched, superset runs discarded) and RECORDS each
# stitch address — under zero-gap layout a completed init sweep's end is
# exactly where the next array begins, so stitch points are the candidate
# array boundaries (step-3 design, 2026-07-11).
#
# Each map region is then VERIFIED against the kernel window using stage 3
# as the checker: per direction, the region's stream must fit a descriptor
# whose predicted set equals the transaction set (two-directional guard).
# A fused region cannot fit — the interleave produces overreach/residual —
# which turns the step-0 fit-then-split failure mode into a detector.
#
# Failing regions are REPAIRED: (a) if reads and writes occupy disjoint
# footprints, cut at the boundary (2mm B|D); (b) otherwise try cut
# candidates largest-prefix-first (maximal munch — small prefixes of a
# replayed array also fit, so smallest-first would accept garbage cuts) and
# recurse. No valid cut => loud abort. Regions that verify are never
# touched, which protects the coincidentally-clean layouts (gemm, mvt).
#
# C-shaping (2026-07-11): this stage follows the same portability contract
# as stages 3-4 — fixed capacities, integer-only arithmetic, explicit
# loops, struct-like records (S2Map / S2Verdict mirror C structs), no
# dynamic set/dict machinery. Ops are packed uint32 words, (addr & ~3) |
# direction_bit — the exact C trace record from 06_c_port.md. The
# set-equality guard is a pair of bitmaps over the region span (C: static
# scratch + memset). Where the C port uses a static scratch array the
# Python builds a fresh list, noted inline. s2_repair recursion is
# depth-bounded (MAX_SPLIT_DEPTH) and maps to static per-depth frames.
# ===========================================================================

WORD = 4
MIN_REGION_BYTES = 64      # drop sub-array init fragments (scaffold globals)
MIN_FIT = 2                # streams shorter than this are scaffolding
MAX_SPLIT_DEPTH = 8        # repair recursion bound (C: static frame count)
S2_MAX_REGIONS = 64        # Phase-A regions incl. scaffold fragments
S2_MAX_STITCH = 4096       # global stitch pool, all regions
S2_MAX_CAND = 512          # candidate cuts per repair frame
OP_ADDR = 0xFFFFFFFC       # packed op: address mask
OP_ST = 1                  # packed op: direction bit (1 = store)

# stage-1 platform constants (01_trace_format.md)
MARKER_START = 0x1C07F000  # kernel-start marker store
MARKER_PASS = 0x1C07F004   # pass-boundary marker store
MARKER_END = 0x1C07F008    # kernel-end marker store
SCAFFOLD_ZONES = (         # never kernel-array traffic
    (0x1C07E000, 0x1C07EFFF),   # BENCH_RESULTS
    (0x1C07F000, 0x1C07F0FF),   # STRIDE markers
    (0x1A104000, 0x1A1040FF),   # SoC stdout / exit flag
    (0x20000000, 0x20000FFF),   # exit flag mirror
)
S1_MAX_PASSES = 4

# stage-5 policy constants (05_stream_selection.md)
MIN_STREAM_TRANSACTIONS = 64   # size filter: amortise the config cost
INNER_LOOP_RATIO = 4           # structural filter vs the pass's max stream
SLOT_SIZE_RATIO = 4            # matrix-to-in0 footprint pre-rank rule

# L2 table constants (07_l2_table_format.md); element_size = 4 matches the
# firmware cfg_* helpers byte-for-byte (HW ignores the field) — decided at
# plan step 4
STRIDE_TABLE_ADDR = 0x1C07D000
STRIDE_MAGIC = 0x44525453      # "STRD" little-endian
STRIDE_VERSION = 1
ELEMENT_SIZE_VALUE = 4


def s1_in_scaffold(a):
    for lo, hi in SCAFFOLD_ZONES:
        if lo <= a <= hi:
            return True
    return False


class S2Map:
    """Phase-A output. C: struct of fixed arrays + a flat stitch pool
    (stitch_reg[i] names the region stitch_addr[i] belongs to)."""
    __slots__ = ("n", "lo", "hi", "n_stitch", "stitch_reg", "stitch_addr")

    def __init__(self):
        self.n = 0
        self.lo = [0] * S2_MAX_REGIONS
        self.hi = [0] * S2_MAX_REGIONS
        self.n_stitch = 0
        self.stitch_reg = [0] * S2_MAX_STITCH
        self.stitch_addr = [0] * S2_MAX_STITCH


def s2_phase_a(pre, n_pre, m):
    """Phase A. pre = word-aligned pre-window store addresses, temporal
    order. Fills m; returns 0, or -1 on capacity overflow (loud abort)."""
    # build raw regions: maximal +4 runs, stitched onto open region ends
    i = 0
    while i < n_pre:
        start = prev = pre[i]
        j = i + 1
        while j < n_pre and pre[j] - prev == WORD:
            prev = pre[j]
            j += 1
        i = j
        run_lo, run_hi = start, prev + WORD
        hit = -1
        for r in range(m.n):
            if run_lo == m.hi[r]:
                hit = r
                break
        if hit >= 0:
            if run_hi > m.hi[hit]:
                m.hi[hit] = run_hi
            if m.n_stitch >= S2_MAX_STITCH:
                return -1
            m.stitch_reg[m.n_stitch] = hit
            m.stitch_addr[m.n_stitch] = run_lo
            m.n_stitch += 1
        else:
            if m.n >= S2_MAX_REGIONS:
                return -1
            m.lo[m.n] = run_lo
            m.hi[m.n] = run_hi
            m.n += 1
    # filter: min size + superset discard (bss zeroing run), then compact
    keep = [False] * m.n               # C: static flag array
    for r in range(m.n):
        if m.hi[r] - m.lo[r] < MIN_REGION_BYTES:
            continue
        contained = 0
        for o in range(m.n):
            if o == r:
                continue
            if (m.lo[r] <= m.lo[o] and m.hi[o] <= m.hi[r]
                    and not (m.lo[o] == m.lo[r] and m.hi[o] == m.hi[r])):
                contained += 1
        if contained >= 2:
            continue
        keep[r] = True
    remap = [-1] * m.n
    new_n = 0
    for r in range(m.n):
        if keep[r]:
            remap[r] = new_n
            m.lo[new_n] = m.lo[r]
            m.hi[new_n] = m.hi[r]
            new_n += 1
    m.n = new_n
    ns = 0
    for s in range(m.n_stitch):
        rr = remap[m.stitch_reg[s]]
        if rr >= 0:
            m.stitch_reg[ns] = rr
            m.stitch_addr[ns] = m.stitch_addr[s]
            ns += 1
    m.n_stitch = ns
    return 0


def s2_split_dirs(ops, i0, i1, rd, wr):
    """Direction-split a packed-op range ONCE into two address arrays, temporal
    order preserved (optimisation A, 2026-07-13).

    Every stage-2 scan used to walk the whole mixed window and test the
    direction bit per op; each s2_verify did that twice (once per direction),
    so the window was traversed 2x per verify. Splitting up-front means a scan
    touches only its own direction's addresses — halving the trace traffic,
    which on this platform is the cost driver (the buffer is in L2 at ~63 cyc
    per access; see 06_c_port.md).

    The split is stable, so a pass's ops occupy a CONTIGUOUS index range in
    each output array — which is why per-pass slices below are index ranges,
    not separate arrays. C: fills two static scratch arrays + counts."""
    for i in range(i0, i1):
        w = ops[i]
        if w & OP_ST:
            wr.append(w & OP_ADDR)
        else:
            rd.append(w & OP_ADDR)


def s2_extract(arr, i0, i1, lo, hi):
    """Address-range slice of ONE direction's stream over arr[i0..i1),
    temporal order. Direction filtering already happened in s2_split_dirs.
    C: fills a static scratch array + count; Python returns a fresh list."""
    T = []
    for i in range(i0, i1):
        a = arr[i]
        if lo <= a < hi:
            T.append(a)
    return T


def s2_fit_check(T, lo, hi):
    """Stage-3 fit + two-directional set guard, allocation-free in C.
    The guard is bitmap-based: (1) the walk length b0*b1*b2 must equal
    len(T) — every trace transaction is one AGU iteration; (2) every
    predicted address must be an actual address (over-prediction); (3)
    every actual address must be predicted (residual). Bitmaps span the
    region (C: two static scratch bitmaps + memset).

    The guard is deliberately SET-based, not sequence-based — this is
    load-bearing, not an oversight (optimisation E tried sequence equality
    here and had to be reverted, 2026-07-14; see the note below). Stage 2
    verifies over the WHOLE window, both passes concatenated, and asks only
    *"do these transactions belong to one affine array?"* — a footprint
    question. A single array re-read in a later pass in a DIFFERENT order
    (atax/mvt `A`: row-major in pass 1, column-major in pass 2) yields a
    region stream that is set-equal to one array's footprint but NOT
    sequence-equal to any one descriptor's walk. Set-equality correctly
    accepts it as one region; the correct per-pass descriptors are then
    recovered separately at stages 3-6 on each pass's slice. Sequence
    equality is the right check at STAGE 6 (per pass, per slot, one
    traversal, FIFO-order-sensitive — `06_reconstruction_check.md`), and the
    wrong check here."""
    d = recover_descriptor(T)
    if not d.valid:
        return False
    n = len(T)
    b0 = d.bound[0] or 1
    b1 = d.bound[1] or 1
    b2 = d.bound[2] or 1
    if b0 * b1 * b2 != n:
        return False
    span_words = (hi - lo) // WORD
    nbytes = (span_words + 7) // 8
    bm_act = bytearray(nbytes)         # C: static bitmap, memset(0)
    bm_pred = bytearray(nbytes)
    for a in T:
        w = (a - lo) // WORD
        bm_act[w >> 3] |= 1 << (w & 7)
    for i2 in range(b2):
        for i1 in range(b1):
            a12 = d.base + i1 * d.stride[1] + i2 * d.stride[2]
            for i0 in range(b0):
                a = a12 + i0 * d.stride[0]
                if a < lo or a >= hi:
                    return False       # over-prediction outside the region
                w = (a - lo) // WORD
                if not (bm_act[w >> 3] >> (w & 7)) & 1:
                    return False       # over-prediction inside the region
                bm_pred[w >> 3] |= 1 << (w & 7)
    for a in T:
        w = (a - lo) // WORD
        if not (bm_pred[w >> 3] >> (w & 7)) & 1:
            return False               # residual
    return True


class S2Verdict:
    """Region verify result. C: plain struct. fit_lo/fit_hi hold the
    footprints of directions that DID fit — a fitting direction inside a
    failing region marks an array boundary (D's writes fit while the A+B
    read interleave does not), so they feed the repair's cut candidates."""
    __slots__ = ("ok", "cut", "n_tot", "n_fit", "fit_lo", "fit_hi")

    def __init__(self):
        self.ok = True
        self.cut = -1                      # disjoint-directions cut, or -1
        self.n_tot = 0                     # region traffic, both directions
        self.n_fit = 0
        self.fit_lo = [0, 0]
        self.fit_hi = [0, 0]


def s2_verify(rd, n_rd, wr, n_wr, lo, hi, v):
    v.ok = True
    v.cut = -1
    v.n_tot = 0
    v.n_fit = 0
    fitted = [False, False]
    flo = [0, 0]
    fhi = [0, 0]
    for want in (0, 1):
        if want:
            T = s2_extract(wr, 0, n_wr, lo, hi)
        else:
            T = s2_extract(rd, 0, n_rd, lo, hi)
        v.n_tot += len(T)
        if len(T) < MIN_FIT:
            continue                       # scaffolding (e.g. the sink read)
        if s2_fit_check(T, lo, hi):
            fitted[want] = True
            mn = mx = T[0]
            for a in T:
                if a < mn:
                    mn = a
                if a > mx:
                    mx = a
            flo[want] = mn
            fhi[want] = mx + WORD
        else:
            v.ok = False
    for want in (0, 1):
        if fitted[want]:
            v.fit_lo[v.n_fit] = flo[want]
            v.fit_hi[v.n_fit] = fhi[want]
            v.n_fit += 1
    if v.ok and fitted[0] and fitted[1]:
        if fhi[0] <= flo[1] or fhi[1] <= flo[0]:
            v.ok = False                   # disjoint footprints = 2 arrays
            v.cut = flo[1] if flo[1] > flo[0] else flo[0]


def s2_cand_insert(cand, c):
    """Descending-unique bounded insert (C: static array + count + memmove;
    when full, the smallest candidate is dropped — maximal munch consumes
    candidates from the top anyway)."""
    p = 0
    while p < len(cand) and cand[p] > c:
        p += 1
    if p < len(cand) and cand[p] == c:
        return
    if len(cand) < S2_MAX_CAND:
        cand.insert(p, c)
    elif p < S2_MAX_CAND:
        cand.insert(p, c)
        cand.pop()


def s2_repair(rd, n_rd, wr, n_wr, lo, hi, m, ridx, depth, out_lo, out_hi):
    """Repairs one region into verified sub-regions, appended to
    out_lo/out_hi. Returns the part count, or -1 (abort). Recursion is
    bounded by MAX_SPLIT_DEPTH; per-call scratch maps to static per-depth
    frames in C."""
    v = S2Verdict()
    s2_verify(rd, n_rd, wr, n_wr, lo, hi, v)
    if v.ok:
        out_lo.append(lo)                  # C: out[cnt++]
        out_hi.append(hi)
        return 1
    if depth >= MAX_SPLIT_DEPTH:
        return -1
    if v.cut >= 0:
        c = v.cut
        t_lo, t_hi = [], []                # C: static per-depth frame
        r1 = s2_repair(rd, n_rd, wr, n_wr, lo, c, m, ridx, depth + 1,
                       t_lo, t_hi)
        if r1 >= 0:
            r2 = s2_repair(rd, n_rd, wr, n_wr, c, hi, m, ridx, depth + 1,
                           t_lo, t_hi)
            if r2 >= 0:
                for k in range(r1 + r2):
                    out_lo.append(t_lo[k])
                    out_hi.append(t_hi[k])
                return r1 + r2
    # Candidate cuts, strongest first:
    #   1. footprint edges of any direction that DID fit (D's writes fit
    #      inside the failing A+B+D region -> its fp_lo is the B|D boundary)
    #   2. init stitch points + window wrap targets, maximal munch (largest
    #      valid prefix wins — small prefixes of a replayed array also fit,
    #      so smallest-first would accept garbage cuts). Wrap targets =
    #      addresses reached by a per-direction backward jump: a replaying
    #      stream repeatedly rewinds to its own base. They are the boundary
    #      source stitch points cannot provide when two arrays are
    #      initialised as one unbroken ascending run (2mm A|B; C|tmp at
    #      SMALL: consecutive ascending-adjacent sweeps never break the +4
    #      run, so no stitch exists at the boundary).
    fpc = []                               # C: uint32 fpc[4]
    for k in range(v.n_fit):
        if lo < v.fit_lo[k] < hi and v.fit_lo[k] not in fpc:
            fpc.append(v.fit_lo[k])
        if lo < v.fit_hi[k] < hi and v.fit_hi[k] not in fpc:
            fpc.append(v.fit_hi[k])
    fpc.sort(reverse=True)                 # <=4 entries; C: insertion sort
    cand = []                              # C: static uint32 [depth][512]
    for s in range(m.n_stitch):
        if m.stitch_reg[s] == ridx and lo < m.stitch_addr[s] < hi:
            s2_cand_insert(cand, m.stitch_addr[s])
    # Each direction is now its own array (optimisation A), so the per-direction
    # `prev` tracking is one scalar per scan instead of an indexed pair. The
    # detected backward-jump set is identical: the split is stable, so each
    # array preserves that direction's temporal order. Insertion order into
    # `cand` differs, which is immaterial — s2_cand_insert keeps it
    # descending-unique.
    for arr, n in ((rd, n_rd), (wr, n_wr)):
        prev = -1
        for i in range(n):
            a = arr[i]
            if a < lo or a >= hi:
                continue
            if prev >= 0 and a > lo and a < prev:
                s2_cand_insert(cand, a)
            prev = a
    for phase in (0, 1):
        seq = fpc if phase == 0 else cand
        for c in seq:
            if phase == 1 and c in fpc:    # already tried (<=4, linear scan)
                continue
            if not (lo < c < hi):
                continue
            lv = S2Verdict()
            s2_verify(rd, n_rd, wr, n_wr, lo, c, lv)
            if lv.n_tot == 0 or not lv.ok:
                continue
            t_lo, t_hi = [], []            # C: static per-depth frame
            r = s2_repair(rd, n_rd, wr, n_wr, c, hi, m, ridx, depth + 1,
                          t_lo, t_hi)
            if r >= 0:
                out_lo.append(lo)
                out_hi.append(c)
                for k in range(r):
                    out_lo.append(t_lo[k])
                    out_hi.append(t_hi[k])
                return 1 + r
    return -1


def s2_merge(rd, n_rd, wr, n_wr, p_lo, p_hi, n_parts):
    """Canonicalise: re-merge adjacent parts whose COMBINED traffic
    verifies as one region. Repair may over-split a replayed array at one
    of its own wrap targets (a prefix of rows also fits); the merged whole
    re-fits as a single descriptor, while genuinely distinct arrays fail
    (interleaved reads don't fit; disjoint footprints trip the rule).
    Parts arrive ascending (repair emits left-to-right). Returns the new
    part count; C: in-place arrays with explicit shifting."""
    changed = True
    while changed:
        changed = False
        i = 0
        while i < n_parts - 1:
            v = S2Verdict()
            s2_verify(rd, n_rd, wr, n_wr, p_lo[i], p_hi[i + 1], v)
            if v.ok:
                p_hi[i] = p_hi[i + 1]
                for k in range(i + 1, n_parts - 1):
                    p_lo[k] = p_lo[k + 1]
                    p_hi[k] = p_hi[k + 1]
                n_parts -= 1
                changed = True
            else:
                i += 1
    return n_parts


def separate_streams(pre_sts, window_ops):
    """Stage 2, host-facing wrapper around the C-shaped s2_* core.
    pre_sts = pre-window store addresses (temporal); window_ops =
    kernel-window [(is_st, addr)] (scaffold zones pre-filtered).
    Returns (streams, diag) or (None, diag) on abort. Each stream:
    {lo, hi, reads: [...], writes: [...]} in temporal order."""
    # host sugar: word-align filter + packing into the C trace record
    pre = [a for a in pre_sts if a % WORD == 0]
    ops = [((a & OP_ADDR) | (OP_ST if s else 0)) for s, a in window_ops]
    n_ops = len(ops)

    # optimisation A: direction-split once, up front (see s2_split_dirs)
    rd, wr = [], []
    s2_split_dirs(ops, 0, n_ops, rd, wr)
    n_rd, n_wr = len(rd), len(wr)

    m = S2Map()
    if s2_phase_a(pre, len(pre), m) < 0:
        return None, {"map": [], "repairs": [],
                      "abort": ("phase-a", "capacity")}
    diag = {"map": [(m.lo[r], m.hi[r]) for r in range(m.n)],
            "repairs": [], "abort": None}
    final = []
    for r in range(m.n):
        touched = False
        for arr, n in ((rd, n_rd), (wr, n_wr)):
            for i in range(n):
                if m.lo[r] <= arr[i] < m.hi[r]:
                    touched = True
                    break
            if touched:
                break
        if not touched:
            continue                       # init-only map entry, unused
        p_lo, p_hi = [], []
        n_parts = s2_repair(rd, n_rd, wr, n_wr, m.lo[r], m.hi[r], m, r, 0,
                            p_lo, p_hi)
        if n_parts < 0:
            diag["abort"] = (m.lo[r], m.hi[r])
            return None, diag
        if n_parts > 1:
            n_parts = s2_merge(rd, n_rd, wr, n_wr, p_lo, p_hi, n_parts)
            diag["repairs"].append(
                ((m.lo[r], m.hi[r]),
                 [(p_lo[k], p_hi[k]) for k in range(n_parts)]))
        for k in range(n_parts):
            final.append((p_lo[k], p_hi[k]))
    streams = []
    for lo, hi in sorted(final):
        streams.append({
            "lo": lo, "hi": hi,
            "reads": [a for s, a in window_ops if not s and lo <= a < hi],
            "writes": [a for s, a in window_ops if s and lo <= a < hi],
        })
    assigned = sum(len(s["reads"]) + len(s["writes"]) for s in streams)
    diag["unassigned"] = len(window_ops) - assigned
    return streams, diag


# ===========================================================================
# Stage 1 — preprocess: marker clipping, pass split, scaffold filter
# (01_trace_format.md). C-shaped: single scan over packed ops.
# ===========================================================================

def s1_preprocess(ops, n_ops):
    """Returns (prewindow_stores, passes) or (None, None) if the marker
    protocol is violated. prewindow_stores = store addresses before the
    kernel-start marker (scaffold zones excluded) — stage 2's map source.
    passes = list of per-pass packed-op lists, scaffold zones excluded.
    C: index ranges over one filtered buffer instead of per-pass lists."""
    w_start = -1
    w_end = -1
    for i in range(n_ops):
        w = ops[i]
        if not (w & OP_ST):
            continue
        a = w & OP_ADDR
        if w_start < 0:
            if a == MARKER_START:
                w_start = i + 1
        elif a == MARKER_END:
            w_end = i
            break
    if w_start < 0 or w_end < 0:
        return None, None                  # missing boundary — invalid trace
    pre = []                               # C: static scratch + count
    for i in range(w_start - 1):
        w = ops[i]
        if (w & OP_ST) and not s1_in_scaffold(w & OP_ADDR):
            pre.append(w & OP_ADDR)
    passes = [[]]                          # C: cut-index array
    for i in range(w_start, w_end):
        w = ops[i]
        a = w & OP_ADDR
        if (w & OP_ST) and a == MARKER_PASS:
            if len(passes) >= S1_MAX_PASSES:
                return None, None
            passes.append([])
            continue
        if s1_in_scaffold(a):
            continue
        passes[-1].append(w)
    for p in passes:
        if not p:
            return None, None              # empty pass segment — invalid
    return pre, passes


# ===========================================================================
# Stage 5 — stream selection (05_stream_selection.md)
# ===========================================================================

def s5_unique_count(T, lo, hi):
    """Swept-footprint size |set(T)| via bitmap (C: static scratch)."""
    span_words = (hi - lo) // WORD
    bm = bytearray((span_words + 7) // 8)
    cnt = 0
    for a in T:
        w = (a - lo) // WORD
        if not (bm[w >> 3] >> (w & 7)) & 1:
            bm[w >> 3] |= 1 << (w & 7)
            cnt += 1
    return cnt


def s5_reuse_rank(reuse_dim):
    if reuse_dim == 1:
        return 0                           # innermost reuse (row/broadcast)
    if reuse_dim == 2:
        return 1                           # plane reuse across the outer loop
    return 2                               # no reuse


def s5_select(read_cands, write_cands):
    """Per-pass selection. Candidates are dicts {desc, T, total, unique}.
    Returns {in0, in1, out0, dropped} or None on over-capacity."""
    sel = {"in0": None, "in1": None, "out0": None, "dropped": []}
    max_total = 0
    for c in read_cands:
        if c["total"] > max_total:
            max_total = c["total"]
    keep = []
    for c in read_cands:
        if c["total"] < MIN_STREAM_TRANSACTIONS:
            sel["dropped"].append((c, "size"))
        elif c["total"] * INNER_LOOP_RATIO < max_total:
            sel["dropped"].append((c, "structural"))
        else:
            keep.append(c)
    if len(keep) > 2:
        return None                        # over-capacity: report, don't drop
    if len(keep) == 1:
        sel["in0"] = keep[0]
    elif len(keep) == 2:
        if keep[0]["unique"] >= keep[1]["unique"]:
            big, small = keep[0], keep[1]
        else:
            big, small = keep[1], keep[0]
        if big["unique"] >= SLOT_SIZE_RATIO * small["unique"]:
            sel["in0"], sel["in1"] = big, small    # matrix-to-in0 rule
        else:
            k0 = (s5_reuse_rank(keep[0]["desc"].reuse_dim),
                  -keep[0]["total"], keep[0]["desc"].base)
            k1 = (s5_reuse_rank(keep[1]["desc"].reuse_dim),
                  -keep[1]["total"], keep[1]["desc"].base)
            if k0 <= k1:
                sel["in0"], sel["in1"] = keep[0], keep[1]
            else:
                sel["in0"], sel["in1"] = keep[1], keep[0]
    if len(write_cands) > 1:
        return None                        # one out0 slot only
    if write_cands:
        sel["out0"] = write_cands[0]
    return sel


# ===========================================================================
# Stage 6 — reconstruction check (06_reconstruction_check.md)
# ===========================================================================

def s6_check(desc, T):
    """List equality of the AGU walk vs the stream's temporal sequence.
    Returns the first divergent index, or -1 if the reconstruction holds.
    Streaming generate-and-compare — the walk is never materialised (in C
    this keeps stage 6 allocation-free; gemm-SMALL's walk is 336k
    elements)."""
    b0 = desc.bound[0] or 1
    b1 = desc.bound[1] or 1
    b2 = desc.bound[2] or 1
    n = len(T)
    if b0 * b1 * b2 != n:
        return min(b0 * b1 * b2, n)
    i = 0
    for i2 in range(b2):
        for i1 in range(b1):
            a12 = desc.base + i1 * desc.stride[1] + i2 * desc.stride[2]
            for i0 in range(b0):
                if a12 + i0 * desc.stride[0] != T[i]:
                    return i
                i += 1
    return -1


# ===========================================================================
# End-to-end pipeline + L2 table emitter
# ===========================================================================

def run_pipeline(ops, n_ops):
    """Stages 1-6 on one packed-op trace. Returns (result, diag);
    result None on abort. result = {"passes": [{"in0"/"in1"/"out0":
    cand|None, "dropped": [(cand, reason)]}]}, each cand carrying its
    inferred descriptor and its temporal stream."""
    diag = {"stage": "", "detail": None}
    pre, passes = s1_preprocess(ops, n_ops)
    if pre is None:
        diag["stage"] = "s1"
        return None, diag

    # stage 2: map from pre-window; verify/repair on the full window.
    # Optimisation A: the window is direction-split ONCE here. The split is
    # stable, so each pass occupies a contiguous index range in rd/wr —
    # recorded below and reused by stages 3-6, so no pass is ever re-split.
    pre_al = [a for a in pre if a % WORD == 0]     # host sugar (C: loop)
    rd, wr = [], []
    rd_beg, rd_end, wr_beg, wr_end = [], [], [], []
    for p in passes:
        rd_beg.append(len(rd))
        wr_beg.append(len(wr))
        s2_split_dirs(p, 0, len(p), rd, wr)
        rd_end.append(len(rd))
        wr_end.append(len(wr))
    n_rd, n_wr = len(rd), len(wr)

    m = S2Map()
    if s2_phase_a(pre_al, len(pre_al), m) < 0:
        diag["stage"] = "s2-phase-a"
        return None, diag
    final = []
    for r in range(m.n):
        touched = False
        for arr, n in ((rd, n_rd), (wr, n_wr)):
            for i in range(n):
                if m.lo[r] <= arr[i] < m.hi[r]:
                    touched = True
                    break
            if touched:
                break
        if not touched:
            continue
        p_lo, p_hi = [], []
        n_parts = s2_repair(rd, n_rd, wr, n_wr, m.lo[r], m.hi[r], m, r, 0,
                            p_lo, p_hi)
        if n_parts < 0:
            diag["stage"] = "s2-repair"
            diag["detail"] = (m.lo[r], m.hi[r])
            return None, diag
        if n_parts > 1:
            n_parts = s2_merge(rd, n_rd, wr, n_wr, p_lo, p_hi, n_parts)
        for k in range(n_parts):
            final.append((p_lo[k], p_hi[k]))

    # stages 3-6 per pass (over this pass's slice of the direction arrays)
    result = {"passes": []}
    for pidx in range(len(passes)):
        read_cands = []
        write_cands = []
        for lo, hi in final:
            for want in (0, 1):
                if want:
                    T = s2_extract(wr, wr_beg[pidx], wr_end[pidx], lo, hi)
                else:
                    T = s2_extract(rd, rd_beg[pidx], rd_end[pidx], lo, hi)
                if len(T) < MIN_FIT:
                    continue               # scaffolding for this pass
                d = recover_descriptor(T)
                if not s2_fit_check(T, lo, hi):
                    diag["stage"] = "s3"
                    diag["detail"] = (pidx, lo, hi, "ST" if want else "LD")
                    return None, diag
                infer_reuse_dim(d, T)
                cand = {"desc": d, "T": T, "total": len(T),
                        "unique": s5_unique_count(T, lo, hi)}
                if want:
                    write_cands.append(cand)
                else:
                    read_cands.append(cand)
        sel = s5_select(read_cands, write_cands)
        if sel is None:
            diag["stage"] = "s5"
            diag["detail"] = pidx
            return None, diag
        for slot in ("in0", "in1", "out0"):
            c = sel[slot]
            if c is None:
                continue
            div = s6_check(c["desc"], c["T"])
            if div >= 0:
                diag["stage"] = "s6"
                diag["detail"] = (pidx, slot, div)
                return None, diag
        result["passes"].append(sel)
    return result, diag


def emit_words(result, kernel_id):
    """Serialise to the version-1 table: list of (uint32, comment).
    C: writes the words straight into L2 at STRIDE_TABLE_ADDR."""
    words = [
        (STRIDE_MAGIC, 'magic "STRD"'),
        (STRIDE_VERSION, "version"),
        (kernel_id, "kernel_id"),
        (len(result["passes"]), "num_passes"),
    ]
    for pidx, sel in enumerate(result["passes"]):
        mask = ((1 if sel["in0"] else 0)
                | (2 if sel["in1"] else 0)
                | (4 if sel["out0"] else 0))
        words.append((mask, f"pass[{pidx}] valid_mask"))
        for slot in ("in0", "in1", "out0"):
            c = sel[slot]
            if c is None:
                for k in range(12):
                    words.append((0, f"pass[{pidx}] {slot} (unused)"))
                continue
            d = c["desc"]
            words.append((d.base & 0xFFFFFFFF, f"pass[{pidx}] {slot} base"))
            words.append((ELEMENT_SIZE_VALUE, "element_size"))
            words.append((d.dim, "dim"))
            for k in range(3):
                words.append((d.bound[k] & 0xFFFFFFFF, f"bound[{k}]"))
            for k in range(3):
                words.append((d.stride[k] & 0xFFFFFFFF, f"stride[{k}]"))
            words.append((1, "k_rows"))
            words.append((1, "k_cols"))
            words.append((d.reuse_dim, "reuse_dim"))
    return words


def write_hex(path, words):
    """Host-side: one 32-bit word per line for $readmemh, read sequentially
    into a temp array and placed at STRIDE_TABLE_ADDR by the testbench (the
    banked L2 has no flat byte-indexed array, so a functional `@addr`
    directive can't target it — the base is a comment)."""
    with open(path, "w") as f:
        f.write(f"// STRIDE descriptor table -> L2 @ 0x{STRIDE_TABLE_ADDR:08X} "
                f"(placed by testbench; firmware reads from here)\n")
        for v, comment in words:
            f.write(f"{v:08X}   // {comment}\n")


# ===========================================================================
# Step-2 driver (host-side; not ported to C)
# ===========================================================================

_agu_walk = agu_walk    # historical local name used by the step-2 driver


def _reference_streams():
    """Import the harness reference table; yield (kernel, dataset, pass_idx,
    slot, ref_desc) for every programmed stream."""
    import stride_harness as H
    for kernel in ("gemm", "2mm", "atax", "mvt"):
        for ds in ("MINI", "SMALL"):
            ref = H.kernel_ref(kernel, ds)
            for pidx, p in enumerate(ref["passes"]):
                for slot in ("in0", "in1", "out0"):
                    if slot in p:
                        name, desc = p[slot]   # desc = (dim, bounds, strides, reuse)
                        yield kernel, ds, pidx, slot, name, desc


def run_check():
    rows = []
    n_pass = 0
    n_fail = 0
    capacity_fired = {"gemm": False, "2mm": False}
    for kernel, ds, pidx, slot, name, ref in _reference_streams():
        rdim, rbound, rstride, rreuse = ref
        oracle = _agu_walk(rdim, rbound, rstride, base=0)
        d = infer(oracle)

        # (1) AGU-walk equivalence: recovered vs reference produce same seq
        got = _agu_walk(d.dim, d.bound, d.stride, base=0)
        equiv = (got == oracle)
        # (2) reuse_dim must match the capacity-adjusted reference
        reuse_ok = (d.reuse_dim == rreuse)
        collapsed = (d.dim != rdim)

        ok = equiv and reuse_ok
        if ok:
            n_pass += 1
        else:
            n_fail += 1
        if kernel in capacity_fired and ds == "SMALL" and rreuse == MAX_DIM \
                and slot == "in1" and d.reuse_dim == MAX_DIM:
            # in1 plane exceeded capacity and stage 4 forced MAX_DIM
            if 2 in [j for j in (1, 2) if d.stride[j] == 0]:
                capacity_fired[kernel] = True

        rows.append((kernel, ds, pidx, slot, name, d, rreuse,
                     equiv, reuse_ok, collapsed, ok))

    # ---- report -----------------------------------------------------------
    print("=== STRIDE step-2 check: stages 3+4 on oracle streams ===\n")
    hdr = (f"{'kernel':6} {'ds':5} {'p':1} {'slot':4} {'arr':4} "
           f"{'recovered dim/bound/stride':38} {'reuse':5} {'ref':4} verdict")
    print(hdr)
    print("-" * len(hdr))
    for (kernel, ds, pidx, slot, name, d, rreuse,
         equiv, reuse_ok, collapsed, ok) in rows:
        shape = f"{d.dim}D {tuple(d.bound)}/{tuple(d.stride)}"
        v = "OK" if ok else "FAIL"
        if ok and collapsed:
            v = "OK(collapsed)"
        flags = ""
        if not equiv:
            flags += " !walk"
        if not reuse_ok:
            flags += f" !reuse(got {d.reuse_dim})"
        print(f"{kernel:6} {ds:5} {pidx:1} {slot:4} {name:4} "
              f"{shape:38} {d.reuse_dim:5} {rreuse:4} {v}{flags}")

    print("\n=== GATE ===")
    print(f"  streams: {n_pass} pass / {n_fail} fail "
          f"(of {n_pass + n_fail})")
    cap = capacity_fired["gemm"] and capacity_fired["2mm"]
    print(f"  capacity branch (reuse_dim=2 -> MAX_DIM at SMALL): "
          f"gemm={capacity_fired['gemm']} 2mm={capacity_fired['2mm']} "
          f"=> {'FIRED' if cap else 'NOT FIRED'}")
    ok = n_fail == 0 and cap
    print(f"  GATE: {'PASS' if ok else 'SEE FINDINGS'}")
    return 0 if ok else 1


KERNEL_ID = {"gemm": 0, "2mm": 1, "atax": 2, "mvt": 3}


def load_trace_packed(path):
    """Host-side: read a `LD/ST 0x<hex>` trace into the packed uint32 record
    (addr & ~3) | dir. The 32-bit low word of the printed address is kept."""
    ops = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) != 2 or p[0] not in ("LD", "ST"):
                continue
            a = int(p[1], 16) & 0xFFFFFFFF
            ops.append((a & OP_ADDR) | (OP_ST if p[0] == "ST" else 0))
    return ops


def run_emit(trace_path, kernel, out_path):
    """Standalone trace -> table: the real Phase-1..6 pipeline on a
    marker-bearing trace (no oracle). This is the S0-regeneration and
    C-port-equivalent entry point."""
    ops = load_trace_packed(trace_path)
    res, diag = run_pipeline(ops, len(ops))
    if res is None:
        print(f"[STRIDE] ABORT at {diag['stage']} ({diag.get('detail')})")
        return 1
    words = emit_words(res, KERNEL_ID[kernel])
    write_hex(out_path, words)
    drops = sum(len(s["dropped"]) for s in res["passes"])
    print(f"[STRIDE] {kernel}: {len(res['passes'])} pass(es), "
          f"{drops} dropped, {len(words)} words -> {out_path}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="run the step-2 self-check (stages 3+4 on oracle "
                         "streams, all kernels x MINI/SMALL)")
    ap.add_argument("--emit", metavar="TRACE",
                    help="run the full pipeline on a marker-bearing trace "
                         "and emit its L2 table (needs --kernel, --out)")
    ap.add_argument("--kernel", choices=list(KERNEL_ID))
    ap.add_argument("--out", help="output .hex path for --emit")
    args = ap.parse_args()
    if args.check:
        sys.exit(run_check())
    if args.emit:
        if not args.kernel or not args.out:
            ap.error("--emit needs --kernel and --out")
        sys.exit(run_emit(args.emit, args.kernel, args.out))
    ap.error("nothing to do; try --check or --emit <trace> --kernel <k> --out <hex>")


if __name__ == "__main__":
    main()
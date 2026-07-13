#!/usr/bin/env python3
"""STRIDE step-1 harness: trace parser, AGU walk, reference-descriptor table,
oracle stream separation, and the step-1 gate.

This file is measuring equipment, not the inference tool. It knows the ground
truth (the Dual reference descriptors transcribed from se_bench.c) and uses it
to (a) resolve each array's base address from the trace itself, (b) split the
trace into per-array per-direction streams, and (c) verify each stream against
the reference descriptor's AGU walk by exact list equality. stride_infer.py
(steps 2+) must reproduce these streams without the ground truth.

Usage:
    python3 stride_harness.py <trace> --kernel gemm --dataset MINI
    python3 stride_harness.py --gate [--simdir ../../../../../sim]

Traces: sim/{kernel}_{dataset}_bl_rtl.trace ("LD 0x<16hex>" / "ST 0x<16hex>",
one 32-bit core-port operation per line; may or may not contain STRIDE
markers at 0x1C07F000/4/8).
"""

import argparse
import os
import sys

MAX_DIM = 3          # se_bench.c: reuse disabled
REUSE_CAP_ELEMS = 2048  # reuse_buffer capacity in 32-bit words

MARKER_START = 0x1C07F000
MARKER_PASS = 0x1C07F004
MARKER_END = 0x1C07F008
MARKER_ADDRS = {MARKER_START, MARKER_PASS, MARKER_END}

# Address ranges that are never kernel-array traffic.
SCAFFOLD_RANGES = (
    (0x1C07E000, 0x1C07EFFF),  # BENCH_RESULTS slots
    (0x1C07F000, 0x1C07F0FF),  # STRIDE markers
    (0x1A104000, 0x1A1040FF),  # SoC stdout / exit flag
    (0x20000000, 0x20000FFF),  # exit flag (observed 0x20000004)
)


def in_scaffold_range(addr):
    return any(lo <= addr <= hi for lo, hi in SCAFFOLD_RANGES)


# ---------------------------------------------------------------------------
# Reference descriptors (ground truth, transcribed from se_bench.c Dual
# variants: gemm_se_pw_dual, mm_se_pass{1,2}_pw_dual, atax_se_pass{1,2}_pw_dual,
# mvt_se_pass{1,2}_pw; mvt's pw IS its dual configuration).
# A descriptor is (dim, bounds[3], strides[3], reuse_dim). Bounds/strides in
# firmware argument order: bound[0] innermost. Strides in bytes.
# ---------------------------------------------------------------------------

def _cap(plane_elems, else_dim=2):
    return else_dim if plane_elems <= REUSE_CAP_ELEMS else MAX_DIM


def kernel_ref(kernel, dataset):
    """Return {arrays: [(name, elem_count)] , passes: [ {slot: (array, desc)} ]}.
    Array list order is irrelevant to resolution (resolution is trace-driven).
    """
    if kernel == "gemm":
        NI, NJ, NK = {"MINI": (20, 25, 30), "SMALL": (60, 70, 80)}[dataset]
        return {
            "dims": dict(NI=NI, NJ=NJ, NK=NK),
            "arrays": [("A", NI * NK), ("B", NK * NJ), ("C", NI * NJ)],
            "passes": [{
                "in0": ("A", (3, (NK, NJ, NI), (4, 0, 4 * NK), 1)),
                "in1": ("B", (3, (NK, NJ, NI), (4 * NJ, 4, 0), _cap(NK * NJ))),
                "out0": ("C", (2, (NJ, NI, 0), (4, 4 * NJ, 0), MAX_DIM)),
            }],
        }
    if kernel == "2mm":
        NI, NJ, NK, NL = {"MINI": (16, 18, 22, 24),
                          "SMALL": (40, 50, 70, 80)}[dataset]
        return {
            "dims": dict(NI=NI, NJ=NJ, NK=NK, NL=NL),
            "arrays": [("A", NI * NK), ("B", NK * NJ), ("C", NJ * NL),
                       ("tmp", NI * NJ), ("D", NI * NL)],
            "passes": [{
                "in0": ("A", (3, (NK, NJ, NI), (4, 0, 4 * NK), 1)),
                "in1": ("B", (3, (NK, NJ, NI), (4 * NJ, 4, 0), _cap(NK * NJ))),
                "out0": ("tmp", (2, (NJ, NI, 0), (4, 4 * NJ, 0), MAX_DIM)),
            }, {
                "in0": ("tmp", (3, (NJ, NL, NI), (4, 0, 4 * NJ), 1)),
                "in1": ("C", (3, (NJ, NL, NI), (4 * NL, 4, 0), _cap(NJ * NL))),
                "out0": ("D", (2, (NL, NI, 0), (4, 4 * NL, 0), MAX_DIM)),
            }],
        }
    if kernel == "atax":
        M, N = {"MINI": (38, 42), "SMALL": (116, 124)}[dataset]
        return {
            "dims": dict(M=M, N=N),
            "arrays": [("A", M * N), ("x", N), ("y", N), ("tmp", M)],
            "passes": [{
                "in0": ("A", (2, (N, M, 0), (4, 4 * N, 0), MAX_DIM)),
                "in1": ("x", (2, (N, M, 0), (4, 0, 0), 1)),
                "out0": ("tmp", (1, (M, 0, 0), (4, 0, 0), MAX_DIM)),
            }, {
                "in0": ("A", (2, (M, N, 0), (4 * N, 4, 0), MAX_DIM)),
                "in1": ("tmp", (2, (M, N, 0), (4, 0, 0), 1)),
                "out0": ("y", (1, (N, 0, 0), (4, 0, 0), MAX_DIM)),
            }],
        }
    if kernel == "mvt":
        N = {"MINI": 40, "SMALL": 120}[dataset]
        return {
            "dims": dict(N=N),
            "arrays": [("A", N * N), ("x1", N), ("x2", N),
                       ("y1", N), ("y2", N)],
            "passes": [{
                "in0": ("A", (2, (N, N, 0), (4, 4 * N, 0), MAX_DIM)),
                "in1": ("y1", (2, (N, N, 0), (4, 0, 0), 1)),
                "out0": ("x1", (1, (N, 0, 0), (4, 0, 0), MAX_DIM)),
            }, {
                "in0": ("A", (2, (N, N, 0), (4 * N, 4, 0), MAX_DIM)),
                "in1": ("y2", (2, (N, N, 0), (4, 0, 0), 1)),
                "out0": ("x2", (1, (N, 0, 0), (4, 0, 0), MAX_DIM)),
            }],
        }
    raise ValueError("unknown kernel " + kernel)


# ---------------------------------------------------------------------------
# AGU walk (Eq. 6.1): innermost-first, reuse_dim ignored (BL issues every
# iteration's address explicitly).
# ---------------------------------------------------------------------------

def agu_walk(desc, base=0):
    _, bounds, strides, _ = desc
    b0, b1, b2 = (bounds[0] or 1), (bounds[1] or 1), (bounds[2] or 1)
    s0, s1, s2 = strides
    out = []
    for i2 in range(b2):
        for i1 in range(b1):
            a12 = base + i1 * s1 + i2 * s2
            for i0 in range(b0):
                out.append(a12 + i0 * s0)
    return out


def expected_streams(ref):
    """Per array: expected kernel-phase LD and ST offset sequences
    (concatenation of walks across passes, temporal pass order), plus the
    pass index of each array's first use per direction (tie-breaker for
    arrays with identical shape and walk, e.g. mvt y1/y2)."""
    reads = {name: [] for name, _ in ref["arrays"]}
    writes = {name: [] for name, _ in ref["arrays"]}
    first_use = {}
    for pidx, p in enumerate(ref["passes"]):
        for slot in ("in0", "in1"):
            if slot in p:
                name, desc = p[slot]
                first_use.setdefault((name, "LD"), pidx)
                reads[name].extend(agu_walk(desc))
        name, desc = p["out0"]
        first_use.setdefault((name, "ST"), pidx)
        writes[name].extend(agu_walk(desc))
    return reads, writes, first_use


# ---------------------------------------------------------------------------
# Trace parsing
# ---------------------------------------------------------------------------

def parse_trace(path):
    ops = []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 2 or parts[0] not in ("LD", "ST"):
                raise ValueError(f"{path}:{lineno}: bad line {line!r}")
            ops.append((parts[0] == "ST", int(parts[1], 16)))
    return ops  # list of (is_store, addr)


# ---------------------------------------------------------------------------
# Oracle resolution: find each array's base from the kernel-phase streams.
#
# Kernel phase starts at the first LD inside the array block (no init loop
# reads its own arrays; init is store-only inside the block). The array block
# is estimated from ST-address clusters large enough to hold the smallest
# array. Every reference stream starts at its array's element 0, so a
# first-touch address is a candidate base; the claim is validated by exact
# equality of the direction-filtered interval subsequence against the
# expected stream (falling back to longest-prefix scoring when no candidate
# matches exactly, which flags real BL/reference divergences without
# derailing resolution).
# ---------------------------------------------------------------------------

def st_clusters(ops, gap=64):
    uniq = sorted({a for s, a in ops if s and not in_scaffold_range(a)})
    if not uniq:
        return []
    clusters = []
    start = prev = uniq[0]
    for a in uniq[1:]:
        if a - prev > gap:
            clusters.append((start, prev))
            start = a
        prev = a
    clusters.append((start, prev))
    return clusters


def find_kernel_start(ops, block_clusters, window=200, need=100):
    """First block-LD that opens a dense run of block-LDs.

    'First LD inside the block' is not enough: the preamble (crt0 bss
    zeroing, bench setup) issues stray reads of globals that share the bss
    block with the arrays, and the init sweeps that follow are store-only —
    a naive first-LD cut lands mid-init and the init sweeps then impersonate
    kernel write streams. Kernel inner loops are LD-dense (>=1 array read
    per iteration), so demand `need` block-LDs in the next `window` ops."""
    is_block_ld = [
        (not s) and any(lo <= a <= hi for lo, hi in block_clusters)
        for s, a in ops]
    prefix = [0]
    for b in is_block_ld:
        prefix.append(prefix[-1] + int(b))
    n = len(ops)
    for i in range(n):
        if is_block_ld[i] and prefix[min(n, i + window)] - prefix[i] >= need:
            return i
    return None


def prefix_match_len(seq, ref):
    n = min(len(seq), len(ref))
    for i in range(n):
        if seq[i] != ref[i]:
            return i
    return n


class Resolved:
    def __init__(self, name, base, count):
        self.name = name
        self.base = base
        self.count = count
        self.end = base + 4 * count  # exclusive

    def contains(self, addr):
        return self.base <= addr < self.end


def resolve_arrays(kernel_ops, ref, exp_reads, exp_writes, first_use):
    """Trace-driven base resolution. A first-touch address claims an array
    when the reference walk (rebased to that address) is a prefix of the
    interval's direction-filtered stream: equal length = exact, longer =
    stream with extras (accumulator reads and the like). Under-length
    prefixes are scaffolding (e.g. mvt reads x1[0..N-1] as accumulator
    input before writing it; that must not claim a read-stream array).
    Candidates identical in shape (mvt y1/y2, x1/x2) are tie-broken by
    first-use pass index — trace pass order is program pass order.
    Returns (resolved{name: Resolved}, notes[list of str])."""
    sizes = dict(ref["arrays"])
    resolved = {}
    notes = []

    def interval_stream(base, count, want_store):
        end = base + 4 * count
        return [a for s, a in kernel_ops
                if s == want_store and base <= a < end]

    idx = 0
    n_ops = len(kernel_ops)
    while idx < n_ops and len(resolved) < len(sizes):
        is_st, addr = kernel_ops[idx]
        idx += 1
        if in_scaffold_range(addr):
            continue
        if any(r.contains(addr) for r in resolved.values()):
            continue
        # first touch of an unresolved interval: try candidates
        exp = exp_writes if is_st else exp_reads
        direction = "ST" if is_st else "LD"
        hits = []
        for name, cnt in sizes.items():
            if name in resolved or not exp[name]:
                continue
            if exp[name][0] != 0:
                continue  # all reference streams start at element 0
            stream = interval_stream(addr, cnt, is_st)
            want = [addr + off for off in exp[name]]
            if len(stream) >= len(want) and stream[:len(want)] == want:
                hits.append((first_use[(name, direction)], name, cnt,
                             len(stream) - len(want)))
        if not hits:
            continue  # scaffolding op
        hits.sort()
        if len(hits) > 1 and hits[0][0] == hits[1][0]:
            names = [h[1] for h in hits]
            raise RuntimeError(f"ambiguous resolution at 0x{addr:08x}: {names}")
        _, name, cnt, extra = hits[0]
        resolved[name] = Resolved(name, addr, cnt)
        if extra:
            notes.append(f"{name}: {direction} stream carries {extra} extra "
                         f"ops beyond the reference walk")
    missing = [n for n in sizes if n not in resolved]
    if missing:
        notes.append(f"UNRESOLVED arrays: {missing}")
    return resolved, notes


# ---------------------------------------------------------------------------
# Per-trace analysis + report
# ---------------------------------------------------------------------------

def analyze(path, kernel, dataset):
    ref = kernel_ref(kernel, dataset)
    exp_reads, exp_writes, first_use = expected_streams(ref)
    ops = parse_trace(path)

    result = {
        "path": path, "kernel": kernel, "dataset": dataset,
        "lines": len(ops),
        "ld": sum(1 for s, _ in ops if not s),
        "st": len(ops) - sum(1 for s, _ in ops if not s),
        "markers": sorted({a for s, a in ops if s and a in MARKER_ADDRS}),
        "streams": {}, "notes": [], "ok": True,
    }

    min_span = min(cnt for _, cnt in ref["arrays"]) * 4
    blocks = [(lo, hi) for lo, hi in st_clusters(ops) if hi - lo + 4 >= min_span]
    kstart = find_kernel_start(ops, blocks)
    if kstart is None:
        result["notes"].append("no kernel-phase LD found inside array block")
        result["ok"] = False
        return result
    result["kernel_start"] = kstart
    kernel_ops = ops[kstart:]
    init_ops = ops[:kstart]

    resolved, notes = resolve_arrays(kernel_ops, ref, exp_reads, exp_writes,
                                     first_use)
    result["notes"].extend(notes)
    if any(n.startswith("UNRESOLVED") for n in notes):
        result["ok"] = False

    for name, cnt in ref["arrays"]:
        if name not in resolved:
            continue
        r = resolved[name]
        lds = [a for s, a in kernel_ops if not s and r.contains(a)]
        sts = [a for s, a in kernel_ops if s and r.contains(a)]
        init_sts = [a for s, a in init_ops if s and r.contains(a)]
        entry = {"base": r.base, "elems": cnt,
                 "kernel_reads": len(lds), "kernel_writes": len(sts),
                 "init_sts": len(init_sts),
                 "init_uniq": len(set(init_sts))}
        for label, seq, exp in (("reads", lds, exp_reads[name]),
                                ("writes", sts, exp_writes[name])):
            want = [r.base + off for off in exp]
            if not want:
                entry[label + "_verdict"] = (
                    "no-ref-stream" + (f" ({len(seq)} scaffold ops)" if seq else ""))
                continue
            if seq == want:
                entry[label + "_verdict"] = f"OK ({len(want)})"
            elif len(seq) > len(want) and seq[:len(want)] == want:
                entry[label + "_verdict"] = (
                    f"OK+EXTRA ({len(want)} walk + {len(seq) - len(want)} "
                    f"extra ops)")
            else:
                m = prefix_match_len(seq, want)
                entry[label + "_verdict"] = (
                    f"FAIL len {len(seq)} vs {len(want)}, diverge@{m}"
                    + (f" (0x{seq[m]:08x} vs 0x{want[m]:08x})"
                       if m < min(len(seq), len(want)) else " (length only)"))
                result["ok"] = False
        result["streams"][name] = entry

    # unassigned kernel ops (scaffolding)
    unassigned = [(s, a) for s, a in kernel_ops
                  if not any(r.contains(a) for r in resolved.values())]
    result["scaffold_ld"] = sum(1 for s, _ in unassigned if not s)
    result["scaffold_st"] = sum(1 for s, _ in unassigned if s)
    return result


def print_report(res):
    tag = f"{res['kernel']}-{res['dataset']}"
    print(f"\n=== {tag}  ({os.path.basename(res['path'])}) ===")
    print(f"  lines={res['lines']}  LD={res['ld']}  ST={res['st']}  "
          f"markers={'yes ' + str([hex(m) for m in res['markers']]) if res['markers'] else 'none'}")
    if "kernel_start" in res:
        print(f"  kernel window starts at op {res['kernel_start']} "
              f"(init phase: {res['kernel_start']} ops)")
    for name, e in res["streams"].items():
        print(f"  {name:4s} base=0x{e['base']:08x} elems={e['elems']:6d}  "
              f"kR={e['kernel_reads']:7d} kW={e['kernel_writes']:6d}  "
              f"initST={e['init_sts']:5d} (uniq {e['init_uniq']})")
        print(f"       reads : {e['reads_verdict']}")
        print(f"       writes: {e['writes_verdict']}")
    print(f"  scaffold ops in kernel window: LD={res.get('scaffold_ld', '?')} "
          f"ST={res.get('scaffold_st', '?')}")
    for n in res["notes"]:
        print(f"  note: {n}")
    print(f"  => {'OK' if res['ok'] else 'FINDINGS (see FAIL lines)'}")


TRACE_SET = [(k, d) for k in ("gemm", "2mm", "atax", "mvt")
             for d in ("MINI", "SMALL")]


# ---------------------------------------------------------------------------
# Phase-A probe (diagnostic, 2026-07-10): runs the REAL init-map stitch rule
# from 02_stream_separation.md — NO reference-walk cheating — to expose where
# it over-fuses adjacent zero-gap arrays. This is the checker for the plan
# step-3 separation repair: a repaired stage 2 must make this print CLEAN for
# all four kernels (gemm+mvt already do; 2mm and atax fuse today).
# ---------------------------------------------------------------------------

def phase_a_stitch(pre_sts):
    """Doc's Phase A rule 1-4 on pre-window stores. Returns [base, end)
    regions. Deliberately the naive rule — the point is to show it fails."""
    regions = []          # [base, end)
    i, n = 0, len(pre_sts)
    while i < n:
        start = prev = pre_sts[i]
        j = i + 1
        while j < n and pre_sts[j] - prev == 4:   # maximal +4 run
            prev = pre_sts[j]
            j += 1
        i = j
        run_lo, run_hi = start, prev + 4
        for r in regions:                          # stitch onto open end
            if run_lo == r[1]:
                r[1] = max(r[1], run_hi)
                break
        else:
            regions.append([run_lo, run_hi])
    # discard superset regions (contain >= 2 others) — the bss-zeroing run
    keep = []
    for r in regions:
        inside = sum(1 for o in regions
                     if o is not r and r[0] <= o[0] and o[1] <= r[1])
        if inside < 2:
            keep.append(tuple(r))
    return sorted(keep)


def run_phasea(simdir, datasets=("MINI",)):
    print("=== Phase-A stitch probe (real map builder, no oracle) ===")
    any_fused = False
    for kernel in ("gemm", "2mm", "atax", "mvt"):
        for ds in datasets:
            path = os.path.join(simdir, f"{kernel}_{ds}_bl_rtl.trace")
            if not os.path.exists(path):
                print(f"  MISSING {path}")
                continue
            ops = parse_trace(path)
            ref = kernel_ref(kernel, ds)
            er, ew, fu = expected_streams(ref)
            min_span = min(c for _, c in ref["arrays"]) * 4
            blocks = [(lo, hi) for lo, hi in st_clusters(ops)
                      if hi - lo + 4 >= min_span]
            kstart = find_kernel_start(ops, blocks)
            pre = [a for s, a in ops[:kstart]
                   if s and not in_scaffold_range(a)]
            regions = phase_a_stitch(pre)
            resolved, _ = resolve_arrays(ops[kstart:], ref, er, ew, fu)
            arrays = sorted((r.base, r.end, nm)
                            for nm, r in resolved.items())
            fused = []
            for lo, hi in regions:
                members = [nm for b, e, nm in arrays if lo <= b < hi]
                if len(members) > 1:
                    fused.append("+".join(members))
            verdict = "CLEAN" if not fused else "FUSED: " + ", ".join(fused)
            any_fused = any_fused or bool(fused)
            print(f"  {kernel}-{ds:5s}: {len(regions)} region(s)  {verdict}")
    print(f"  => {'ALL CLEAN' if not any_fused else 'SEPARATION BROKEN on some kernels (expected pre-step-3)'}")
    return 0


def run_gate2(simdir):
    """Step-3 gate: BLIND stage-2 separation (stride_infer.separate_streams)
    must reproduce the oracle assignment on all 8 BL traces. The blind side
    sees only the pre-window stores and the kernel window (scaffold zones
    filtered by fixed platform constants); the oracle side is the step-1
    reference-walk resolution. 2mm and atax are the discriminating cases
    (they fuse under the unrepaired stitch rule)."""
    import stride_infer as I
    print("=== STEP-3 GATE: blind separation == oracle, 8 traces ===\n")
    n_ok = 0
    for kernel, dataset in TRACE_SET:
        path = os.path.join(simdir, f"{kernel}_{dataset}_bl_rtl.trace")
        if not os.path.exists(path):
            print(f"  {kernel}-{dataset}: MISSING trace")
            continue
        ops = parse_trace(path)
        ref = kernel_ref(kernel, dataset)
        er, ew, fu = expected_streams(ref)
        min_span = min(c for _, c in ref["arrays"]) * 4
        blocks = [(lo, hi) for lo, hi in st_clusters(ops)
                  if hi - lo + 4 >= min_span]
        kstart = find_kernel_start(ops, blocks)
        kernel_ops = ops[kstart:]

        # blind inputs (manual clip stands in for markers until step 5)
        pre = [a for s, a in ops[:kstart] if s and not in_scaffold_range(a)]
        window = [(s, a) for s, a in kernel_ops if not in_scaffold_range(a)]
        streams, diag = I.separate_streams(pre, window)

        # oracle
        oracle, _ = resolve_arrays(kernel_ops, ref, er, ew, fu)

        tag = f"{kernel}-{dataset}"
        if streams is None:
            print(f"  {tag}: ABORT in region 0x{diag['abort'][0]:08x}.."
                  f"0x{diag['abort'][1]:08x}")
            continue
        problems = []
        for name, r in oracle.items():
            match = [s for s in streams
                     if s["lo"] == r.base and s["hi"] == r.end]
            if len(match) != 1:
                problems.append(f"{name}: no unique region "
                                f"[0x{r.base:08x},0x{r.end:08x})")
                continue
            o_reads = [a for s, a in kernel_ops if not s and r.contains(a)]
            o_writes = [a for s, a in kernel_ops if s and r.contains(a)]
            if match[0]["reads"] != o_reads:
                problems.append(f"{name}: read stream mismatch")
            if match[0]["writes"] != o_writes:
                problems.append(f"{name}: write stream mismatch")
        extras = [s for s in streams
                  if not any(s["lo"] == r.base and s["hi"] == r.end
                             for r in oracle.values())
                  and len(s["reads"]) + len(s["writes"]) >= 64]
        for s in extras:
            problems.append(f"extra region [0x{s['lo']:08x},0x{s['hi']:08x}) "
                            f"with {len(s['reads'])}R/{len(s['writes'])}W")
        repaired = ", ".join(
            f"0x{lo:08x}..0x{hi:08x}->{len(parts)}"
            for (lo, hi), parts in diag["repairs"]) or "none"
        if problems:
            print(f"  {tag}: FAIL ({'; '.join(problems)})  "
                  f"[repairs: {repaired}]")
        else:
            n_ok += 1
            print(f"  {tag}: OK  {len(oracle)} arrays matched exactly  "
                  f"[repairs: {repaired}]")
    print(f"\n  GATE: {'PASS' if n_ok == len(TRACE_SET) else 'FAIL'} "
          f"({n_ok}/{len(TRACE_SET)})")
    return 0 if n_ok == len(TRACE_SET) else 1


KERNEL_IDS = {"gemm": 0, "2mm": 1, "atax": 2, "mvt": 3}

# expected stage-5 drops: kernel -> {(pass_idx, array): reason_by_dataset}
EXPECTED_DROPS = {
    "atax": {(0, "tmp"): {"MINI": "size", "SMALL": "structural"},
             (1, "y"): {"MINI": "size", "SMALL": "structural"}},
    "mvt": {(0, "x1"): {"MINI": "size", "SMALL": "structural"},
            (1, "x2"): {"MINI": "size", "SMALL": "structural"}},
    "gemm": {}, "2mm": {},
}


def run_gate4(simdir):
    """Step-4 gate: end-to-end stride_infer pipeline (stages 1-6 + emitter)
    on all 8 traces. Markers are synthetic (oracle-positioned) — stage 1
    runs its real marker logic; only the positions are oracle-assisted
    until the S0 marker traces exist (plan step 5). Checks: selection
    agreement + AGU-walk equivalence + reuse_dim vs the Dual reference;
    drop reasons incl. the atax/mvt-SMALL structural-filter cases; stage 6
    catches a corrupted descriptor. Emits sim/stride/<k>_<d>_stride.hex."""
    import stride_infer as I
    outdir = os.path.join(simdir, "stride")
    os.makedirs(outdir, exist_ok=True)
    print("=== STEP-4 GATE: end-to-end pipeline, 8 traces ===\n")
    n_ok = 0
    corrupt_checked = False
    for kernel, dataset in TRACE_SET:
        path = os.path.join(simdir, f"{kernel}_{dataset}_bl_rtl.trace")
        if not os.path.exists(path):
            print(f"  {kernel}-{dataset}: MISSING trace")
            continue
        ops = parse_trace(path)
        ref = kernel_ref(kernel, dataset)
        er, ew, fu = expected_streams(ref)
        min_span = min(c for _, c in ref["arrays"]) * 4
        blocks = [(lo, hi) for lo, hi in st_clusters(ops)
                  if hi - lo + 4 >= min_span]
        kstart = find_kernel_start(ops, blocks)
        oracle, _ = resolve_arrays(ops[kstart:], ref, er, ew, fu)

        # synthetic markers at oracle-derived positions
        last = max(i for i in range(kstart, len(ops))
                   if ops[i][0] and any(r.contains(ops[i][1])
                                        for r in oracle.values()))
        raw2 = list(ops[:kstart]) + [(True, I.MARKER_START)]
        if len(ref["passes"]) == 2:
            p0_out = ref["passes"][0]["out0"][0]
            r0 = oracle[p0_out]
            pb = max(i for i in range(kstart, last + 1)
                     if ops[i][0] and r0.contains(ops[i][1]))
            raw2 += list(ops[kstart:pb + 1]) + [(True, I.MARKER_PASS)]
            raw2 += list(ops[pb + 1:last + 1])
        else:
            raw2 += list(ops[kstart:last + 1])
        raw2 += [(True, I.MARKER_END)] + list(ops[last + 1:])
        packed = [((a & 0xFFFFFFFC) | (1 if s else 0)) for s, a in raw2]

        res, diag = I.run_pipeline(packed, len(packed))
        tag = f"{kernel}-{dataset}"
        if res is None:
            print(f"  {tag}: ABORT at {diag['stage']} ({diag['detail']})")
            continue
        problems = []
        base2name = {r.base: nm for nm, r in oracle.items()}
        for p, refpass in enumerate(ref["passes"]):
            sel = res["passes"][p]
            for slot in ("in0", "in1", "out0"):
                name, (rdim, rb, rs, rreuse) = refpass[slot]
                c = sel[slot]
                if c is None:
                    problems.append(f"p{p}.{slot}: empty (want {name})")
                    continue
                d = c["desc"]
                if d.base != oracle[name].base:
                    problems.append(f"p{p}.{slot}: wrong array "
                                    f"(0x{d.base:08x}, want {name})")
                    continue
                want = I.agu_walk(rdim, rb, rs, oracle[name].base)
                got = I.agu_walk(d.dim, d.bound, d.stride, d.base)
                if got != want:
                    problems.append(f"p{p}.{slot}: walk mismatch ({name})")
                if d.reuse_dim != rreuse:
                    problems.append(f"p{p}.{slot}: reuse {d.reuse_dim} "
                                    f"(want {rreuse})")
            # drop-reason accounting for this pass
            got_drops = {}
            for c, reason in sel["dropped"]:
                nm = base2name.get(c["desc"].base, hex(c["desc"].base))
                got_drops[nm] = reason
            for (dp, nm), by_ds in EXPECTED_DROPS[kernel].items():
                if dp != p:
                    continue
                want_r = by_ds[dataset]
                if got_drops.get(nm) != want_r:
                    problems.append(f"p{p}: drop {nm} = "
                                    f"{got_drops.get(nm)} (want {want_r})")
        # emit the table
        words = I.emit_words(res, KERNEL_IDS[kernel])
        hexpath = os.path.join(outdir, f"{kernel}_{dataset}_stride.hex")
        I.write_hex(hexpath, words)

        # corruption test once, on gemm MINI's selected in0
        if kernel == "gemm" and dataset == "MINI":
            c = res["passes"][0]["in0"]
            bad = I.Desc()
            bad.base = c["desc"].base
            bad.dim = c["desc"].dim
            bad.bound = list(c["desc"].bound)
            bad.stride = list(c["desc"].stride)
            bad.stride[2] += 4
            div = I.s6_check(bad, c["T"])
            if div < 0:
                problems.append("corruption NOT caught by stage 6")
            else:
                corrupt_checked = True
        if problems:
            print(f"  {tag}: FAIL ({'; '.join(problems)})")
        else:
            n_ok += 1
            drops = sum(len(s["dropped"]) for s in res["passes"])
            print(f"  {tag}: OK  {len(res['passes'])} pass(es), "
                  f"{drops} dropped stream(s), table -> "
                  f"{os.path.basename(hexpath)}")
    print(f"\n  corruption test: "
          f"{'stage 6 caught stride[2]+4 at gemm-MINI' if corrupt_checked else 'FAIL'}")
    ok = n_ok == len(TRACE_SET) and corrupt_checked
    print(f"  GATE: {'PASS' if ok else 'FAIL'} ({n_ok}/{len(TRACE_SET)})")
    return 0 if ok else 1


def run_gate(simdir):
    results = []
    for kernel, dataset in TRACE_SET:
        path = os.path.join(simdir, f"{kernel}_{dataset}_bl_rtl.trace")
        if not os.path.exists(path):
            print(f"MISSING trace: {path}")
            results.append(None)
            continue
        res = analyze(path, kernel, dataset)
        print_report(res)
        results.append(res)

    print("\n=== STEP-1 GATE ===")
    ok = all(r is not None for r in results)
    gemm_mini = next((r for r in results if r and r["kernel"] == "gemm"
                      and r["dataset"] == "MINI"), None)
    if gemm_mini:
        a = gemm_mini["streams"].get("A", {}).get("kernel_reads")
        b = gemm_mini["streams"].get("B", {}).get("kernel_reads")
        print(f"  gemm-MINI A reads = {a} (want 15000)  "
              f"B reads = {b} (want 15000)")
        ok = ok and a == 15000 and b == 15000
    n_ok = sum(1 for r in results if r and r["ok"])
    print(f"  traces analyzed clean: {n_ok}/{len(TRACE_SET)}")
    print(f"  GATE: {'PASS' if ok and n_ok == len(TRACE_SET) else 'SEE FINDINGS'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", nargs="?", help="single trace file to analyze")
    ap.add_argument("--kernel", choices=["gemm", "2mm", "atax", "mvt"])
    ap.add_argument("--dataset", choices=["MINI", "SMALL"])
    ap.add_argument("--gate", action="store_true", help="run full step-1 gate")
    ap.add_argument("--phasea", action="store_true",
                    help="probe the raw init-map stitch rule (shows the "
                         "unrepaired separation gap: 2mm/atax over-fuse)")
    ap.add_argument("--gate2", action="store_true",
                    help="step-3 gate: blind stage-2 separation "
                         "(stride_infer) == oracle on all 8 traces")
    ap.add_argument("--gate4", action="store_true",
                    help="step-4 gate: end-to-end pipeline + emitter, "
                         "selection agreement vs the Dual reference")
    ap.add_argument("--simdir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "..", "..", "..", "sim"))
    args = ap.parse_args()

    if args.phasea:
        sys.exit(run_phasea(args.simdir))
    if args.gate2:
        sys.exit(run_gate2(args.simdir))
    if args.gate4:
        sys.exit(run_gate4(args.simdir))
    if args.gate:
        sys.exit(run_gate(args.simdir))
    if not (args.trace and args.kernel and args.dataset):
        ap.error("need <trace> --kernel --dataset, or --gate")
    res = analyze(args.trace, args.kernel, args.dataset)
    print_report(res)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
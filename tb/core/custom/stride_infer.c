/* stride_infer.c — C port of stride_infer.py (the STRIDE inference tool).
 *
 * Faithful transcription of the six C-shaped stages; stride_infer.py is the
 * reference. Every function carries its Python counterpart's name; the
 * fixed capacities, constants and loop structures mirror the Python
 * one-for-one so a side-by-side read is a diff, not a review. The one
 * deliberate deviation is noted where it happens: candidates re-extract
 * their stream on demand (stage 6) instead of keeping it materialised —
 * same deterministic extraction, ~124 kB of L2 saved.
 *
 * Compile modes:
 *   (default)      freestanding, linked into se_bench via STRIDE_INSYS=1;
 *                  entry stride_insys_infer() reads the TB-captured packed
 *                  trace at 0x1C050000 and writes the table to 0x1C07D000.
 *   -DSTRIDE_HOST  hosted; main() reads an `LD/ST 0x...` text trace and
 *                  prints the table words — diffed word-for-word against
 *                  `stride_infer.py --emit` (the regression net).
 *
 * All scratch is static (L2 .bss): the cluster stack is 1 kB. The repair
 * recursion (bounded, MAX_SPLIT_DEPTH) uses static per-depth frames.
 */
#include "stride_infer.h"

/* ── constants (mirror stride_infer.py module constants) ────────────────── */
#define MAX_DIM             3
#define REUSE_BUFFER_ELEMS  2048
#define WORD                4
#define MIN_REGION_BYTES    64
#define MIN_FIT             2
#define MAX_SPLIT_DEPTH     8
#define S2_MAX_REGIONS      64
#define S2_MAX_STITCH       4096
#define S2_MAX_CAND         512
#define OP_ADDR             0xFFFFFFFCu
#define OP_ST               1u
#define MARKER_START        0x1C07F000u
#define MARKER_PASS         0x1C07F004u
#define MARKER_END          0x1C07F008u
#define S1_MAX_PASSES       4
#define MIN_STREAM_TRANSACTIONS 64
#define INNER_LOOP_RATIO    4
#define SLOT_SIZE_RATIO     4
#define STRIDE_TABLE_ADDR   0x1C07D000u
#define STRIDE_MAGIC        0x44525453u   /* "STRD" little-endian */
#define STRIDE_VERSION      1u
#define ELEMENT_SIZE_VALUE  4u

/* ── C-port capacities (defensive; the Python lists are unbounded).
 *    Host gets room for SMALL-class traces; the target is sized for MINI
 *    (measured 2026-07-12: window<=30501, pre<=4238, stream<=15000,
 *    region span<=1600 words, parts<=4, candidates<=8).               ── */
#ifdef STRIDE_HOST
#define SI_MAX_OPS      8000000
#define SI_MAX_PRE      65536
#define SI_MAX_STREAM   1048576
#define SI_BM_WORDS     2097152
#define SI_MAX_WRITES   1048576
#else
#define SI_MAX_OPS      STRIDE_TRACE_CAP
#define SI_MAX_PRE      8192
#define SI_MAX_STREAM   16384
#define SI_BM_WORDS     32768
/* Direction-split write staging (optimisation A). Writes are a small minority
 * of every in-scope window (MINI: gemm 500, 2mm 672, atax/mvt 80), so staging
 * them costs ~3 kB while the reads compact in place — no full-size duplicate
 * of the window, which would not fit between the firmware and the trace buffer
 * at 0x1C050000. Exceeding this aborts loudly (STRIDE_ERR_CAPACITY).        */
#define SI_MAX_WRITES   8192
#endif
#define SI_MAX_PARTS    16
#define SI_MAX_FINAL    64
#define SI_MAX_RCAND    16
#define SI_MAX_WCAND    8
#define SI_MAX_WORDS    160          /* table words: 4 + 4*(1+36) = 152 max */

/* ── Descriptor (mirrors class Desc; replay_candidates as a bitmask) ────── */
typedef struct {
    uint32_t base;
    uint32_t dim;
    uint32_t bound[3];
    int32_t  stride[3];
    uint32_t replay_mask;    /* bit j = level j is a replay candidate */
    uint32_t reuse_dim;
    int32_t  valid;
} sdesc_t;

/* ── Stage-2 memory map (mirrors class S2Map) ───────────────────────────── */
typedef struct {
    int32_t  n;
    uint32_t lo[S2_MAX_REGIONS];
    uint32_t hi[S2_MAX_REGIONS];
    int32_t  n_stitch;
    int32_t  stitch_reg[S2_MAX_STITCH];
    uint32_t stitch_addr[S2_MAX_STITCH];
} s2map_t;

/* ── Region verify result (mirrors class S2Verdict) ─────────────────────── */
typedef struct {
    int32_t  ok;
    int64_t  cut;            /* disjoint-directions cut, or -1 */
    int32_t  n_tot;
    int32_t  n_fit;
    uint32_t fit_lo[2];
    uint32_t fit_hi[2];
} s2verdict_t;

/* ── Stream candidate (stages 3-5; T re-extracted on demand, see header) ── */
typedef struct {
    sdesc_t  d;
    uint32_t lo, hi;
    uint32_t want;           /* direction: 0 = reads, 1 = writes */
    int32_t  total;
    int32_t  unique;
} scand_t;

/* ── static scratch (L2; the 1 kB stack takes nothing big) ──────────────
 * On target the arrays live in .stride_scratch, a NOLOAD section OUTSIDE
 * crt0's __bss_start/__bss_end zeroing loop: zeroing their ~156 kB costs
 * ~39k boot-time stores on the core data port, which overflowed the TB
 * trace capture (S3 finding, 2026-07-12). Safe because nothing here is
 * read before being written up to its count (bitmaps are memset per use);
 * the scalar counts stay in ordinary .bss.                              ── */
#ifdef STRIDE_HOST
#define SI_SCRATCH
#else
#define SI_SCRATCH __attribute__((section(".stride_scratch")))
#endif
SI_SCRATCH static uint32_t si_pre[SI_MAX_PRE];
static int32_t  si_n_pre;
SI_SCRATCH static uint32_t si_T[SI_MAX_STREAM];
                                           /* shared extract scratch — the
                                            * call graph never nests two live
                                            * extractions (verify consumes T
                                            * before recursing; candidates
                                            * consume T before the next one) */
SI_SCRATCH static uint8_t  si_bm_act[SI_BM_WORDS / 8];
SI_SCRATCH static uint8_t  si_bm_pred[SI_BM_WORDS / 8];
SI_SCRATCH static s2map_t  si_map;
SI_SCRATCH static struct {                 /* repair per-depth frames (incl.
                                            * the verdicts: two per live call
                                            * would strain the 1 kB stack) */
    uint32_t cand[S2_MAX_CAND];
    int32_t  n_cand;
    uint32_t fpc[4];
    int32_t  n_fpc;
    uint32_t t_lo[SI_MAX_PARTS], t_hi[SI_MAX_PARTS];
    int32_t  t_n;
    s2verdict_t v, lv;
} si_fr[MAX_SPLIT_DEPTH];
SI_SCRATCH static int32_t si_keep[S2_MAX_REGIONS];   /* phase-A filter flags */
SI_SCRATCH static int32_t si_remap[S2_MAX_REGIONS];
SI_SCRATCH static uint32_t si_p_lo[SI_MAX_PARTS], si_p_hi[SI_MAX_PARTS];
SI_SCRATCH static uint32_t si_fin_lo[SI_MAX_FINAL], si_fin_hi[SI_MAX_FINAL];
static int32_t  si_fin_n;
static int32_t  si_pass_start[S1_MAX_PASSES], si_pass_end[S1_MAX_PASSES];
static int32_t  si_n_passes;
SI_SCRATCH static scand_t  si_rc[SI_MAX_RCAND], si_wc[SI_MAX_WCAND];
static int32_t  si_n_rc, si_n_wc;
static uint32_t si_err;                    /* sticky capacity-abort flag */

/* ── Direction-split state (optimisation A) ─────────────────────────────────
 * After s2_split_dirs the window buffer holds bare addresses: reads in
 * ops[0..si_n_rd), writes in ops[si_n_rd..si_n_rd+si_n_wr), each in temporal
 * order. The split is stable, so a pass occupies a contiguous index range in
 * each block — recorded here, and reused by stages 3-6 so no pass is ever
 * re-split.                                                              ── */
SI_SCRATCH static uint32_t si_wr_tmp[SI_MAX_WRITES];   /* write staging */
static int32_t  si_n_rd, si_n_wr;
static int32_t  si_rd_beg[S1_MAX_PASSES], si_rd_end[S1_MAX_PASSES];
static int32_t  si_wr_beg[S1_MAX_PASSES], si_wr_end[S1_MAX_PASSES];

/* ═══════════════════════════════════════════════════════════════════════ *
 *  Stage 3 — descriptor recovery (recover_descriptor, _run_length)        *
 * ═══════════════════════════════════════════════════════════════════════ */

static int32_t run_length(const uint32_t *T, int32_t n, int32_t i, int32_t step)
{
    int32_t k = i + 1;
    while (k < n && (int32_t)(T[k] - T[k - 1]) == step)
        k++;
    return k - i;
}

static void recover_descriptor(const uint32_t *T, int32_t n, sdesc_t *d)
{
    int32_t  i, k;
    int32_t  s0, s1, s2;
    int32_t  b0, b1, b2, nblocks, nsuper, sb;

    d->base = 0; d->dim = 0;
    d->bound[0] = d->bound[1] = d->bound[2] = 0;
    d->stride[0] = d->stride[1] = d->stride[2] = 0;
    d->replay_mask = 0;
    d->reuse_dim = MAX_DIM;
    d->valid = 0;
    if (n == 0)
        return;
    d->base = T[0];

    /* ---- Pass 1: innermost stride[0], bound[0] -------------------------- */
    s0 = 0;
    for (i = 0; i < n - 1; i++) {
        int32_t delta = (int32_t)(T[i + 1] - T[i]);
        if (delta != 0) { s0 = delta; break; }
    }
    if (s0 == 0) {
        /* every address identical — degenerate single-point replay */
        d->dim = 1;
        d->bound[0] = (uint32_t)n;
        d->valid = 1;
        return;
    }
    b0 = run_length(T, n, 0, s0);
    if (b0 == n) {
        /* fully contiguous — minimum-dim form is dim=1 */
        d->dim = 1;
        d->bound[0] = (uint32_t)n;
        d->stride[0] = s0;
        d->valid = 1;
        return;
    }

    /* ---- Pass 2: middle stride[1], bound[1] ----------------------------- */
    nblocks = n / b0;
    s1 = (int32_t)(T[b0] - T[0]);
    b1 = nblocks;
    for (k = 2; k <= nblocks; k++) {
        if (k == nblocks || (int32_t)(T[k * b0] - T[(k - 1) * b0]) != s1) {
            b1 = k;
            break;
        }
    }
    /* confirm constant across every block (mirrors the Python block; it can
     * only re-affirm b1 = nblocks) */
    if (b1 == nblocks &&
        (nblocks >= 2
             ? (int32_t)(T[nblocks * b0 - b0] - T[nblocks * b0 - 2 * b0])
             : s1) == s1) {
        int32_t is_const = 1;
        for (k = 1; k < nblocks; k++) {
            if ((int32_t)(T[k * b0] - T[(k - 1) * b0]) != s1) { is_const = 0; break; }
        }
        if (is_const)
            b1 = nblocks;
    }

    if (b0 * b1 == n) {
        /* 2D fit. NOTE: the min-dim collapse is NOT applied here — it already
         * happened in pass 1. A fully contiguous walk never breaks its +s0
         * run, so b0 == n fires and dim=1 returns above. A dim2->dim1 collapse
         * guard here (s1 == b0*s0) would be unreachable: b0 is the *maximal*
         * +s0 run from T[0], so the run stopped because T[b0]-T[b0-1] != s0;
         * with T[b0-1] = T[0]+(b0-1)*s0 that forces s1 != b0*s0. (Such a guard
         * was removed 2026-07-13 after being proven dead over 182k sequences.)
         * Mirrors stride_infer.py. */
        d->dim = 2;
        d->bound[0] = (uint32_t)b0; d->bound[1] = (uint32_t)b1;
        d->stride[0] = s0;          d->stride[1] = s1;
        if (s1 == 0)
            d->replay_mask = 1u << 1;
        d->valid = 1;
        return;
    }

    /* ---- Pass 3: outer stride[2], bound[2] ------------------------------ */
    sb = b0 * b1;
    nsuper = n / sb;
    s2 = (int32_t)(T[sb] - T[0]);
    b2 = nsuper;
    for (k = 1; k < nsuper; k++) {
        if ((int32_t)(T[k * sb] - T[(k - 1) * sb]) != s2) { b2 = k; break; }
    }
    d->dim = 3;
    d->bound[0] = (uint32_t)b0; d->bound[1] = (uint32_t)b1; d->bound[2] = (uint32_t)b2;
    d->stride[0] = s0;          d->stride[1] = s1;          d->stride[2] = s2;
    if (d->stride[1] == 0) d->replay_mask |= 1u << 1;
    if (d->stride[2] == 0) d->replay_mask |= 1u << 2;
    d->valid = 1;
}

/* ═══════════════════════════════════════════════════════════════════════ *
 *  Stage 4 — reuse_dim inference (infer_reuse_dim)                        *
 * ═══════════════════════════════════════════════════════════════════════ */

static void infer_reuse_dim(sdesc_t *d, const uint32_t *T, int32_t n)
{
    int32_t level, j, i;

    if (d->replay_mask == 0) {
        d->reuse_dim = MAX_DIM;
        return;
    }
    for (level = 1; level <= 2; level++) {     /* innermost plausible first */
        int32_t pass_size, identical;
        if (!(d->replay_mask & (1u << level)))
            continue;
        pass_size = 1;
        for (j = 0; j < level; j++)
            pass_size *= (int32_t)d->bound[j];
        if (pass_size == 0 || 2 * pass_size > n)
            continue;                          /* not enough data; skip */
        identical = 1;
        for (i = 0; i < pass_size; i++) {
            if (T[i] != T[pass_size + i]) { identical = 0; break; }
        }
        if (identical) {
            if (pass_size <= REUSE_BUFFER_ELEMS)
                d->reuse_dim = (uint32_t)level;  /* commit */
            else
                d->reuse_dim = MAX_DIM;          /* plane too big — refetch */
            return;
        }
    }
    d->reuse_dim = MAX_DIM;
}

/* ═══════════════════════════════════════════════════════════════════════ *
 *  Stage 1 — preprocess (s1_in_scaffold, s1_preprocess)                   *
 * ═══════════════════════════════════════════════════════════════════════ */

static int32_t s1_in_scaffold(uint32_t a)
{
    if (a >= 0x1C07E000u && a <= 0x1C07EFFFu) return 1;   /* BENCH_RESULTS */
    if (a >= 0x1C07F000u && a <= 0x1C07F0FFu) return 1;   /* STRIDE markers */
    if (a >= 0x1A104000u && a <= 0x1A1040FFu) return 1;   /* SoC stdout/exit */
    if (a >= 0x20000000u && a <= 0x20000FFFu) return 1;   /* exit mirror */
    return 0;
}

/* Fills si_pre and compacts the scaffold-filtered kernel window IN PLACE
 * into ops[0..], recording per-pass index cuts. Safe: the write index never
 * catches the read index (w_start >= 1). Returns the window length, or -1
 * on a marker-protocol violation / capacity overflow (si_err set).       */
static int32_t s1_preprocess(uint32_t *ops, int32_t n_ops)
{
    int32_t i, w_start = -1, w_end = -1, wi = 0;

    for (i = 0; i < n_ops; i++) {
        uint32_t w = ops[i], a;
        if (!(w & OP_ST))
            continue;
        a = w & OP_ADDR;
        if (w_start < 0) {
            if (a == MARKER_START)
                w_start = i + 1;
        } else if (a == MARKER_END) {
            w_end = i;
            break;
        }
    }
    if (w_start < 0 || w_end < 0)
        return -1;                     /* missing boundary — invalid trace */

    si_n_pre = 0;
    for (i = 0; i < w_start - 1; i++) {
        uint32_t w = ops[i];
        if ((w & OP_ST) && !s1_in_scaffold(w & OP_ADDR)) {
            if (si_n_pre >= SI_MAX_PRE) { si_err = STRIDE_ERR_CAPACITY; return -1; }
            si_pre[si_n_pre++] = w & OP_ADDR;
        }
    }

    si_n_passes = 1;
    si_pass_start[0] = 0;
    for (i = w_start; i < w_end; i++) {
        uint32_t w = ops[i], a = w & OP_ADDR;
        if ((w & OP_ST) && a == MARKER_PASS) {
            if (si_n_passes >= S1_MAX_PASSES)
                return -1;
            si_pass_end[si_n_passes - 1] = wi;
            si_pass_start[si_n_passes] = wi;
            si_n_passes++;
            continue;
        }
        if (s1_in_scaffold(a))
            continue;
        ops[wi++] = w;
    }
    si_pass_end[si_n_passes - 1] = wi;
    for (i = 0; i < si_n_passes; i++) {
        if (si_pass_end[i] == si_pass_start[i])
            return -1;                 /* empty pass segment — invalid */
    }
    return wi;
}

/* ═══════════════════════════════════════════════════════════════════════ *
 *  Stage 2 — stream separation (s2_phase_a .. s2_merge)                   *
 * ═══════════════════════════════════════════════════════════════════════ */

static int32_t s2_phase_a(const uint32_t *pre, int32_t n_pre, s2map_t *m)
{
    int32_t i = 0, r, s, new_n, ns;

    m->n = 0;
    m->n_stitch = 0;
    while (i < n_pre) {
        uint32_t start = pre[i], prev = pre[i];
        uint32_t run_lo, run_hi;
        int32_t  j = i + 1, hit = -1;
        while (j < n_pre && pre[j] - prev == WORD) {
            prev = pre[j];
            j++;
        }
        i = j;
        run_lo = start;
        run_hi = prev + WORD;
        for (r = 0; r < m->n; r++) {
            if (run_lo == m->hi[r]) { hit = r; break; }
        }
        if (hit >= 0) {
            if (run_hi > m->hi[hit])
                m->hi[hit] = run_hi;
            if (m->n_stitch >= S2_MAX_STITCH)
                return -1;
            m->stitch_reg[m->n_stitch] = hit;
            m->stitch_addr[m->n_stitch] = run_lo;
            m->n_stitch++;
        } else {
            if (m->n >= S2_MAX_REGIONS)
                return -1;
            m->lo[m->n] = run_lo;
            m->hi[m->n] = run_hi;
            m->n++;
        }
    }
    /* filter: min size + superset discard (bss zeroing run), then compact */
    for (r = 0; r < m->n; r++) {
        int32_t o, contained = 0;
        si_keep[r] = 0;
        if (m->hi[r] - m->lo[r] < MIN_REGION_BYTES)
            continue;
        for (o = 0; o < m->n; o++) {
            if (o == r)
                continue;
            if (m->lo[r] <= m->lo[o] && m->hi[o] <= m->hi[r]
                    && !(m->lo[o] == m->lo[r] && m->hi[o] == m->hi[r]))
                contained++;
        }
        if (contained >= 2)
            continue;
        si_keep[r] = 1;
    }
    new_n = 0;
    for (r = 0; r < m->n; r++) {
        si_remap[r] = -1;
        if (si_keep[r]) {
            si_remap[r] = new_n;
            m->lo[new_n] = m->lo[r];
            m->hi[new_n] = m->hi[r];
            new_n++;
        }
    }
    m->n = new_n;
    ns = 0;
    for (s = 0; s < m->n_stitch; s++) {
        int32_t rr = si_remap[m->stitch_reg[s]];
        if (rr >= 0) {
            m->stitch_reg[ns] = rr;
            m->stitch_addr[ns] = m->stitch_addr[s];
            ns++;
        }
    }
    m->n_stitch = ns;
    return 0;
}

/* Direction-split the compacted window ONCE, in place (optimisation A).
 *
 * Every stage-2 scan used to walk the whole mixed window and test the
 * direction bit per op, and each s2_verify did that twice (once per
 * direction) — so the window was traversed 2x per verify. On this platform
 * the window lives in L2 (~63 cyc/access) and that traffic is the cost
 * driver, so halving it halves the scan cost.
 *
 * Reads compact to the front of ops[] (never writing ahead of the read
 * cursor, since n_rd <= i throughout); writes stage through si_wr_tmp and are
 * appended after them, so the result fits the original buffer exactly
 * (n_rd + n_wr == n_win) with no full-size duplicate. Both blocks keep
 * temporal order, so each pass stays a contiguous index range in each.
 * Returns 0, or -1 on capacity overflow.                                  */
static int32_t s2_split_dirs(uint32_t *ops, int32_t n_win)
{
    int32_t i, p, n_rd = 0, n_wr = 0;

    (void)n_win;
    for (p = 0; p < si_n_passes; p++) {
        si_rd_beg[p] = n_rd;
        si_wr_beg[p] = n_wr;
        for (i = si_pass_start[p]; i < si_pass_end[p]; i++) {
            uint32_t w = ops[i];
            if (w & OP_ST) {
                if (n_wr >= SI_MAX_WRITES) {
                    si_err = STRIDE_ERR_CAPACITY;
                    return -1;
                }
                si_wr_tmp[n_wr++] = w & OP_ADDR;
            } else {
                ops[n_rd++] = w & OP_ADDR;     /* n_rd <= i: safe in place */
            }
        }
        si_rd_end[p] = n_rd;
        si_wr_end[p] = n_wr;
    }
    for (i = 0; i < n_wr; i++)
        ops[n_rd + i] = si_wr_tmp[i];
    si_n_rd = n_rd;
    si_n_wr = n_wr;
    return 0;
}

/* Address-range slice of ONE direction's stream over arr[i0..i1), temporal
 * order, into the shared scratch si_T. Direction filtering already happened
 * in s2_split_dirs. Returns the count, or -1 on overflow.                 */
static int32_t s2_extract(const uint32_t *arr, int32_t i0, int32_t i1,
                          uint32_t lo, uint32_t hi)
{
    int32_t i, n = 0;
    for (i = i0; i < i1; i++) {
        uint32_t a = arr[i];
        if (a >= lo && a < hi) {
            if (n >= SI_MAX_STREAM) { si_err = STRIDE_ERR_CAPACITY; return -1; }
            si_T[n++] = a;
        }
    }
    return n;
}

/* Stage-3 fit + two-directional SET guard over bitmaps (s2_fit_check).
 *
 * The guard is deliberately set-based, not sequence-based — load-bearing, not
 * an oversight (optimisation E tried an ordered comparison here and had to be
 * reverted, 2026-07-14). Stage 2 verifies over the WHOLE window, both passes
 * concatenated, and asks only *"do these transactions belong to one affine
 * array?"* — a footprint question. A single array re-read in a later pass in a
 * DIFFERENT order (atax/mvt A: row-major in pass 1, column-major in pass 2) is
 * set-equal to one array's footprint but NOT sequence-equal to any one walk;
 * set-equality correctly accepts it as one region, and the correct per-pass
 * descriptors are recovered separately at stages 3-6 on each pass's slice.
 * Sequence equality is the right check at STAGE 6 (per pass, per slot, one
 * traversal, FIFO-order-sensitive — 06_reconstruction_check.md), the wrong
 * check here.                                                               */
static int32_t s2_fit_check(const uint32_t *T, int32_t n, uint32_t lo, uint32_t hi)
{
    sdesc_t  d;
    int32_t  i, span_words, nbytes;
    int32_t  b0, b1, b2, i0, i1, i2;

    recover_descriptor(T, n, &d);
    if (!d.valid)
        return 0;
    b0 = d.bound[0] ? (int32_t)d.bound[0] : 1;
    b1 = d.bound[1] ? (int32_t)d.bound[1] : 1;
    b2 = d.bound[2] ? (int32_t)d.bound[2] : 1;
    if (b0 * b1 * b2 != n)
        return 0;
    span_words = (int32_t)((hi - lo) / WORD);
    if (span_words > SI_BM_WORDS) { si_err = STRIDE_ERR_CAPACITY; return 0; }
    nbytes = (span_words + 7) / 8;
    for (i = 0; i < nbytes; i++) { si_bm_act[i] = 0; si_bm_pred[i] = 0; }
    for (i = 0; i < n; i++) {
        uint32_t w = (T[i] - lo) / WORD;
        si_bm_act[w >> 3] |= (uint8_t)(1u << (w & 7));
    }
    for (i2 = 0; i2 < b2; i2++) {
        for (i1 = 0; i1 < b1; i1++) {
            uint32_t a12 = d.base + (uint32_t)(i1 * d.stride[1])
                                  + (uint32_t)(i2 * d.stride[2]);
            for (i0 = 0; i0 < b0; i0++) {
                uint32_t a = a12 + (uint32_t)(i0 * d.stride[0]);
                uint32_t w;
                if (a < lo || a >= hi)
                    return 0;          /* over-prediction outside the region */
                w = (a - lo) / WORD;
                if (!((si_bm_act[w >> 3] >> (w & 7)) & 1))
                    return 0;          /* over-prediction inside the region */
                si_bm_pred[w >> 3] |= (uint8_t)(1u << (w & 7));
            }
        }
    }
    for (i = 0; i < n; i++) {
        uint32_t w = (T[i] - lo) / WORD;
        if (!((si_bm_pred[w >> 3] >> (w & 7)) & 1))
            return 0;                  /* residual */
    }
    return 1;
}

static void s2_verify(const uint32_t *rd, int32_t n_rd,
                      const uint32_t *wr, int32_t n_wr,
                      uint32_t lo, uint32_t hi, s2verdict_t *v)
{
    int32_t  fitted[2] = {0, 0};
    uint32_t flo[2] = {0, 0}, fhi[2] = {0, 0};
    int32_t  want, i;

    v->ok = 1;
    v->cut = -1;
    v->n_tot = 0;
    v->n_fit = 0;
    for (want = 0; want <= 1; want++) {
        int32_t n = want ? s2_extract(wr, 0, n_wr, lo, hi)
                         : s2_extract(rd, 0, n_rd, lo, hi);
        if (n < 0) { v->ok = 0; return; }          /* capacity abort */
        v->n_tot += n;
        if (n < MIN_FIT)
            continue;                  /* scaffolding (e.g. the sink read) */
        if (s2_fit_check(si_T, n, lo, hi)) {
            uint32_t mn = si_T[0], mx = si_T[0];
            fitted[want] = 1;
            for (i = 0; i < n; i++) {
                if (si_T[i] < mn) mn = si_T[i];
                if (si_T[i] > mx) mx = si_T[i];
            }
            flo[want] = mn;
            fhi[want] = mx + WORD;
        } else {
            v->ok = 0;
        }
    }
    for (want = 0; want <= 1; want++) {
        if (fitted[want]) {
            v->fit_lo[v->n_fit] = flo[want];
            v->fit_hi[v->n_fit] = fhi[want];
            v->n_fit++;
        }
    }
    if (v->ok && fitted[0] && fitted[1]) {
        if (fhi[0] <= flo[1] || fhi[1] <= flo[0]) {
            v->ok = 0;                 /* disjoint footprints = 2 arrays */
            v->cut = (flo[1] > flo[0]) ? (int64_t)flo[1] : (int64_t)flo[0];
        }
    }
}

/* Descending-unique bounded insert (s2_cand_insert).                       */
static void s2_cand_insert(uint32_t *cand, int32_t *n_cand, uint32_t c)
{
    int32_t p = 0, k;
    while (p < *n_cand && cand[p] > c)
        p++;
    if (p < *n_cand && cand[p] == c)
        return;
    if (*n_cand < S2_MAX_CAND) {
        for (k = *n_cand; k > p; k--)
            cand[k] = cand[k - 1];
        cand[p] = c;
        (*n_cand)++;
    } else if (p < S2_MAX_CAND) {
        for (k = S2_MAX_CAND - 1; k > p; k--)
            cand[k] = cand[k - 1];
        cand[p] = c;                   /* smallest candidate dropped */
    }
}

/* Repairs one region into verified sub-regions appended to out_lo/out_hi
 * (count in *out_n). Returns the part count, or -1 (abort). Static
 * per-depth frames; recursion bounded by MAX_SPLIT_DEPTH.                 */
static int32_t s2_repair(const uint32_t *rd, int32_t n_rd,
                         const uint32_t *wr, int32_t n_wr,
                         uint32_t lo, uint32_t hi,
                         const s2map_t *m, int32_t ridx, int32_t depth,
                         uint32_t *out_lo, uint32_t *out_hi, int32_t *out_n)
{
    s2verdict_t *v = &si_fr[depth].v;
    int32_t     s, i, k, phase, dir;

    s2_verify(rd, n_rd, wr, n_wr, lo, hi, v);
    if (si_err)
        return -1;
    if (v->ok) {
        if (*out_n >= SI_MAX_PARTS) { si_err = STRIDE_ERR_CAPACITY; return -1; }
        out_lo[*out_n] = lo;
        out_hi[*out_n] = hi;
        (*out_n)++;
        return 1;
    }
    if (depth >= MAX_SPLIT_DEPTH)
        return -1;
    if (v->cut >= 0) {
        uint32_t c = (uint32_t)v->cut;
        int32_t  r1, r2;
        si_fr[depth].t_n = 0;
        r1 = s2_repair(rd, n_rd, wr, n_wr, lo, c, m, ridx, depth + 1,
                       si_fr[depth].t_lo, si_fr[depth].t_hi, &si_fr[depth].t_n);
        if (r1 >= 0) {
            r2 = s2_repair(rd, n_rd, wr, n_wr, c, hi, m, ridx, depth + 1,
                           si_fr[depth].t_lo, si_fr[depth].t_hi,
                           &si_fr[depth].t_n);
            if (r2 >= 0) {
                for (k = 0; k < r1 + r2; k++) {
                    if (*out_n >= SI_MAX_PARTS) { si_err = STRIDE_ERR_CAPACITY; return -1; }
                    out_lo[*out_n] = si_fr[depth].t_lo[k];
                    out_hi[*out_n] = si_fr[depth].t_hi[k];
                    (*out_n)++;
                }
                return r1 + r2;
            }
        }
        if (si_err)
            return -1;
    }
    /* Candidate cuts, strongest first: footprint edges of any direction
     * that DID fit, then init stitch points + window wrap targets under
     * maximal munch (largest valid prefix wins).                          */
    si_fr[depth].n_fpc = 0;
    for (k = 0; k < v->n_fit; k++) {
        uint32_t e;
        e = v->fit_lo[k];
        if (lo < e && e < hi) {
            int32_t dup = 0;
            for (i = 0; i < si_fr[depth].n_fpc; i++)
                if (si_fr[depth].fpc[i] == e) dup = 1;
            if (!dup && si_fr[depth].n_fpc < 4)
                si_fr[depth].fpc[si_fr[depth].n_fpc++] = e;
        }
        e = v->fit_hi[k];
        if (lo < e && e < hi) {
            int32_t dup = 0;
            for (i = 0; i < si_fr[depth].n_fpc; i++)
                if (si_fr[depth].fpc[i] == e) dup = 1;
            if (!dup && si_fr[depth].n_fpc < 4)
                si_fr[depth].fpc[si_fr[depth].n_fpc++] = e;
        }
    }
    /* descending insertion sort (<=4 entries) */
    for (i = 1; i < si_fr[depth].n_fpc; i++) {
        uint32_t e = si_fr[depth].fpc[i];
        for (k = i - 1; k >= 0 && si_fr[depth].fpc[k] < e; k--)
            si_fr[depth].fpc[k + 1] = si_fr[depth].fpc[k];
        si_fr[depth].fpc[k + 1] = e;
    }
    si_fr[depth].n_cand = 0;
    for (s = 0; s < m->n_stitch; s++) {
        if (m->stitch_reg[s] == ridx
                && lo < m->stitch_addr[s] && m->stitch_addr[s] < hi)
            s2_cand_insert(si_fr[depth].cand, &si_fr[depth].n_cand,
                           m->stitch_addr[s]);
    }
    /* Wrap targets, per direction. Each direction is now its own array, so the
     * per-direction `prev` is one scalar per scan instead of an indexed pair.
     * The detected backward-jump set is identical: the split is stable, so each
     * block preserves that direction's temporal order. Insertion order into
     * cand[] differs, which is immaterial — s2_cand_insert keeps it
     * descending-unique.                                                     */
    for (dir = 0; dir <= 1; dir++) {
        const uint32_t *arr = dir ? wr : rd;
        int32_t         n   = dir ? n_wr : n_rd;
        int32_t         have_prev = 0;
        uint32_t        prev_a = 0;
        for (i = 0; i < n; i++) {
            uint32_t a = arr[i];
            if (a < lo || a >= hi)
                continue;
            if (have_prev && lo < a && a < prev_a)
                s2_cand_insert(si_fr[depth].cand, &si_fr[depth].n_cand, a);
            have_prev = 1;
            prev_a = a;
        }
    }
    for (phase = 0; phase <= 1; phase++) {
        int32_t n_seq = (phase == 0) ? si_fr[depth].n_fpc : si_fr[depth].n_cand;
        for (s = 0; s < n_seq; s++) {
            uint32_t    c = (phase == 0) ? si_fr[depth].fpc[s]
                                         : si_fr[depth].cand[s];
            s2verdict_t *lv = &si_fr[depth].lv;
            int32_t     r;
            if (phase == 1) {          /* already tried (<=4, linear scan) */
                int32_t in_fpc = 0;
                for (i = 0; i < si_fr[depth].n_fpc; i++)
                    if (si_fr[depth].fpc[i] == c) in_fpc = 1;
                if (in_fpc)
                    continue;
            }
            if (!(lo < c && c < hi))
                continue;
            s2_verify(rd, n_rd, wr, n_wr, lo, c, lv);
            if (si_err)
                return -1;
            if (lv->n_tot == 0 || !lv->ok)
                continue;
            si_fr[depth].t_n = 0;
            r = s2_repair(rd, n_rd, wr, n_wr, c, hi, m, ridx, depth + 1,
                          si_fr[depth].t_lo, si_fr[depth].t_hi,
                          &si_fr[depth].t_n);
            if (r >= 0) {
                if (*out_n + 1 + r > SI_MAX_PARTS) { si_err = STRIDE_ERR_CAPACITY; return -1; }
                out_lo[*out_n] = lo;
                out_hi[*out_n] = c;
                (*out_n)++;
                for (k = 0; k < r; k++) {
                    out_lo[*out_n] = si_fr[depth].t_lo[k];
                    out_hi[*out_n] = si_fr[depth].t_hi[k];
                    (*out_n)++;
                }
                return 1 + r;
            }
            if (si_err)
                return -1;
        }
    }
    return -1;
}

/* Canonicalise: re-merge adjacent parts whose combined traffic verifies as
 * one region (s2_merge). In-place with explicit shifting.                 */
static int32_t s2_merge(const uint32_t *rd, int32_t n_rd,
                        const uint32_t *wr, int32_t n_wr,
                        uint32_t *p_lo, uint32_t *p_hi, int32_t n_parts)
{
    int32_t changed = 1;
    while (changed) {
        int32_t i = 0;
        changed = 0;
        while (i < n_parts - 1) {
            s2verdict_t v;
            s2_verify(rd, n_rd, wr, n_wr, p_lo[i], p_hi[i + 1], &v);
            if (si_err)
                return n_parts;
            if (v.ok) {
                int32_t k;
                p_hi[i] = p_hi[i + 1];
                for (k = i + 1; k < n_parts - 1; k++) {
                    p_lo[k] = p_lo[k + 1];
                    p_hi[k] = p_hi[k + 1];
                }
                n_parts--;
                changed = 1;
            } else {
                i++;
            }
        }
    }
    return n_parts;
}

/* ═══════════════════════════════════════════════════════════════════════ *
 *  Stage 5 — stream selection (s5_unique_count, s5_reuse_rank, s5_select) *
 * ═══════════════════════════════════════════════════════════════════════ */

static int32_t s5_unique_count(const uint32_t *T, int32_t n,
                               uint32_t lo, uint32_t hi)
{
    int32_t span_words = (int32_t)((hi - lo) / WORD);
    int32_t nbytes = (span_words + 7) / 8;
    int32_t i, cnt = 0;
    if (span_words > SI_BM_WORDS) { si_err = STRIDE_ERR_CAPACITY; return 0; }
    for (i = 0; i < nbytes; i++)
        si_bm_act[i] = 0;              /* shared with fit_check; never live
                                        * at the same time */
    for (i = 0; i < n; i++) {
        uint32_t w = (T[i] - lo) / WORD;
        if (!((si_bm_act[w >> 3] >> (w & 7)) & 1)) {
            si_bm_act[w >> 3] |= (uint8_t)(1u << (w & 7));
            cnt++;
        }
    }
    return cnt;
}

static uint32_t s5_reuse_rank(uint32_t reuse_dim)
{
    if (reuse_dim == 1) return 0;      /* innermost reuse (row/broadcast) */
    if (reuse_dim == 2) return 1;      /* plane reuse across the outer loop */
    return 2;                          /* no reuse */
}

/* Tuple compare (reuse_rank, -total, base): k(a) <= k(b).                 */
static int32_t s5_key_le(const scand_t *a, const scand_t *b)
{
    uint32_t ra = s5_reuse_rank(a->d.reuse_dim);
    uint32_t rb = s5_reuse_rank(b->d.reuse_dim);
    if (ra != rb)      return ra < rb;
    if (a->total != b->total) return a->total > b->total;
    return a->d.base <= b->d.base;
}

/* Per-pass selection over si_rc/si_wc. Writes selected candidate indices
 * (-1 = slot empty) and returns 0, or -1 on over-capacity (Python: None). */
static int32_t s5_select(int32_t *sel_in0, int32_t *sel_in1, int32_t *sel_out0)
{
    int32_t keep[SI_MAX_RCAND];
    int32_t n_keep = 0, i;
    int32_t max_total = 0;

    *sel_in0 = *sel_in1 = *sel_out0 = -1;
    for (i = 0; i < si_n_rc; i++) {
        if (si_rc[i].total > max_total)
            max_total = si_rc[i].total;
    }
    for (i = 0; i < si_n_rc; i++) {
        if (si_rc[i].total < MIN_STREAM_TRANSACTIONS)
            continue;                  /* dropped: size */
        if (si_rc[i].total * INNER_LOOP_RATIO < max_total)
            continue;                  /* dropped: structural */
        keep[n_keep++] = i;
    }
    if (n_keep > 2)
        return -1;                     /* over-capacity: report, don't drop */
    if (n_keep == 1) {
        *sel_in0 = keep[0];
    } else if (n_keep == 2) {
        int32_t big, small;
        if (si_rc[keep[0]].unique >= si_rc[keep[1]].unique) {
            big = keep[0]; small = keep[1];
        } else {
            big = keep[1]; small = keep[0];
        }
        if (si_rc[big].unique >= SLOT_SIZE_RATIO * si_rc[small].unique) {
            *sel_in0 = big;            /* matrix-to-in0 rule */
            *sel_in1 = small;
        } else if (s5_key_le(&si_rc[keep[0]], &si_rc[keep[1]])) {
            *sel_in0 = keep[0];
            *sel_in1 = keep[1];
        } else {
            *sel_in0 = keep[1];
            *sel_in1 = keep[0];
        }
    }
    if (si_n_wc > 1)
        return -1;                     /* one out0 slot only */
    if (si_n_wc == 1)
        *sel_out0 = 0;
    return 0;
}

/* ═══════════════════════════════════════════════════════════════════════ *
 *  Stage 6 — reconstruction check (s6_check)                              *
 * ═══════════════════════════════════════════════════════════════════════ */

static int32_t s6_check(const sdesc_t *d, const uint32_t *T, int32_t n)
{
    int32_t b0 = d->bound[0] ? (int32_t)d->bound[0] : 1;
    int32_t b1 = d->bound[1] ? (int32_t)d->bound[1] : 1;
    int32_t b2 = d->bound[2] ? (int32_t)d->bound[2] : 1;
    int32_t i = 0, i0, i1, i2;

    if (b0 * b1 * b2 != n)
        return (b0 * b1 * b2 < n) ? b0 * b1 * b2 : n;
    for (i2 = 0; i2 < b2; i2++) {
        for (i1 = 0; i1 < b1; i1++) {
            uint32_t a12 = d->base + (uint32_t)(i1 * d->stride[1])
                                   + (uint32_t)(i2 * d->stride[2]);
            for (i0 = 0; i0 < b0; i0++) {
                if (a12 + (uint32_t)(i0 * d->stride[0]) != T[i])
                    return i;
                i++;
            }
        }
    }
    return -1;
}

/* ═══════════════════════════════════════════════════════════════════════ *
 *  Pipeline + emitter (run_pipeline, emit_words)                          *
 * ═══════════════════════════════════════════════════════════════════════ */

static void emit_desc(volatile uint32_t *dst, int32_t *w, const sdesc_t *d)
{
    int32_t k;
    dst[(*w)++] = d->base;
    dst[(*w)++] = ELEMENT_SIZE_VALUE;
    dst[(*w)++] = d->dim;
    for (k = 0; k < 3; k++)
        dst[(*w)++] = d->bound[k];
    for (k = 0; k < 3; k++)
        dst[(*w)++] = (uint32_t)d->stride[k];
    dst[(*w)++] = 1;                   /* k_rows */
    dst[(*w)++] = 1;                   /* k_cols */
    dst[(*w)++] = d->reuse_dim;
}

/* Stages 1-6 over the packed trace, table words written to dst. Returns a
 * STRIDE_* status; *out_words = word count on success. On any abort dst[0]
 * (the magic slot) is left 0 by the caller's pre-invalidation.            */
static uint32_t stride_run(uint32_t *ops, int32_t n_ops, uint32_t kernel_id,
                           volatile uint32_t *dst, int32_t *out_words)
{
    int32_t n_win, r, p, k, w;
    const uint32_t *rdv, *wrv;         /* direction views into ops (opt. A) */

    si_err = 0;
    n_win = s1_preprocess(ops, n_ops);
    if (n_win < 0)
        return si_err ? si_err : STRIDE_ERR_S1;

    /* Optimisation A: direction-split the compacted window ONCE, in place.
     * Afterwards ops[] holds bare addresses — reads in [0, si_n_rd), writes
     * in [si_n_rd, si_n_rd+si_n_wr) — and every stage-2 scan walks one
     * direction instead of testing the direction bit over the mixed window. */
    if (s2_split_dirs(ops, n_win) < 0)
        return si_err;
    rdv = ops;
    wrv = ops + si_n_rd;

    /* stage 2: map from pre-window; verify/repair on the full window */
    if (s2_phase_a(si_pre, si_n_pre, &si_map) < 0)
        return STRIDE_ERR_S2_PHASEA;
    si_fin_n = 0;
    for (r = 0; r < si_map.n; r++) {
        int32_t touched = 0, n_parts = 0;
        int32_t i;
        for (i = 0; i < n_win && !touched; i++) {
            uint32_t a = ops[i];       /* reads then writes: one flat sweep */
            if (si_map.lo[r] <= a && a < si_map.hi[r]) touched = 1;
        }
        if (!touched)
            continue;                  /* init-only map entry, unused */
        n_parts = 0;
        k = s2_repair(rdv, si_n_rd, wrv, si_n_wr,
                      si_map.lo[r], si_map.hi[r], &si_map, r, 0,
                      si_p_lo, si_p_hi, &n_parts);
        if (k < 0)
            return si_err ? si_err : STRIDE_ERR_S2_REPAIR;
        if (n_parts > 1) {
            n_parts = s2_merge(rdv, si_n_rd, wrv, si_n_wr,
                               si_p_lo, si_p_hi, n_parts);
            if (si_err)
                return si_err;
        }
        for (k = 0; k < n_parts; k++) {
            if (si_fin_n >= SI_MAX_FINAL)
                return STRIDE_ERR_CAPACITY;
            si_fin_lo[si_fin_n] = si_p_lo[k];
            si_fin_hi[si_fin_n] = si_p_hi[k];
            si_fin_n++;
        }
    }

    /* stages 3-6 per pass, emitting as we go (header first) */
    w = 0;
    dst[w++] = 0;                      /* magic written LAST, on success */
    dst[w++] = STRIDE_VERSION;
    dst[w++] = kernel_id;
    dst[w++] = (uint32_t)si_n_passes;
    for (p = 0; p < si_n_passes; p++) {
        /* this pass's slice of each direction block (opt. A: the split is
         * stable, so a pass is a contiguous range in each) */
        int32_t rb = si_rd_beg[p], re = si_rd_end[p];
        int32_t wb = si_wr_beg[p], we = si_wr_end[p];
        int32_t f, want, sel_in0, sel_in1, sel_out0;
        uint32_t mask;
        int32_t sel_idx[3];

        si_n_rc = 0;
        si_n_wc = 0;
        for (f = 0; f < si_fin_n; f++) {
            for (want = 0; want <= 1; want++) {
                sdesc_t d;
                int32_t n = want
                    ? s2_extract(wrv, wb, we, si_fin_lo[f], si_fin_hi[f])
                    : s2_extract(rdv, rb, re, si_fin_lo[f], si_fin_hi[f]);
                if (n < 0)
                    return si_err;
                if (n < MIN_FIT)
                    continue;          /* scaffolding for this pass */
                recover_descriptor(si_T, n, &d);
                if (!s2_fit_check(si_T, n, si_fin_lo[f], si_fin_hi[f]))
                    return si_err ? si_err : STRIDE_ERR_S3;
                infer_reuse_dim(&d, si_T, n);
                if (want) {
                    if (si_n_wc >= SI_MAX_WCAND)
                        return STRIDE_ERR_CAPACITY;
                    si_wc[si_n_wc].d = d;
                    si_wc[si_n_wc].lo = si_fin_lo[f];
                    si_wc[si_n_wc].hi = si_fin_hi[f];
                    si_wc[si_n_wc].want = 1;
                    si_wc[si_n_wc].total = n;
                    si_wc[si_n_wc].unique =
                        s5_unique_count(si_T, n, si_fin_lo[f], si_fin_hi[f]);
                    si_n_wc++;
                } else {
                    if (si_n_rc >= SI_MAX_RCAND)
                        return STRIDE_ERR_CAPACITY;
                    si_rc[si_n_rc].d = d;
                    si_rc[si_n_rc].lo = si_fin_lo[f];
                    si_rc[si_n_rc].hi = si_fin_hi[f];
                    si_rc[si_n_rc].want = 0;
                    si_rc[si_n_rc].total = n;
                    si_rc[si_n_rc].unique =
                        s5_unique_count(si_T, n, si_fin_lo[f], si_fin_hi[f]);
                    si_n_rc++;
                }
                if (si_err)
                    return si_err;
            }
        }
        if (s5_select(&sel_in0, &sel_in1, &sel_out0) < 0)
            return STRIDE_ERR_S5;

        /* stage 6 on each selected slot (re-extract: deterministic, same
         * result as the Python's kept list) */
        sel_idx[0] = sel_in0; sel_idx[1] = sel_in1; sel_idx[2] = sel_out0;
        for (k = 0; k < 3; k++) {
            const scand_t *c;
            int32_t n;
            if (sel_idx[k] < 0)
                continue;
            c = (k == 2) ? &si_wc[sel_idx[k]] : &si_rc[sel_idx[k]];
            n = c->want ? s2_extract(wrv, wb, we, c->lo, c->hi)
                        : s2_extract(rdv, rb, re, c->lo, c->hi);
            if (n < 0)
                return si_err;
            if (s6_check(&c->d, si_T, n) >= 0)
                return STRIDE_ERR_S6;
        }

        mask = (sel_in0 >= 0 ? 1u : 0u)
             | (sel_in1 >= 0 ? 2u : 0u)
             | (sel_out0 >= 0 ? 4u : 0u);
        dst[w++] = mask;
        for (k = 0; k < 3; k++) {
            if (sel_idx[k] < 0) {
                int32_t z;
                for (z = 0; z < 12; z++)
                    dst[w++] = 0;
            } else {
                const scand_t *c =
                    (k == 2) ? &si_wc[sel_idx[k]] : &si_rc[sel_idx[k]];
                emit_desc(dst, &w, &c->d);
            }
        }
    }
    dst[0] = STRIDE_MAGIC;             /* commit */
    *out_words = w;
    return STRIDE_OK;
}

#ifndef STRIDE_HOST
/* ═══════════════════════════════════════════════════════════════════════ *
 *  Firmware entry (freestanding)                                          *
 * ═══════════════════════════════════════════════════════════════════════ */

uint32_t stride_insys_infer(uint32_t kernel_id)
{
    extern char _sp;                   /* top of the L2 stack (link.ld) */
    extern char __stride_scratch_end;  /* top of the NOLOAD scratch section */
    volatile uint32_t *tbl = (volatile uint32_t *)STRIDE_TABLE_ADDR;
    volatile uint32_t *tb = (volatile uint32_t *)STRIDE_TRACE_BUF_ADDR;
    uint32_t n;
    int32_t  out_words = 0;

    tbl[0] = 0;                        /* deterministic-invalid until commit */
    if ((uint32_t)&_sp > STRIDE_TRACE_BUF_ADDR ||
        (uint32_t)&__stride_scratch_end > STRIDE_TRACE_BUF_ADDR)
        return STRIDE_ERR_LAYOUT;      /* image grew into the trace buffer */
    if (tb[0] != STRIDE_TRACE_MAGIC)
        return STRIDE_ERR_TRACE;       /* no capture (or TB overflow) */
    n = tb[1];
    if (n == 0 || n > STRIDE_TRACE_CAP)
        return STRIDE_ERR_TRACE;
    return stride_run((uint32_t *)(STRIDE_TRACE_BUF_ADDR + 8), (int32_t)n,
                      kernel_id, tbl, &out_words);
}

#else /* STRIDE_HOST */
/* ═══════════════════════════════════════════════════════════════════════ *
 *  Host harness: text trace in, table words out (regression vs Python)    *
 * ═══════════════════════════════════════════════════════════════════════ */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t host_ops[SI_MAX_OPS];
static uint32_t host_tbl[SI_MAX_WORDS];

int main(int argc, char **argv)
{
    FILE *f;
    char line[128];
    int32_t n_ops = 0, out_words = 0;
    uint32_t kernel_id, status;

    if (argc != 3) {
        fprintf(stderr, "usage: %s <trace> <kernel_id 0..3>\n", argv[0]);
        return 2;
    }
    kernel_id = (uint32_t)strtoul(argv[2], NULL, 0);
    f = fopen(argv[1], "r");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    while (fgets(line, sizeof line, f)) {
        unsigned long long a;
        uint32_t dir;
        if (!strncmp(line, "LD 0x", 5))      dir = 0;
        else if (!strncmp(line, "ST 0x", 5)) dir = OP_ST;
        else continue;
        a = strtoull(line + 3, NULL, 16);
        if (n_ops >= SI_MAX_OPS) {
            fprintf(stderr, "trace overflows SI_MAX_OPS\n");
            return 2;
        }
        host_ops[n_ops++] = ((uint32_t)a & OP_ADDR) | dir;
    }
    fclose(f);

    status = stride_run(host_ops, n_ops, kernel_id, host_tbl, &out_words);
    if (status != STRIDE_OK) {
        fprintf(stderr, "[stride_infer.c] ABORT status=%u\n", status);
        return 1;
    }
    for (int32_t i = 0; i < out_words; i++)
        printf("%08X\n", host_tbl[i]);
    return 0;
}
#endif /* STRIDE_HOST */

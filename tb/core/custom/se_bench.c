/*
 * se_bench.c — PolyBench cycle/instruction benchmark on PULP cluster core 0.
 *
 * Compiles with `make -f Makefile.se_smoke APP=se_bench KERNEL=<n> sim_fast`
 * where <n> ∈ { jac1d, mvt, atax, gemm, 2mm, jac2d, all }.
 *
 * Per enabled kernel: runs up to four variants and records BENCH_RESULTS
 * slots that tb_pulp.sv prints after exit:
 *   _0001  baseline      — regular ld/sw, no SE
 *   _0002  SE-pop        — stream.pop from in0 + regular sw for output
 *   _0003  SE-pop+pw     — stream.pop from in0 + stream.push for output
 *   _0004  dual-stream   — adds in1 (second read stream) on top of _0003:
 *                          gemm/2mm: plane-reuse of the second operand;
 *                          atax/mvt: vector-reuse of the broadcast operand.
 *                          (original dual-stream committed 2026-06-12, see
 *                          01-ToDo/06-12 dual-stream predictions.md; mvt
 *                          restructured 2026-07-18 so its Read (_0002) is a
 *                          single stream like the other kernels and the second
 *                          operand moves to the Dual variant _0004.)
 *
 * Bug B (concurrent pop+push hang) was verified resolved 2026-05-22 by
 * se_smoke.c Phases K and L. Write-FSM partial-burst flush (eng_done_i)
 * was added 2026-05-23 in se_axi_backend.sv, enabling atax (M=38, N=42)
 * to use real bounds without dummy-push padding.
 *
 * Sizes are PolyBench MINI per dissertation descriptor table.
 */

#include <stdint.h>
#include "bench.h"

/* Disable fmadd contraction for the whole file so the BL and SE-pop
 * paths emit the same fmul + fadd instruction pair. Without this GCC
 * fuses BL's inner-loop multiply-add to fmadd (one rounding) while
 * SE-pop's inline-asm STREAM_POP operands prevent fusion (two
 * roundings). The 1-ULP gap that results breaks bit-exact verify on
 * mvt SE-pop x1. The asm("":"+f"(...)) barrier alone was not strong
 * enough at -O1; the pragma disables contraction unconditionally. */
#pragma GCC optimize ("fp-contract=off")

/* BENCH_VARIANT selects which kernel variants execute. Used for AXI trace
 * cross-validation, where contamination between variants must be avoided.
 *   unset / RUN_ALL  — all three (BL, SE-pop, SE-pop+push) execute (default)
 *   RUN_BL_ONLY      — only baseline executes; SE backends remain idle so
 *                      only s_core_ext_bus shows traffic in the AXI trace
 *   RUN_SE_ONLY      — only SE-pop+push executes; baseline and SE-pop are
 *                      skipped so the BL data path stays clean
 * Pass -DBENCH_VARIANT_BL_ONLY or -DBENCH_VARIANT_SE_ONLY at compile time
 * to select a single variant. */
#if !defined(BENCH_VARIANT_BL_ONLY) && !defined(BENCH_VARIANT_SE_ONLY) && !defined(BENCH_VARIANT_PWS_ONLY)
#define BENCH_VARIANT_ALL
#endif
#if defined(BENCH_VARIANT_ALL) || defined(BENCH_VARIANT_BL_ONLY)
#define BENCH_DO_BL  1
#else
#define BENCH_DO_BL  0
#endif
#if defined(BENCH_VARIANT_ALL)
#define BENCH_DO_SE  1
#else
#define BENCH_DO_SE  0
#endif
#if defined(BENCH_VARIANT_ALL) || defined(BENCH_VARIANT_SE_ONLY)
#define BENCH_DO_PW  1
#else
#define BENCH_DO_PW  0
#endif
/* PWS = dual-stream variant (adds the second read stream on in1). Gated
 * separately so it can be trace-isolated like the other variants. */
#if defined(BENCH_VARIANT_ALL) || defined(BENCH_VARIANT_PWS_ONLY)
#define BENCH_DO_PWS 1
#else
#define BENCH_DO_PWS 0
#endif

/* ── Exit protocol (matches se_smoke + tb_pulp poll) ──────────────────── */
#define EXIT_ADDR  0x1A1040A0UL
#define EXIT_PASS  0x80000000UL
#define EXIT_FAIL  0x80000001UL

/* ── SE register map ──────────────────────────────────────────────────── */
#define SE_BASE             0x10202000UL
#define SE_IN0_BASE_ADDR    (SE_BASE + 0x00)
#define SE_IN0_ELEM_SIZE    (SE_BASE + 0x04)
#define SE_IN0_DIM          (SE_BASE + 0x08)
#define SE_IN0_BOUND0       (SE_BASE + 0x0C)
#define SE_IN0_BOUND1       (SE_BASE + 0x10)
#define SE_IN0_BOUND2       (SE_BASE + 0x14)
#define SE_IN0_STRIDE0      (SE_BASE + 0x18)
#define SE_IN0_STRIDE1      (SE_BASE + 0x1C)
#define SE_IN0_STRIDE2      (SE_BASE + 0x20)
#define SE_IN0_KROWS        (SE_BASE + 0x24)
#define SE_IN0_KCOLS        (SE_BASE + 0x28)
#define SE_IN0_REUSE_DIM    (SE_BASE + 0x2C)
#define SE_IN1_BASE_ADDR    (SE_BASE + 0x30)
#define SE_IN1_ELEM_SIZE    (SE_BASE + 0x34)
#define SE_IN1_DIM          (SE_BASE + 0x38)
#define SE_IN1_BOUND0       (SE_BASE + 0x3C)
#define SE_IN1_BOUND1       (SE_BASE + 0x40)
#define SE_IN1_BOUND2       (SE_BASE + 0x44)
#define SE_IN1_STRIDE0      (SE_BASE + 0x48)
#define SE_IN1_STRIDE1      (SE_BASE + 0x4C)
#define SE_IN1_STRIDE2      (SE_BASE + 0x50)
#define SE_IN1_KROWS        (SE_BASE + 0x54)
#define SE_IN1_KCOLS        (SE_BASE + 0x58)
#define SE_IN1_REUSE_DIM    (SE_BASE + 0x5C)
#define SE_OUT0_BASE_ADDR   (SE_BASE + 0x60)
#define SE_OUT0_ELEM_SIZE   (SE_BASE + 0x64)
#define SE_OUT0_DIM         (SE_BASE + 0x68)
#define SE_OUT0_BOUND0      (SE_BASE + 0x6C)
#define SE_OUT0_BOUND1      (SE_BASE + 0x70)
#define SE_OUT0_BOUND2      (SE_BASE + 0x74)
#define SE_OUT0_STRIDE0     (SE_BASE + 0x78)
#define SE_OUT0_STRIDE1     (SE_BASE + 0x7C)
#define SE_OUT0_STRIDE2     (SE_BASE + 0x80)
#define SE_OUT0_KROWS       (SE_BASE + 0x84)
#define SE_OUT0_KCOLS       (SE_BASE + 0x88)
#define SE_OUT0_REUSE_DIM   (SE_BASE + 0x8C)
#define SE_CTRL             (SE_BASE + 0x90)
#define SE_STATUS           (SE_BASE + 0x94)

#define STATUS_DONE_IN0     (1u << 0)
#define STATUS_DONE_IN1     (1u << 1)
#define STATUS_DONE_OUT0    (1u << 2)
#define CTRL_CFG_IN0        (1u << 1)
#define CTRL_CFG_IN1        (1u << 2)
#define CTRL_CFG_OUT0       (1u << 3)
#define CTRL_START          (1u << 0)
#define MAX_DIM             3

static inline void     se_wr(uint32_t addr, uint32_t val) { *(volatile uint32_t *)addr = val; }
static inline uint32_t se_rd(uint32_t addr)               { return *(volatile uint32_t *)addr; }

/* ── STRIDE trace markers (Phase 1) ───────────────────────────────────────
 * Address-encoded kernel-window markers for the STRIDE inference tool. Gated
 * so the canonical performance binaries are unaffected. Written on the core
 * data master, so they appear in the BL AXI trace as ordinary stores. */
#ifdef STRIDE_TRACE_MARKERS
static inline void stride_mark(uint32_t addr) { *(volatile uint32_t *)addr = 0u; }
#define STRIDE_MARK_KERNEL_START()  stride_mark(0x1C07F000u)
#define STRIDE_MARK_PASS_BOUNDARY() stride_mark(0x1C07F004u)
#define STRIDE_MARK_KERNEL_END()    stride_mark(0x1C07F008u)
#else
#define STRIDE_MARK_KERNEL_START()
#define STRIDE_MARK_PASS_BOUNDARY()
#define STRIDE_MARK_KERNEL_END()
#endif

/* ── STRIDE closed-loop: program descriptors from the inferred L2 table ────
 * The table at 0x1C07_D000 is emitted by stride_infer.py and loaded into L2
 * by the testbench ($readmemh). Layout matches 07_l2_table_format.md; the
 * field order matches the SE MMIO registers so programming a stream is a
 * flat 12-word copy. Enabled by -DSTRIDE_CLOSED_LOOP; when off, the *_pw_dual
 * functions program their hand-written descriptors exactly as before. */
#define STRIDE_TABLE_ADDR 0x1C07D000u
#define STRIDE_MAGIC      0x44525453u   /* "STRD" little-endian */

typedef struct {
    uint32_t base_addr, element_size, dim;
    uint32_t bound[3], stride[3];
    uint32_t k_rows, k_cols, reuse_dim;
} stride_desc_t;                        /* 48 bytes */

typedef struct {
    uint32_t      valid_mask;           /* bit0=in0, bit1=in1, bit2=out0 */
    stride_desc_t in0, in1, out0;
} stride_pass_t;                        /* 148 bytes */

typedef struct {
    uint32_t      magic, version, kernel_id, num_passes;
    stride_pass_t passes[2];
} stride_table_t;

/* Counts passes actually programmed from the L2 table (valid magic). Lets
 * the closed-loop verify distinguish "table used" from "hand-coded fallback"
 * — a bit-exact pass with hits==0 would be a false positive. */
static volatile uint32_t stride_table_hits = 0;

/* ── STRIDE in-system inference (step 6 / S3) ──────────────────────────────
 * One-run self-configuring demo: the TB captures the BL kernel window as a
 * packed trace in L2 (dumped at the kernel-END marker), stride_insys_infer()
 * (stride_infer.c) runs the six-stage pipeline ON THIS CORE and writes the
 * descriptor table to 0x1C07D000, and the existing stride_program_pass()
 * runtime fallback picks it up. Addresses are consistent by construction —
 * the trace is of the very binary that runs the SE. Inference runs once,
 * explicitly AFTER each kernel's baseline (never lazily inside a Dual bench
 * window, which would pollute its cycle count). */
#ifdef STRIDE_INSYS
#include "stride_infer.h"
#if (defined(BENCH_GEMM) + defined(BENCH_2MM) + defined(BENCH_ATAX) + \
     defined(BENCH_MVT) + defined(BENCH_JAC1D) + defined(BENCH_JAC2D)) != 1
#error "STRIDE_INSYS requires a single KERNEL (gemm|2mm|atax|mvt)"
#endif
#if defined(BENCH_GEMM)
#define STRIDE_KERNEL_ID 0u
#elif defined(BENCH_2MM)
#define STRIDE_KERNEL_ID 1u
#elif defined(BENCH_ATAX)
#define STRIDE_KERNEL_ID 2u
#elif defined(BENCH_MVT)
#define STRIDE_KERNEL_ID 3u
#else
#error "STRIDE_INSYS supports only gemm|2mm|atax|mvt"
#endif
static volatile uint32_t stride_infer_status = 0xFFFFFFFFu;  /* not yet run */
static volatile uint32_t stride_infer_cycles = 0;
static void stride_insys_once(void)
{
    uint32_t c0;
    if (stride_infer_status != 0xFFFFFFFFu) return;
    c0 = bench_cycle();
    stride_infer_status = stride_insys_infer(STRIDE_KERNEL_ID);
    stride_infer_cycles = bench_cycle() - c0;
}
#endif /* STRIDE_INSYS */

static void stride_program_stream(uint32_t mmio_base, const stride_desc_t *d)
{
    volatile uint32_t *r = (volatile uint32_t *)mmio_base;
    r[0]  = d->base_addr;  r[1]  = d->element_size;  r[2]  = d->dim;
    r[3]  = d->bound[0];   r[4]  = d->bound[1];      r[5]  = d->bound[2];
    r[6]  = d->stride[0];  r[7]  = d->stride[1];     r[8]  = d->stride[2];
    r[9]  = d->k_rows;     r[10] = d->k_cols;        r[11] = d->reuse_dim;
}

/* Program one pass from the table and start the engine. Returns the pass's
 * valid_mask (0 on a bad table — magic/version mismatch). */
static uint32_t stride_program_pass(int pass_idx)
{
    const stride_table_t *tbl = (const stride_table_t *)STRIDE_TABLE_ADDR;
#ifdef STRIDE_INSYS
    stride_insys_once();   /* idempotent safety; the real call sites are the
                            * post-baseline hooks, outside any bench window */
#endif
    if (tbl->magic != STRIDE_MAGIC || tbl->version != 1u) return 0;
    const stride_pass_t *p = &tbl->passes[pass_idx];
    uint32_t cfg = CTRL_START;
    if (p->valid_mask & 0x1) { stride_program_stream(SE_IN0_BASE_ADDR,  &p->in0);  cfg |= CTRL_CFG_IN0;  }
    if (p->valid_mask & 0x2) { stride_program_stream(SE_IN1_BASE_ADDR,  &p->in1);  cfg |= CTRL_CFG_IN1;  }
    if (p->valid_mask & 0x4) { stride_program_stream(SE_OUT0_BASE_ADDR, &p->out0); cfg |= CTRL_CFG_OUT0; }
    se_wr(SE_CTRL, cfg & ~CTRL_START);   /* config phase */
    se_wr(SE_CTRL, cfg);                 /* config + start */
    stride_table_hits++;
    return p->valid_mask;
}

/* ── stream.pop encodings (sid=0 / sid=1) ─────────────────────────────── */
#define STREAM_POP_0(rd) do { \
    register uint32_t _se_r asm("a0"); \
    __asm__ volatile (".word 0x0000657b" : "=r"(_se_r) :: "memory"); \
    (rd) = _se_r; \
} while (0)

#define STREAM_POP_1(rd) do { \
    register uint32_t _se_r asm("a0"); \
    __asm__ volatile (".word 0x0010657b" : "=r"(_se_r) :: "memory"); \
    (rd) = _se_r; \
} while (0)

/* stream.push sid=0 — funct3=111, rs1=a0(x10), rs2=x0
 *   encoding: [funct7=0][rs2=00000][rs1=01010][funct3=111][rd=00000][opcode=1111011] = 0x0005707b
 * Concurrent pop+push validated 2026-05-22 by se_smoke Phase L (64 iters,
 * fills the 32-entry write FIFO). The earlier "Bug B hang" was soft-emul
 * slowness mistaken for a hang; resolved by HWFP + icache + Option-D fix. */
#define STREAM_PUSH_0(rs) do { \
    register uint32_t _se_r asm("a0") = (uint32_t)(rs); \
    __asm__ volatile (".word 0x0005707b" :: "r"(_se_r) : "memory"); \
} while (0)

typedef union { uint32_t u; float f; } f2u_t;

/* Bit-exact output-equivalence check between an SE variant and the saved
 * baseline snapshot. Emits one bench_record per call: cyc=mismatch count
 * (0 = PASS), ins=first mismatch index (0xFFFFFFFF if PASS). Verify
 * labels are the SE variant's bench label XOR'd with 0xF0000000 so they
 * are easy to grep out of the transcript. */
static void verify_floats(const float *out, const float *snap, int n,
                          uint32_t verify_label)
{
    uint32_t mismatch = 0;
    uint32_t first_idx = 0xFFFFFFFFu;
    f2u_t a, b;
    for (int i = 0; i < n; i++) {
        a.f = out[i];
        b.f = snap[i];
        if (a.u != b.u) {
            if (mismatch == 0) first_idx = (uint32_t)i;
            mismatch++;
        }
    }
    bench_record(verify_label, mismatch, first_idx);
}

/* Bounded done-poll. mask combines STATUS_DONE_INx bits. */
static int wait_done(uint32_t mask)
{
    for (int p = 0; p < 200000; p++) {
        if ((se_rd(SE_STATUS) & mask) == mask) return 0;
    }
    return 1;
}

/* Helper: write the 12-field descriptor for in0 in one shot. */
static void cfg_in0(uint32_t base, uint32_t dim,
                    uint32_t b0, uint32_t b1, uint32_t b2,
                    uint32_t s0, uint32_t s1, uint32_t s2,
                    uint32_t krows, uint32_t kcols, uint32_t reuse_dim)
{
    se_wr(SE_IN0_BASE_ADDR, base);
    se_wr(SE_IN0_ELEM_SIZE, 4);
    se_wr(SE_IN0_DIM,       dim);
    se_wr(SE_IN0_BOUND0,    b0);
    se_wr(SE_IN0_BOUND1,    b1);
    se_wr(SE_IN0_BOUND2,    b2);
    se_wr(SE_IN0_STRIDE0,   s0);
    se_wr(SE_IN0_STRIDE1,   s1);
    se_wr(SE_IN0_STRIDE2,   s2);
    se_wr(SE_IN0_KROWS,     krows);
    se_wr(SE_IN0_KCOLS,     kcols);
    se_wr(SE_IN0_REUSE_DIM, reuse_dim);
}

static void cfg_out0(uint32_t base, uint32_t dim,
                     uint32_t b0, uint32_t b1, uint32_t b2,
                     uint32_t s0, uint32_t s1, uint32_t s2,
                     uint32_t krows, uint32_t kcols, uint32_t reuse_dim)
{
    se_wr(SE_OUT0_BASE_ADDR, base);
    se_wr(SE_OUT0_ELEM_SIZE, 4);
    se_wr(SE_OUT0_DIM,       dim);
    se_wr(SE_OUT0_BOUND0,    b0);
    se_wr(SE_OUT0_BOUND1,    b1);
    se_wr(SE_OUT0_BOUND2,    b2);
    se_wr(SE_OUT0_STRIDE0,   s0);
    se_wr(SE_OUT0_STRIDE1,   s1);
    se_wr(SE_OUT0_STRIDE2,   s2);
    se_wr(SE_OUT0_KROWS,     krows);
    se_wr(SE_OUT0_KCOLS,     kcols);
    se_wr(SE_OUT0_REUSE_DIM, reuse_dim);
}

static void cfg_in1(uint32_t base, uint32_t dim,
                    uint32_t b0, uint32_t b1, uint32_t b2,
                    uint32_t s0, uint32_t s1, uint32_t s2,
                    uint32_t krows, uint32_t kcols, uint32_t reuse_dim)
{
    se_wr(SE_IN1_BASE_ADDR, base);
    se_wr(SE_IN1_ELEM_SIZE, 4);
    se_wr(SE_IN1_DIM,       dim);
    se_wr(SE_IN1_BOUND0,    b0);
    se_wr(SE_IN1_BOUND1,    b1);
    se_wr(SE_IN1_BOUND2,    b2);
    se_wr(SE_IN1_STRIDE0,   s0);
    se_wr(SE_IN1_STRIDE1,   s1);
    se_wr(SE_IN1_STRIDE2,   s2);
    se_wr(SE_IN1_KROWS,     krows);
    se_wr(SE_IN1_KCOLS,     kcols);
    se_wr(SE_IN1_REUSE_DIM, reuse_dim);
}

/* ══════════════════════════════════════════════════════════════════════ *
 *  KERNEL: jacobi-1d  (PolyBench MINI: N=30, T=20)                       *
 * ══════════════════════════════════════════════════════════════════════ */
#ifdef BENCH_JAC1D
/* PolyBench dataset sizes — selected by -DDATASET_<SIZE> from the Makefile.
 * jac1d_pad arrays scale as 4·(J1_N + 3) bytes each (two arrays). */
#if defined(DATASET_LARGE)
#define J1_N      2000
#define J1_T      500
#elif defined(DATASET_MEDIUM)
#define J1_N      400
#define J1_T      100
#elif defined(DATASET_SMALL)
#define J1_N      120
#define J1_T      40
#else  /* MINI default */
#define J1_N      30
#define J1_T      20
#endif

/* For the SE-push variant the write starts at &dst[1] — we need that
 * address to be 16B aligned (A3 burst alignment). Trick: declare a
 * 16B-aligned padded storage and expose j1_A/j1_B at +3 floats so
 * (&j1_*[1] = pad + 16) is 16B aligned. Logical size J1_N preserved;
 * writes cover j1_*[1..J1_N-2] = 28 elements = 7 bursts of 4. */
static float j1_A_pad[J1_N + 3] __attribute__((aligned(16)));
static float j1_B_pad[J1_N + 3] __attribute__((aligned(16)));
#define j1_A (&j1_A_pad[3])
#define j1_B (&j1_B_pad[3])

#if defined(BENCH_VARIANT_ALL)
static float j1_A_snap[J1_N];
#endif

static void j1_init(void)
{
    for (int i = 0; i < J1_N; i++) {
        j1_A[i] = ((float)i + 2.0f) / (float)J1_N;
        j1_B[i] = ((float)i + 3.0f) / (float)J1_N;
    }
}

static void j1_baseline(void)
{
    for (int t = 0; t < J1_T; t++) {
        for (int i = 1; i < J1_N - 1; i++)
            j1_B[i] = (j1_A[i - 1] + j1_A[i] + j1_A[i + 1]) * (1.0f / 3.0f);
        for (int i = 1; i < J1_N - 1; i++)
            j1_A[i] = (j1_B[i - 1] + j1_B[i] + j1_B[i + 1]) * (1.0f / 3.0f);
    }
}

static int j1_se_pass(const float *src, float *dst)
{
    /* Full descriptor write each pass — the SE was observed to hang when
     * many re-arms (T=20 × 2 passes = 40) were issued with only BASE_ADDR
     * changing between starts. Rewriting all fields resets the AGU state
     * deterministically. The cost (~13 MMIO writes ≈ 130 cycles) is
     * negligible vs the per-pass kernel cost (~120 000 cycles). */
    cfg_in0((uint32_t)src, 2, 1, J1_N - 2, 0, 4, 4, 0, 3, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    const float third = 1.0f / 3.0f;
    f2u_t e0, e1, e2;
    for (int i = 0; i < J1_N - 2; i++) {
        STREAM_POP_0(e0.u);
        STREAM_POP_0(e1.u);
        STREAM_POP_0(e2.u);
        dst[i + 1] = (e0.f + e1.f + e2.f) * third;
    }
    return wait_done(STATUS_DONE_IN0);
}

static int j1_se(void)
{
    for (int t = 0; t < J1_T; t++) {
        if (j1_se_pass(j1_A, j1_B)) return 1;
        if (j1_se_pass(j1_B, j1_A)) return 2;
    }
    return 0;
}

/* SE-read+write pass: in0 = 3-element window over src, out0 = dst[1..N-2]
 * (28 elements = 7 bursts of 4). dst is aligned via the j1_*_pad shift. */
static int j1_se_pass_pw(const float *src, float *dst)
{
    cfg_in0((uint32_t)src, 2, 1, J1_N - 2, 0, 4, 4, 0, 3, 1, MAX_DIM);
    cfg_out0((uint32_t)&dst[1], 1,
             J1_N - 2, 0, 0,           4, 0, 0,
             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    const float third = 1.0f / 3.0f;
    f2u_t e0, e1, e2, w;
    for (int i = 0; i < J1_N - 2; i++) {
        STREAM_POP_0(e0.u);
        STREAM_POP_0(e1.u);
        STREAM_POP_0(e2.u);
        w.f = (e0.f + e1.f + e2.f) * third;
        STREAM_PUSH_0(w.u);
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

static int j1_se_pw(void)
{
    for (int t = 0; t < J1_T; t++) {
        if (j1_se_pass_pw(j1_A, j1_B)) return 1;
        if (j1_se_pass_pw(j1_B, j1_A)) return 2;
    }
    return 0;
}

static void do_jac1d(void)
{
    uint32_t c0, c1, i0, i1;
    (void)c0; (void)c1; (void)i0; (void)i1;
#if BENCH_DO_BL
    j1_init();
    c0 = bench_cycle(); i0 = bench_instret();
    j1_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1A1C0001u, c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    for (int i = 0; i < J1_N; i++) j1_A_snap[i] = j1_A[i];
#endif
#endif
#if BENCH_DO_SE
    j1_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = j1_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1A1C0002u | (err << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(j1_A, j1_A_snap, J1_N, 0xEA1C0002u);
#endif
#endif
#if BENCH_DO_PW
    j1_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pw = j1_se_pw();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1A1C0003u | (err_pw << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(j1_A, j1_A_snap, J1_N, 0xEA1C0003u);
#endif
#endif
}
#endif /* BENCH_JAC1D */

/* ══════════════════════════════════════════════════════════════════════ *
 *  KERNEL: mvt  (PolyBench MINI: N=40)                                   *
 *  pass 1: x1[i] += A[i][j]    * y1[j]                                   *
 *  pass 2: x2[i] += A[j][i]    * y2[j]                                   *
 * ══════════════════════════════════════════════════════════════════════ */
#ifdef BENCH_MVT
/* PolyBench-MINI strict size; ~5-6 min wall per kernel side at N=40 with
 * the AGU-gating fix. Larger N amortizes the SE descriptor-config overhead
 * (which dominates the small-N regime — see N=12 measurements). */
/* mvt arrays scale as 4·N·(N+4) bytes (A is N×N, x1/x2/y1/y2 are length N).
 * MEDIUM (N=400) requires 640 KB which exceeds the 512 KB L2; the macro
 * here still accepts MEDIUM so the firmware is portable to larger L2. */
#if defined(DATASET_MEDIUM)
#define MVT_N     400
#elif defined(DATASET_SMALL)
#define MVT_N     120
#else  /* MINI */
#define MVT_N     40
#endif

static float mvt_A [MVT_N * MVT_N];
/* x1/x2 16B-aligned for SE out0 writes (A3 burst alignment). N=40, 40%4=0. */
static float mvt_x1[MVT_N] __attribute__((aligned(16)));
static float mvt_x2[MVT_N] __attribute__((aligned(16)));
static float mvt_y1[MVT_N];
static float mvt_y2[MVT_N];

#if defined(BENCH_VARIANT_ALL)
static float mvt_x1_snap[MVT_N];
static float mvt_x2_snap[MVT_N];
#endif

#define MVT_A_(i,j) mvt_A[(i) * MVT_N + (j)]

static void mvt_init(void)
{
    for (int i = 0; i < MVT_N; i++) {
        mvt_x1[i] = ((float)i + 1.0f) / (float)MVT_N;
        mvt_x2[i] = ((float)i + 2.0f) / (float)MVT_N;
        mvt_y1[i] = ((float)i + 3.0f) / (float)MVT_N;
        mvt_y2[i] = ((float)i + 4.0f) / (float)MVT_N;
        for (int j = 0; j < MVT_N; j++)
            MVT_A_(i,j) = ((float)(i * j + 1)) / (float)MVT_N;
    }
}

static void mvt_baseline(void)
{
    /* Local-sum accumulation matches the SE variant's FP summation order
     * (sum across j first, then add to x1/x2) so the BL and SE outputs
     * are bit-exact under strict FP semantics. The previous form
     * accumulated directly onto x1[i]/x2[i] and produced 1-ULP-different
     * bits despite being mathematically equal.
     *
     * The asm("":"+f"(prod)) is an FP-register no-op that prevents GCC
     * from contracting (A*y) + sum into a single fmadd instruction. The
     * SE-pop path can not contract because its operands come from inline
     * STREAM_POP asm with memory clobber, so it emits fmul + fadd (two
     * roundings). Without the barrier the BL fuses to fmadd (one
     * rounding), producing 1-ULP-different bits per inner iteration.
     * Pass 2 (x2) is column-major on A so GCC does not contract there. */
    STRIDE_MARK_KERNEL_START();
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            float prod = MVT_A_(i,j) * mvt_y1[j];
            __asm__ volatile ("" : "+f"(prod));
            sum += prod;
        }
        mvt_x1[i] += sum;
    }
    STRIDE_MARK_PASS_BOUNDARY();
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            float prod = MVT_A_(j,i) * mvt_y2[j];
            __asm__ volatile ("" : "+f"(prod));
            sum += prod;
        }
        mvt_x2[i] += sum;
    }
    STRIDE_MARK_KERNEL_END();
}

/* Pass 1 (Read variant): in0=A row-major SINGLE stream; y1[j] via plain load,
 * output x1 via plain sw. The broadcast vector y stays on the core's lw so the
 * Read column isolates a single read stream (latency win on the dominant A
 * loads), uniform with the other kernels; y's in1 vector-reuse moves to the
 * Dual variant (mvt_se_pass1_pw). */
static int mvt_se_pass1(void)
{
    cfg_in0((uint32_t)mvt_A, 2,
            MVT_N, MVT_N, 0,        4, MVT_N * 4, 0,    1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    f2u_t a;
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            STREAM_POP_0(a.u);
            sum += a.f * mvt_y1[j];
        }
        mvt_x1[i] += sum;
    }
    return wait_done(STATUS_DONE_IN0);
}

/* Pass 2 (Read variant): in0=A column-major (Aᵀ) SINGLE stream; y2[j] via
 * plain load, output x2 via plain sw. See mvt_se_pass1. */
static int mvt_se_pass2(void)
{
    cfg_in0((uint32_t)mvt_A, 2,
            MVT_N, MVT_N, 0,        MVT_N * 4, 4, 0,    1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    f2u_t a;
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            STREAM_POP_0(a.u);
            sum += a.f * mvt_y2[j];
        }
        mvt_x2[i] += sum;
    }
    return wait_done(STATUS_DONE_IN0);
}

static int mvt_se(void)
{
    int r = mvt_se_pass1();    if (r) return 1;
    r     = mvt_se_pass2();    if (r) return 2;
    return 0;
}

/* Dual variant passes (in0=A + in1=y vector-reuse + out0=x push): the full
 * three-stream configuration, mvt's deployed best. SE-read+write mechanics:
 * add out0 = x1/x2 (40 elements, 10 bursts of 4). x1/x2 are accumulated; we
 * read the prior value with a regular load before pushing the updated value —
 * no read-after-write hazard since iteration i only touches x[i] (push for
 * i-1 doesn't affect read of x[i]).*/
static int mvt_se_pass1_pw(void)
{
#ifdef STRIDE_CLOSED_LOOP
    /* Use the inferred L2 table if present (valid magic); otherwise fall
     * back to the hand-written descriptors below. This keeps ONE binary
     * usable for both Phase-1 tracing (no table -> hand path -> the BL run
     * still traces with this binary's array addresses) and Phase-2 verify
     * (table present -> inferred descriptors), so the addresses agree. */
    if (!stride_program_pass(0))
#endif
    {
    cfg_in0((uint32_t)mvt_A, 2,
            MVT_N, MVT_N, 0,        4, MVT_N * 4, 0,    1, 1, MAX_DIM);
    cfg_in1((uint32_t)mvt_y1, 2,
            MVT_N, MVT_N, 0,        4, 0, 0,            1, 1, 1);
    cfg_out0((uint32_t)mvt_x1, 1,
             MVT_N, 0, 0,            4, 0, 0,            1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0 | CTRL_START);
    }

    f2u_t a, y, x;
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            STREAM_POP_0(a.u);
            STREAM_POP_1(y.u);
            sum += a.f * y.f;
        }
        x.f = mvt_x1[i] + sum;
        STREAM_PUSH_0(x.u);
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_IN1 | STATUS_DONE_OUT0);
}

static int mvt_se_pass2_pw(void)
{
#ifdef STRIDE_CLOSED_LOOP
    if (!stride_program_pass(1))   /* table absent/invalid -> hand-coded */
#endif
    {
    cfg_in0((uint32_t)mvt_A, 2,
            MVT_N, MVT_N, 0,        MVT_N * 4, 4, 0,    1, 1, MAX_DIM);
    cfg_in1((uint32_t)mvt_y2, 2,
            MVT_N, MVT_N, 0,        4, 0, 0,            1, 1, 1);
    cfg_out0((uint32_t)mvt_x2, 1,
             MVT_N, 0, 0,            4, 0, 0,            1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0 | CTRL_START);
    }

    f2u_t a, y, x;
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            STREAM_POP_0(a.u);
            STREAM_POP_1(y.u);
            sum += a.f * y.f;
        }
        x.f = mvt_x2[i] + sum;
        STREAM_PUSH_0(x.u);
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_IN1 | STATUS_DONE_OUT0);
}

static int mvt_se_pw(void)
{
    int r = mvt_se_pass1_pw();   if (r) return 1;
    r     = mvt_se_pass2_pw();   if (r) return 2;
    return 0;
}

/* ---------------------------------------------------------------------------
 * SE-push-SINGLE variants — mvt's Write variant (single read stream + push).
 *
 * in0=A streamed, out0=x pushed, y1[j]/y2[j] via plain load (in1 disabled).
 * This is the WRITE step of mvt's cumulative decomposition: it adds the
 * output-push stream on top of the single-stream Read while the broadcast
 * vector y still stays on the core's lw. The second read stream (in1=y with
 * vector-reuse) is added on top of this in the Dual variant (mvt_se_pw).
 *
 * (Originally a single-stream decomposition probe, 2026-06-12; promoted to the
 * Write variant 2026-07-18 when mvt's Read was made single-stream.)
 * --------------------------------------------------------------------------- */
static int mvt_se_pass1_pw_single(void)
{
    cfg_in0((uint32_t)mvt_A, 2,
            MVT_N, MVT_N, 0,        4, MVT_N * 4, 0,    1, 1, MAX_DIM);
    cfg_out0((uint32_t)mvt_x1, 1,
             MVT_N, 0, 0,            4, 0, 0,            1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    f2u_t a, x;
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            STREAM_POP_0(a.u);
            sum += a.f * mvt_y1[j];
        }
        x.f = mvt_x1[i] + sum;
        STREAM_PUSH_0(x.u);
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

static int mvt_se_pass2_pw_single(void)
{
    cfg_in0((uint32_t)mvt_A, 2,
            MVT_N, MVT_N, 0,        MVT_N * 4, 4, 0,    1, 1, MAX_DIM);
    cfg_out0((uint32_t)mvt_x2, 1,
             MVT_N, 0, 0,            4, 0, 0,            1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    f2u_t a, x;
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            STREAM_POP_0(a.u);
            sum += a.f * mvt_y2[j];
        }
        x.f = mvt_x2[i] + sum;
        STREAM_PUSH_0(x.u);
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

static int mvt_se_pw_single(void)
{
    int r = mvt_se_pass1_pw_single();   if (r) return 1;
    r     = mvt_se_pass2_pw_single();   if (r) return 2;
    return 0;
}

static void do_mvt(void)
{
    uint32_t c0, c1, i0, i1;
    (void)c0; (void)c1; (void)i0; (void)i1;
#if BENCH_DO_BL
    mvt_init();
    c0 = bench_cycle(); i0 = bench_instret();
    mvt_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x6D710001u, c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    for (int i = 0; i < MVT_N; i++) { mvt_x1_snap[i] = mvt_x1[i]; mvt_x2_snap[i] = mvt_x2[i]; }
#endif
#ifdef STRIDE_INSYS
    stride_insys_once();   /* trace buffer complete at the baseline END marker */
#endif
#endif
#if BENCH_DO_SE
    mvt_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = mvt_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x6D710002u | (err << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(mvt_x1, mvt_x1_snap, MVT_N, 0x9D710002u);
    verify_floats(mvt_x2, mvt_x2_snap, MVT_N, 0x9D710012u);
#endif
#endif
#if BENCH_DO_PW
    mvt_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pw = mvt_se_pw_single();   /* Write: single read stream (in0=A) + output push */
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x6D710003u | (err_pw << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(mvt_x1, mvt_x1_snap, MVT_N, 0x9D710003u);
    verify_floats(mvt_x2, mvt_x2_snap, MVT_N, 0x9D710013u);
#endif
#endif
#if BENCH_DO_PWS
    mvt_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pws = mvt_se_pw();   /* Dual: second read stream (in1=y, vector-reuse) + push */
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x6D710004u | (err_pws << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(mvt_x1, mvt_x1_snap, MVT_N, 0x9D710004u);
    verify_floats(mvt_x2, mvt_x2_snap, MVT_N, 0x9D710014u);
#endif
#endif
}
#endif /* BENCH_MVT */

/* ══════════════════════════════════════════════════════════════════════ *
 *  KERNEL: atax  (PolyBench MINI: M=38, N=42)                            *
 *  pass 1: tmp[i] = Σ_j A[i][j] * x[j]                                   *
 *  pass 2: y[j]   = Σ_i A[i][j] * tmp[i]                                 *
 * ══════════════════════════════════════════════════════════════════════ */
#ifdef BENCH_ATAX
/* atax A matrix is M×N floats, tmp is M, x/y are N each.
 * MEDIUM (M=390, N=410) requires ~629 KB which exceeds the 512 KB L2. */
#if defined(DATASET_MEDIUM)
#define ATAX_M    390
#define ATAX_N    410
#elif defined(DATASET_SMALL)
#define ATAX_M    116
#define ATAX_N    124
#else  /* MINI */
#define ATAX_M    38
#define ATAX_N    42
#endif

/* ATAX_M=38, ATAX_N=42 — neither is a multiple of 4. Originally the SE
 * write FSM was hard-locked to 4-word bursts and dangling words sat in
 * the backend forever; we worked around it by padding to M_PAD=40,
 * N_PAD=44 with dummy pushes. After the 2026-05-22 partial-burst-flush
 * fix in se_axi_backend.sv (eng_done_i triggers a short burst with
 * AWLEN<=1 and WSTRB-masked last beat), bound[0]=M and bound[0]=N work
 * directly. 16B alignment of the buffer base is still required. */
static float atax_A  [ATAX_M * ATAX_N];
static float atax_x  [ATAX_N];
static float atax_y  [ATAX_N] __attribute__((aligned(16)));
static float atax_tmp[ATAX_M] __attribute__((aligned(16)));

#if defined(BENCH_VARIANT_ALL)
static float atax_y_snap[ATAX_N];
/* tmp snapshot used to isolate pass-1 vs pass-2 bugs in dual variant. */
static float atax_tmp_snap[ATAX_M];
#endif

#define ATAX_A_(i,j) atax_A[(i) * ATAX_N + (j)]

static void atax_init(void)
{
    for (int i = 0; i < ATAX_M; i++) {
        atax_tmp[i] = 0.0f;
        for (int j = 0; j < ATAX_N; j++)
            ATAX_A_(i,j) = ((float)(i * j + 1)) / (float)ATAX_M;
    }
    for (int j = 0; j < ATAX_N; j++) {
        atax_x[j] = ((float)j + 2.0f) / (float)ATAX_N;
        atax_y[j] = 0.0f;
    }
}

static void atax_baseline(void)
{
    STRIDE_MARK_KERNEL_START();
    for (int i = 0; i < ATAX_M; i++)
        for (int j = 0; j < ATAX_N; j++)
            atax_tmp[i] += ATAX_A_(i,j) * atax_x[j];
    STRIDE_MARK_PASS_BOUNDARY();
    for (int j = 0; j < ATAX_N; j++)
        for (int i = 0; i < ATAX_M; i++)
            atax_y[j] += ATAX_A_(i,j) * atax_tmp[i];
    STRIDE_MARK_KERNEL_END();
}

/* Pass 1: SE pulls A; x loaded regularly. */
static int atax_se_pass1(void)
{
    cfg_in0((uint32_t)atax_A, 2,
            ATAX_N, ATAX_M, 0,    4, ATAX_N * 4, 0,    1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    f2u_t a;
    for (int i = 0; i < ATAX_M; i++) {
        float sum = 0.0f;
        for (int j = 0; j < ATAX_N; j++) {
            STREAM_POP_0(a.u);
            sum += a.f * atax_x[j];
        }
        atax_tmp[i] = sum;
    }
    return wait_done(STATUS_DONE_IN0);
}

/* Pass 2: SE pulls A column-major; tmp loaded regularly. */
static int atax_se_pass2(void)
{
    cfg_in0((uint32_t)atax_A, 2,
            ATAX_M, ATAX_N, 0,    ATAX_N * 4, 4, 0,    1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    f2u_t a;
    for (int j = 0; j < ATAX_N; j++) {
        float sum = 0.0f;
        for (int i = 0; i < ATAX_M; i++) {
            STREAM_POP_0(a.u);
            sum += a.f * atax_tmp[i];
        }
        atax_y[j] += sum;
    }
    return wait_done(STATUS_DONE_IN0);
}

static int atax_se(void)
{
    int r = atax_se_pass1();    if (r) return 1;
    r     = atax_se_pass2();    if (r) return 2;
    return 0;
}

/* Pass1 SE-read+write: in0=A row-major, out0=atax_tmp (38 elements = 9 full
 * bursts + 1 partial 2-word burst, flushed by eng_done_i in backend). */
static int atax_se_pass1_pw(void)
{
    cfg_in0((uint32_t)atax_A, 2,
            ATAX_N, ATAX_M, 0,    4, ATAX_N * 4, 0,    1, 1, MAX_DIM);
    cfg_out0((uint32_t)atax_tmp, 1,
             ATAX_M, 0, 0,        4, 0, 0,             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    f2u_t a, t;
    for (int i = 0; i < ATAX_M; i++) {
        float sum = 0.0f;
        for (int j = 0; j < ATAX_N; j++) {
            STREAM_POP_0(a.u);
            sum += a.f * atax_x[j];
        }
        t.f = sum;
        STREAM_PUSH_0(t.u);
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

/* Pass2 SE-read+write: same accumulate semantics as baseline (y[j] += ...).
 * Reads atax_y[j] via load BEFORE pushing the updated value — push for j-1
 * doesn't conflict with read of j. 42 elements = 10 full bursts + 1 partial
 * 2-word burst, flushed by eng_done_i in backend. */
static int atax_se_pass2_pw(void)
{
    cfg_in0((uint32_t)atax_A, 2,
            ATAX_M, ATAX_N, 0,    ATAX_N * 4, 4, 0,    1, 1, MAX_DIM);
    cfg_out0((uint32_t)atax_y, 1,
             ATAX_N, 0, 0,        4, 0, 0,             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    f2u_t a, y;
    for (int j = 0; j < ATAX_N; j++) {
        float sum = 0.0f;
        for (int i = 0; i < ATAX_M; i++) {
            STREAM_POP_0(a.u);
            sum += a.f * atax_tmp[i];
        }
        y.f = atax_y[j] + sum;
        STREAM_PUSH_0(y.u);
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

static int atax_se_pw(void)
{
    int r = atax_se_pass1_pw();   if (r) return 1;
    r     = atax_se_pass2_pw();   if (r) return 2;
    return 0;
}

/* ---------------------------------------------------------------------------
 * SE-push-DUAL variants (probe, 2026-06-12).
 *
 * P1: adds in1 for x. x is length N, broadcast over outer i.
 *     in0(A) bounds (N, M, 0) strides (4, N*4, 0) — sequential row-major
 *     in1(x) bounds (N, M, 0) strides (4, 0, 0)   — reused over middle i
 *
 * P2: adds in1 for tmp. tmp is length M, broadcast over outer j.
 *     in0(A) bounds (M, N, 0) strides (N*4, 4, 0) — column-major (transpose)
 *     in1(tmp) bounds (M, N, 0) strides (4, 0, 0) — reused over middle j
 *
 * P2's in1 fetches mm_tmp which P1 wrote via out0; pass1's wait_done(OUT0)
 * ensures all tmp pushes are in L2 before pass2 reads them. Same RAW barrier
 * as the existing SE-push variant.
 *
 * Expected: lifts atax from 1.51/1.63× into the 1.75–2.05× band.
 * --------------------------------------------------------------------------- */
static int atax_se_pass1_pw_dual(void)
{
#ifdef STRIDE_CLOSED_LOOP
    /* Use the inferred L2 table if present (valid magic); otherwise fall
     * back to the hand-written descriptors below. This keeps ONE binary
     * usable for both Phase-1 tracing (no table -> hand path -> the BL run
     * still traces with this binary's array addresses) and Phase-2 verify
     * (table present -> inferred descriptors), so the addresses agree. */
    if (!stride_program_pass(0))
#endif
    {
    cfg_in0((uint32_t)atax_A, 2,
            ATAX_N, ATAX_M, 0,    4, ATAX_N * 4, 0,    1, 1, MAX_DIM);
    /* in1 broadcasts atax_x: bound[1]=M with reuse_dim=1 captures the
     * length-N vector once and replays it M times. The natural bound
     * matches the C model's analytical prediction. */
    cfg_in1((uint32_t)atax_x, 2,
            ATAX_N, ATAX_M, 0,    4, 0, 0,             1, 1, 1);
    cfg_out0((uint32_t)atax_tmp, 1,
             ATAX_M, 0, 0,        4, 0, 0,             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0 | CTRL_START);
    }

    f2u_t a, x, t;
    for (int i = 0; i < ATAX_M; i++) {
        float sum = 0.0f;
        for (int j = 0; j < ATAX_N; j++) {
            STREAM_POP_0(a.u);
            STREAM_POP_1(x.u);
            sum += a.f * x.f;
        }
        t.f = sum;
        STREAM_PUSH_0(t.u);
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_IN1 | STATUS_DONE_OUT0);
}

static int atax_se_pass2_pw_dual(void)
{
#ifdef STRIDE_CLOSED_LOOP
    if (!stride_program_pass(1))   /* table absent/invalid -> hand-coded */
#endif
    {
    cfg_in0((uint32_t)atax_A, 2,
            ATAX_M, ATAX_N, 0,    ATAX_N * 4, 4, 0,    1, 1, MAX_DIM);
    cfg_in1((uint32_t)atax_tmp, 2,
            ATAX_M, ATAX_N, 0,    4, 0, 0,             1, 1, 1);
    cfg_out0((uint32_t)atax_y, 1,
             ATAX_N, 0, 0,        4, 0, 0,             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0 | CTRL_START);
    }

    f2u_t a, t, y;
    for (int j = 0; j < ATAX_N; j++) {
        float sum = 0.0f;
        for (int i = 0; i < ATAX_M; i++) {
            STREAM_POP_0(a.u);
            STREAM_POP_1(t.u);
            sum += a.f * t.f;
        }
        y.f = atax_y[j] + sum;
        STREAM_PUSH_0(y.u);
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_IN1 | STATUS_DONE_OUT0);
}

static int atax_se_pw_dual(void)
{
    int r = atax_se_pass1_pw_dual();   if (r) return 1;
    r     = atax_se_pass2_pw_dual();   if (r) return 2;
    return 0;
}

/* ---------------------------------------------------------------------------
 * DIAGNOSTIC: in1-only broadcast test (2026-06-12).
 *
 * Isolates in1 from in0 and out0. Configures in1 with the atax-pass-1 dual
 * descriptor (broadcast x[0..N-1] across M outer iters), pops M*N values via
 * STREAM_POP_1, and compares each popped value to the expected atax_x[j] via
 * a plain ld.
 *
 * Records two values to a single bench slot:
 *   - cycles field   = total mismatch count
 *   - instrs field   = first mismatch encoded as (i << 16) | j
 *                       (0xFFFFFFFF if no mismatch)
 *
 * If this diagnostic FAILS at the same bounds as the dual variant, the bug
 * is in1 alone (descriptor / FSM / FIFO). If it PASSES, the bug is induced
 * by concurrency with in0 and/or out0.
 *
 * Uses the rectangular (N, M) bound at MINI to reproduce the original
 * bug and the square (N, N) bound at SMALL to check the buffer-related
 * failure. Wait condition skips STATUS_DONE_IN1 for the square case where
 * the engine queues more iterations than CPU consumes.
 * --------------------------------------------------------------------------- */
static void atax_in1_only_diag(uint32_t *errors_out, uint32_t *first_bad_out)
{
    /* Use the same descriptor pattern as the dual variant. */
    cfg_in1((uint32_t)atax_x, 2,
            ATAX_N, ATAX_N, 0,    4, 0, 0,             1, 1, 1);
    se_wr(SE_CTRL, CTRL_CFG_IN1);
    se_wr(SE_CTRL, CTRL_CFG_IN1 | CTRL_START);

    uint32_t errors = 0;
    uint32_t first_bad = 0xFFFFFFFFu;
    f2u_t x_pop, x_exp;

    for (int i = 0; i < ATAX_M; i++) {
        for (int j = 0; j < ATAX_N; j++) {
            STREAM_POP_1(x_pop.u);
            x_exp.f = atax_x[j];
            if (x_pop.u != x_exp.u) {
                if (first_bad == 0xFFFFFFFFu) {
                    first_bad = ((uint32_t)i << 16) | (uint32_t)j;
                }
                errors++;
            }
        }
    }

    /* Don't wait on STATUS_DONE_IN1 — square config queues excess iters. */
    *errors_out = errors;
    *first_bad_out = first_bad;
}

static void do_atax(void)
{
    uint32_t c0, c1, i0, i1;
    (void)c0; (void)c1; (void)i0; (void)i1;
#if BENCH_DO_BL
    atax_init();
    c0 = bench_cycle(); i0 = bench_instret();
    atax_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xA1A50001u, c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    /* Snapshot BOTH tmp (after pass 1) and y (after pass 2) so the dual
     * variant's verify can isolate pass-1 bugs from pass-2 bugs. tmp verify
     * labels are bench XOR 0xD0000000; y verify labels are XOR 0xF0000000. */
    for (int i = 0; i < ATAX_M; i++) atax_tmp_snap[i] = atax_tmp[i];
    for (int i = 0; i < ATAX_N; i++) atax_y_snap[i]   = atax_y[i];
#endif
#ifdef STRIDE_INSYS
    stride_insys_once();   /* trace buffer complete at the baseline END marker */
#endif
#endif
#if BENCH_DO_SE
    atax_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = atax_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xA1A50002u | (err << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(atax_tmp, atax_tmp_snap, ATAX_M, 0x71A50002u);
    verify_floats(atax_y,   atax_y_snap,   ATAX_N, 0x51A50002u);
#endif
#endif
#if BENCH_DO_PW
    atax_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pw = atax_se_pw();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xA1A50003u | (err_pw << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(atax_tmp, atax_tmp_snap, ATAX_M, 0x71A50003u);
    verify_floats(atax_y,   atax_y_snap,   ATAX_N, 0x51A50003u);
#endif
#endif
#if BENCH_DO_PWS
    atax_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pws = atax_se_pw_dual();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xA1A50004u | (err_pws << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(atax_tmp, atax_tmp_snap, ATAX_M, 0x71A50004u);
    verify_floats(atax_y,   atax_y_snap,   ATAX_N, 0x51A50004u);

    /* DIAGNOSTIC (2026-06-12): in1-only test. Compares each STREAM_POP_1
     * value to plain-ld atax_x[j]. Isolates in1 from in0/out0.
     *   slot label 0xA1A50005: cycles = error_count, instrs = first_bad
     *                          (first_bad = (i<<16)|j; 0xFFFFFFFF if PASS) */
    atax_init();
    uint32_t diag_errs, diag_first_bad;
    atax_in1_only_diag(&diag_errs, &diag_first_bad);
    bench_record(0xA1A50005u, diag_errs, diag_first_bad);
#endif
#endif
}
#endif /* BENCH_ATAX */

/* ══════════════════════════════════════════════════════════════════════ *
 *  KERNEL: gemm  (PolyBench MINI: NI=20, NJ=25, NK=30)                   *
 *  C[i][j] = α · Σ_k A[i][k] * B[k][j]                                   *
 *  (no β·C term — matches the 3-stream descriptor table)                 *
 * ══════════════════════════════════════════════════════════════════════ */
#ifdef BENCH_GEMM
/* gemm: A is NI×NK, B is NK×NJ, C is NI×NJ.
 * MEDIUM (200/220/240) requires ~566 KB; exceeds the 512 KB L2. */
#if defined(DATASET_MEDIUM)
#define GE_NI    200
#define GE_NJ    220
#define GE_NK    240
#elif defined(DATASET_SMALL)
#define GE_NI    60
#define GE_NJ    70
#define GE_NK    80
#else  /* MINI */
#define GE_NI    20
#define GE_NJ    25
#define GE_NK    30
#endif
#define GE_ALPHA 1.5f

static float ge_A[GE_NI * GE_NK];
static float ge_B[GE_NK * GE_NJ];
/* ge_C 16-byte aligned for SE out0: write FSM emits AXI bursts of 4 words
 * (16 B); first-burst start address must be 16B-aligned (A3 assertion). */
static float ge_C[GE_NI * GE_NJ] __attribute__((aligned(16)));

#if defined(BENCH_VARIANT_ALL)
static float ge_C_snap[GE_NI * GE_NJ];
#endif

#define GE_A_(i,k) ge_A[(i) * GE_NK + (k)]
#define GE_B_(k,j) ge_B[(k) * GE_NJ + (j)]
#define GE_C_(i,j) ge_C[(i) * GE_NJ + (j)]

static void gemm_init(void)
{
    for (int i = 0; i < GE_NI; i++)
        for (int k = 0; k < GE_NK; k++)
            GE_A_(i,k) = ((float)(i * k + 1)) / (float)GE_NI;
    for (int k = 0; k < GE_NK; k++)
        for (int j = 0; j < GE_NJ; j++)
            GE_B_(k,j) = ((float)(k * j + 2)) / (float)GE_NJ;
    for (int i = 0; i < GE_NI; i++)
        for (int j = 0; j < GE_NJ; j++)
            GE_C_(i,j) = 0.0f;
}

static void gemm_baseline(void)
{
    STRIDE_MARK_KERNEL_START();
    for (int i = 0; i < GE_NI; i++)
        for (int j = 0; j < GE_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < GE_NK; k++)
                acc += GE_A_(i,k) * GE_B_(k,j);
            GE_C_(i,j) = GE_ALPHA * acc;
        }
    STRIDE_MARK_KERNEL_END();
}

/* SE pulls A as 3D stream (k inner, j middle, i outer with row-reuse via
 * stride[j]=0). B is loaded regularly. C is written via regular sw. */
static int gemm_se(void)
{
    cfg_in0((uint32_t)ge_A, 3,
            GE_NK, GE_NJ, GE_NI,        4, 0, GE_NK * 4,
            1, 1, 1);
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    f2u_t a;
    for (int i = 0; i < GE_NI; i++)
        for (int j = 0; j < GE_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < GE_NK; k++) {
                STREAM_POP_0(a.u);
                acc += a.f * GE_B_(k,j);
            }
            GE_C_(i,j) = GE_ALPHA * acc;
        }
    return wait_done(STATUS_DONE_IN0);
}

/* SE-read+write variant: same in0 stream as gemm_se, plus an out0 stream
 * that pushes one C[i][j] per inner-loop completion (NJ*NI = 500 pushes,
 * 125 AXI write bursts of 4 words each). The pop+push concurrent pattern
 * was the original Bug B; resolved as of 2026-05-22 (se_smoke Phase L). */
static int gemm_se_pw(void)
{
    cfg_in0((uint32_t)ge_A, 3,
            GE_NK, GE_NJ, GE_NI,        4, 0, GE_NK * 4,
            1, 1, 1);
    /* out0: 2D iteration over (j inner, i outer) writing C[i][j] row-major.
     *   bound=(NJ, NI), stride=(4, NJ*4) — j increments 4 bytes, i jumps to
     *   the next row of NJ floats. Total 500 elements = 125 bursts of 4. */
    cfg_out0((uint32_t)ge_C, 2,
             GE_NJ, GE_NI, 0,           4, GE_NJ * 4, 0,
             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    f2u_t a, c;
    for (int i = 0; i < GE_NI; i++)
        for (int j = 0; j < GE_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < GE_NK; k++) {
                STREAM_POP_0(a.u);
                acc += a.f * GE_B_(k,j);
            }
            c.f = GE_ALPHA * acc;
            STREAM_PUSH_0(c.u);
        }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

/* ---------------------------------------------------------------------------
 * SE-push-DUAL variant — ONE-SESSION rewrite (2026-06-12).
 *
 * History: per-outer-i sessions were a workaround for an earlier observation
 * of a 3D-in1 + stride[2]=0 + reuse_dim=MAX_DIM bug. That workaround hit
 * cfg_bad=1 on every iteration where (i * GE_NJ * 4) % 16 != 0 — the
 * out0 BASE alignment check (out0_base_addr[3:0] != 0) rejects the cfg,
 * start_o never pulses, and wait_done hangs forever.
 *
 * Rewrite: single session over the full C matrix.
 *   in0  3D, reuse_dim=1 (broadcast A[i][k] across the j axis) — identical
 *        to the descriptor used by the working gemm_se_pw single-stream var.
 *   in1  3D, reuse_dim=2 (reuse the full (k,j) plane of B across the i axis).
 *        Reuse buffer holds NK*NJ = up to 750 elements at MINI, well under
 *        MAX_REUSE_BUF_ELEMS=2048.
 *   out0 2D over (j inner, i outer) writing C row-major — identical to
 *        gemm_se_pw's out0 descriptor.
 *
 * The CPU keeps the same triple-loop pop/push pattern as the per-i version,
 * but the engine runs as one session so out0 BASE is just ge_C (already
 * 16B-aligned via attribute), and we exercise the real dual-stream
 * concurrent path the dissertation is about.
 * --------------------------------------------------------------------------- */
static int gemm_se_pw_dual(void)
{
#ifdef STRIDE_CLOSED_LOOP
    /* Program in0/in1/out0 from the STRIDE-inferred L2 table if present
     * (valid magic); otherwise fall through to the hand-written descriptors.
     * The compute loop is unchanged, so this tests that the inferred
     * (possibly min-dim-collapsed) descriptors drive the identical kernel,
     * while one binary stays usable for both the Phase-1 trace (no table)
     * and the Phase-2 verify (table present). */
    if (!stride_program_pass(0))
#endif
    {
    /* in0(A full): 3D (k inner, j middle, i outer) with j-axis reuse.
     * Same descriptor as gemm_se_pw, known good. */
    cfg_in0((uint32_t)ge_A, 3,
            GE_NK, GE_NJ, GE_NI,    4, 0, GE_NK * 4,
            1, 1, 1);
    /* in1(B full): 3D (k inner, j middle, i outer), reuse on outer-i axis.
     * stride[2]=0 means "no advance when i increments"; reuse_dim=2 tells
     * the AGU to skip fetches when only idx[2] changes — so the engine
     * fetches each (k,j) of B exactly once and replays from the reuse
     * buffer for the remaining (GE_NI-1) outer-i iterations.
     *
     * Requires the 2026-06-12 reuse_buffer.sv fix (linearized fill for
     * 2D-plane reuse). Before that fix, the buffer wrote reuse_buf[idx0]
     * only, leaving just the last j-column in the buffer; first wrong
     * element was ge_C[1][0] (456/500 mismatches at MINI).
     *
     * Capacity fallback: the (k,j) plane is GE_NK*GE_NJ floats. If it
     * exceeds the 2048-word reuse buffer (e.g. SMALL: 80*70=5600),
     * fall back to reuse_dim=MAX_DIM (always-fetch). Correct but slower:
     * loses the in1 cache benefit. */
#if (GE_NK * GE_NJ) <= 2048
    cfg_in1((uint32_t)ge_B, 3,
            GE_NK, GE_NJ, GE_NI,    GE_NJ * 4, 4, 0,
            1, 1, 2);
#else
    cfg_in1((uint32_t)ge_B, 3,
            GE_NK, GE_NJ, GE_NI,    GE_NJ * 4, 4, 0,
            1, 1, MAX_DIM);
#endif
    /* out0(C full): 2D (j inner, i outer) writing C row-major.
     * Same descriptor as gemm_se_pw, known good; ge_C is 16B-aligned. */
    cfg_out0((uint32_t)ge_C, 2,
             GE_NJ, GE_NI, 0,       4, GE_NJ * 4, 0,
             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0 | CTRL_START);
    }

    f2u_t a, b, c;
    for (int i = 0; i < GE_NI; i++) {
        for (int j = 0; j < GE_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < GE_NK; k++) {
                STREAM_POP_0(a.u);
                STREAM_POP_1(b.u);
                acc += a.f * b.f;
            }
            c.f = GE_ALPHA * acc;
            STREAM_PUSH_0(c.u);
        }
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_IN1 | STATUS_DONE_OUT0);
}

static void do_gemm(void)
{
    uint32_t c0, c1, i0, i1;
    /* Volatile sink defeats GCC dead-code-elim on the baseline: without
     * an observable read of ge_C, GCC drops the entire baseline loop
     * because ge_C is a static buffer never used elsewhere. The SE
     * version survives DCE only because STREAM_POP_0 is opaque. We read
     * the sink AFTER bench_record so it doesn't pollute the cycle count.
     */
    static volatile float _gemm_sink;
    (void)_gemm_sink; (void)c0; (void)c1; (void)i0; (void)i1;

#if BENCH_DO_BL
    gemm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    gemm_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xE6E10001u, c1 - c0, i1 - i0);
    _gemm_sink = GE_C_(GE_NI - 1, GE_NJ - 1);
#if defined(BENCH_VARIANT_ALL)
    for (int i = 0; i < GE_NI * GE_NJ; i++) ge_C_snap[i] = ge_C[i];
#endif
#ifdef STRIDE_INSYS
    stride_insys_once();   /* trace buffer complete at the baseline END marker */
#endif
#endif

#if BENCH_DO_SE
    gemm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = gemm_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xE6E10002u | (err << 28), c1 - c0, i1 - i0);
    _gemm_sink = GE_C_(GE_NI - 1, GE_NJ - 1);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(ge_C, ge_C_snap, GE_NI * GE_NJ, 0x16E10002u);
#endif
#endif

#if BENCH_DO_PW
    gemm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pw = gemm_se_pw();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xE6E10003u | (err_pw << 28), c1 - c0, i1 - i0);
    _gemm_sink = GE_C_(GE_NI - 1, GE_NJ - 1);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(ge_C, ge_C_snap, GE_NI * GE_NJ, 0x16E10003u);
#endif
#endif

#if BENCH_DO_PWS
    gemm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pws = gemm_se_pw_dual();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xE6E10004u | (err_pws << 28), c1 - c0, i1 - i0);
    _gemm_sink = GE_C_(GE_NI - 1, GE_NJ - 1);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(ge_C, ge_C_snap, GE_NI * GE_NJ, 0x16E10004u);
#endif
#endif
}
#endif /* BENCH_GEMM */

/* ══════════════════════════════════════════════════════════════════════ *
 *  KERNEL: 2mm  (PolyBench MINI: NI=16, NJ=18, NK=22, NL=24)             *
 *  pass 1: tmp[i][j] = α · Σ_k A[i][k] * B[k][j]                          *
 *  pass 2: D[i][j]   =       Σ_k tmp[i][k] * C[k][j]                      *
 * ══════════════════════════════════════════════════════════════════════ */
#ifdef BENCH_2MM
/* 2mm: A is NI×NK, B is NK×NJ, tmp is NI×NJ, C is NJ×NL, D is NI×NL.
 * MEDIUM (180/190/210/220) requires ~755 KB; exceeds the 512 KB L2. */
#if defined(DATASET_MEDIUM)
#define MM_NI    180
#define MM_NJ    190
#define MM_NK    210
#define MM_NL    220
#elif defined(DATASET_SMALL)
#define MM_NI    40
#define MM_NJ    50
#define MM_NK    70
#define MM_NL    80
#else  /* MINI */
#define MM_NI    16
#define MM_NJ    18
#define MM_NK    22
#define MM_NL    24
#endif
#define MM_ALPHA 1.5f

static float mm_A  [MM_NI * MM_NK];
static float mm_B  [MM_NK * MM_NJ];
/* mm_tmp and mm_D are SE out0 targets in the _pw variant — 16B aligned for
 * A3 burst alignment. NI*NJ=288, NI*NL=384, both divisible by 4. */
static float mm_tmp[MM_NI * MM_NJ] __attribute__((aligned(16)));
static float mm_C  [MM_NJ * MM_NL];
static float mm_D  [MM_NI * MM_NL] __attribute__((aligned(16)));

#if defined(BENCH_VARIANT_ALL)
static float mm_D_snap[MM_NI * MM_NL];
#endif

#define MM_A_(i,k)  mm_A  [(i) * MM_NK + (k)]
#define MM_B_(k,j)  mm_B  [(k) * MM_NJ + (j)]
#define MM_T_(i,j)  mm_tmp[(i) * MM_NJ + (j)]
#define MM_C_(k,l)  mm_C  [(k) * MM_NL + (l)]
#define MM_D_(i,l)  mm_D  [(i) * MM_NL + (l)]

static void mm_init(void)
{
    for (int i = 0; i < MM_NI; i++)
        for (int k = 0; k < MM_NK; k++)
            MM_A_(i,k) = ((float)(i * k + 1)) / (float)MM_NI;
    for (int k = 0; k < MM_NK; k++)
        for (int j = 0; j < MM_NJ; j++)
            MM_B_(k,j) = ((float)(k * j + 2)) / (float)MM_NJ;
    for (int j = 0; j < MM_NJ; j++)
        for (int l = 0; l < MM_NL; l++)
            MM_C_(j,l) = ((float)(j * l + 3)) / (float)MM_NL;
    for (int i = 0; i < MM_NI; i++) {
        for (int j = 0; j < MM_NJ; j++) MM_T_(i,j) = 0.0f;
        for (int l = 0; l < MM_NL; l++) MM_D_(i,l) = 0.0f;
    }
}

static void mm_baseline(void)
{
    STRIDE_MARK_KERNEL_START();
    for (int i = 0; i < MM_NI; i++)
        for (int j = 0; j < MM_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < MM_NK; k++)
                acc += MM_A_(i,k) * MM_B_(k,j);
            MM_T_(i,j) = MM_ALPHA * acc;
        }
    STRIDE_MARK_PASS_BOUNDARY();
    for (int i = 0; i < MM_NI; i++)
        for (int l = 0; l < MM_NL; l++) {
            float acc = 0.0f;
            for (int j = 0; j < MM_NJ; j++)
                acc += MM_T_(i,j) * MM_C_(j,l);
            MM_D_(i,l) = acc;
        }
    STRIDE_MARK_KERNEL_END();
}

static int mm_se_pass1(void)
{
    /* tmp[i][j] = α · Σ_k A[i][k] * B[k][j]. SE pulls A; B loaded regularly. */
    cfg_in0((uint32_t)mm_A, 3,
            MM_NK, MM_NJ, MM_NI,        4, 0, MM_NK * 4,
            1, 1, 1);
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    f2u_t a;
    for (int i = 0; i < MM_NI; i++)
        for (int j = 0; j < MM_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < MM_NK; k++) {
                STREAM_POP_0(a.u);
                acc += a.f * MM_B_(k,j);
            }
            MM_T_(i,j) = MM_ALPHA * acc;
        }
    return wait_done(STATUS_DONE_IN0);
}

static int mm_se_pass2(void)
{
    /* D[i][l] = Σ_j tmp[i][j] * C[j][l]. SE pulls tmp; C loaded regularly. */
    cfg_in0((uint32_t)mm_tmp, 3,
            MM_NJ, MM_NL, MM_NI,        4, 0, MM_NJ * 4,
            1, 1, 1);
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    f2u_t t;
    for (int i = 0; i < MM_NI; i++)
        for (int l = 0; l < MM_NL; l++) {
            float acc = 0.0f;
            for (int j = 0; j < MM_NJ; j++) {
                STREAM_POP_0(t.u);
                acc += t.f * MM_C_(j,l);
            }
            MM_D_(i,l) = acc;
        }
    return wait_done(STATUS_DONE_IN0);
}

static int mm_se(void)
{
    int r = mm_se_pass1();    if (r) return 1;
    r     = mm_se_pass2();    if (r) return 2;
    return 0;
}

/* Pass1 SE-read+write: in0=A (3D row-reuse), out0=tmp (288 elements, 72 bursts) */
static int mm_se_pass1_pw(void)
{
    cfg_in0((uint32_t)mm_A, 3,
            MM_NK, MM_NJ, MM_NI,        4, 0, MM_NK * 4,
            1, 1, 1);
    cfg_out0((uint32_t)mm_tmp, 2,
             MM_NJ, MM_NI, 0,            4, MM_NJ * 4, 0,
             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    f2u_t a, t;
    for (int i = 0; i < MM_NI; i++)
        for (int j = 0; j < MM_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < MM_NK; k++) {
                STREAM_POP_0(a.u);
                acc += a.f * MM_B_(k,j);
            }
            t.f = MM_ALPHA * acc;
            STREAM_PUSH_0(t.u);
        }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

/* Pass2 SE-read+write: in0=tmp (3D row-reuse), out0=D (384 elements, 96 bursts).
 * Pass1's wait_done(OUT0) ensures all tmp pushes have drained to L2 before
 * pass2's in0 reads tmp — clean RAW barrier. */
static int mm_se_pass2_pw(void)
{
    cfg_in0((uint32_t)mm_tmp, 3,
            MM_NJ, MM_NL, MM_NI,        4, 0, MM_NJ * 4,
            1, 1, 1);
    cfg_out0((uint32_t)mm_D, 2,
             MM_NL, MM_NI, 0,            4, MM_NL * 4, 0,
             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    f2u_t t, d;
    for (int i = 0; i < MM_NI; i++)
        for (int l = 0; l < MM_NL; l++) {
            float acc = 0.0f;
            for (int j = 0; j < MM_NJ; j++) {
                STREAM_POP_0(t.u);
                acc += t.f * MM_C_(j,l);
            }
            d.f = acc;
            STREAM_PUSH_0(d.u);
        }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

static int mm_se_pw(void)
{
    int r = mm_se_pass1_pw();    if (r) return 1;
    r     = mm_se_pass2_pw();    if (r) return 2;
    return 0;
}

/* ---------------------------------------------------------------------------
 * SE-push-DUAL variants — single-session form (2026-06-12).
 *
 * K1: in1=B reused over outer i (reuse_dim=2). Fill = NK*NJ unique values
 *     captured during i=0, replayed for the remaining NI-1 outer iterations.
 * K2: in1=C reused over outer i. Same shape: fill = NJ*NL, replay (NI-1)×.
 *
 * Both passes rely on the 2026-06-12 reuse_buffer.sv 2D-reuse fix (write_ptr_2d
 * linearization of the (inner,middle) plane). Earlier revisions used
 * reuse_dim=0 here as a workaround that forced full refetch every outer i —
 * correct results but no in1 cache benefit. Now that the buffer fills the
 * full plane and replays correctly, in1's AXI traffic drops by ~NI×.
 *
 * Fill sizes at MINI: K1 = 22*18 = 396; K2 = 18*24 = 432; both well under
 * MAX_REUSE_BUF_ELEMS = 2048.
 * --------------------------------------------------------------------------- */
static int mm_se_pass1_pw_dual(void)
{
#ifdef STRIDE_CLOSED_LOOP
    /* Use the inferred L2 table if present (valid magic); otherwise fall
     * back to the hand-written descriptors below. This keeps ONE binary
     * usable for both Phase-1 tracing (no table -> hand path -> the BL run
     * still traces with this binary's array addresses) and Phase-2 verify
     * (table present -> inferred descriptors), so the addresses agree. */
    if (!stride_program_pass(0))
#endif
    {
    cfg_in0((uint32_t)mm_A, 3,
            MM_NK, MM_NJ, MM_NI,        4, 0, MM_NK * 4,
            1, 1, 1);
    /* K1 plane = MM_NK*MM_NJ; falls back to MAX_DIM if it exceeds 2048. */
#if (MM_NK * MM_NJ) <= 2048
    cfg_in1((uint32_t)mm_B, 3,
            MM_NK, MM_NJ, MM_NI,        MM_NJ * 4, 4, 0,
            1, 1, 2);
#else
    cfg_in1((uint32_t)mm_B, 3,
            MM_NK, MM_NJ, MM_NI,        MM_NJ * 4, 4, 0,
            1, 1, MAX_DIM);
#endif
    cfg_out0((uint32_t)mm_tmp, 2,
             MM_NJ, MM_NI, 0,            4, MM_NJ * 4, 0,
             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0 | CTRL_START);
    }

    f2u_t a, b, t;
    for (int i = 0; i < MM_NI; i++)
        for (int j = 0; j < MM_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < MM_NK; k++) {
                STREAM_POP_0(a.u);
                STREAM_POP_1(b.u);
                acc += a.f * b.f;
            }
            t.f = MM_ALPHA * acc;
            STREAM_PUSH_0(t.u);
        }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_IN1 | STATUS_DONE_OUT0);
}

static int mm_se_pass2_pw_dual(void)
{
#ifdef STRIDE_CLOSED_LOOP
    if (!stride_program_pass(1))   /* table absent/invalid -> hand-coded */
#endif
    {
    cfg_in0((uint32_t)mm_tmp, 3,
            MM_NJ, MM_NL, MM_NI,        4, 0, MM_NJ * 4,
            1, 1, 1);
    /* K2 plane = MM_NJ*MM_NL; falls back to MAX_DIM if it exceeds 2048. */
#if (MM_NJ * MM_NL) <= 2048
    cfg_in1((uint32_t)mm_C, 3,
            MM_NJ, MM_NL, MM_NI,        MM_NL * 4, 4, 0,
            1, 1, 2);
#else
    cfg_in1((uint32_t)mm_C, 3,
            MM_NJ, MM_NL, MM_NI,        MM_NL * 4, 4, 0,
            1, 1, MAX_DIM);
#endif
    cfg_out0((uint32_t)mm_D, 2,
             MM_NL, MM_NI, 0,            4, MM_NL * 4, 0,
             1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0 | CTRL_START);
    }

    f2u_t t, c, d;
    for (int i = 0; i < MM_NI; i++)
        for (int l = 0; l < MM_NL; l++) {
            float acc = 0.0f;
            for (int j = 0; j < MM_NJ; j++) {
                STREAM_POP_0(t.u);
                STREAM_POP_1(c.u);
                acc += t.f * c.f;
            }
            d.f = acc;
            STREAM_PUSH_0(d.u);
        }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_IN1 | STATUS_DONE_OUT0);
}

static int mm_se_pw_dual(void)
{
    int r = mm_se_pass1_pw_dual();    if (r) return 1;
    r     = mm_se_pass2_pw_dual();    if (r) return 2;
    return 0;
}

static void do_2mm(void)
{
    uint32_t c0, c1, i0, i1;
    (void)c0; (void)c1; (void)i0; (void)i1;
    /* Volatile sink defeats GCC DCE on mm_baseline's K2 pass. mm_D is
     * otherwise unobserved when mm_se_pw is not compiled in (variant-
     * gated builds), and -O1 then eliminates the entire K2 loop. The
     * sink reads mm_D's last element AFTER bench_record so it does not
     * pollute the cycle count; same pattern as _gemm_sink. */
    static volatile float _mm_sink;
    (void)_mm_sink;
#if BENCH_DO_BL
    mm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    mm_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x2EEE0001u, c1 - c0, i1 - i0);
    _mm_sink = MM_D_(MM_NI - 1, MM_NL - 1);
#if defined(BENCH_VARIANT_ALL)
    for (int i = 0; i < MM_NI * MM_NL; i++) mm_D_snap[i] = mm_D[i];
#endif
#ifdef STRIDE_INSYS
    stride_insys_once();   /* trace buffer complete at the baseline END marker */
#endif
#endif
#if BENCH_DO_SE
    mm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = mm_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x2EEE0002u | (err << 28), c1 - c0, i1 - i0);
    _mm_sink = MM_D_(MM_NI - 1, MM_NL - 1);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(mm_D, mm_D_snap, MM_NI * MM_NL, 0xDEEE0002u);
#endif
#endif
#if BENCH_DO_PW
    mm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pw = mm_se_pw();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x2EEE0003u | (err_pw << 28), c1 - c0, i1 - i0);
    _mm_sink = MM_D_(MM_NI - 1, MM_NL - 1);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(mm_D, mm_D_snap, MM_NI * MM_NL, 0xDEEE0003u);
#endif
#endif
#if BENCH_DO_PWS
    mm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pws = mm_se_pw_dual();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x2EEE0004u | (err_pws << 28), c1 - c0, i1 - i0);
    _mm_sink = MM_D_(MM_NI - 1, MM_NL - 1);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(mm_D, mm_D_snap, MM_NI * MM_NL, 0xDEEE0004u);
#endif
#endif
}
#endif /* BENCH_2MM */

/* ══════════════════════════════════════════════════════════════════════ *
 *  KERNEL: jacobi-2d  (PolyBench MINI: N=30, T=20)                       *
 *  5-point stencil: B[i][j] = (A[i-1][j]+A[i+1][j]+A[i][j-1]+A[i][j+1]   *
 *                              +A[i][j]) / 5                              *
 *  SE: 2-D sliding window k_rows=3, bound[0]=N → kernel pops 3 rows ×    *
 *      N elements per output ROW (i index), then computes N-2 cells.      *
 * ══════════════════════════════════════════════════════════════════════ */
#ifdef BENCH_JAC2D
/* jac2d: grid is N×N; two grids (A, B) padded to NPAD column stride.
 * MEDIUM (N=250, T=100) requires ~492 KB with NPAD=252 padding; just fits
 * within 512 KB L2 but leaves little room for code/heap. */
#if defined(DATASET_MEDIUM)
#define J2_N      250
#define J2_T      100
#elif defined(DATASET_SMALL)
#define J2_N      90
#define J2_T      40
#else  /* MINI */
#define J2_N      30
#define J2_T      20
#endif
/* J2_NPAD = 32 = smallest multiple of 4 ≥ J2_N. Row stride must be a
 * multiple of 16 bytes for the SE write FSM (4-word burst = 16B; A3
 * asserts first-burst addr is 16B aligned, AND subsequent bursts within
 * the same stream inherit the +16B step). With raw J2_N=30, row stride
 * = 120 mod 16 = 8 — odd rows would land at offsets 4 mod 16.
 * NPAD=32 → row stride = 128 = 0 mod 16. Inner cells [1..28] start at
 * dst[i][1], so the storage is also shifted +3 floats so &dst[1][1] is
 * 16B aligned. Logical N=30 unchanged. */
#define J2_NPAD   (((J2_N) + 3) & ~3)  /* J2_N rounded up to next multiple of 4 */

static float j2_A_storage[J2_N * J2_NPAD + 3] __attribute__((aligned(16)));
static float j2_B_storage[J2_N * J2_NPAD + 3] __attribute__((aligned(16)));
#define j2_A (&j2_A_storage[3])
#define j2_B (&j2_B_storage[3])

#if defined(BENCH_VARIANT_ALL)
static float j2_A_snap[J2_N * J2_NPAD];
#endif

#define J2_A_(i,j) j2_A[(i) * J2_NPAD + (j)]
#define J2_B_(i,j) j2_B[(i) * J2_NPAD + (j)]

static void j2_init(void)
{
    for (int i = 0; i < J2_N; i++)
        for (int j = 0; j < J2_N; j++) {
            J2_A_(i,j) = ((float)(i * J2_N + j + 1));
            J2_B_(i,j) = 0.0f;
        }
}

static void j2_baseline(void)
{
    const float fifth = 1.0f / 5.0f;
    for (int t = 0; t < J2_T; t++) {
        for (int i = 1; i < J2_N - 1; i++)
            for (int j = 1; j < J2_N - 1; j++)
                J2_B_(i,j) = (J2_A_(i-1,j) + J2_A_(i+1,j)
                            + J2_A_(i,j-1) + J2_A_(i,j+1)
                            + J2_A_(i,j)) * fifth;
        for (int i = 1; i < J2_N - 1; i++)
            for (int j = 1; j < J2_N - 1; j++)
                J2_A_(i,j) = (J2_B_(i-1,j) + J2_B_(i+1,j)
                            + J2_B_(i,j-1) + J2_B_(i,j+1)
                            + J2_B_(i,j)) * fifth;
    }
}

/* One pass: src → dst, 5-point stencil over interior cells.
 *
 * The SE descriptor (dim, bounds, strides, k_rows/k_cols, reuse_dim) is
 * identical for every pass — only base_addr alternates between A and B.
 * After the first j2_se_full_pass primes the descriptor, subsequent
 * passes call j2_se_fast_pass which only rewrites base_addr and re-issues
 * CTRL_START. The reuse_buffer counters reset on start (rtl/read/
 * reuse_buffer.sv:200-208) and the FSM re-enters ACTIVE from DONE
 * (rtl/read/read_stream_fsm.sv:53), so a 2-write re-arm replaces the
 * ~8-write full reconfigure.
 */
/* Register-shift sliding-window stencil: holds the 3x3 stencil neighbourhood
 * in 7 FP registers (a10 = west; a01/a11/a21 = mid col north/center/south;
 * a02/a12/a22 = right col north/east/south). Per inner step: pop 3 new
 * values for the right column, compute the stencil, slide mid→left and
 * right→mid (4 register-to-register moves; the 2 unused corners of the
 * left column are discarded by the prime pop and never re-derived).
 *
 * The prior `buf[3][J2_N]` array forced a stack spill to L2 on every
 * stencil read (no L1 D-cache on RI5CY), accounting for the +156,800
 * cluster-port reads observed in the AXI trace. This version touches
 * no memory between pops and the final dst write — the trace residual
 * goes to zero and jac2d SE flips positive vs BL.
 *
 * Pop sequence per outer row (matches SE k_rows=3 column-major delivery):
 *   columns 0..N-1 emitted as 3 elements each (top, mid, bot rows),
 *   total 3*N = 90 pops per outer step. Same as before. */
static inline void j2_stencil_compute(const float *src_unused, float *dst,
                                      float buf_unused[3][J2_N])
{
    (void)src_unused;
    (void)buf_unused;
    const float fifth = 1.0f / 5.0f;
    f2u_t v;

    for (int i = 1; i < J2_N - 1; i++) {
        float a10;                          /* west — middle row of left col */
        float a01, a11, a21;                /* mid col: north, center, south */
        float a02, a12, a22;                /* right col: upper-east, east, lower-east */

        /* Prime col 0: pop 3, keep only middle row (becomes west for j=1). */
        STREAM_POP_0(v.u);                  /* A[i-1][0]  discard */
        STREAM_POP_0(v.u); a10 = v.f;       /* A[i  ][0]  → west */
        STREAM_POP_0(v.u);                  /* A[i+1][0]  discard */

        /* Prime col 1: pop 3, becomes mid column for j=1. */
        STREAM_POP_0(v.u); a01 = v.f;       /* A[i-1][1] */
        STREAM_POP_0(v.u); a11 = v.f;       /* A[i  ][1] */
        STREAM_POP_0(v.u); a21 = v.f;       /* A[i+1][1] */

        for (int j = 1; j < J2_N - 1; j++) {
            /* Pop col j+1: right column for this stencil. */
            STREAM_POP_0(v.u); a02 = v.f;
            STREAM_POP_0(v.u); a12 = v.f;
            STREAM_POP_0(v.u); a22 = v.f;

            /* 5-point stencil: north + south + west + east + center. */
            dst[i * J2_NPAD + j] = (a01 + a21 + a10 + a12 + a11) * fifth;

            /* Slide: new west = old center; new mid col = old right col. */
            a10 = a11;
            a01 = a02;
            a11 = a12;
            a21 = a22;
        }
    }
}

static int j2_se_full_pass(const float *src, float *dst)
{
    static float buf[3][J2_N];
    cfg_in0((uint32_t)src, 2, J2_N, J2_N - 2, 0,
                              4, J2_NPAD * 4, 0,
                              3, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);
    j2_stencil_compute(src, dst, buf);
    return wait_done(STATUS_DONE_IN0);
}

/* Soft restart: only base_addr changes between passes. ~6 fewer MMIO
 * writes per re-arm (40 re-arms × ~6 writes ≈ 240 instructions saved). */
static int j2_se_fast_pass(const float *src, float *dst)
{
    static float buf[3][J2_N];
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)src);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);
    j2_stencil_compute(src, dst, buf);
    return wait_done(STATUS_DONE_IN0);
}

static int j2_se(void)
{
    /* Prime the descriptor and run the first pass the long way. */
    if (j2_se_full_pass(j2_A, j2_B)) return 1;
    if (j2_se_fast_pass(j2_B, j2_A)) return 2;
    /* Subsequent T-1 timesteps reuse the descriptor — only base_addr
     * gets rewritten between passes. */
    for (int t = 1; t < J2_T; t++) {
        if (j2_se_fast_pass(j2_A, j2_B)) return 1;
        if (j2_se_fast_pass(j2_B, j2_A)) return 2;
    }
    return 0;
}

/* SE-read+write: out0 streams dst[1..N-2][1..N-2] = 28×28 = 784 elements.
 * Row stride = J2_NPAD*4 = 128 (16B-multiple), base = &dst[1*NPAD+1] which
 * sits at 16B-aligned offset from j2_*_storage (12 + 132 = 144). */
static int j2_se_full_pass_pw(const float *src, float *dst)
{
    static float buf[3][J2_N];
    cfg_in0((uint32_t)src, 2, J2_N, J2_N - 2, 0,
                              4, J2_NPAD * 4, 0,
                              3, 1, MAX_DIM);
    cfg_out0((uint32_t)&dst[J2_NPAD + 1], 2,
                              J2_N - 2, J2_N - 2, 0,
                              4, J2_NPAD * 4, 0,
                              1, 1, MAX_DIM);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    const float fifth = 1.0f / 5.0f;
    f2u_t v, w;
    (void)buf;
    for (int i = 1; i < J2_N - 1; i++) {
        /* Register-shift sliding window; see j2_stencil_compute for the
         * detailed comment. SE-push variant pushes each stencil result
         * onto the out0 stream instead of storing to dst directly. */
        float a10;
        float a01, a11, a21;
        float a02, a12, a22;

        STREAM_POP_0(v.u);                  /* discard A[i-1][0] */
        STREAM_POP_0(v.u); a10 = v.f;       /* A[i][0] → west */
        STREAM_POP_0(v.u);                  /* discard A[i+1][0] */
        STREAM_POP_0(v.u); a01 = v.f;       /* A[i-1][1] */
        STREAM_POP_0(v.u); a11 = v.f;       /* A[i][1]   */
        STREAM_POP_0(v.u); a21 = v.f;       /* A[i+1][1] */

        for (int j = 1; j < J2_N - 1; j++) {
            STREAM_POP_0(v.u); a02 = v.f;
            STREAM_POP_0(v.u); a12 = v.f;
            STREAM_POP_0(v.u); a22 = v.f;

            w.f = (a01 + a21 + a10 + a12 + a11) * fifth;
            STREAM_PUSH_0(w.u);

            a10 = a11;
            a01 = a02; a11 = a12; a21 = a22;
        }
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

/* Soft re-arm: only rewrite the two base addresses, reuse all other descriptor
 * fields. Cuts per-pass MMIO overhead in ~half — even more important here
 * because jac2d's pain is precisely the re-arm cost. */
static int j2_se_fast_pass_pw(const float *src, float *dst)
{
    static float buf[3][J2_N];
    se_wr(SE_IN0_BASE_ADDR,  (uint32_t)src);
    se_wr(SE_OUT0_BASE_ADDR, (uint32_t)&dst[J2_NPAD + 1]);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    const float fifth = 1.0f / 5.0f;
    f2u_t v, w;
    (void)buf;
    for (int i = 1; i < J2_N - 1; i++) {
        /* Register-shift sliding window; see j2_stencil_compute. */
        float a10;
        float a01, a11, a21;
        float a02, a12, a22;

        STREAM_POP_0(v.u);
        STREAM_POP_0(v.u); a10 = v.f;
        STREAM_POP_0(v.u);
        STREAM_POP_0(v.u); a01 = v.f;
        STREAM_POP_0(v.u); a11 = v.f;
        STREAM_POP_0(v.u); a21 = v.f;

        for (int j = 1; j < J2_N - 1; j++) {
            STREAM_POP_0(v.u); a02 = v.f;
            STREAM_POP_0(v.u); a12 = v.f;
            STREAM_POP_0(v.u); a22 = v.f;

            w.f = (a01 + a21 + a10 + a12 + a11) * fifth;
            STREAM_PUSH_0(w.u);

            a10 = a11;
            a01 = a02; a11 = a12; a21 = a22;
        }
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_OUT0);
}

static int j2_se_pw(void)
{
    if (j2_se_full_pass_pw(j2_A, j2_B)) return 1;
    if (j2_se_fast_pass_pw(j2_B, j2_A)) return 2;
    for (int t = 1; t < J2_T; t++) {
        if (j2_se_fast_pass_pw(j2_A, j2_B)) return 1;
        if (j2_se_fast_pass_pw(j2_B, j2_A)) return 2;
    }
    return 0;
}

static void do_jac2d(void)
{
    uint32_t c0, c1, i0, i1;
    (void)c0; (void)c1; (void)i0; (void)i1;
#if BENCH_DO_BL
    j2_init();
    c0 = bench_cycle(); i0 = bench_instret();
    j2_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1AC20001u, c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    for (int i = 0; i < J2_N * J2_NPAD; i++) j2_A_snap[i] = j2_A[i];
#endif
#endif
#if BENCH_DO_SE
    j2_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = j2_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1AC20002u | (err << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(j2_A, j2_A_snap, J2_N * J2_NPAD, 0xEAC20002u);
#endif
#endif
#if BENCH_DO_PW
    j2_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err_pw = j2_se_pw();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1AC20003u | (err_pw << 28), c1 - c0, i1 - i0);
#if defined(BENCH_VARIANT_ALL)
    verify_floats(j2_A, j2_A_snap, J2_N * J2_NPAD, 0xEAC20003u);
#endif
#endif
}
#endif /* BENCH_JAC2D */

/* ══════════════════════════════════════════════════════════════════════ *
 *  Main                                                                  *
 * ══════════════════════════════════════════════════════════════════════ */
int main(void)
{
    volatile uint32_t *exit_reg = (volatile uint32_t *)EXIT_ADDR;

    /* Enable the cluster icache. r_enable_icache resets to '0 in
     * hier_icache_ctrl_unit.sv, so without this write every instruction
     * fetch goes to L2 via AXI (~14 cyc/instr). Writing 0xFFFFFFFF to
     * the icache ctrl base enables all banks. */
    *(volatile uint32_t *)0x10201400UL = 0xFFFFFFFFUL;

    bench_init();
    bench_reset_counters();

#ifdef STRIDE_INSYS
    /* Defined-invalid trace-buffer header until the TB capture dumps it at
     * the kernel-END marker. Without this, running an INSYS binary without
     * the +STRIDE_INSYS plusarg would read X from uninitialised L2 and trip
     * RISCY's branch-X guard (cf. the invalid.hex lesson, 2026-07-12). With
     * it, the magic reads 0 -> STRIDE_ERR_TRACE -> hand fallback. */
    *(volatile uint32_t *)STRIDE_TRACE_BUF_ADDR = 0u;
#endif

#ifdef BENCH_MVT
    do_mvt();
#endif
#ifdef BENCH_JAC1D
    do_jac1d();
#endif
#ifdef BENCH_ATAX
    do_atax();
#endif
#ifdef BENCH_GEMM
    do_gemm();
#endif
#ifdef BENCH_2MM
    do_2mm();
#endif
#ifdef BENCH_JAC2D
    do_jac2d();
#endif

#ifdef STRIDE_CLOSED_LOOP
    /* STRIDE closed-loop signal: how many passes were programmed from the L2
     * table. 0 = no valid table (Phase-1 trace / hand fallback); >0 = the
     * inferred descriptors actually drove the engine (Phase-2 verify). */
    bench_record(0x57A1DE00u, stride_table_hits, 0);
#endif
#ifdef STRIDE_INSYS
    /* On-core inference cost + status: cyc = inference cycles (measured on
     * this core, outside every kernel bench window), ins = STRIDE_* status
     * (0 = OK; 0xFFFFFFFF = never ran). */
    bench_record(0x57A1DE01u, stride_infer_cycles, stride_infer_status);
#endif

    bench_finalize();
    *exit_reg = EXIT_PASS;
    return 0;
}

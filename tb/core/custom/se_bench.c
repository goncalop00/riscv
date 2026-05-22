/*
 * se_bench.c — PolyBench cycle/instruction benchmark on PULP cluster core 0.
 *
 * Compiles with `make -f Makefile.se_smoke APP=se_bench KERNEL=<n> sim_fast`
 * where <n> ∈ { jac1d, mvt, atax, gemm, 2mm, jac2d, all }.
 *
 * Per enabled kernel: runs the baseline (regular ld/sw) then the SE version
 * (stream.pop from in0[/in1] + regular sw for output) and records two
 * BENCH_RESULTS slots that tb_pulp.sv prints after exit.
 *
 * SE write streams are NOT used here — the kernel-driven pop+push concurrent
 * pattern hangs as of 2026-05-17. All output paths use regular `sw`.
 *
 * Sizes are PolyBench MINI per dissertation descriptor table.
 */

#include <stdint.h>
#include "bench.h"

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
#define SE_CTRL             (SE_BASE + 0x90)
#define SE_STATUS           (SE_BASE + 0x94)

#define STATUS_DONE_IN0     (1u << 0)
#define STATUS_DONE_IN1     (1u << 1)
#define CTRL_CFG_IN0        (1u << 1)
#define CTRL_CFG_IN1        (1u << 2)
#define CTRL_START          (1u << 0)
#define MAX_DIM             3

static inline void     se_wr(uint32_t addr, uint32_t val) { *(volatile uint32_t *)addr = val; }
static inline uint32_t se_rd(uint32_t addr)               { return *(volatile uint32_t *)addr; }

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

typedef union { uint32_t u; float f; } f2u_t;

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
#define J1_N      30  /* PolyBench-MINI */
#define J1_T      20  /* PolyBench-MINI */

static float j1_A[J1_N];
static float j1_B[J1_N];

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

static void do_jac1d(void)
{
    uint32_t c0, c1, i0, i1;
    j1_init();
    c0 = bench_cycle(); i0 = bench_instret();
    j1_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1A1C0001u, c1 - c0, i1 - i0);

    j1_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = j1_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1A1C0002u | (err << 28), c1 - c0, i1 - i0);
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
#define MVT_N     40

static float mvt_A [MVT_N * MVT_N];
static float mvt_x1[MVT_N];
static float mvt_x2[MVT_N];
static float mvt_y1[MVT_N];
static float mvt_y2[MVT_N];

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
    for (int i = 0; i < MVT_N; i++)
        for (int j = 0; j < MVT_N; j++)
            mvt_x1[i] += MVT_A_(i,j) * mvt_y1[j];
    for (int i = 0; i < MVT_N; i++)
        for (int j = 0; j < MVT_N; j++)
            mvt_x2[i] += MVT_A_(j,i) * mvt_y2[j];
}

/* Pass 1: in0=A row-major, in1=y1 reused per row. */
static int mvt_se_pass1(void)
{
    cfg_in0((uint32_t)mvt_A, 2,
            MVT_N, MVT_N, 0,        4, MVT_N * 4, 0,    1, 1, MAX_DIM);
    cfg_in1((uint32_t)mvt_y1, 2,
            MVT_N, MVT_N, 0,        4, 0, 0,            1, 1, 1);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_START);

    f2u_t a, y;
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            STREAM_POP_0(a.u);
            STREAM_POP_1(y.u);
            sum += a.f * y.f;
        }
        mvt_x1[i] += sum;
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_IN1);
}

/* Pass 2: in0=A column-major (Aᵀ), in1=y2 reused per column. */
static int mvt_se_pass2(void)
{
    cfg_in0((uint32_t)mvt_A, 2,
            MVT_N, MVT_N, 0,        MVT_N * 4, 4, 0,    1, 1, MAX_DIM);
    cfg_in1((uint32_t)mvt_y2, 2,
            MVT_N, MVT_N, 0,        4, 0, 0,            1, 1, 1);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_START);

    f2u_t a, y;
    for (int i = 0; i < MVT_N; i++) {
        float sum = 0.0f;
        for (int j = 0; j < MVT_N; j++) {
            STREAM_POP_0(a.u);
            STREAM_POP_1(y.u);
            sum += a.f * y.f;
        }
        mvt_x2[i] += sum;
    }
    return wait_done(STATUS_DONE_IN0 | STATUS_DONE_IN1);
}

static int mvt_se(void)
{
    int r = mvt_se_pass1();    if (r) return 1;
    r     = mvt_se_pass2();    if (r) return 2;
    return 0;
}

static void do_mvt(void)
{
    uint32_t c0, c1, i0, i1;
    mvt_init();
    c0 = bench_cycle(); i0 = bench_instret();
    mvt_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x6D710001u, c1 - c0, i1 - i0);

    mvt_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = mvt_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x6D710002u | (err << 28), c1 - c0, i1 - i0);
}
#endif /* BENCH_MVT */

/* ══════════════════════════════════════════════════════════════════════ *
 *  KERNEL: atax  (PolyBench MINI: M=38, N=42)                            *
 *  pass 1: tmp[i] = Σ_j A[i][j] * x[j]                                   *
 *  pass 2: y[j]   = Σ_i A[i][j] * tmp[i]                                 *
 * ══════════════════════════════════════════════════════════════════════ */
#ifdef BENCH_ATAX
#define ATAX_M    38
#define ATAX_N    42

static float atax_A  [ATAX_M * ATAX_N];
static float atax_x  [ATAX_N];
static float atax_y  [ATAX_N];
static float atax_tmp[ATAX_M];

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
    for (int i = 0; i < ATAX_M; i++)
        for (int j = 0; j < ATAX_N; j++)
            atax_tmp[i] += ATAX_A_(i,j) * atax_x[j];
    for (int j = 0; j < ATAX_N; j++)
        for (int i = 0; i < ATAX_M; i++)
            atax_y[j] += ATAX_A_(i,j) * atax_tmp[i];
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

static void do_atax(void)
{
    uint32_t c0, c1, i0, i1;
    atax_init();
    c0 = bench_cycle(); i0 = bench_instret();
    atax_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xA1A50001u, c1 - c0, i1 - i0);

    atax_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = atax_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xA1A50002u | (err << 28), c1 - c0, i1 - i0);
}
#endif /* BENCH_ATAX */

/* ══════════════════════════════════════════════════════════════════════ *
 *  KERNEL: gemm  (PolyBench MINI: NI=20, NJ=25, NK=30)                   *
 *  C[i][j] = α · Σ_k A[i][k] * B[k][j]                                   *
 *  (no β·C term — matches the 3-stream descriptor table)                 *
 * ══════════════════════════════════════════════════════════════════════ */
#ifdef BENCH_GEMM
#define GE_NI    20
#define GE_NJ    25
#define GE_NK    30
#define GE_ALPHA 1.5f

static float ge_A[GE_NI * GE_NK];
static float ge_B[GE_NK * GE_NJ];
static float ge_C[GE_NI * GE_NJ];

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
    for (int i = 0; i < GE_NI; i++)
        for (int j = 0; j < GE_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < GE_NK; k++)
                acc += GE_A_(i,k) * GE_B_(k,j);
            GE_C_(i,j) = GE_ALPHA * acc;
        }
}

/* SE pulls A as 3D stream (k inner, j middle, i outer with row-reuse via
 * stride[j]=0). B is loaded regularly. */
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

    gemm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    gemm_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xE6E10001u, c1 - c0, i1 - i0);
    _gemm_sink = GE_C_(GE_NI - 1, GE_NJ - 1);

    gemm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = gemm_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0xE6E10002u | (err << 28), c1 - c0, i1 - i0);
    _gemm_sink = GE_C_(GE_NI - 1, GE_NJ - 1);
}
#endif /* BENCH_GEMM */

/* ══════════════════════════════════════════════════════════════════════ *
 *  KERNEL: 2mm  (PolyBench MINI: NI=16, NJ=18, NK=22, NL=24)             *
 *  pass 1: tmp[i][j] = α · Σ_k A[i][k] * B[k][j]                          *
 *  pass 2: D[i][j]   =       Σ_k tmp[i][k] * C[k][j]                      *
 * ══════════════════════════════════════════════════════════════════════ */
#ifdef BENCH_2MM
#define MM_NI    16
#define MM_NJ    18
#define MM_NK    22
#define MM_NL    24
#define MM_ALPHA 1.5f

static float mm_A  [MM_NI * MM_NK];
static float mm_B  [MM_NK * MM_NJ];
static float mm_tmp[MM_NI * MM_NJ];
static float mm_C  [MM_NJ * MM_NL];
static float mm_D  [MM_NI * MM_NL];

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
    for (int i = 0; i < MM_NI; i++)
        for (int j = 0; j < MM_NJ; j++) {
            float acc = 0.0f;
            for (int k = 0; k < MM_NK; k++)
                acc += MM_A_(i,k) * MM_B_(k,j);
            MM_T_(i,j) = MM_ALPHA * acc;
        }
    for (int i = 0; i < MM_NI; i++)
        for (int l = 0; l < MM_NL; l++) {
            float acc = 0.0f;
            for (int j = 0; j < MM_NJ; j++)
                acc += MM_T_(i,j) * MM_C_(j,l);
            MM_D_(i,l) = acc;
        }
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

static void do_2mm(void)
{
    uint32_t c0, c1, i0, i1;
    mm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    mm_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x2EEE0001u, c1 - c0, i1 - i0);

    mm_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = mm_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x2EEE0002u | (err << 28), c1 - c0, i1 - i0);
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
#define J2_N      30  /* PolyBench-MINI */
#define J2_T      20  /* PolyBench-MINI */

static float j2_A[J2_N * J2_N];
static float j2_B[J2_N * J2_N];

#define J2_A_(i,j) j2_A[(i) * J2_N + (j)]
#define J2_B_(i,j) j2_B[(i) * J2_N + (j)]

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
static inline void j2_stencil_compute(const float *src_unused, float *dst,
                                      float buf[3][J2_N])
{
    (void)src_unused;
    const float fifth = 1.0f / 5.0f;
    f2u_t v;
    for (int i = 1; i < J2_N - 1; i++) {
        for (int r = 0; r < 3; r++)
            for (int j = 0; j < J2_N; j++) {
                STREAM_POP_0(v.u);
                buf[r][j] = v.f;
            }
        for (int j = 1; j < J2_N - 1; j++)
            dst[i * J2_N + j] = (buf[0][j] + buf[2][j]
                               + buf[1][j-1] + buf[1][j+1]
                               + buf[1][j]) * fifth;
    }
}

static int j2_se_full_pass(const float *src, float *dst)
{
    static float buf[3][J2_N];
    cfg_in0((uint32_t)src, 2, J2_N, J2_N - 2, 0,
                              4, J2_N * 4, 0,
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

static void do_jac2d(void)
{
    uint32_t c0, c1, i0, i1;
    j2_init();
    c0 = bench_cycle(); i0 = bench_instret();
    j2_baseline();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1AC20001u, c1 - c0, i1 - i0);

    j2_init();
    c0 = bench_cycle(); i0 = bench_instret();
    int err = j2_se();
    c1 = bench_cycle(); i1 = bench_instret();
    bench_record(0x1AC20002u | (err << 28), c1 - c0, i1 - i0);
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

#ifdef BENCH_JAC1D
    do_jac1d();
#endif
#ifdef BENCH_MVT
    do_mvt();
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

    bench_finalize();
    *exit_reg = EXIT_PASS;
    return 0;
}

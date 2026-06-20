/*
 * se_in1_iso.c — minimal in0+in1 cold-start test (v2).
 *
 * Purpose: isolate the cold-start observation we saw on mvt SE-pop pass-1
 * (in1's first pop returned y1[6] instead of y1[0]). v1 (in1 only) hung
 * because the SE never delivered data with no in0 traffic. v2 configures
 * BOTH streams so the AR/R arbitration mirrors mvt's pattern but with
 * tiny arrays of distinctive values so each popped value is identifiable.
 *
 * Test:
 *   - a_arr[10]: distinctive in0 values (1, 2, 3, ..., 10) — easy to spot.
 *   - y_arr[10]: distinctive in1 values (100, 200, ..., 1000).
 *   - Both arrays are 1D contiguous, reuse_dim=MAX_DIM (no reuse).
 *   - Configure both in0 and in1, start, then loop: pop a, pop y, repeat.
 *   - Record each (a, y) pair into BENCH_RESULTS.
 *
 * Expected if cold-start bug reproduces in this minimal context:
 *   - y[0] popped is NOT 100.0; likely y_arr[6] = 700.0 (mirroring mvt).
 *   - a values are correct (a_arr[0..9] = 1..10).
 *
 * Expected if bug requires mvt's specific descriptor (dim=2, reuse_dim=1,
 * row-major in0):
 *   - All a and y values correct.
 */

#include <stdint.h>
#include "bench.h"

#define EXIT_ADDR           0x1A1040A0UL
/* tb_pulp polls EXIT_ADDR and exits when bit 31 of the read value is 1
 * (see tb_pulp.sv:1055). Writing 0 here leaves the TB spinning forever. */
#define EXIT_PASS           0x80000000UL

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

#define CTRL_CFG_IN0        (1u << 1)
#define CTRL_CFG_IN1        (1u << 2)
#define CTRL_START          (1u << 0)
#define MAX_DIM             3
#define STATUS_DONE_IN0     (1u << 0)
#define STATUS_DONE_IN1     (1u << 1)

static inline void se_wr(uint32_t a, uint32_t v) { *(volatile uint32_t *)a = v; }
static inline uint32_t se_rd(uint32_t a)         { return *(volatile uint32_t *)a; }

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

/* v6: mvt's EXACT dimensions, same shape, tight inner loop. If this
 * reproduces the bug we have a clean reproducer; if not, mvt's specific
 * init pattern or memory layout matters. */
#define NIN  40
#define NOUT 40
static float a_arr[NIN * NOUT] __attribute__((aligned(16)));
static float y_arr[NIN] __attribute__((aligned(16)));

int main(void)
{
    volatile uint32_t *exit_reg = (volatile uint32_t *)EXIT_ADDR;

    /* Enable icache. */
    *(volatile uint32_t *)0x10201400UL = 0xFFFFFFFFUL;

    bench_init();
    bench_reset_counters();

    /* Distinctive values, mvt-style. y_arr[i] = (i+3)/40, matching
     * mvt_y1's init exactly so y_arr[6] = 9/40 = 0.225 — if the bug
     * reproduces and delivers y_arr[6] first, we'll see 0.225. */
    for (int i = 0; i < NIN * NOUT; i++) a_arr[i] = (float)((i % NIN) + 1) / (float)NIN;
    for (int i = 0; i < NIN; i++)        y_arr[i] = ((float)i + 3.0f) / (float)NIN;

    /* in0: mvt-style row-major 2D read of a NOUT×NIN matrix. */
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)a_arr);
    se_wr(SE_IN0_ELEM_SIZE, 4);
    se_wr(SE_IN0_DIM,       2);
    se_wr(SE_IN0_BOUND0,    NIN);
    se_wr(SE_IN0_BOUND1,    NOUT);
    se_wr(SE_IN0_BOUND2,    0);
    se_wr(SE_IN0_STRIDE0,   4);
    se_wr(SE_IN0_STRIDE1,   NIN * 4);
    se_wr(SE_IN0_STRIDE2,   0);
    se_wr(SE_IN0_KROWS,     1);
    se_wr(SE_IN0_KCOLS,     1);
    se_wr(SE_IN0_REUSE_DIM, MAX_DIM);

    /* in1: mvt-style — NIN inner elements, replayed NOUT times. */
    se_wr(SE_IN1_BASE_ADDR, (uint32_t)y_arr);
    se_wr(SE_IN1_ELEM_SIZE, 4);
    se_wr(SE_IN1_DIM,       2);
    se_wr(SE_IN1_BOUND0,    NIN);
    se_wr(SE_IN1_BOUND1,    NOUT);
    se_wr(SE_IN1_BOUND2,    0);
    se_wr(SE_IN1_STRIDE0,   4);
    se_wr(SE_IN1_STRIDE1,   0);
    se_wr(SE_IN1_STRIDE2,   0);
    se_wr(SE_IN1_KROWS,     1);
    se_wr(SE_IN1_KCOLS,     1);
    se_wr(SE_IN1_REUSE_DIM, 1);

    /* v8 addition: PRIOR SE INVOCATION using in0+in1 (small) — this
     * pattern is known to work (v3-v5). The point is to put the SE
     * backend into a "post-completed-run" state before the main test,
     * mirroring how mvt SE-pop runs AFTER jac1d's SE has already
     * completed. */
    {
        static float warmup_a[4] __attribute__((aligned(16)));
        static float warmup_y[4] __attribute__((aligned(16)));
        for (int i = 0; i < 4; i++) {
            warmup_a[i] = (float)(i + 7);
            warmup_y[i] = (float)((i + 7) * 100);
        }

        se_wr(SE_IN0_BASE_ADDR, (uint32_t)warmup_a);
        se_wr(SE_IN0_ELEM_SIZE, 4);
        se_wr(SE_IN0_DIM,       1);
        se_wr(SE_IN0_BOUND0,    4);
        se_wr(SE_IN0_BOUND1,    0);
        se_wr(SE_IN0_BOUND2,    0);
        se_wr(SE_IN0_STRIDE0,   4);
        se_wr(SE_IN0_STRIDE1,   0);
        se_wr(SE_IN0_STRIDE2,   0);
        se_wr(SE_IN0_KROWS,     1);
        se_wr(SE_IN0_KCOLS,     1);
        se_wr(SE_IN0_REUSE_DIM, MAX_DIM);
        se_wr(SE_IN1_BASE_ADDR, (uint32_t)warmup_y);
        se_wr(SE_IN1_ELEM_SIZE, 4);
        se_wr(SE_IN1_DIM,       1);
        se_wr(SE_IN1_BOUND0,    4);
        se_wr(SE_IN1_BOUND1,    0);
        se_wr(SE_IN1_BOUND2,    0);
        se_wr(SE_IN1_STRIDE0,   4);
        se_wr(SE_IN1_STRIDE1,   0);
        se_wr(SE_IN1_STRIDE2,   0);
        se_wr(SE_IN1_KROWS,     1);
        se_wr(SE_IN1_KCOLS,     1);
        se_wr(SE_IN1_REUSE_DIM, MAX_DIM);
        se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1);
        se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_START);
        f2u_t tmp0, tmp1;
        for (int j = 0; j < 4; j++) {
            STREAM_POP_0(tmp0.u);
            STREAM_POP_1(tmp1.u);
        }
        for (int p = 0; p < 200000; p++) {
            uint32_t s = se_rd(SE_STATUS);
            if ((s & (STATUS_DONE_IN0 | STATUS_DONE_IN1)) ==
                (STATUS_DONE_IN0 | STATUS_DONE_IN1)) break;
        }
        bench_record(0xABCD0000u, se_rd(SE_STATUS), tmp1.u);
    }

    /* Checkpoint A: pre-CTRL. If we see this in the readback, we know
     * the cfg writes completed and main reached this point. */
    bench_record(0xABCD0001u, 0x11111111u, 0x11111111u);

    /* Two-phase CTRL: cfg, then cfg+start. Same as mvt. */
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1);
    bench_record(0xABCD0002u, 0x22222222u, 0x22222222u);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_START);

    /* Checkpoint C: post-start. Read STATUS once and record. */
    uint32_t status_after_start = se_rd(SE_STATUS);
    bench_record(0xABCD0003u, status_after_start, 0x33333333u);

    /* Capture the first 10 (a, y) pairs from outer i=0 to see if the
     * bug reproduces. Use a static array for the captures to keep the
     * inner loop tight (matching mvt's body exactly: 2 pops + fmadd). */
    static f2u_t cap_a[10], cap_y[10];
    f2u_t a, y;
    float sum = 0.0f;
    for (int i = 0; i < NOUT; i++) {
        for (int j = 0; j < NIN; j++) {
            STREAM_POP_0(a.u);
            STREAM_POP_1(y.u);
            if (i == 0 && j < 10) {
                cap_a[j] = a;
                cap_y[j] = y;
            }
            sum += a.f * y.f;
        }
    }
    /* Record captures after the loop completes (outside the timed
     * portion). */
    for (int j = 0; j < 10; j++) {
        bench_record(0xC0DE0000u | (uint32_t)j, cap_y[j].u, cap_a[j].u);
    }
    /* Make sure sum isn't dead-code-eliminated. */
    *(volatile float *)0x1C07DFFCUL = sum;

    bench_finalize();

    *exit_reg = EXIT_PASS;
    while (1) { /* halt */ }
    return 0;
}

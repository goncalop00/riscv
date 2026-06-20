/*
 * bench.h — cycle / instruction counter helpers for the cluster sim.
 *
 * RI5CY exposes per-event counters via custom CSRs (pulp-runtime
 * pcer_v2.h, hal/riscv/riscv_v5.h):
 *   - PCER  (0xCC0): bitmask of enabled events. bit0=cycles, bit1=instr.
 *   - PCMR  (0xCC1): mode register. ACTIVE=1, SATURATE=2.
 *   - 0x79F:         write-all-counters helper (zero-init).
 *   - PCCR0 (0x780): cycle counter when bit0 of PCER is set.
 *   - PCCR1 (0x781): instruction counter when bit1 of PCER is set.
 * Standard RDCYCLE / RDINSTRET (0xC00/0xC02) are NOT implemented on RI5CY.
 *
 * Results protocol (read by tb_pulp.sv after exit poll):
 *   - Firmware writes (label_id, cycles, instrs) triples into BENCH_RESULTS.
 *   - Slot i lives at BENCH_RESULTS + i * 12.
 *   - Sentinel: label_id == 0xFFFFFFFF terminates the table.
 *   - BENCH_MAX_SLOTS slots reserved (12 B each).
 */

#ifndef BENCH_H
#define BENCH_H

#include <stdint.h>

#define BENCH_RESULTS   0x1C07E000UL   /* L2 PRIV1, far below heap/stack */
#define BENCH_MAX_SLOTS 64
#define BENCH_SENTINEL  0xFFFFFFFFUL

#define PCER_CYCLES_MASK    (1u << 0)
#define PCER_INSTR_MASK     (1u << 1)
#define PCMR_ACTIVE         (1u << 0)
#define PCMR_SATURATE       (1u << 1)

/* Configure PCER to count cycles + instructions, then start the counters.
 * Counters are NOT zeroed by this call — bench_reset_counters() does that. */
static inline void bench_init(void)
{
    uint32_t mask = PCER_CYCLES_MASK | PCER_INSTR_MASK;
    uint32_t mode = PCMR_ACTIVE | PCMR_SATURATE;
    __asm__ volatile ("csrw 0xCC0, %0" :: "r"(mask));
    __asm__ volatile ("csrw 0xCC1, %0" :: "r"(mode));
}

/* Zero all PCCR counters in one shot via the 0x79F helper CSR. */
static inline void bench_reset_counters(void)
{
    __asm__ volatile ("csrw 0x79F, %0" :: "r"(0u));
}

static inline uint32_t bench_cycle(void)
{
    uint32_t v;
    __asm__ volatile ("csrr %0, 0x780" : "=r"(v));   /* PCCR0 (cycles) */
    return v;
}

static inline uint32_t bench_instret(void)
{
    uint32_t v;
    __asm__ volatile ("csrr %0, 0x781" : "=r"(v));   /* PCCR1 (instructions) */
    return v;
}

/* Slot index state shared across the test program. */
static int _bench_slot_idx = 0;

static inline void bench_record(uint32_t label, uint32_t cyc, uint32_t ins)
{
    if (_bench_slot_idx >= BENCH_MAX_SLOTS) return;
    volatile uint32_t *p = (volatile uint32_t *)(BENCH_RESULTS + _bench_slot_idx * 12);
    p[0] = label;
    p[1] = cyc;
    p[2] = ins;
    _bench_slot_idx++;
}

static inline void bench_finalize(void)
{
    /* Write sentinel after the last valid slot. */
    if (_bench_slot_idx < BENCH_MAX_SLOTS) {
        volatile uint32_t *p = (volatile uint32_t *)(BENCH_RESULTS + _bench_slot_idx * 12);
        p[0] = BENCH_SENTINEL;
    }
}

/*
 * Usage pattern:
 *
 *   uint32_t c0 = bench_cycle();
 *   uint32_t i0 = bench_instret();
 *   ... kernel ...
 *   uint32_t c1 = bench_cycle();
 *   uint32_t i1 = bench_instret();
 *   bench_record(0xLABEL, c1 - c0, i1 - i0);
 *
 *   ... more kernels ...
 *
 *   bench_finalize();
 */

#endif /* BENCH_H */

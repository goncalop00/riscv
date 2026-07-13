/* stride_infer.h — STRIDE on-core inference (C port of stride_infer.py).
 *
 * Shared constants between the inference translation unit (stride_infer.c),
 * the firmware orchestration (se_bench.c, -DSTRIDE_INSYS) and the testbench
 * capture block (tb_pulp.sv, +STRIDE_INSYS). The Python tool remains the
 * reference implementation; this port is validated against it word-for-word
 * on the four MINI marker traces (see 04_implementation/06_c_port.md).
 */
#ifndef STRIDE_INFER_H
#define STRIDE_INFER_H

#include <stdint.h>

/* ── In-system trace buffer (written by the TB capture at the kernel-END
 *    marker; read by stride_insys_infer). Layout: [magic][count][entries...]
 *    Entry: (addr & ~3) | is_store — the packed record of 06_c_port.md.  ── */
#define STRIDE_TRACE_BUF_ADDR  0x1C050000u
#define STRIDE_TRACE_MAGIC     0x45435254u   /* "TRCE" little-endian */
#define STRIDE_TRACE_CAP       45000u        /* entries; gemm MINI needs 34752 */

/* ── Status codes (returned by stride_insys_infer; recorded in the
 *    0x57A1DE01 bench slot's instr field). 1-6 mirror the Python pipeline's
 *    abort stages; 7-9 are C-port defensive aborts.                       ── */
#define STRIDE_OK              0u
#define STRIDE_ERR_S1          1u   /* marker protocol violated            */
#define STRIDE_ERR_S2_PHASEA   2u   /* memory-map capacity overflow        */
#define STRIDE_ERR_S2_REPAIR   3u   /* no valid cut for a fused region     */
#define STRIDE_ERR_S3          4u   /* recovered descriptor fails fit      */
#define STRIDE_ERR_S5          5u   /* selection over-capacity             */
#define STRIDE_ERR_S6          6u   /* reconstruction diverges             */
#define STRIDE_ERR_CAPACITY    7u   /* a fixed C array would overflow      */
#define STRIDE_ERR_TRACE       8u   /* trace buffer magic/count invalid    */
#define STRIDE_ERR_LAYOUT      9u   /* firmware image overlaps the buffer  */

/* Entry point: full pipeline on the TB-captured trace buffer; on success the
 * version-1 descriptor table is written to L2 at 0x1C07D000 (the table magic
 * is force-invalidated first, so any abort leaves a deterministic 0 there). */
uint32_t stride_insys_infer(uint32_t kernel_id);

#endif /* STRIDE_INFER_H */

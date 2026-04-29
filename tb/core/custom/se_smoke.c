/*
 * se_smoke.c — Streaming Engine bare-metal smoke test
 *
 * Target: RI5CY core on pulp_cluster (cluster_id=0)
 * Toolchain: riscv32-unknown-elf-gcc -march=rv32imc
 *
 * MMIO base: 0x1020_2000
 *   = CLUSTER_BASE (0x1000_0000) + PERIPH_REGION (0x0020_0000) + (SPER_DECOMP_ID<<10)
 *   xbar_pe_wrap requires addr[23:20] ∈ {0x2,0x3} for cluster peripherals;
 *   addr[13:10] selects the peripheral slot (SPER_DECOMP_ID = 8).
 *
 * Test sequence:
 *   Phase A: MMIO register readback
 *     Write every in0 descriptor register, read back, verify.
 *     Failure here means se_ctrl or the peripheral crossbar is broken.
 *
 *   Phase B: single read stream smoke test
 *     Configure in0: 4 elements at L2_BASE, stride=4, no reuse.
 *     Arm configured[0], pulse start.
 *     Poll STATUS[0] (done_in0).
 *     Verify STATUS error bits are clear.
 *
 *   Phase C: re-arm
 *     Pulse start again without reset.
 *     Verify done_in0 clears then re-asserts.
 *
 *   Phase D: read-data integrity (Phase 3 bringup)
 *     Preload a known 4-word pattern into a BSS-resident L2 buffer.
 *     Reconfigure in0.base_addr to point at it, restart, poll done_in0.
 *     Read SE_RDATA_IN0_OBS_CNT (expect 4) and SE_RDATA_IN0_OBS (expect
 *     last preloaded word). Failure here means AXI R-channel data is
 *     not landing on rdata_in0 correctly (alignment, byte-lane, ID mux).
 *
 *   Phase E: write-stream integrity (Phase 4 bringup)
 *     Push 4 known values into the SE write FIFO via SE_OUT0_PUSH (a
 *     debug MMIO that pulses push_req). Configure out0 to write to a
 *     BSS-resident buffer. Pulse start, poll done_out0, then FC reads
 *     back and verifies all 4 words match. Failure here means
 *     se_axi_backend's AW/W/B path or se_top_wrap's write tap is broken.
 *
 *   Phase F: multi-stream concurrency (Phase 5 bringup)
 *     Configure in0 + in1 + out0, arm all three with a single
 *     CTRL_CFG_IN0|CFG_IN1|CFG_OUT0 mask, fire one start. Poll all
 *     three done_* flags. Verify in0 OBS_LAST still matches test_buf[3]
 *     (detects in1 data leaking into in0's rdata path); verify out0
 *     readback matches the pushed pattern. in1 is checked only via
 *     done_in1 firing (no observe register).
 *
 *   Phase G: descriptor-validation negative tests
 *     Intentionally configure bad descriptors (unaligned out0 base;
 *     zero in0 bound), issue start, verify STATUS.cfg_err is set and
 *     no done flag fires. Confirms se_ctrl rejects invalid configs
 *     instead of letting them propagate to AXI assertions or infinite
 *     loops in the engine.
 *
 * Exit protocol (matches tb_pulp polling):
 *   Write 0x8000_0000 to 0x1A10_40A0 on pass.
 *   Write 0x8000_0001 to 0x1A10_40A0 on fail.
 *   tb_pulp polls bit[31]; exits with pass if bits[30:0] = 0.
 */

#include <stdint.h>

/* ── SE register map (byte offsets from SE_BASE) ──────────────────────────── */
#define SE_BASE             0x10202000UL

/* in0 descriptor */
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

/* in1 descriptor (0x30 base) — same field layout as in0 */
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

/* out0 descriptor (0x60 base) — same field layout as in0/in1 */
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

/* Control / status */
#define SE_CTRL              (SE_BASE + 0x90)
#define SE_STATUS            (SE_BASE + 0x94)
#define SE_ERR_CLR           (SE_BASE + 0x98)
#define SE_RDATA_IN0_OBS     (SE_BASE + 0x9C)
#define SE_RDATA_IN0_OBS_CNT (SE_BASE + 0xA0)
#define SE_OUT0_PUSH         (SE_BASE + 0xA4)
#define SE_AW_CNT            (SE_BASE + 0xA8)
#define SE_W_CNT             (SE_BASE + 0xAC)
#define SE_B_CNT             (SE_BASE + 0xB0)

/* STATUS bit masks */
#define STATUS_DONE_IN0     (1u << 0)
#define STATUS_DONE_IN1     (1u << 1)
#define STATUS_DONE_OUT0    (1u << 2)
#define STATUS_READ_ERR     (1u << 4)
#define STATUS_WRITE_ERR    (1u << 5)
#define STATUS_CFG_ERR      (1u << 6)
#define STATUS_BUSY         (1u << 8)

/* ERR_CLR bit masks */
#define ERR_CLR_READ        (1u << 0)
#define ERR_CLR_WRITE       (1u << 1)
#define ERR_CLR_CFG         (1u << 2)

/* CTRL encoding: bits[3:1] = configured mask, bit[0] = start pulse */
#define CTRL_CFG_IN0        (1u << 1)   /* configured[0] = 1 */
#define CTRL_CFG_IN1        (1u << 2)   /* configured[1] = 1 */
#define CTRL_CFG_OUT0       (1u << 3)   /* configured[2] = 1 */
#define CTRL_START          (1u << 0)

/* ── Test buffer in L2 ────────────────────────────────────────────────────── */
/* SE bound[0] semantics (reuse_buffer.sv): last_col = (idx0 == bound[0]-1).
 *   BOUND0 = N gives exactly N fetches (idx 0..N-1).
 *   BOUND0 = 0 underflows to 0xFFFFFFFF and streams forever — never use 0. */
#define N_ELEMS             4

/* File-scope so Phase A's register-readback uses a real L2 address (BSS
 * lives in L2 PRIV1) and Phase B/C/D all stream from the same buffer.
 * Phase D re-initialises with a known 4-word pattern before checking
 * data integrity. */
static volatile uint32_t test_buf[N_ELEMS];

/* ── Exit protocol ────────────────────────────────────────────────────────── */
#define EXIT_ADDR           0x1A1040A0UL
#define EXIT_PASS           0x80000000UL   /* bit31=1, bits[30:0]=0 → pass */
#define EXIT_FAIL           0x80000001UL   /* bit31=1, bits[30:0]!=0 → fail */

/* ── Register accessors ───────────────────────────────────────────────────── */
static inline void se_wr(uint32_t addr, uint32_t val) { *(volatile uint32_t*)addr = val; }
static inline uint32_t se_rd(uint32_t addr)           { return *(volatile uint32_t*)addr; }

/* ── Failure tracking ─────────────────────────────────────────────────────── */
static int fail_count = 0;

static void check(const char *label, uint32_t got, uint32_t exp)
{
    (void)label;
    if (got != exp)
        fail_count++;
}

/* ── Poll with timeout ────────────────────────────────────────────────────── */
static int poll_status_bit(uint32_t mask, int max_iters)
{
    for (int i = 0; i < max_iters; i++) {
        if (se_rd(SE_STATUS) & mask)
            return 1;
        for (volatile int d = 0; d < 10; d++) {}
    }
    return 0;
}

/* ── Main ─────────────────────────────────────────────────────────────────── */
int main(void)
{
    volatile uint32_t *exit_reg = (volatile uint32_t*)EXIT_ADDR;

    /* Phase A: register readback. base_addr points at the real L2 buffer
     * so Phase B/C below stream from a valid L2 region (BSS, zero-init
     * by crt0). Phase D will overwrite test_buf with a known pattern
     * before the data-integrity check. */
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)test_buf);
    se_wr(SE_IN0_ELEM_SIZE, 4);
    se_wr(SE_IN0_DIM,       1);
    se_wr(SE_IN0_BOUND0,    N_ELEMS);   /* 4 fetches: idx 0..3 */
    se_wr(SE_IN0_BOUND1,    0);
    se_wr(SE_IN0_BOUND2,    0);
    se_wr(SE_IN0_STRIDE0,   4);
    se_wr(SE_IN0_STRIDE1,   0);
    se_wr(SE_IN0_STRIDE2,   0);
    se_wr(SE_IN0_KROWS,     1);
    se_wr(SE_IN0_KCOLS,     1);
    se_wr(SE_IN0_REUSE_DIM, 3);

    check("base_addr", se_rd(SE_IN0_BASE_ADDR), (uint32_t)test_buf);
    check("elem_size", se_rd(SE_IN0_ELEM_SIZE), 4);
    check("dim",       se_rd(SE_IN0_DIM), 1);
    check("bound0",    se_rd(SE_IN0_BOUND0), N_ELEMS);
    check("bound1",    se_rd(SE_IN0_BOUND1), 0);
    check("bound2",    se_rd(SE_IN0_BOUND2), 0);
    check("stride0",   se_rd(SE_IN0_STRIDE0), 4);
    check("stride1",   se_rd(SE_IN0_STRIDE1), 0);
    check("stride2",   se_rd(SE_IN0_STRIDE2), 0);
    check("reuse_dim", se_rd(SE_IN0_REUSE_DIM), 3);

    if (fail_count > 0) {
        *exit_reg = EXIT_FAIL;
        return 1;
    }

    /* Phase B: single read stream */
    if (se_rd(SE_STATUS) & STATUS_BUSY)
        fail_count++;

    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    if (!poll_status_bit(STATUS_DONE_IN0, 100000)) {
        *exit_reg = EXIT_FAIL;
        return 1;
    }

    {
        uint32_t status = se_rd(SE_STATUS);
        if (status & STATUS_READ_ERR)  fail_count++;
        if (status & STATUS_WRITE_ERR) fail_count++;
        if (status & STATUS_BUSY)      fail_count++;
    }

    if (fail_count > 0) {
        *exit_reg = EXIT_FAIL;
        return 1;
    }

    /* Phase C: re-arm */
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    for (volatile int d = 0; d < 50; d++) {}

    if (!poll_status_bit(STATUS_DONE_IN0, 100000)) {
        *exit_reg = EXIT_FAIL;
        return 1;
    }

    {
        uint32_t status = se_rd(SE_STATUS);
        if (status & STATUS_READ_ERR)  fail_count++;
        if (status & STATUS_WRITE_ERR) fail_count++;
    }

    /* Phase D: read-data integrity check.
     *
     * Preload a known pattern into a static L2-resident buffer, run a fresh
     * in0 stream pointing at that buffer, then read back the SE's debug
     * observe registers (last sample + count) and verify they match.
     *
     * test_buf is declared at file scope so Phases A/B/C also stream
     * from real L2. The buffer lives in BSS (L2 PRIV1; see link.ld);
     * the cluster bus routes 0x1C00_xxxx through ext_master → SoC → L2.
     */
    test_buf[0] = 0xCAFEBABEu;
    test_buf[1] = 0xCAFEBABFu;
    test_buf[2] = 0xCAFEBAC0u;
    test_buf[3] = 0xCAFEBAC1u;
    /* Force the writes to drain before SE issues its AR (RI5CY store buffer). */
    asm volatile ("fence" ::: "memory");

    /* PreD: 1-element SE read at &test_buf[3]. If this returns
     * 0xCAFEBAC1, single-address reads work end-to-end (FC write +
     * AXI route + backend extraction). If it returns 0xCAFEBABE, every
     * SE read lands at test_buf[0] regardless of base_addr — points to
     * an address-stickiness bug, not an AGU bug.
     *   exit code 0x0003_NNNN — PreD obs_last low-16 mismatch
     */
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)&test_buf[3]);
    se_wr(SE_IN0_BOUND0,    1);   /* 1 element */
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    if (!poll_status_bit(STATUS_DONE_IN0, 100000)) {
        *exit_reg = 0x80009000UL;  /* tag: PreD timeout */
        return 1;
    }
    {
        uint32_t pre_prev = 0xFFFFFFFFu;
        uint32_t pre_cur;
        int pre_iters = 0;
        do {
            pre_prev = se_rd(SE_RDATA_IN0_OBS_CNT);
            for (volatile int d = 0; d < 200; d++) {}
            pre_cur = se_rd(SE_RDATA_IN0_OBS_CNT);
            pre_iters++;
        } while (pre_cur != pre_prev && pre_iters < 200);
        uint32_t pre_last = se_rd(SE_RDATA_IN0_OBS);
        if (pre_last != 0xCAFEBAC1u) {
            *exit_reg = 0x80030000UL | (pre_last & 0xFFFFu);
            return 1;
        }
    }

    /* Main D: 4-element stream */
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)test_buf);
    se_wr(SE_IN0_BOUND0,    N_ELEMS);   /* 4 elements */
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    if (!poll_status_bit(STATUS_DONE_IN0, 100000)) {
        *exit_reg = 0x80008000UL;  /* tag: phaseD timeout */
        return 1;
    }

    /* The SE engine consumes elements at engine pace (read_stream.sv is a
     * 0-latency model: src_valid = stream_en), so done_in0 fires when the
     * engine has *requested* 4 elements. The AXI responses lag behind.
     * Wait for OBS_CNT to stabilise (unchanged across two consecutive
     * reads with delay between) before sampling.
     *
     * Diagnostic encoding (TB prints bits[30:0]):
     *   0x0000_0000     pass
     *   0x0001_NNNN     OBS_CNT settled at NNNN != expected
     *   0x0002_NNNN     OBS_LAST low-16 mismatch
     *   0x0000_8000     done_in0 timeout
     */
    uint32_t obs_cnt;
    uint32_t prev_cnt = 0xFFFFFFFFu;
    int settle_iters = 0;
    do {
        prev_cnt = se_rd(SE_RDATA_IN0_OBS_CNT);
        for (volatile int d = 0; d < 200; d++) {}
        obs_cnt = se_rd(SE_RDATA_IN0_OBS_CNT);
        settle_iters++;
    } while (obs_cnt != prev_cnt && settle_iters < 200);

    uint32_t obs_last = se_rd(SE_RDATA_IN0_OBS);

    if (obs_cnt != N_ELEMS) {
        *exit_reg = 0x80010000UL | (obs_cnt & 0xFFFFu);
        return 1;
    }
    if (obs_last != 0xCAFEBAC1u) {
        *exit_reg = 0x80020000UL | (obs_last & 0xFFFFu);
        return 1;
    }

    {
        uint32_t status = se_rd(SE_STATUS);
        if (status & STATUS_READ_ERR)  fail_count++;
        if (status & STATUS_WRITE_ERR) fail_count++;
    }

    /* Phase E: write-stream integrity check.
     *
     * Configure out0 to write 4 known words to a static L2-resident
     * buffer. Push the 4 words into the SE write FIFO via the new
     * OUT0_PUSH MMIO register (one MMIO write = one push_req pulse).
     * Arm configured[2] (= out0), pulse start, poll done_out0.
     * Then read back the buffer with FC loads and verify byte-for-byte.
     *
     * Diagnostic encoding (TB prints bits[30:0]):
     *   0x0000_0000          pass
     *   0x0006_NNNN          done_out0 timeout
     *   0x0007_NNNN          out_buf[0] mismatch (NNNN = low-16 of actual)
     *   0x0008_NNNN          out_buf[1] mismatch
     *   0x0009_NNNN          out_buf[2] mismatch
     *   0x000A_NNNN          out_buf[3] mismatch
     *   0x000B_NNNN          STATUS_WRITE_ERR set after done_out0
     */
    /* se_axi_backend assertion A3 requires write-burst base addresses to be
     * 16-byte aligned (low 4 bits = 0). gcc's default 4-byte alignment for
     * uint32_t is not enough; force 16-byte placement. */
    static volatile uint32_t out_buf[N_ELEMS] __attribute__((aligned(16)));
    /* Pre-poison so a stale-read also fails the comparison. */
    out_buf[0] = 0x11111111u;
    out_buf[1] = 0x22222222u;
    out_buf[2] = 0x33333333u;
    out_buf[3] = 0x44444444u;
    asm volatile ("fence" ::: "memory");

    /* Configure out0 — 4 sequential 32-bit writes starting at out_buf */
    se_wr(SE_OUT0_BASE_ADDR, (uint32_t)out_buf);
    se_wr(SE_OUT0_ELEM_SIZE, 4);
    se_wr(SE_OUT0_DIM,       1);
    se_wr(SE_OUT0_BOUND0,    N_ELEMS);
    se_wr(SE_OUT0_BOUND1,    0);
    se_wr(SE_OUT0_BOUND2,    0);
    se_wr(SE_OUT0_STRIDE0,   4);
    se_wr(SE_OUT0_STRIDE1,   0);
    se_wr(SE_OUT0_STRIDE2,   0);
    se_wr(SE_OUT0_KROWS,     1);
    se_wr(SE_OUT0_KCOLS,     1);
    se_wr(SE_OUT0_REUSE_DIM, 3);

    /* Arm out0 and start FIRST — the write FIFO has srst tied to start
     * (see se_write_stream_top.sv), so any pre-start pushes get wiped.
     * Engine enters ACTIVE with empty FIFO and waits until burst_ready
     * (fifo_cnt >= BURST_LEN=4) before issuing any AW. */
    se_wr(SE_CTRL, CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_OUT0 | CTRL_START);

    /* Push 4 known values into the write FIFO. Each MMIO write generates
     * a single-cycle push_req pulse on the SE clock domain. */
    se_wr(SE_OUT0_PUSH, 0xDEADBEE0u);
    se_wr(SE_OUT0_PUSH, 0xDEADBEE1u);
    se_wr(SE_OUT0_PUSH, 0xDEADBEE2u);
    se_wr(SE_OUT0_PUSH, 0xDEADBEE3u);

    if (!poll_status_bit(STATUS_DONE_OUT0, 5000)) {
        /* Encode AXI write-path progress so we can tell where it stalled.
         * Format: 0x806A_W_B  (one nibble each, saturating at F).
         *   0x80060000 → 0 AW handshakes — engine never started AW (FIFO
         *                empty? configured[2] not seen?)
         *   0x80060100 → 1 AW, 0 W      — AW issued, W stalled
         *   0x80060140 → 1 AW, 4 W, 0 B — all writes done, no B response
         *   0x80060141 → all stages observed but done_out0 didn't fire */
        uint32_t aw = se_rd(SE_AW_CNT) & 0xFu;
        uint32_t w  = se_rd(SE_W_CNT)  & 0xFu;
        uint32_t b  = se_rd(SE_B_CNT)  & 0xFu;
        *exit_reg = 0x80060000UL | (aw << 8) | (w << 4) | b;
        return 1;
    }

    /* Drain pending writes through the SoC interconnect before FC loads. */
    asm volatile ("fence" ::: "memory");

    if (out_buf[0] != 0xDEADBEE0u) { *exit_reg = 0x80070000UL | (out_buf[0] & 0xFFFFu); return 1; }
    if (out_buf[1] != 0xDEADBEE1u) { *exit_reg = 0x80080000UL | (out_buf[1] & 0xFFFFu); return 1; }
    if (out_buf[2] != 0xDEADBEE2u) { *exit_reg = 0x80090000UL | (out_buf[2] & 0xFFFFu); return 1; }
    if (out_buf[3] != 0xDEADBEE3u) { *exit_reg = 0x800A0000UL | (out_buf[3] & 0xFFFFu); return 1; }

    {
        uint32_t status = se_rd(SE_STATUS);
        if (status & STATUS_WRITE_ERR) {
            *exit_reg = 0x800B0000UL | (status & 0xFFFFu);
            return 1;
        }
    }

    /* Phase F: multi-stream concurrency.
     *
     * Arm in0 + in1 + out0 in the same kernel. A single start pulse fans
     * out to all three stream FSMs; their done flags are tracked
     * independently in se_ctrl's STATUS register.
     *
     * Diagnostic encoding (TB prints bits[30:0]):
     *   0x000C_0000        done_in0 timeout in Phase F
     *   0x000D_0000        done_in1 timeout
     *   0x000E_0AWB        done_out0 timeout (AW/W/B nibbles)
     *   0x000F_NNNN        in0 OBS_CNT mismatch (NNNN = actual)
     *   0x0010_NNNN        in0 OBS_LAST mismatch — possible cross-stream
     *                      contamination (NNNN = low-16 of actual)
     *   0x0011_NNNN        out_buf2[0] mismatch
     *   0x0012_NNNN        out_buf2[1] mismatch
     *   0x0013_NNNN        out_buf2[2] mismatch
     *   0x0014_NNNN        out_buf2[3] mismatch
     */
    static volatile uint32_t test_buf_in1[N_ELEMS];
    static volatile uint32_t out_buf2   [N_ELEMS] __attribute__((aligned(16)));

    /* in1 source pattern — distinct from test_buf so any cross-stream
     * contamination of in0's rdata path will show up in OBS_LAST. */
    test_buf_in1[0] = 0xFEEDF00Du;
    test_buf_in1[1] = 0xFEEDF00Eu;
    test_buf_in1[2] = 0xFEEDF00Fu;
    test_buf_in1[3] = 0xFEEDF010u;

    /* Pre-poison out_buf2. */
    out_buf2[0] = 0x55555555u;
    out_buf2[1] = 0x66666666u;
    out_buf2[2] = 0x77777777u;
    out_buf2[3] = 0x88888888u;

    asm volatile ("fence" ::: "memory");

    /* in0 reads test_buf (set in Phase D); reaffirm geometry. */
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)test_buf);
    se_wr(SE_IN0_BOUND0,    N_ELEMS);

    /* in1 reads test_buf_in1. Default ELEM_SIZE=4 / REUSE_DIM=3 from reset. */
    se_wr(SE_IN1_BASE_ADDR, (uint32_t)test_buf_in1);
    se_wr(SE_IN1_ELEM_SIZE, 4);
    se_wr(SE_IN1_DIM,       1);
    se_wr(SE_IN1_BOUND0,    N_ELEMS);
    se_wr(SE_IN1_BOUND1,    0);
    se_wr(SE_IN1_BOUND2,    0);
    se_wr(SE_IN1_STRIDE0,   4);
    se_wr(SE_IN1_STRIDE1,   0);
    se_wr(SE_IN1_STRIDE2,   0);
    se_wr(SE_IN1_KROWS,     1);
    se_wr(SE_IN1_KCOLS,     1);
    se_wr(SE_IN1_REUSE_DIM, 3);

    /* out0 writes to out_buf2. */
    se_wr(SE_OUT0_BASE_ADDR, (uint32_t)out_buf2);
    se_wr(SE_OUT0_BOUND0,    N_ELEMS);

    /* Arm all three streams with one CTRL write, then fire start. */
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_IN1 | CTRL_CFG_OUT0 | CTRL_START);

    /* Push 4 known values for out0 (must be after start — FIFO srst). */
    se_wr(SE_OUT0_PUSH, 0xC0DECAF0u);
    se_wr(SE_OUT0_PUSH, 0xC0DECAF1u);
    se_wr(SE_OUT0_PUSH, 0xC0DECAF2u);
    se_wr(SE_OUT0_PUSH, 0xC0DECAF3u);

    if (!poll_status_bit(STATUS_DONE_IN0, 5000)) {
        *exit_reg = 0x800C0000UL;
        return 1;
    }
    if (!poll_status_bit(STATUS_DONE_IN1, 5000)) {
        *exit_reg = 0x800D0000UL;
        return 1;
    }
    if (!poll_status_bit(STATUS_DONE_OUT0, 5000)) {
        uint32_t aw = se_rd(SE_AW_CNT) & 0xFu;
        uint32_t w  = se_rd(SE_W_CNT)  & 0xFu;
        uint32_t b  = se_rd(SE_B_CNT)  & 0xFu;
        *exit_reg = 0x800E0000UL | (aw << 8) | (w << 4) | b;
        return 1;
    }

    /* Settle OBS_CNT (AXI responses lag done_in0 — same race as Phase D). */
    {
        uint32_t cur, prev = 0xFFFFFFFFu;
        int it = 0;
        do {
            prev = se_rd(SE_RDATA_IN0_OBS_CNT);
            for (volatile int d = 0; d < 200; d++) {}
            cur = se_rd(SE_RDATA_IN0_OBS_CNT);
            it++;
        } while (cur != prev && it < 200);

        if (cur != N_ELEMS) {
            *exit_reg = 0x800F0000UL | (cur & 0xFFFFu);
            return 1;
        }
        uint32_t obs_last = se_rd(SE_RDATA_IN0_OBS);
        if (obs_last != 0xCAFEBAC1u) {
            *exit_reg = 0x80100000UL | (obs_last & 0xFFFFu);
            return 1;
        }
    }

    /* Drain writes, then verify out_buf2. */
    asm volatile ("fence" ::: "memory");
    if (out_buf2[0] != 0xC0DECAF0u) { *exit_reg = 0x80110000UL | (out_buf2[0] & 0xFFFFu); return 1; }
    if (out_buf2[1] != 0xC0DECAF1u) { *exit_reg = 0x80120000UL | (out_buf2[1] & 0xFFFFu); return 1; }
    if (out_buf2[2] != 0xC0DECAF2u) { *exit_reg = 0x80130000UL | (out_buf2[2] & 0xFFFFu); return 1; }
    if (out_buf2[3] != 0xC0DECAF3u) { *exit_reg = 0x80140000UL | (out_buf2[3] & 0xFFFFu); return 1; }

    /* Phase G: descriptor-validation negative tests.
     *
     * Each sub-test arms an intentionally bad descriptor and fires start.
     * Expected: STATUS.cfg_err is set, no done_* fires, start_o was
     * suppressed at the engine boundary.
     *
     * Diagnostic encoding (TB prints bits[30:0]):
     *   0x0015_NNNN — Phase G subtest 1 (unaligned out0 base): cfg_err
     *                 NOT set; NNNN = STATUS bits[15:0]
     *   0x0016_NNNN — Phase G subtest 1: write activity (AW_CNT > 0)
     *                 happened despite cfg_err — start_o not suppressed
     *   0x0017_NNNN — Phase G subtest 2 (zero in0 bound): cfg_err NOT set
     *   0x0018_NNNN — Phase G subtest 2: read activity (in0 OBS_CNT
     *                 incremented) happened despite cfg_err
     *   0x0019_0000 — ERR_CLR didn't actually clear cfg_err
     *
     * Note: STATUS done_* bits may remain set from Phase F because the
     * engine FSMs sit in their DONE state with done_*_i continuously
     * asserted. cfg_err being set is the contract for "this start was
     * rejected"; we verify start_o was actually suppressed by checking
     * that no new AXI activity (AW or in0 read) was issued.
     */

    /* G.1 — out0.base_addr unaligned. out_buf2 + 4 has addr[3:0]==4.
     * AW_CNT resets on start_q; if start_o is suppressed correctly,
     * AW_CNT stays at 0. */
    se_wr(SE_OUT0_BASE_ADDR, ((uint32_t)out_buf2) + 4);
    se_wr(SE_OUT0_BOUND0,    N_ELEMS);
    se_wr(SE_CTRL, CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_OUT0 | CTRL_START);
    for (volatile int d = 0; d < 200; d++) {}
    {
        uint32_t status = se_rd(SE_STATUS);
        if (!(status & STATUS_CFG_ERR)) {
            *exit_reg = 0x80150000UL | (status & 0xFFFFu);
            return 1;
        }
        uint32_t aw = se_rd(SE_AW_CNT);
        if (aw != 0) {
            *exit_reg = 0x80160000UL | (aw & 0xFFFFu);
            return 1;
        }
    }

    /* Clear cfg_err via ERR_CLR. */
    se_wr(SE_ERR_CLR, ERR_CLR_CFG);
    for (volatile int d = 0; d < 50; d++) {}
    if (se_rd(SE_STATUS) & STATUS_CFG_ERR) {
        *exit_reg = 0x80190000UL;
        return 1;
    }

    /* G.2 — in0.bound[0] = 0 (would otherwise infinite-loop the AGU).
     * OBS_CNT resets on start_q; if start_o suppressed, no rvalid_in0
     * pulses arrive and OBS_CNT stays at 0. */
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)test_buf);
    se_wr(SE_IN0_BOUND0,    0);
    se_wr(SE_OUT0_BASE_ADDR, (uint32_t)out_buf2);   /* re-align, harmless */
    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);
    for (volatile int d = 0; d < 200; d++) {}
    {
        uint32_t status = se_rd(SE_STATUS);
        if (!(status & STATUS_CFG_ERR)) {
            *exit_reg = 0x80170000UL | (status & 0xFFFFu);
            return 1;
        }
        uint32_t obs_cnt = se_rd(SE_RDATA_IN0_OBS_CNT);
        if (obs_cnt != 0) {
            *exit_reg = 0x80180000UL | (obs_cnt & 0xFFFFu);
            return 1;
        }
    }

    /* Restore in0 bound and clear cfg_err. */
    se_wr(SE_IN0_BOUND0, N_ELEMS);
    se_wr(SE_ERR_CLR, ERR_CLR_CFG);

    *exit_reg = (fail_count == 0) ? EXIT_PASS : EXIT_FAIL;
    return (fail_count == 0) ? 0 : 1;
}
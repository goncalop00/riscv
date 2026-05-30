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
 *   Phase H: window-mode read (k_rows=2, sliding window).
 *     3-row x 2-col image in L2; configure in0 with k_rows=2 so the
 *     reuse buffer holds 2 rows and slides by one row per output
 *     position. With OUT_POS=2 the engine emits 8 elements (= FIFO
 *     depth — fits without a pop consumer) from 6 unique memory
 *     fetches. Verifies that win_next_row routing into the AGU and
 *     the window run/slide logic in reuse_buffer V3 work end-to-end
 *     through the cluster wrapper.
 *
 *   Phase I: stream.pop custom-instruction read (Phase L2-L4 bringup).
 *     Reconfigure in0 for the same 4-word flat stream used in Phase D.
 *     Execute four stream.pop sid=0 instructions; each stalls the core
 *     in EX until the SE FIFO delivers pop_valid. Verify each popped
 *     word matches the Phase D test pattern (0xCAFEBABE..0xCAFEBAC1).
 *     Failure here means the core-to-SE pop handshake, the EX-stage
 *     writeback gate, or the pipeline stall logic is broken.
 *
 *   Phase J: stream.push custom-instruction write (Phase L2-L4 bringup).
 *     Configure out0 to write 4 words to a new aligned L2 buffer.
 *     Start the SE, then execute four stream.push sid=0 instructions;
 *     each stalls until push_ready. SE drains the write FIFO to L2 via
 *     AXI. Poll done_out0, then FC loads verify byte-for-byte.
 *     Failure here means the core-to-SE push handshake or the push
 *     data path (alu_operand_a → push_data_o) is broken.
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

/* ── Custom stream.pop / stream.push instructions ─────────────────────────── */
/* R-type encoding: opcode=0x7b (HWLOOP), funct7=0.
 *   stream.pop:  funct3=6 (0b110), rd=a0, rs1=x0, rs2=x{sid}
 *   stream.push: funct3=7 (0b111), rd=x0, rs1=a0, rs2=x{sid}
 * Encoding for sid=0: rd/rs1=a0(x10)
 *   pop:  [31:25]=0 [24:20]=0 [19:15]=0 [14:12]=110 [11:7]=01010 [6:0]=1111011 = 0x0000657b
 *   push: [31:25]=0 [24:20]=0 [19:15]=01010 [14:12]=111 [11:7]=0 [6:0]=1111011 = 0x0005707b
 * Encoding for sid=1: rs2=x1 adds 1<<20 = 0x00100000
 *   pop sid=1:  0x0010657b   push sid=1: 0x0015707b
 *
 * .insn is not supported by binutils 2.28; use pinned-register .word instead.
 * The register pin (asm("a0")) tells GCC the asm operand lives in a0, which
 * matches the hardcoded rd/rs1 field in the .word encoding. */
#define _SE_POP_WORD_0  "0x0000657b"
#define _SE_POP_WORD_1  "0x0010657b"
#define _SE_PUSH_WORD_0 "0x0005707b"
#define _SE_PUSH_WORD_1 "0x0015707b"

#define STREAM_POP(rd, sid) do { \
    register uint32_t _se_r asm("a0"); \
    __asm__ volatile (".word " _SE_POP_WORD_ ## sid \
                      : "=r"(_se_r) :: "memory"); \
    (rd) = _se_r; \
} while (0)

#define STREAM_PUSH(rs, sid) do { \
    register uint32_t _se_r asm("a0") = (uint32_t)(rs); \
    __asm__ volatile (".word " _SE_PUSH_WORD_ ## sid \
                      :: "r"(_se_r) : "memory"); \
} while (0)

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
/* DEBUG_POLL_LIMIT: 500 iterations for quick stall diagnosis; restore to 1 after. */
#define DEBUG_POLL_LIMIT 500

static int poll_status_bit(uint32_t mask, int max_iters)
{
    int limit = (max_iters < DEBUG_POLL_LIMIT) ? max_iters : DEBUG_POLL_LIMIT;
    for (int i = 0; i < limit; i++) {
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
    asm volatile ("fence" ::: "memory");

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

    /* Phase H: window-mode read (k_rows=2).
     *
     * 4-row x 4-col image. With k_rows=2 and OUT_POS=3 the engine emits:
     *   total outputs   = OUT_POS * COLS * k_rows = 3 * 4 * 2 = 24
     *   total fetches   = ROWS * COLS              = 4 * 4     = 16
     *
     * 24 outputs need a FIFO depth >= 24 (no MMIO pop wired through to
     * drain the read FIFO from FC). FIFO_DEPTH was bumped to 32 in
     * se_package.sv so the full window run completes without backpressure.
     *
     * Fetch order (initial fill rows 0-1, then slide rows 2 and 3):
     *   img[0][0..3], img[1][0..3], img[2][0..3], img[3][0..3]
     *   → OBS_LAST captures the last fetched value: img[3][3].
     *
     * OBS_CNT reflects AXI R responses, i.e. the unique-fetch count (16),
     * not the pop count (24).
     *
     * Diagnostic encoding (TB prints bits[30:0]):
     *   0x001A_0000 — Phase H done_in0 timeout
     *   0x001B_NNNN — OBS_CNT mismatch (NNNN = actual)
     *   0x001C_NNNN — OBS_LAST low-16 mismatch
     */
    static volatile uint32_t img_buf[16];
    for (int i = 0; i < 16; i++) img_buf[i] = 0xC0FFEE00u | (uint32_t)i;
    asm volatile ("fence" ::: "memory");

    /* in0 descriptor — 2D window stream, k_rows=2 */
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)img_buf);
    se_wr(SE_IN0_ELEM_SIZE, 4);
    se_wr(SE_IN0_DIM,       2);
    se_wr(SE_IN0_BOUND0,    4);   /* COLS */
    se_wr(SE_IN0_BOUND1,    3);   /* OUT_POS = ROWS - k_rows + 1 */
    se_wr(SE_IN0_BOUND2,    0);
    se_wr(SE_IN0_STRIDE0,   4);   /* element stride */
    se_wr(SE_IN0_STRIDE1,   16);  /* row stride = COLS * 4 */
    se_wr(SE_IN0_STRIDE2,   0);
    se_wr(SE_IN0_KROWS,     2);   /* 2-row window */
    se_wr(SE_IN0_KCOLS,     1);
    se_wr(SE_IN0_REUSE_DIM, 3);   /* unused in window mode */

    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);

    if (!poll_status_bit(STATUS_DONE_IN0, 100000)) {
        *exit_reg = 0x801A0000UL;
        return 1;
    }

    {
        uint32_t cur, prev = 0xFFFFFFFFu;
        int it = 0;
        do {
            prev = se_rd(SE_RDATA_IN0_OBS_CNT);
            for (volatile int d = 0; d < 200; d++) {}
            cur = se_rd(SE_RDATA_IN0_OBS_CNT);
            it++;
        } while (cur != prev && it < 200);

        if (cur != 16) {
            *exit_reg = 0x801B0000UL | (cur & 0xFFFFu);
            return 1;
        }
        uint32_t obs_last = se_rd(SE_RDATA_IN0_OBS);
        if (obs_last != 0xC0FFEE0Fu) {
            *exit_reg = 0x801C0000UL | (obs_last & 0xFFFFu);
            return 1;
        }
    }

    /* Phase I: stream.pop custom-instruction read integrity.
     *
     * Reconfigure in0 for a flat 4-element stream from test_buf (unchanged
     * since Phase D: 0xCAFEBABE..0xCAFEBAC1). Execute four stream.pop sid=0
     * instructions — each stalls the core in EX until pop_valid is asserted
     * by the SE FIFO. After 4 pops poll done_in0 (should already be set).
     *
     * Diagnostic encoding (TB prints bits[30:0]):
     *   0x001D_0000 — done_in0 timeout in Phase I
     *   0x001E_NNNN — popped[0] mismatch (NNNN = low-16 of actual)
     *   0x001F_NNNN — popped[1] mismatch
     *   0x0020_NNNN — popped[2] mismatch
     *   0x0021_NNNN — popped[3] mismatch
     */
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)test_buf);
    se_wr(SE_IN0_ELEM_SIZE, 4);
    se_wr(SE_IN0_DIM,       1);
    se_wr(SE_IN0_BOUND0,    N_ELEMS);
    se_wr(SE_IN0_BOUND1,    0);
    se_wr(SE_IN0_BOUND2,    0);
    se_wr(SE_IN0_STRIDE0,   4);
    se_wr(SE_IN0_STRIDE1,   0);
    se_wr(SE_IN0_STRIDE2,   0);
    se_wr(SE_IN0_KROWS,     1);
    se_wr(SE_IN0_KCOLS,     1);
    se_wr(SE_IN0_REUSE_DIM, 3);

    se_wr(SE_CTRL, CTRL_CFG_IN0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_START);
    asm volatile ("fence" ::: "memory");

    uint32_t pop0, pop1, pop2, pop3;
    STREAM_POP(pop0, 0);
    STREAM_POP(pop1, 0);
    STREAM_POP(pop2, 0);
    STREAM_POP(pop3, 0);

    if (!poll_status_bit(STATUS_DONE_IN0, 100000)) {
        *exit_reg = 0x801D0000UL;
        return 1;
    }
    if (pop0 != 0xCAFEBABEu) { *exit_reg = 0x801E0000UL | (pop0 & 0xFFFFu); return 1; }
    if (pop1 != 0xCAFEBABFu) { *exit_reg = 0x801F0000UL | (pop1 & 0xFFFFu); return 1; }
    if (pop2 != 0xCAFEBAC0u) { *exit_reg = 0x80200000UL | (pop2 & 0xFFFFu); return 1; }
    if (pop3 != 0xCAFEBAC1u) { *exit_reg = 0x80210000UL | (pop3 & 0xFFFFu); return 1; }

    /* Phase J: stream.push custom-instruction write integrity.
     *
     * Configure out0 to write 4 known words to a new 16-byte-aligned L2
     * buffer. Start the SE, then execute four stream.push sid=0 instructions
     * to fill the write FIFO. Each push stalls until push_ready. The SE then
     * drains the FIFO to L2 via AXI burst. Poll done_out0, then verify.
     *
     * Diagnostic encoding (TB prints bits[30:0]):
     *   0x0022_AWB  — done_out0 timeout (AW/W/B nibbles as in Phase E)
     *   0x0023_NNNN — out_buf_j[0] mismatch
     *   0x0024_NNNN — out_buf_j[1] mismatch
     *   0x0025_NNNN — out_buf_j[2] mismatch
     *   0x0026_NNNN — out_buf_j[3] mismatch
     */
    static volatile uint32_t out_buf_j[N_ELEMS] __attribute__((aligned(16)));
    out_buf_j[0] = 0x11111111u;
    out_buf_j[1] = 0x22222222u;
    out_buf_j[2] = 0x33333333u;
    out_buf_j[3] = 0x44444444u;
    asm volatile ("fence" ::: "memory");

    se_wr(SE_OUT0_BASE_ADDR, (uint32_t)out_buf_j);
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

    /* Start out0 before pushing — write FIFO srst fires on start_q. */
    se_wr(SE_CTRL, CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_OUT0 | CTRL_START);

    /* Push 4 known values via custom instructions. */
    STREAM_PUSH(0xBEEF0000u, 0);
    STREAM_PUSH(0xBEEF0001u, 0);
    STREAM_PUSH(0xBEEF0002u, 0);
    STREAM_PUSH(0xBEEF0003u, 0);

    if (!poll_status_bit(STATUS_DONE_OUT0, 5000)) {
        uint32_t aw = se_rd(SE_AW_CNT) & 0xFu;
        uint32_t w  = se_rd(SE_W_CNT)  & 0xFu;
        uint32_t b  = se_rd(SE_B_CNT)  & 0xFu;
        *exit_reg = 0x80220000UL | (aw << 8) | (w << 4) | b;
        return 1;
    }

    asm volatile ("fence" ::: "memory");
    if (out_buf_j[0] != 0xBEEF0000u) { *exit_reg = 0x80230000UL | (out_buf_j[0] & 0xFFFFu); return 1; }
    if (out_buf_j[1] != 0xBEEF0001u) { *exit_reg = 0x80240000UL | (out_buf_j[1] & 0xFFFFu); return 1; }
    if (out_buf_j[2] != 0xBEEF0002u) { *exit_reg = 0x80250000UL | (out_buf_j[2] & 0xFFFFu); return 1; }
    if (out_buf_j[3] != 0xBEEF0003u) { *exit_reg = 0x80260000UL | (out_buf_j[3] & 0xFFFFu); return 1; }

    /* Phase K: concurrent stream.pop + stream.push (Bug B reproducer).
     *
     * Phases I (pop only) and J (push only) both pass; Phase F passed with
     * all three streams concurrent BUT push driven by MMIO. This phase
     * exercises the path that has historically hung: in0 read AND out0
     * write configured simultaneously, with the kernel inner-loop driving
     * BOTH pop and push through the custom-instruction path.
     *
     * Test: stream test_buf[0..3] (pattern from Phase D) through in0,
     * pipe each popped word straight to out_buf_k via stream.push.
     *
     * Expected: out_buf_k mirrors test_buf (0xCAFEBABE..0xCAFEBAC1) and
     * both done_in0 and done_out0 fire.
     *
     * Exit code encoding:
     *   0x8027_00SS   timeout — SS = STATUS[7:0] at giveup (bits 0..2 are
     *                            done_in0/in1/out0; bit 8 is busy; etc.)
     *   0x80280000..0x802B0000 | low16 — out_buf_k[i] mismatch
     */
    static volatile uint32_t out_buf_k[N_ELEMS] __attribute__((aligned(16)));
    out_buf_k[0] = 0;
    out_buf_k[1] = 0;
    out_buf_k[2] = 0;
    out_buf_k[3] = 0;
    asm volatile ("fence" ::: "memory");

    /* Refresh in0 descriptor (test_buf still holds 0xCAFEBABE..C1) */
    se_wr(SE_IN0_BASE_ADDR, (uint32_t)test_buf);
    se_wr(SE_IN0_ELEM_SIZE, 4);
    se_wr(SE_IN0_DIM,       1);
    se_wr(SE_IN0_BOUND0,    N_ELEMS);
    se_wr(SE_IN0_BOUND1,    0);
    se_wr(SE_IN0_BOUND2,    0);
    se_wr(SE_IN0_STRIDE0,   4);
    se_wr(SE_IN0_STRIDE1,   0);
    se_wr(SE_IN0_STRIDE2,   0);
    se_wr(SE_IN0_KROWS,     1);
    se_wr(SE_IN0_KCOLS,     1);
    se_wr(SE_IN0_REUSE_DIM, 3);

    /* Refresh out0 descriptor pointing at the new buffer */
    se_wr(SE_OUT0_BASE_ADDR, (uint32_t)out_buf_k);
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

    /* Arm both streams simultaneously */
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    /* Pop + push pipeline — unrolled to keep the .word encoding deterministic. */
    uint32_t k0, k1, k2, k3;
    STREAM_POP(k0, 0); STREAM_PUSH(k0, 0);
    STREAM_POP(k1, 0); STREAM_PUSH(k1, 0);
    STREAM_POP(k2, 0); STREAM_PUSH(k2, 0);
    STREAM_POP(k3, 0); STREAM_PUSH(k3, 0);

    /* Poll for BOTH done bits asserted; poll_status_bit() short-circuits on
     * any matching bit, so we do an inline (status & mask) == mask poll. */
    {
        const uint32_t want = STATUS_DONE_IN0 | STATUS_DONE_OUT0;
        int got = 0;
        for (int p = 0; p < DEBUG_POLL_LIMIT; p++) {
            if ((se_rd(SE_STATUS) & want) == want) { got = 1; break; }
            for (volatile int d = 0; d < 10; d++) {}
        }
        if (!got) {
            uint32_t s = se_rd(SE_STATUS) & 0xFFu;
            *exit_reg = 0x80270000UL | s;
            return 1;
        }
    }

    asm volatile ("fence" ::: "memory");
    if (out_buf_k[0] != 0xCAFEBABEu) { *exit_reg = 0x80280000UL | (out_buf_k[0] & 0xFFFFu); return 1; }
    if (out_buf_k[1] != 0xCAFEBABFu) { *exit_reg = 0x80290000UL | (out_buf_k[1] & 0xFFFFu); return 1; }
    if (out_buf_k[2] != 0xCAFEBAC0u) { *exit_reg = 0x802A0000UL | (out_buf_k[2] & 0xFFFFu); return 1; }
    if (out_buf_k[3] != 0xCAFEBAC1u) { *exit_reg = 0x802B0000UL | (out_buf_k[3] & 0xFFFFu); return 1; }

    /* Also ensure k0..k3 matched the source pattern, otherwise we drained
     * the in0 FIFO with foreign data. (k0..k3 should equal test_buf[0..3]
     * since they were the pop results.) */
    if (k0 != 0xCAFEBABEu) { *exit_reg = 0x802C0000UL | (k0 & 0xFFFFu); return 1; }
    if (k1 != 0xCAFEBABFu) { *exit_reg = 0x802D0000UL | (k1 & 0xFFFFu); return 1; }
    if (k2 != 0xCAFEBAC0u) { *exit_reg = 0x802E0000UL | (k2 & 0xFFFFu); return 1; }
    if (k3 != 0xCAFEBAC1u) { *exit_reg = 0x802F0000UL | (k3 & 0xFFFFu); return 1; }

    /* Phase L: stress concurrent pop+push at scale that fills write FIFO.
     *
     * FIFO_DEPTH=32; we drive 64 iterations so the backend MUST drain bursts
     * while the kernel keeps pushing. This is the actual scenario from the
     * mvt/jac1d kernels where the original Bug B was reported. If the
     * backpressure path between push_ready and the AXI write FSM has any
     * deadlock, this will hang.
     *
     * Source: src_buf_l[0..63] = 0xC0DE0000..C0DE003F
     * Dest:   out_buf_l[0..63], expected to equal source
     *
     * Exit codes:
     *   0x80300000 | (status & 0xFF)  — pop+push timeout (read STATUS for which done bit missing)
     *   0x80310000 | (idx)            — first mismatched out_buf_l[idx]
     *   0x80320000 | (idx)            — first mismatched popped value during the loop
     */
    #define L_ELEMS 64
    static volatile uint32_t src_buf_l[L_ELEMS] __attribute__((aligned(16)));
    static volatile uint32_t out_buf_l[L_ELEMS] __attribute__((aligned(16)));
    for (int i = 0; i < L_ELEMS; i++) src_buf_l[i] = 0xC0DE0000u | (uint32_t)i;
    for (int i = 0; i < L_ELEMS; i++) out_buf_l[i] = 0;
    asm volatile ("fence" ::: "memory");

    se_wr(SE_IN0_BASE_ADDR, (uint32_t)src_buf_l);
    se_wr(SE_IN0_ELEM_SIZE, 4);
    se_wr(SE_IN0_DIM,       1);
    se_wr(SE_IN0_BOUND0,    L_ELEMS);
    se_wr(SE_IN0_BOUND1,    0);
    se_wr(SE_IN0_BOUND2,    0);
    se_wr(SE_IN0_STRIDE0,   4);
    se_wr(SE_IN0_STRIDE1,   0);
    se_wr(SE_IN0_STRIDE2,   0);
    se_wr(SE_IN0_KROWS,     1);
    se_wr(SE_IN0_KCOLS,     1);
    se_wr(SE_IN0_REUSE_DIM, 3);

    se_wr(SE_OUT0_BASE_ADDR, (uint32_t)out_buf_l);
    se_wr(SE_OUT0_ELEM_SIZE, 4);
    se_wr(SE_OUT0_DIM,       1);
    se_wr(SE_OUT0_BOUND0,    L_ELEMS);
    se_wr(SE_OUT0_BOUND1,    0);
    se_wr(SE_OUT0_BOUND2,    0);
    se_wr(SE_OUT0_STRIDE0,   4);
    se_wr(SE_OUT0_STRIDE1,   0);
    se_wr(SE_OUT0_STRIDE2,   0);
    se_wr(SE_OUT0_KROWS,     1);
    se_wr(SE_OUT0_KCOLS,     1);
    se_wr(SE_OUT0_REUSE_DIM, 3);

    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0);
    se_wr(SE_CTRL, CTRL_CFG_IN0 | CTRL_CFG_OUT0 | CTRL_START);

    /* Tight pop->push loop. Each push will eventually stall on push_ready
     * once FIFO has 32 entries in flight; the backend's burst-of-4 drain
     * must release one slot per ~10-cycle AXI burst. */
    int loop_mismatch_idx = -1;
    for (int i = 0; i < L_ELEMS; i++) {
        uint32_t v;
        STREAM_POP(v, 0);
        if (v != (0xC0DE0000u | (uint32_t)i)) {
            if (loop_mismatch_idx < 0) loop_mismatch_idx = i;
        }
        STREAM_PUSH(v, 0);
    }

    if (loop_mismatch_idx >= 0) {
        *exit_reg = 0x80320000UL | ((uint32_t)loop_mismatch_idx & 0xFFFFu);
        return 1;
    }

    /* Both done bits must rise */
    {
        const uint32_t want = STATUS_DONE_IN0 | STATUS_DONE_OUT0;
        int got = 0;
        for (int p = 0; p < DEBUG_POLL_LIMIT; p++) {
            if ((se_rd(SE_STATUS) & want) == want) { got = 1; break; }
            for (volatile int d = 0; d < 10; d++) {}
        }
        if (!got) {
            uint32_t s = se_rd(SE_STATUS) & 0xFFu;
            *exit_reg = 0x80300000UL | s;
            return 1;
        }
    }

    asm volatile ("fence" ::: "memory");
    for (int i = 0; i < L_ELEMS; i++) {
        if (out_buf_l[i] != (0xC0DE0000u | (uint32_t)i)) {
            *exit_reg = 0x80310000UL | ((uint32_t)i & 0xFFFFu);
            return 1;
        }
    }

    *exit_reg = (fail_count == 0) ? EXIT_PASS : EXIT_FAIL;
    return (fail_count == 0) ? 0 : 1;
}
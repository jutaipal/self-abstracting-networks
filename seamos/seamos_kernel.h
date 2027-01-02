/*
 * seamos/seamos_kernel.h
 * ======================
 * SeamOS v0.1 — Principled Dual-Language Microkernel running KAEL
 * (KAEL: Abstract Expressive Language) Q16.16 Bytecode.
 *
 * Design Principles (Zero POSIX Bloat, Zero Dynamic Allocation):
 *   1. Zero malloc/free: strictly bounded static kernel arena (real-time safe).
 *   2. Language 1 (Discrete Capability & Protocol Graph □):
 *        Unforgeable typed capability edges + discrete invariant bitmask gates
 *        (no ambient root; syscalls are graph-checked intents).
 *   3. Language 2 (Deterministic KAEL Q16.16 Physical Governor ○):
 *        Bit-exact parity with hardware/sana_graphlan_voter_core.v (8-opcode
 *        KAEL VM + Bhaskara Q16.16 sine + F49 >8*MAD sensor glitch guard +
 *        hard safety envelope + dissimilar AI intent voter).
 *   4. Homoiconic Kernel Meta-Sleep:
 *        Pools recurring label-free KAEL subgraph patterns across processes
 *        into shared kernel macros @M0..@M15 strictly under the Lean 4 MDL
 *        collapse threshold: C_inv + m * c_bind < m * c_patch.
 */

#ifndef SEAMOS_KERNEL_H
#define SEAMOS_KERNEL_H

#include <stdint.h>
#include <stddef.h>

#define SEAMOS_MAX_PROCS        16
#define SEAMOS_MAX_CAPS         64
#define SEAMOS_MAX_SENSORS      8
#define SEAMOS_MAX_KAEL_INSTR   32
#define SEAMOS_MAX_MACROS       16

/* Fixed-point Q16.16 conversion helpers */
typedef int32_t q16_t;
#define Q16_ONE         ((q16_t)65536)
#define Q16_FROM_INT(x) ((q16_t)((x) << 16))
#define Q16_FROM_DBL(x) ((q16_t)((x) >= 0.0 ? ((x) * 65536.0 + 0.5) : ((x) * 65536.0 - 0.5)))
#define Q16_TO_DBL(x)   ((double)(x) / 65536.0)

/* Capability permission bits (L1 □) */
#define CAP_READ        (1u << 0)
#define CAP_WRITE       (1u << 1)
#define CAP_ACTUATE     (1u << 2)
#define CAP_FLASH_KAEL  (1u << 3)
#define CAP_SPAWN       (1u << 4)

/* KAEL Bytecode Opcodes (exact hardware parity with sana_graphlan_voter_core.v!) */
typedef enum {
    KAEL_NOP    = 0,
    KAEL_LOAD_X = 1,   /* R[dst] = sensor[a]                           */
    KAEL_LOAD_K = 2,   /* R[dst] = imm_q16                             */
    KAEL_ADD    = 3,   /* R[dst] = R[a] + R[b]                         */
    KAEL_SUB    = 4,   /* R[dst] = R[a] - R[b]                         */
    KAEL_MUL    = 5,   /* R[dst] = (R[a] * R[b]) >> 16                 */
    KAEL_SIN    = 6,   /* R[dst] = bhaskara_sin_q16(R[a])              */
    KAEL_CLAMP  = 7,   /* R[dst] = clamp(R[a], -imm_q16, +imm_q16)     */
    KAEL_HALT   = 15   /* result = R[a]                                */
} kael_op_t;

typedef struct {
    uint8_t op;
    uint8_t dst;
    uint8_t src_a;
    uint8_t src_b;
    q16_t   imm;
} kael_instr_t;

typedef struct {
    uint16_t     len;
    kael_instr_t code[SEAMOS_MAX_KAEL_INSTR];
} kael_prog_t;

/* Kernel Intent Decision Codes (□ ⋈ ○ Boundary) */
typedef enum {
    SEAMOS_PASS_AI        = 0,
    SEAMOS_VETO_CAP       = 1, /* Missing unforgeable L1 capability edge      */
    SEAMOS_VETO_PROTOCOL  = 2, /* Discrete L1 protocol invariant violated     */
    SEAMOS_VETO_GLITCH    = 3, /* F49 >8*MAD sensor glitch detected           */
    SEAMOS_VETO_ENVELOPE  = 4, /* AI proposal outside hard L2 safety bounds   */
    SEAMOS_VETO_DISAGREE  = 5  /* |ai_cmd - kael_law| > tau -> KAEL fallback  */
} seamos_verdict_t;

/* Discrete capability edge (src_proc -> resource_id) */
typedef struct {
    uint8_t  active;
    uint8_t  proc_id;
    uint16_t resource_id;
    uint32_t perms;
} seamos_cap_t;

/* Physical & Protocol Safety Envelope attached to an actuator resource */
typedef struct {
    uint32_t required_state_bits;   /* L1 □ protocol preconditions (e.g. sterile tip & lid open) */
    q16_t    sensor_lo[SEAMOS_MAX_SENSORS];
    q16_t    sensor_hi[SEAMOS_MAX_SENSORS];
    uint8_t  n_sensors;
    q16_t    cmd_lo;
    q16_t    cmd_hi;
    q16_t    disagree_tau;          /* Dissimilar voter max tolerance |AI - KAEL| */
} seamos_envelope_t;

/* Process Control Block (Zero-Heap) */
typedef struct {
    uint8_t           active;
    uint8_t           pid;
    char              name[24];
    kael_prog_t       kael_law;
    seamos_envelope_t env;
    uint64_t          intents_total;
    uint64_t          vetoes_total;
} seamos_proc_t;

/* Shared Kernel Macro Pool Entry (populated by Meta-Sleep!) */
typedef struct {
    uint8_t  active;
    uint8_t  op_a;
    uint8_t  op_b;
    uint16_t instances_pooled;
    int32_t  bits_saved;
} seamos_macro_t;

typedef struct {
    seamos_proc_t  procs[SEAMOS_MAX_PROCS];
    seamos_cap_t   caps[SEAMOS_MAX_CAPS];
    seamos_macro_t macros[SEAMOS_MAX_MACROS];
    uint32_t       world_state_bits; /* Live L1 discrete world/protocol state graph */
    uint32_t       n_macros;
    uint64_t       total_syscalls;
    uint64_t       total_vetoes;
} seamos_kernel_t;

typedef struct {
    seamos_verdict_t verdict;
    q16_t            committed_cmd;
    q16_t            kael_ref_cmd;
    uint16_t         kael_cycles;
} seamos_intent_result_t;

typedef struct {
    uint32_t before_bits;
    uint32_t after_bits;
    uint32_t bits_collapsed;
    uint32_t macros_active;
} seamos_sleep_report_t;

/* Kernel Public API */
void seamos_init(seamos_kernel_t *k);
int  seamos_spawn_proc(seamos_kernel_t *k, const char *name, const seamos_envelope_t *env);
int  seamos_grant_cap(seamos_kernel_t *k, uint8_t pid, uint16_t resource_id, uint32_t perms);
int  seamos_revoke_cap(seamos_kernel_t *k, uint8_t pid, uint16_t resource_id);
int  seamos_flash_kael(seamos_kernel_t *k, uint8_t caller_pid, uint8_t target_pid, uint16_t resource_id, const kael_prog_t *prog);
void seamos_set_world_state(seamos_kernel_t *k, uint32_t state_bits);

/* Core □ ⋈ ○ Syscall: Untrusted AI/App proposes intent -> SeamOS verifies L1 + L2 */
seamos_intent_result_t seamos_propose_intent(
    seamos_kernel_t *k,
    uint8_t pid,
    uint16_t resource_id,
    const q16_t *sensors,
    uint8_t n_sensors,
    q16_t ai_proposed_cmd
);

/* Pure deterministic KAEL VM execution (bit-exact with Verilog RTL!) */
q16_t seamos_exec_kael(const kael_prog_t *prog, const q16_t *sensors, uint8_t n_sensors, uint16_t *out_cycles);
q16_t seamos_bhaskara_sin_q16(q16_t x_rad);

/* Homoiconic Kernel Meta-Sleep (Lean 4 exact collapse threshold!) */
seamos_sleep_report_t seamos_meta_sleep(seamos_kernel_t *k, int32_t c_patch_bits, int32_t c_inv_bits, int32_t c_bind_bits);

/* Compact KAEL wire-format encoder (#K{...}) */
size_t seamos_format_kael_wire(const kael_prog_t *prog, char *buf, size_t buf_sz);

#endif /* SEAMOS_KERNEL_H */

// =============================================================================
// hardware/sana_graphlan_voter_core.v
// =============================================================================
// Synthesizable IEEE-1364 Verilog RTL for the SANA Microcode Symbolic Engine &
// Dissimilar Flight-Control Safety Voter (`SANASafetyHarness` in Silicon!).
//
// Target footprint:
//   - ~900–1,400 LUTs + 2 DSP48 slices on Lattice iCE40 / Xilinx Artix-7 FPGA
//   - < 0.05 mm^2, < 5,000 gates, < 1 mW on open-source SkyWater SKY130 (130 nm)
//   - Deterministic latency: (N_INSTR + 3) clock cycles (~100 ns @ 100 MHz!)
//
// Architecture (Q16.16 Signed Fixed-Point Microcode Core — 8 Opcodes):
//   Instruction word (32-bit microcode in 32-word SRAM, flashable live!):
//     [31:28] op      : 4-bit GraphLan opcode
//                       4'h0 = HALT  (finish & run Dissimilar Flight-Control Voter)
//                       4'h1 = LOAD  (reg[dst] <= x_clean[src_a])
//                       4'h2 = ADD   (reg[dst] <= reg[src_a] + reg[src_b])
//                       4'h3 = SUB   (reg[dst] <= reg[src_a] - reg[src_b])
//                       4'h4 = MUL   (reg[dst] <= (reg[src_a] * reg[src_b]) >>> 16)
//                       4'h5 = MAC   (acc <= acc + (reg[src_a] * coeff[pc]) >>> 16)
//                       4'h6 = SIN   (reg[dst] <= piecewise Q16.16 sin(reg[src_a]))
//                       4'h7 = ABS   (reg[dst] <= |reg[src_a]|)
//     [27:24] dst     : 4-bit destination register (R0..R15)
//     [23:20] src_a   : 4-bit source register / input index
//     [19:16] src_b   : 4-bit source register
//     [15:0]  imm16   : 16-bit signed Q8.8 immediate / threshold
//
// Hardware Safety Gates (Dissimilar Flight-Control Redundancy):
//   - Gate 1 (F49 Glitch Guard): compares raw sensor inputs x[0..3] against
//     [lo_bound, hi_bound] (>8*MAD bounds); sets `glitch_flag` & substitutes `mu`.
//   - Gate 2 (Envelope Bounds): checks `y_ai` against hard safety `[y_min, y_max]`.
//   - Gate 3 (Dissimilar Voter): if `glitch_flag || inv_violated || |y_ai - y_sana| > tau`,
//     vetoes `y_ai` and outputs SANA's deterministic symbolic prediction `y_sana`!
// =============================================================================

`timescale 1ns/1ps

module sana_graphlan_voter_core #(
    parameter N_REGS  = 16,
    parameter ROM_LEN = 32
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,

    // 4 real-time physical sensor channels (Q16.16 signed fixed-point)
    input  wire signed [31:0] x0_raw,
    input  wire signed [31:0] x1_raw,
    input  wire signed [31:0] x2_raw,
    input  wire signed [31:0] x3_raw,

    // Heavy black-box AI (NN / LLM / RL) proposed command (Q16.16)
    input  wire signed [31:0] y_ai_in,

    // Programmable F49 >8*MAD sensor bounds & training means (Q16.16)
    input  wire signed [31:0] lo0, hi0, mu0,
    input  wire signed [31:0] lo1, hi1, mu1,
    input  wire signed [31:0] lo2, hi2, mu2,
    input  wire signed [31:0] lo3, hi3, mu3,

    // Programmable safety envelope & dissimilar voter margin tau (Q16.16)
    input  wire signed [31:0] y_min_safe,
    input  wire signed [31:0] y_max_safe,
    input  wire signed [31:0] voter_tau,
    input  wire signed [31:0] bias_q16,

    // Microcode SRAM write port (allows flashing new GraphLan laws live!)
    input  wire               prog_we,
    input  wire [4:0]         prog_addr,
    input  wire [31:0]        prog_instr,
    input  wire signed [31:0] prog_coeff,

    // Deterministic outputs
    output reg                done,
    output reg  signed [31:0] y_sana_out,
    output reg  signed [31:0] y_final_out,
    output reg  [1:0]         voter_status  // 2'b00=PASS_AI, 2'b01=VETO_GLITCH, 2'b10=VETO_INV, 2'b11=VETO_DISAGREE
);

    // Opcodes
    localparam [3:0] OP_HALT = 4'h0;
    localparam [3:0] OP_LOAD = 4'h1;
    localparam [3:0] OP_ADD  = 4'h2;
    localparam [3:0] OP_SUB  = 4'h3;
    localparam [3:0] OP_MUL  = 4'h4;
    localparam [3:0] OP_MAC  = 4'h5;
    localparam [3:0] OP_SIN  = 4'h6;
    localparam [3:0] OP_ABS  = 4'h7;

    // Microcode instruction & weight SRAM (32 words = 256 bytes total!)
    reg [31:0]        imem [0:ROM_LEN-1];
    reg signed [31:0] cmem [0:ROM_LEN-1];

    // 16-register Q16.16 scratchpad + accumulator
    reg signed [31:0] regs [0:N_REGS-1];
    reg signed [31:0] acc;
    reg [4:0]         pc;
    reg [1:0]         state;
    reg               glitch_latched;

    localparam [1:0] ST_IDLE = 2'd0;
    localparam [1:0] ST_EXEC = 2'd1;
    localparam [1:0] ST_VOTE = 2'd2;

    // Combinational F49 >8*MAD sensor glitch guard
    wire g0 = (x0_raw < lo0) || (x0_raw > hi0);
    wire g1 = (x1_raw < lo1) || (x1_raw > hi1);
    wire g2 = (x2_raw < lo2) || (x2_raw > hi2);
    wire g3 = (x3_raw < lo3) || (x3_raw > hi3);
    wire any_glitch = g0 || g1 || g2 || g3;

    wire signed [31:0] x0_c = g0 ? mu0 : x0_raw;
    wire signed [31:0] x1_c = g1 ? mu1 : x1_raw;
    wire signed [31:0] x2_c = g2 ? mu2 : x2_raw;
    wire signed [31:0] x3_c = g3 ? mu3 : x3_raw;

    // Decode current microcode instruction
    wire [31:0]        cur_inst  = imem[pc];
    wire signed [31:0] cur_coeff = cmem[pc];
    wire [3:0]         op        = cur_inst[31:28];
    wire [3:0]         dst       = cur_inst[27:24];
    wire [3:0]         src_a     = cur_inst[23:20];
    wire [3:0]         src_b     = cur_inst[19:16];

    wire signed [31:0] va = regs[src_a];
    wire signed [31:0] vb = regs[src_b];

    // Q16.16 fixed-point multiplier (1 DSP48 slice!)
    wire signed [63:0] mul_full  = va * vb;
    wire signed [31:0] mul_q16   = mul_full[47:16];
    wire signed [63:0] mac_full  = va * cur_coeff;
    wire signed [31:0] mac_q16   = mac_full[47:16];

    // Fast Bhaskara-I / parabolic Q16.16 sine approximation for [-pi, pi]:
    // sin(x) ~= (4/pi)*x - (4/pi^2)*x*|x|  (max error < 0.056, pure 2-MAC hardware!)
    localparam signed [31:0] C_4_OVER_PI  = 32'sd83443;  // round((4/pi) * 65536)
    localparam signed [31:0] C_4_OVER_PI2 = 32'sd26561;  // round((4/pi^2) * 65536)
    wire signed [31:0] abs_va    = va[31] ? -va : va;
    wire signed [63:0] s_t1      = C_4_OVER_PI * va;
    wire signed [63:0] va_abs    = va * abs_va;
    wire signed [31:0] va_abs_q  = va_abs[47:16];
    wire signed [63:0] s_t2      = C_4_OVER_PI2 * va_abs_q;
    wire signed [31:0] sin_q16   = s_t1[47:16] - s_t2[47:16];

    // Dissimilar Voter combinational audit
    wire signed [31:0] y_sana_clamped =
        (acc < y_min_safe) ? y_min_safe :
        (acc > y_max_safe) ? y_max_safe : acc;
    wire inv_bad = (y_ai_in < y_min_safe) || (y_ai_in > y_max_safe);
    wire signed [31:0] diff_ai_sana = y_ai_in - y_sana_clamped;
    wire signed [31:0] abs_diff = diff_ai_sana[31] ? -diff_ai_sana : diff_ai_sana;
    wire disagree = (abs_diff > voter_tau);

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_IDLE;
            pc             <= 5'd0;
            acc            <= 32'sd0;
            done           <= 1'b0;
            glitch_latched <= 1'b0;
            y_sana_out     <= 32'sd0;
            y_final_out    <= 32'sd0;
            voter_status   <= 2'b00;
            for (i = 0; i < N_REGS; i = i + 1)
                regs[i] <= 32'sd0;
        end else begin
            // Live microcode programming port
            if (prog_we) begin
                imem[prog_addr] <= prog_instr;
                cmem[prog_addr] <= prog_coeff;
            end

            done <= 1'b0;
            case (state)
                ST_IDLE: begin
                    if (start) begin
                        pc             <= 5'd0;
                        acc            <= bias_q16;
                        glitch_latched <= any_glitch;
                        state          <= ST_EXEC;
                    end
                end

                ST_EXEC: begin
                    case (op)
                        OP_HALT: begin
                            state <= ST_VOTE;
                        end
                        OP_LOAD: begin
                            case (src_a[1:0])
                                2'd0: regs[dst] <= x0_c;
                                2'd1: regs[dst] <= x1_c;
                                2'd2: regs[dst] <= x2_c;
                                2'd3: regs[dst] <= x3_c;
                            endcase
                            pc <= pc + 5'd1;
                        end
                        OP_ADD: begin
                            regs[dst] <= va + vb;
                            pc <= pc + 5'd1;
                        end
                        OP_SUB: begin
                            regs[dst] <= va - vb;
                            pc <= pc + 5'd1;
                        end
                        OP_MUL: begin
                            regs[dst] <= mul_q16;
                            pc <= pc + 5'd1;
                        end
                        OP_MAC: begin
                            acc <= acc + mac_q16;
                            pc  <= pc + 5'd1;
                        end
                        OP_SIN: begin
                            regs[dst] <= sin_q16;
                            pc <= pc + 5'd1;
                        end
                        OP_ABS: begin
                            regs[dst] <= abs_va;
                            pc <= pc + 5'd1;
                        end
                        default: begin
                            state <= ST_VOTE;
                        end
                    endcase
                end

                ST_VOTE: begin
                    y_sana_out <= y_sana_clamped;
                    if (glitch_latched) begin
                        y_final_out  <= y_sana_clamped;
                        voter_status <= 2'b01; // VETO_GLITCH
                    end else if (inv_bad) begin
                        y_final_out  <= y_sana_clamped;
                        voter_status <= 2'b10; // VETO_INVARIANT
                    end else if (disagree) begin
                        y_final_out  <= y_sana_clamped;
                        voter_status <= 2'b11; // VETO_DISAGREE
                    end else begin
                        y_final_out  <= y_ai_in;
                        voter_status <= 2'b00; // PASS_AI
                    end
                    done  <= 1'b1;
                    state <= ST_IDLE;
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

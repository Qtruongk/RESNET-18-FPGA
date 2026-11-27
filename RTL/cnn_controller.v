`timescale 1ns / 1ps
`include "quant_config.vh"

module cnn_controller #(
    parameter TOTAL_LAYERS = 22
)(
    input  wire                   clk,
    input  wire                   rst,

    // Host / SoC System Interface
    input  wire                   start,
    output reg                    done,
    output reg  [3:0]             pred_class,

    // Compute Core Control Interface
    output reg                    core_start,
    input  wire                   core_done,
    output reg  [11:0]            cfg_k,
    output reg  [7:0]             cfg_tile_m,
    output reg  [7:0]             cfg_tile_n,

    // Memory Ping-Pong Management
    output reg                    ub_bank_sel,

    // Post-Processing Unit Parameters for Current Layer
    output reg  signed [15:0]     mult_scale,
    output reg  [4:0]             shift_amt,
    output reg                    res_en,
    output reg                    relu_en,

    // Global Average Pooling Interface
    output reg                    gap_start,
    input  wire                   gap_done,

    // Argmax Interface
    output reg                    argmax_start,
    input  wire                   argmax_done,
    input  wire [3:0]             argmax_class,

    // Diagnostic / Status Outputs
    output reg  [4:0]             layer_idx,
    output reg  [2:0]             stage_id
);

    // =========================================================================
    // FSM State Encoding
    // =========================================================================
    localparam [2:0] ST_IDLE       = 3'd0;
    localparam [2:0] ST_LAYER_INIT = 3'd1;
    localparam [2:0] ST_LAYER_RUN  = 3'd2;
    localparam [2:0] ST_GAP_RUN    = 3'd3;
    localparam [2:0] ST_ARGMAX_RUN = 3'd4;
    localparam [2:0] ST_DONE       = 3'd5;

    reg [2:0] state, next_state;

    // -------------------------------------------------------------------------
    // 1. State Register
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (rst) begin
            state <= ST_IDLE;
        end else begin
            state <= next_state;
        end
    end

    // -------------------------------------------------------------------------
    // 2. Next State Logic
    // -------------------------------------------------------------------------
    always @(*) begin
        next_state = state;
        case (state)
            ST_IDLE: begin
                if (start)
                    next_state = ST_LAYER_INIT;
                else
                    next_state = ST_IDLE;
            end

            ST_LAYER_INIT: begin
                if (layer_idx == 5'd20) // GAP Layer
                    next_state = ST_GAP_RUN;
                else if (layer_idx == 5'd22) // Argmax Layer
                    next_state = ST_ARGMAX_RUN;
                else
                    next_state = ST_LAYER_RUN;
            end

            ST_LAYER_RUN: begin
                if (core_done) begin
                    next_state = ST_LAYER_INIT;
                end else begin
                    next_state = ST_LAYER_RUN;
                end
            end

            ST_GAP_RUN: begin
                if (gap_done)
                    next_state = ST_LAYER_INIT; // Advance to FC layer (Layer 22)
                else
                    next_state = ST_GAP_RUN;
            end

            ST_ARGMAX_RUN: begin
                if (argmax_done)
                    next_state = ST_DONE;
                else
                    next_state = ST_ARGMAX_RUN;
            end

            ST_DONE: begin
                if (!start)
                    next_state = ST_IDLE;
                else
                    next_state = ST_DONE;
            end

            default: next_state = ST_IDLE;
        endcase
    end

    // -------------------------------------------------------------------------
    // 3. Layer Configuration & Datapath Dispatching
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (rst) begin
            layer_idx    <= 5'd0;
            stage_id     <= 3'd0;
            done         <= 1'b0;
            core_start   <= 1'b0;
            gap_start    <= 1'b0;
            argmax_start <= 1'b0;
            ub_bank_sel  <= 1'b0;
            pred_class   <= 4'd0;
            cfg_k        <= 12'd4;
            cfg_tile_m   <= 8'd2;
            cfg_tile_n   <= 8'd2;
            mult_scale   <= 16'd0;
            shift_amt    <= 5'd0;
            res_en       <= 1'b0;
            relu_en      <= 1'b1;
        end else begin
            core_start   <= 1'b0;
            gap_start    <= 1'b0;
            argmax_start <= 1'b0;

            case (state)
                ST_IDLE: begin
                    layer_idx   <= 5'd0;
                    stage_id    <= 3'd0;
                    done        <= 1'b0;
                    ub_bank_sel <= 1'b0;
                end

                ST_LAYER_INIT: begin
                    // Toggle Ping-Pong buffer bank for each convolution layer
                    if (layer_idx > 0) begin
                        ub_bank_sel <= ~ub_bank_sel;
                    end

                    // Lookup layer specific quantization and tiling parameters
                    case (layer_idx)
                        // Layer 0: Stem Conv1 (64x64, 1-ch -> 64-ch, 3x3)
                        5'd0: begin
                            stage_id   <= 3'd0;
                            mult_scale <= STEM_CONV1_M_CONV1;
                            shift_amt  <= STEM_CONV1_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b1;
                            cfg_k      <= 12'd9;
                            cfg_tile_m <= 8'd4;
                            cfg_tile_n <= 8'd4;
                            core_start <= 1'b1;
                        end

                        // Layer 1..4: Stage 1 (2 BasicBlocks, 64-ch, 64x64)
                        5'd1: begin
                            stage_id   <= 3'd1;
                            mult_scale <= S1B0_M_CONV1;
                            shift_amt  <= S1B0_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd2: begin
                            mult_scale <= S1B0_M_CONV2;
                            shift_amt  <= S1B0_S_CONV2[4:0];
                            res_en     <= 1'b1; // Residual add
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd3: begin
                            mult_scale <= S1B1_M_CONV1;
                            shift_amt  <= S1B1_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd4: begin
                            mult_scale <= S1B1_M_CONV2;
                            shift_amt  <= S1B1_S_CONV2[4:0];
                            res_en     <= 1'b1;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end

                        // Layer 5..9: Stage 2 (2 BasicBlocks, 128-ch, 32x32, stride 2)
                        5'd5: begin
                            stage_id   <= 3'd2;
                            mult_scale <= S2B0_M_CONV1;
                            shift_amt  <= S2B0_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd6: begin
                            mult_scale <= S2B0_M_SC;
                            shift_amt  <= S2B0_S_SC[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b0;
                            core_start <= 1'b1;
                        end
                        5'd7: begin
                            mult_scale <= S2B0_M_CONV2;
                            shift_amt  <= S2B0_S_CONV2[4:0];
                            res_en     <= 1'b1;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd8: begin
                            mult_scale <= S2B1_M_CONV1;
                            shift_amt  <= S2B1_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd9: begin
                            mult_scale <= S2B1_M_CONV2;
                            shift_amt  <= S2B1_S_CONV2[4:0];
                            res_en     <= 1'b1;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end

                        // Layer 10..14: Stage 3 (2 BasicBlocks, 256-ch, 16x16, stride 2)
                        5'd10: begin
                            stage_id   <= 3'd3;
                            mult_scale <= S3B0_M_CONV1;
                            shift_amt  <= S3B0_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd11: begin
                            mult_scale <= S3B0_M_SC;
                            shift_amt  <= S3B0_S_SC[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b0;
                            core_start <= 1'b1;
                        end
                        5'd12: begin
                            mult_scale <= S3B0_M_CONV2;
                            shift_amt  <= S3B0_S_CONV2[4:0];
                            res_en     <= 1'b1;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd13: begin
                            mult_scale <= S3B1_M_CONV1;
                            shift_amt  <= S3B1_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd14: begin
                            mult_scale <= S3B1_M_CONV2;
                            shift_amt  <= S3B1_S_CONV2[4:0];
                            res_en     <= 1'b1;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end

                        // Layer 15..19: Stage 4 (2 BasicBlocks, 512-ch, 8x8, stride 2)
                        5'd15: begin
                            stage_id   <= 3'd4;
                            mult_scale <= S4B0_M_CONV1;
                            shift_amt  <= S4B0_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd16: begin
                            mult_scale <= S4B0_M_SC;
                            shift_amt  <= S4B0_S_SC[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b0;
                            core_start <= 1'b1;
                        end
                        5'd17: begin
                            mult_scale <= S4B0_M_CONV2;
                            shift_amt  <= S4B0_S_CONV2[4:0];
                            res_en     <= 1'b1;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd18: begin
                            mult_scale <= S4B1_M_CONV1;
                            shift_amt  <= S4B1_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end
                        5'd19: begin
                            mult_scale <= S4B1_M_CONV2;
                            shift_amt  <= S4B1_S_CONV2[4:0];
                            res_en     <= 1'b1;
                            relu_en    <= 1'b1;
                            core_start <= 1'b1;
                        end

                        // Layer 20: Global Average Pooling Trigger (8x8 -> 1x1x512)
                        5'd20: begin
                            gap_start <= 1'b1;
                        end

                        // Layer 21: Fully Connected Layer (512 -> 9)
                        5'd21: begin
                            mult_scale <= FC_OUT_M_CONV1;
                            shift_amt  <= FC_OUT_S_CONV1[4:0];
                            res_en     <= 1'b0;
                            relu_en    <= 1'b0; // No ReLU on logits
                            cfg_k      <= 12'd512;
                            cfg_tile_m <= 8'd1;
                            cfg_tile_n <= 8'd1;
                            core_start <= 1'b1;
                        end

                        // Layer 22: Argmax Trigger
                        5'd22: begin
                            argmax_start <= 1'b1;
                        end
                    endcase
                end

                ST_LAYER_RUN: begin
                    if (core_done) begin
                        layer_idx <= layer_idx + 1;
                    end
                end

                ST_GAP_RUN: begin
                    if (gap_done) begin
                        layer_idx <= layer_idx + 1;
                    end
                end

                ST_ARGMAX_RUN: begin
                    if (argmax_done) begin
                        pred_class <= argmax_class;
                    end
                end

                ST_DONE: begin
                    done <= 1'b1;
                end
            endcase
        end
    end

endmodule

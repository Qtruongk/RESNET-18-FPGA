`timescale 1ns / 1ps

module controller_fsm #(
    parameter ROWS       = 4,
    parameter COLS       = 4,
    parameter ADDR_WIDTH = 10
)(
    input  wire                   clk,
    input  wire                   rst,
    input  wire                   start,
    input  wire [11:0]            cfg_k,
    input  wire [7:0]             cfg_tile_m,
    input  wire [7:0]             cfg_tile_n,
    output wire                   idle,
    output reg                    done,
    output reg                    rd_en_a,
    output reg                    rd_en_b,
    output reg  [ADDR_WIDTH-1:0]  rd_addr_a,
    output reg  [ADDR_WIDTH-1:0]  rd_addr_b,
    output reg                    accumulate_done,
    output reg                    shift_en,
    output reg                    post_valid_in,
    input  wire                   post_valid_out,
    output wire                   wr_en_c,
    output reg  [ADDR_WIDTH-1:0]  wr_addr_c
);

    // =========================================================================
    // State Definitions
    // =========================================================================
    localparam [2:0] S_IDLE       = 3'd0;
    localparam [2:0] S_COMPUTE    = 3'd1;
    localparam [2:0] S_FLUSH      = 3'd2;
    localparam [2:0] S_DRAIN      = 3'd3;
    localparam [2:0] S_NEXT_TILE  = 3'd4;
    localparam [2:0] S_WAIT_DRAIN = 3'd5;
    localparam [2:0] S_DONE       = 3'd6;

    reg [2:0] state, next_state;

    assign idle = (state == S_IDLE);

    // Pipeline Flush Latency formula:
    // T_flush = 1 (BRAM read) + (ROWS - 1) + (COLS - 1) (Skew + Systolic traversal) + 1 (PE Stage 1 Mul)
    // T_flush = ROWS + COLS
    localparam [7:0] T_FLUSH = ROWS + COLS;

    // Loop & Helper Counters
    reg [11:0] k_cnt;
    reg [7:0]  tile_m;
    reg [7:0]  tile_n;
    reg [7:0]  flush_cnt;
    reg [7:0]  drain_cnt;
    reg [3:0]  wait_cnt;

    // Automatic write-back enable driven directly by post-processing valid
    assign wr_en_c = post_valid_out;

    // =========================================================================
    // 1. State Register (Synchronous Active-High Reset)
    // =========================================================================
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
        end else begin
            state <= next_state;
        end
    end

    // =========================================================================
    // 2. Next State Logic
    // =========================================================================
    always @(*) begin
        next_state = state;
        case (state)
            S_IDLE: begin
                if (start)
                    next_state = S_COMPUTE;
                else
                    next_state = S_IDLE;
            end

            S_COMPUTE: begin
                if (k_cnt == cfg_k - 1)
                    next_state = S_FLUSH;
                else
                    next_state = S_COMPUTE;
            end

            S_FLUSH: begin
                if (flush_cnt == T_FLUSH - 1)
                    next_state = S_DRAIN;
                else
                    next_state = S_FLUSH;
            end

            S_DRAIN: begin
                if (drain_cnt == ROWS)
                    next_state = S_NEXT_TILE;
                else
                    next_state = S_DRAIN;
            end

            S_NEXT_TILE: begin
                if ((tile_n == cfg_tile_n - 1) && (tile_m == cfg_tile_m - 1))
                    next_state = S_WAIT_DRAIN;
                else
                    next_state = S_COMPUTE;
            end

            S_WAIT_DRAIN: begin
                // Wait for the 3-cycle post_proc_array pipeline to complete write-backs
                if (wait_cnt == 4'd5)
                    next_state = S_DONE;
                else
                    next_state = S_WAIT_DRAIN;
            end

            S_DONE: begin
                if (!start)
                    next_state = S_IDLE;
                else
                    next_state = S_DONE;
            end

            default: next_state = S_IDLE;
        endcase
    end

    // =========================================================================
    // 3. Datapath & Counter Control
    // =========================================================================
    always @(posedge clk) begin
        if (rst) begin
            k_cnt           <= 12'd0;
            tile_m          <= 8'd0;
            tile_n          <= 8'd0;
            flush_cnt       <= 8'd0;
            drain_cnt       <= 8'd0;
            wait_cnt        <= 4'd0;
            rd_en_a         <= 1'b0;
            rd_en_b         <= 1'b0;
            rd_addr_a       <= {ADDR_WIDTH{1'b0}};
            rd_addr_b       <= {ADDR_WIDTH{1'b0}};
            accumulate_done <= 1'b0;
            shift_en        <= 1'b0;
            post_valid_in   <= 1'b0;
            done            <= 1'b0;
            wr_addr_c       <= {ADDR_WIDTH{1'b0}};
        end else begin
            case (state)
                S_IDLE: begin
                    k_cnt           <= 12'd0;
                    tile_m          <= 8'd0;
                    tile_n          <= 8'd0;
                    flush_cnt       <= 8'd0;
                    drain_cnt       <= 8'd0;
                    wait_cnt        <= 4'd0;
                    rd_en_a         <= 1'b0;
                    rd_en_b         <= 1'b0;
                    accumulate_done <= 1'b0;
                    shift_en        <= 1'b0;
                    post_valid_in   <= 1'b0;
                    done            <= 1'b0;
                    if (start) begin
                        wr_addr_c <= {ADDR_WIDTH{1'b0}};
                    end
                end

                S_COMPUTE: begin
                    rd_en_a   <= 1'b1;
                    rd_en_b   <= 1'b1;
                    rd_addr_a <= tile_m * cfg_k + k_cnt;
                    rd_addr_b <= tile_n * cfg_k + k_cnt;

                    if (k_cnt == cfg_k - 1) begin
                        k_cnt <= 12'd0;
                    end else begin
                        k_cnt <= k_cnt + 1;
                    end
                end

                S_FLUSH: begin
                    rd_en_a <= 1'b0;
                    rd_en_b <= 1'b0;
                    if (flush_cnt == T_FLUSH - 1) begin
                        flush_cnt <= 8'd0;
                    end else begin
                        flush_cnt <= flush_cnt + 1;
                    end
                end

                S_DRAIN: begin
                    if (drain_cnt == 0) begin
                        accumulate_done <= 1'b1;
                        shift_en        <= 1'b0;
                        post_valid_in   <= 1'b0;
                    end else begin
                        accumulate_done <= 1'b0;
                        shift_en        <= (drain_cnt < ROWS) ? 1'b1 : 1'b0;
                        post_valid_in   <= 1'b1;
                    end

                    if (drain_cnt == ROWS) begin
                        drain_cnt <= 8'd0;
                    end else begin
                        drain_cnt <= drain_cnt + 1;
                    end
                end

                S_NEXT_TILE: begin
                    accumulate_done <= 1'b0;
                    shift_en        <= 1'b0;
                    post_valid_in   <= 1'b0;

                    if (tile_n == cfg_tile_n - 1) begin
                        tile_n <= 8'd0;
                        if (tile_m == cfg_tile_m - 1) begin
                            tile_m <= 8'd0;
                        end else begin
                            tile_m <= tile_m + 1;
                        end
                    end else begin
                        tile_n <= tile_n + 1;
                    end
                end

                S_WAIT_DRAIN: begin
                    accumulate_done <= 1'b0;
                    shift_en        <= 1'b0;
                    post_valid_in   <= 1'b0;
                    wait_cnt        <= wait_cnt + 1;
                end

                S_DONE: begin
                    done <= 1'b1;
                end
            endcase

            // Increment write address automatically upon valid data from post_proc
            if (post_valid_out) begin
                wr_addr_c <= wr_addr_c + 1;
            end
        end
    end

endmodule

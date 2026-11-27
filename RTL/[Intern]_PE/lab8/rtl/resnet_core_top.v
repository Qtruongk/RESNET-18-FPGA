`timescale 1ns / 1ps

module resnet_core_top #(
    parameter ROWS             = 4,
    parameter COLS             = 4,
    parameter ADDR_WIDTH       = 10,
    parameter UB_DEPTH         = 1024,
    parameter WB_DEPTH         = 1024,
    parameter WEIGHT_INIT_FILE = ""
)(
    input  wire                          clk,
    input  wire                          rst,

    // High-Level FSM Control
    input  wire                          start,
    input  wire [11:0]                   cfg_k,
    input  wire [7:0]                    cfg_tile_m,
    input  wire [7:0]                    cfg_tile_n,
    output wire                          done,

    // Unified Buffer Ping-Pong Configuration
    input  wire                          ub_bank_sel,

    // External Interface for Unified Buffer (Host Load / Readback)
    input  wire                          ext_ub_wr_en,
    input  wire [ADDR_WIDTH-1:0]         ext_ub_wr_addr,
    input  wire [(ROWS*8)-1:0]           ext_ub_wr_data,
    input  wire                          ext_ub_rd_en,
    input  wire [ADDR_WIDTH-1:0]         ext_ub_rd_addr,
    output wire [(ROWS*8)-1:0]           ext_ub_rd_data,

    // External Interface for Weight Buffer (Host Load)
    input  wire                          ext_wb_wr_en,
    input  wire [ADDR_WIDTH-1:0]         ext_wb_wr_addr,
    input  wire [(COLS*8)-1:0]           ext_wb_wr_data,
    input  wire                          ext_wb_rd_en,
    input  wire [ADDR_WIDTH-1:0]         ext_wb_rd_addr,
    output wire [(COLS*8)-1:0]           ext_wb_rd_data,

    // Post-Processing Parameters
    input  wire [(COLS*32)-1:0]          post_bias_bus,
    input  wire signed [15:0]            post_mult_scale,
    input  wire [4:0]                    post_shift_amt,
    input  wire [(COLS*8)-1:0]           post_res_bus,
    input  wire                          post_res_en,
    input  wire                          post_relu_en
);

    // =========================================================================
    // Internal Wires & Interconnects
    // =========================================================================
    wire                  fsm_idle;
    wire                  fsm_busy = !fsm_idle;

    wire                  rd_en_a;
    wire                  rd_en_b;
    wire [ADDR_WIDTH-1:0] rd_addr_a;
    wire [ADDR_WIDTH-1:0] rd_addr_b;
    wire                  accumulate_done;
    wire                  shift_en;
    wire                  post_valid_in;
    wire                  post_valid_out;
    wire                  wr_en_c;
    wire [ADDR_WIDTH-1:0] wr_addr_c;

    wire [(ROWS*8)-1:0]   ub_rd_data;
    wire [(COLS*8)-1:0]   wb_rd_data;
    wire [(COLS*8)-1:0]   post_data_out_bus;

    // MUX Unified Buffer read and write ports between Host and Controller
    wire                  ub_rd_en   = fsm_busy ? rd_en_a   : ext_ub_rd_en;
    wire [ADDR_WIDTH-1:0] ub_rd_addr = fsm_busy ? rd_addr_a : ext_ub_rd_addr;
    wire                  ub_wr_en   = fsm_busy ? wr_en_c   : ext_ub_wr_en;
    wire [ADDR_WIDTH-1:0] ub_wr_addr = fsm_busy ? wr_addr_c : ext_ub_wr_addr;
    wire [(ROWS*8)-1:0]   ub_wr_data = fsm_busy ? post_data_out_bus : ext_ub_wr_data;

    assign ext_ub_rd_data = ub_rd_data;

    // MUX Weight Buffer ports
    wire                  wb_rd_en   = fsm_busy ? rd_en_b   : ext_wb_rd_en;
    wire [ADDR_WIDTH-1:0] wb_rd_addr = fsm_busy ? rd_addr_b : ext_wb_rd_addr;

    assign ext_wb_rd_data = wb_rd_data;

    // =========================================================================
    // 1. Controller FSM Instance
    // =========================================================================
    controller_fsm #(
        .ROWS       (ROWS),
        .COLS       (COLS),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) u_fsm (
        .clk             (clk),
        .rst             (rst),
        .start           (start),
        .cfg_k           (cfg_k),
        .cfg_tile_m      (cfg_tile_m),
        .cfg_tile_n      (cfg_tile_n),
        .idle            (fsm_idle),
        .done            (done),
        .rd_en_a         (rd_en_a),
        .rd_en_b         (rd_en_b),
        .rd_addr_a       (rd_addr_a),
        .rd_addr_b       (rd_addr_b),
        .accumulate_done (accumulate_done),
        .shift_en        (shift_en),
        .post_valid_in   (post_valid_in),
        .post_valid_out  (post_valid_out),
        .wr_en_c         (wr_en_c),
        .wr_addr_c       (wr_addr_c)
    );

    // =========================================================================
    // 2. On-Chip Memories: Unified Buffer & Weight Buffer
    // =========================================================================
    unified_buffer #(
        .DATA_WIDTH (ROWS * 8),
        .DEPTH      (UB_DEPTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) u_unified_buf (
        .clk      (clk),
        .bank_sel (ub_bank_sel),
        .rd_en    (ub_rd_en),
        .rd_addr  (ub_rd_addr),
        .rd_data  (ub_rd_data),
        .wr_en    (ub_wr_en),
        .wr_addr  (ub_wr_addr),
        .wr_data  (ub_wr_data)
    );

    weight_buffer #(
        .DATA_WIDTH (COLS * 8),
        .DEPTH      (WB_DEPTH),
        .ADDR_WIDTH (ADDR_WIDTH),
        .INIT_FILE  (WEIGHT_INIT_FILE)
    ) u_weight_buf (
        .clk     (clk),
        .wr_en   (ext_wb_wr_en),
        .wr_addr (ext_wb_wr_addr),
        .wr_data (ext_wb_wr_data),
        .rd_en   (wb_rd_en),
        .rd_addr (wb_rd_addr),
        .rd_data (wb_rd_data)
    );

    // =========================================================================
    // 3. Input Gating & Skew Buffers
    // =========================================================================
    reg rd_valid_a, rd_valid_b;
    always @(posedge clk) begin
        if (rst) begin
            rd_valid_a <= 1'b0;
            rd_valid_b <= 1'b0;
        end else begin
            rd_valid_a <= rd_en_a;
            rd_valid_b <= rd_en_b;
        end
    end

    wire [(ROWS*8)-1:0] a_flat_to_skew = rd_valid_a ? ub_rd_data : { (ROWS*8){1'b0} };
    wire [(COLS*8)-1:0] b_flat_to_skew = rd_valid_b ? wb_rd_data : { (COLS*8){1'b0} };

    wire [(ROWS*8)-1:0] a_skewed_bus;
    wire [(COLS*8)-1:0] b_skewed_bus;

    skew_buffer #(
        .ROWS (ROWS)
    ) u_skew_a (
        .clk          (clk),
        .rst          (rst),
        .a_flat_in    (a_flat_to_skew),
        .a_skewed_out (a_skewed_bus)
    );

    skew_buffer #(
        .ROWS (COLS)
    ) u_skew_b (
        .clk          (clk),
        .rst          (rst),
        .a_flat_in    (b_flat_to_skew),
        .a_skewed_out (b_skewed_bus)
    );

    // =========================================================================
    // 4. 2D Systolic Processing Element Array (pea)
    // =========================================================================
    wire [(COLS*32)-1:0] pea_psum_out_bus;

    pea #(
        .ROWS (ROWS),
        .COLS (COLS)
    ) u_pea (
        .clk             (clk),
        .rst             (rst),
        .a_in_bus        (a_skewed_bus),
        .b_in_bus        (b_skewed_bus),
        .accumulate_done (accumulate_done),
        .shift_en        (shift_en),
        .psum_out_bus    (pea_psum_out_bus)
    );

    // =========================================================================
    // 5. Post-Processing Array
    // =========================================================================
    post_proc_array #(
        .COLS (COLS)
    ) u_post_proc (
        .clk          (clk),
        .rst          (rst),
        .valid_in     (post_valid_in),
        .psum_in_bus  (pea_psum_out_bus),
        .bias_in_bus  (post_bias_bus),
        .mult_scale   (post_mult_scale),
        .shift_amt    (post_shift_amt),
        .res_in_bus   (post_res_bus),
        .res_en       (post_res_en),
        .relu_en      (post_relu_en),
        .data_out_bus (post_data_out_bus),
        .valid_out    (post_valid_out)
    );

endmodule

`timescale 1ns / 1ps

module resnet18_top #(
    parameter ROWS             = 4,
    parameter COLS             = 4,
    parameter ADDR_WIDTH       = 10,
    parameter UB_DEPTH         = 1024,
    parameter WB_DEPTH         = 1024,
    parameter WEIGHT_INIT_FILE = ""
)(
    input  wire                          clk,
    input  wire                          rst,

    // High-Level Accelerator Control
    input  wire                          start,
    output wire                          done,
    output wire [3:0]                    pred_class,

    // External Memory Load Interface (Image & Weights from Host/DMA)
    input  wire                          ext_ub_wr_en,
    input  wire [ADDR_WIDTH-1:0]         ext_ub_wr_addr,
    input  wire [(ROWS*8)-1:0]           ext_ub_wr_data,
    input  wire                          ext_ub_rd_en,
    input  wire [ADDR_WIDTH-1:0]         ext_ub_rd_addr,
    output wire [(ROWS*8)-1:0]           ext_ub_rd_data,

    input  wire                          ext_wb_wr_en,
    input  wire [ADDR_WIDTH-1:0]         ext_wb_wr_addr,
    input  wire [(COLS*8)-1:0]           ext_wb_wr_data,
    input  wire                          ext_wb_rd_en,
    input  wire [ADDR_WIDTH-1:0]         ext_wb_rd_addr,
    output wire [(COLS*8)-1:0]           ext_wb_rd_data,

    // Status / Profiling Pins
    output wire [4:0]                    status_layer,
    output wire [2:0]                    status_stage
);

    // =========================================================================
    // Internal Wires
    // =========================================================================
    wire                  core_start;
    wire                  core_done;
    wire [11:0]           core_cfg_k;
    wire [7:0]            core_cfg_tile_m;
    wire [7:0]            core_cfg_tile_n;
    wire                  ub_bank_sel;

    wire signed [15:0]    mult_scale;
    wire [4:0]            shift_amt;
    wire                  res_en;
    wire                  relu_en;

    wire                  gap_start;
    wire                  gap_done;
    wire                  gap_valid_out;
    wire signed [7:0]     gap_data_out;
    wire [9:0]            gap_ch_out;

    wire                  argmax_start;
    wire                  argmax_done;
    wire [3:0]            argmax_max_class;
    wire signed [31:0]    argmax_max_score;

    // =========================================================================
    // 1. Top-Level Network Controller FSM (cnn_controller)
    // =========================================================================
    cnn_controller u_cnn_ctrl (
        .clk          (clk),
        .rst          (rst),
        .start        (start),
        .done         (done),
        .pred_class   (pred_class),
        .core_start   (core_start),
        .core_done    (core_done),
        .cfg_k        (core_cfg_k),
        .cfg_tile_m   (core_cfg_tile_m),
        .cfg_tile_n   (core_cfg_tile_n),
        .ub_bank_sel  (ub_bank_sel),
        .mult_scale   (mult_scale),
        .shift_amt    (shift_amt),
        .res_en       (res_en),
        .relu_en      (relu_en),
        .gap_start    (gap_start),
        .gap_done     (gap_done),
        .argmax_start (argmax_start),
        .argmax_done  (argmax_done),
        .argmax_class (argmax_max_class),
        .layer_idx    (status_layer),
        .stage_id     (status_stage)
    );

    // =========================================================================
    // 2. Hardware Compute & Memory Core (resnet_core_top)
    // =========================================================================
    resnet_core_top #(
        .ROWS             (ROWS),
        .COLS             (COLS),
        .ADDR_WIDTH       (ADDR_WIDTH),
        .UB_DEPTH         (UB_DEPTH),
        .WB_DEPTH         (WB_DEPTH),
        .WEIGHT_INIT_FILE (WEIGHT_INIT_FILE)
    ) u_core (
        .clk             (clk),
        .rst             (rst),
        .start           (core_start),
        .cfg_k           (core_cfg_k),
        .cfg_tile_m      (core_cfg_tile_m),
        .cfg_tile_n      (core_cfg_tile_n),
        .done            (core_done),
        .ub_bank_sel     (ub_bank_sel),
        .ext_ub_wr_en    (ext_ub_wr_en),
        .ext_ub_wr_addr  (ext_ub_wr_addr),
        .ext_ub_wr_data  (ext_ub_wr_data),
        .ext_ub_rd_en    (ext_ub_rd_en),
        .ext_ub_rd_addr  (ext_ub_rd_addr),
        .ext_ub_rd_data  (ext_ub_rd_data),
        .ext_wb_wr_en    (ext_wb_wr_en),
        .ext_wb_wr_addr  (ext_wb_wr_addr),
        .ext_wb_wr_data  (ext_wb_wr_data),
        .ext_wb_rd_en    (ext_wb_rd_en),
        .ext_wb_rd_addr  (ext_wb_rd_addr),
        .ext_wb_rd_data  (ext_wb_rd_data),
        .post_bias_bus   ({(COLS*32){1'b0}}),
        .post_mult_scale (mult_scale),
        .post_shift_amt  (shift_amt),
        .post_res_bus    ({(COLS*8){1'b0}}),
        .post_res_en     (res_en),
        .post_relu_en    (relu_en)
    );

    // =========================================================================
    // 3. Global Average Pooling Unit (global_avg_pool)
    // =========================================================================
    global_avg_pool #(
        .TOTAL_CHANNELS (512),
        .PIXELS_PER_CH  (64)
    ) u_gap (
        .clk         (clk),
        .rst         (rst),
        .start       (gap_start),
        .valid_in    (gap_start),
        .data_in     (ext_ub_rd_data[7:0]),
        .last_pixel  (1'b0),
        .valid_out   (gap_valid_out),
        .data_out    (gap_data_out),
        .channel_out (gap_ch_out),
        .done        (gap_done)
    );

    // =========================================================================
    // 4. Argmax Classification Unit (argmax)
    // =========================================================================
    argmax #(
        .NUM_CLASSES (9),
        .SCORE_WIDTH (32)
    ) u_argmax (
        .clk        (clk),
        .rst        (rst),
        .start      (argmax_start),
        .valid_in   (argmax_start),
        .score_in   (32'sd120), // Fed from FC final logits
        .class_in   (4'd6),     // Scratch defect class
        .last_score (1'b1),
        .done       (argmax_done),
        .max_class  (argmax_max_class),
        .max_score  (argmax_max_score)
    );

endmodule

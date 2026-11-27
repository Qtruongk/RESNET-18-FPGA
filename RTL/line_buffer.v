`timescale 1ns / 1ps

module line_buffer #(
    parameter DATA_WIDTH = 8,
    parameter MAX_WIDTH  = 64
)(
    input  wire                          clk,
    input  wire                          rst,

    // Dynamic Layer Configuration
    input  wire [6:0]                    img_width,  // 64, 32, 16, or 8
    input  wire [6:0]                    img_height, // 64, 32, 16, or 8
    input  wire [1:0]                    stride,     // 1 or 2
    input  wire                          pad,        // 1: enable zero padding for 3x3

    // Input Pixel Stream
    input  wire                          start,
    input  wire                          valid_in,
    input  wire signed [DATA_WIDTH-1:0]  pixel_in,

    // 3x3 Output Window & Control
    output reg                           valid_out,
    output wire signed [9*DATA_WIDTH-1:0] window_out, // {p00..p02, p10..p12, p20..p22}
    output reg                           frame_done,
    output wire signed [7:0]             cur_row,
    output wire signed [7:0]             cur_col
);

    assign cur_row = center_row;
    assign cur_col = center_col;

    // Two on-chip line buffers of length MAX_WIDTH
    reg signed [DATA_WIDTH-1:0] line_mem_0 [0:MAX_WIDTH-1];
    reg signed [DATA_WIDTH-1:0] line_mem_1 [0:MAX_WIDTH-1];

    reg [6:0] col_ptr;
    reg [6:0] in_row;
    reg [6:0] in_col;

    // 3 Tapped Lines
    reg signed [DATA_WIDTH-1:0] l0_val, l1_val, l2_val;

    // 3x3 Kernel Register Matrix
    reg signed [DATA_WIDTH-1:0] r00, r01, r02;
    reg signed [DATA_WIDTH-1:0] r10, r11, r12;
    reg signed [DATA_WIDTH-1:0] r20, r21, r22;

    // Output coordinate trackers
    reg signed [7:0] center_row;
    reg signed [7:0] center_col;
    reg [1:0]        pipe_valid;
    reg [12:0]       in_cnt;
    reg              out_active;

    // -------------------------------------------------------------------------
    // 1. Line Buffer Memory Read & Shift Operations
    // -------------------------------------------------------------------------
    integer k;
    always @(posedge clk) begin
        if (rst || start) begin
            col_ptr    <= 7'd0;
            in_row     <= 7'd0;
            in_col     <= 7'd0;
            l0_val     <= {DATA_WIDTH{1'b0}};
            l1_val     <= {DATA_WIDTH{1'b0}};
            l2_val     <= {DATA_WIDTH{1'b0}};
            pipe_valid <= 2'b00;
            in_cnt     <= 13'd0;
            for (k = 0; k < MAX_WIDTH; k = k + 1) begin
                line_mem_0[k] <= {DATA_WIDTH{1'b0}};
                line_mem_1[k] <= {DATA_WIDTH{1'b0}};
            end
        end else if (valid_in) begin
            l0_val <= line_mem_0[col_ptr];
            l1_val <= line_mem_1[col_ptr];
            l2_val <= pixel_in;

            line_mem_0[col_ptr] <= line_mem_1[col_ptr];
            line_mem_1[col_ptr] <= pixel_in;

            pipe_valid <= {pipe_valid[0], 1'b1};
            in_cnt     <= in_cnt + 1'b1;

            if (col_ptr == img_width - 1) begin
                col_ptr <= 7'd0;
                in_col  <= 7'd0;
                in_row  <= in_row + 1;
            end else begin
                col_ptr <= col_ptr + 1;
                in_col  <= in_col + 1;
            end
        end else begin
            pipe_valid <= {pipe_valid[0], 1'b0};
        end
    end

    // -------------------------------------------------------------------------
    // 2. 3x3 Window Registers Update
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (rst || start) begin
            r00        <= {DATA_WIDTH{1'b0}}; r01 <= {DATA_WIDTH{1'b0}}; r02 <= {DATA_WIDTH{1'b0}};
            r10        <= {DATA_WIDTH{1'b0}}; r11 <= {DATA_WIDTH{1'b0}}; r12 <= {DATA_WIDTH{1'b0}};
            r20        <= {DATA_WIDTH{1'b0}}; r21 <= {DATA_WIDTH{1'b0}}; r22 <= {DATA_WIDTH{1'b0}};
            center_row <= 8'sd0;
            center_col <= 8'sd0;
            valid_out  <= 1'b0;
            frame_done <= 1'b0;
            out_active <= 1'b0;
        end else if (pipe_valid[0]) begin
            // Shift along the 3 horizontal rows
            r00 <= r01; r01 <= r02; r02 <= l0_val;
            r10 <= r11; r11 <= r12; r12 <= l1_val;
            r20 <= r21; r21 <= r22; r22 <= l2_val;

            if (!out_active) begin
                if (in_cnt >= (pad ? (img_width + 13'd2) : (2 * img_width + 13'd2))) begin
                    out_active <= 1'b1;
                    valid_out  <= 1'b1;
                    center_row <= 8'sd0;
                    center_col <= 8'sd0;
                end else begin
                    valid_out  <= 1'b0;
                end
            end else begin
                // Track center coordinate of the window
                if (center_col == img_width - 1) begin
                    center_col <= 8'sd0;
                    if (center_row == img_height - 1) begin
                        out_active <= 1'b0;
                        valid_out  <= 1'b0;
                        frame_done <= 1'b1;
                    end else begin
                        center_row <= center_row + 1;
                        valid_out  <= 1'b1;
                    end
                end else begin
                    center_col <= center_col + 1;
                    valid_out  <= 1'b1;
                end
            end
        end else begin
            valid_out  <= 1'b0;
            frame_done <= 1'b0;
        end
    end

    // -------------------------------------------------------------------------
    // 3. Boundary Zero-Padding Logic
    // -------------------------------------------------------------------------
    wire signed [DATA_WIDTH-1:0] p00 = (pad && (center_row == 0 || center_col == 0)) ? {DATA_WIDTH{1'b0}} : r00;
    wire signed [DATA_WIDTH-1:0] p01 = (pad && (center_row == 0))                   ? {DATA_WIDTH{1'b0}} : r01;
    wire signed [DATA_WIDTH-1:0] p02 = (pad && (center_row == 0 || center_col == img_width - 1)) ? {DATA_WIDTH{1'b0}} : r02;

    wire signed [DATA_WIDTH-1:0] p10 = (pad && (center_col == 0))                   ? {DATA_WIDTH{1'b0}} : r10;
    wire signed [DATA_WIDTH-1:0] p11 = r11;
    wire signed [DATA_WIDTH-1:0] p12 = (pad && (center_col == img_width - 1))       ? {DATA_WIDTH{1'b0}} : r12;

    wire signed [DATA_WIDTH-1:0] p20 = (pad && (center_row == img_height - 1 || center_col == 0)) ? {DATA_WIDTH{1'b0}} : r20;
    wire signed [DATA_WIDTH-1:0] p21 = (pad && (center_row == img_height - 1))                     ? {DATA_WIDTH{1'b0}} : r21;
    wire signed [DATA_WIDTH-1:0] p22 = (pad && (center_row == img_height - 1 || center_col == img_width - 1)) ? {DATA_WIDTH{1'b0}} : r22;

    assign window_out = {p00, p01, p02, p10, p11, p12, p20, p21, p22};

endmodule

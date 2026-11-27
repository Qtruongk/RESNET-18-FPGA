`timescale 1ns / 1ps

module post_proc_array #(
    parameter COLS = 4
)(
    input  wire                          clk,
    input  wire                          rst,
    input  wire                          valid_in,
    input  wire [(COLS*32)-1:0]          psum_in_bus,
    input  wire [(COLS*32)-1:0]          bias_in_bus,
    input  wire signed [15:0]            mult_scale,
    input  wire        [4:0]             shift_amt,
    input  wire [(COLS*8)-1:0]           res_in_bus,
    input  wire                          res_en,
    input  wire                          relu_en,
    output wire [(COLS*8)-1:0]           data_out_bus,
    output wire                          valid_out
);

    wire [COLS-1:0] lane_valid;

    genvar c;
    generate
        for (c = 0; c < COLS; c = c + 1) begin : gen_lane
            post_proc_lane u_lane (
                .clk        (clk),
                .rst        (rst),
                .valid_in   (valid_in),
                .psum_in    (psum_in_bus[(c+1)*32-1 : c*32]),
                .bias_in    (bias_in_bus[(c+1)*32-1 : c*32]),
                .mult_scale (mult_scale),
                .shift_amt  (shift_amt),
                .res_in     (res_in_bus[(c+1)*8-1 : c*8]),
                .res_en     (res_en),
                .relu_en    (relu_en),
                .data_out   (data_out_bus[(c+1)*8-1 : c*8]),
                .valid_out  (lane_valid[c])
            );
        end
    endgenerate

    // All lanes run synchronously with identical 3-cycle pipeline latency
    assign valid_out = lane_valid[0];

endmodule

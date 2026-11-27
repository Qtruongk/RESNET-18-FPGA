`timescale 1ns / 1ps

module unified_buffer #(
    parameter DATA_WIDTH = 32, // ROWS * 8 (default ROWS = 4)
    parameter DEPTH      = 1024,
    parameter ADDR_WIDTH = 10
)(
    input  wire                   clk,
    input  wire                   bank_sel, // 0: Read Bank 0 / Write Bank 1; 1: Read Bank 1 / Write Bank 0
    input  wire                   rd_en,
    input  wire [ADDR_WIDTH-1:0]  rd_addr,
    output wire [DATA_WIDTH-1:0]  rd_data,
    input  wire                   wr_en,
    input  wire [ADDR_WIDTH-1:0]  wr_addr,
    input  wire [DATA_WIDTH-1:0]  wr_data
);

    // Bank 0 control signals
    wire                  b0_wr_en   = bank_sel  ? wr_en : 1'b0;
    wire                  b0_rd_en   = !bank_sel ? rd_en : 1'b0;
    wire [DATA_WIDTH-1:0] b0_rd_data;

    // Bank 1 control signals
    wire                  b1_wr_en   = !bank_sel ? wr_en : 1'b0;
    wire                  b1_rd_en   = bank_sel  ? rd_en : 1'b0;
    wire [DATA_WIDTH-1:0] b1_rd_data;

    // Instantiate Bank 0 (Simple Dual-Port BRAM)
    bram_sdp #(
        .DATA_WIDTH (DATA_WIDTH),
        .DEPTH      (DEPTH),
        .ADDR_WIDTH (ADDR_WIDTH),
        .INIT_FILE  ("")
    ) u_bank0 (
        .clk     (clk),
        .wr_en   (b0_wr_en),
        .wr_addr (wr_addr),
        .wr_data (wr_data),
        .rd_en   (b0_rd_en),
        .rd_addr (rd_addr),
        .rd_data (b0_rd_data)
    );

    // Instantiate Bank 1 (Simple Dual-Port BRAM)
    bram_sdp #(
        .DATA_WIDTH (DATA_WIDTH),
        .DEPTH      (DEPTH),
        .ADDR_WIDTH (ADDR_WIDTH),
        .INIT_FILE  ("")
    ) u_bank1 (
        .clk     (clk),
        .wr_en   (b1_wr_en),
        .wr_addr (wr_addr),
        .wr_data (wr_data),
        .rd_en   (b1_rd_en),
        .rd_addr (rd_addr),
        .rd_data (b1_rd_data)
    );

    // Synchronize bank_sel by 1 clock cycle to match the 1-cycle read latency of BRAM
    reg bank_sel_d1;
    always @(posedge clk) begin
        bank_sel_d1 <= bank_sel;
    end

    // Select read data based on pipelined bank_sel
    assign rd_data = (bank_sel_d1 == 1'b0) ? b0_rd_data : b1_rd_data;

endmodule

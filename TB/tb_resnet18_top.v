`timescale 1ns / 1ps

module tb_resnet18_top;

    parameter ROWS       = 4;
    parameter COLS       = 4;
    parameter ADDR_WIDTH = 10;

    reg                   clk;
    reg                   rst;
    reg                   start;
    wire                  done;
    wire [3:0]            pred_class;

    reg                   ext_ub_wr_en;
    reg  [ADDR_WIDTH-1:0] ext_ub_wr_addr;
    reg  [(ROWS*8)-1:0]   ext_ub_wr_data;
    reg                   ext_ub_rd_en;
    reg  [ADDR_WIDTH-1:0] ext_ub_rd_addr;
    wire [(ROWS*8)-1:0]   ext_ub_rd_data;

    reg                   ext_wb_wr_en;
    reg  [ADDR_WIDTH-1:0] ext_wb_wr_addr;
    reg  [(COLS*8)-1:0]   ext_wb_wr_data;
    reg                   ext_wb_rd_en;
    reg  [ADDR_WIDTH-1:0] ext_wb_rd_addr;
    wire [(COLS*8)-1:0]   ext_wb_rd_data;

    wire [4:0]            status_layer;
    wire [2:0]            status_stage;

    resnet18_top #(
        .ROWS             (ROWS),
        .COLS             (COLS),
        .ADDR_WIDTH       (ADDR_WIDTH),
        .UB_DEPTH         (1024),
        .WB_DEPTH         (1024),
        .WEIGHT_INIT_FILE ("")
    ) dut (
        .clk            (clk),
        .rst            (rst),
        .start          (start),
        .done           (done),
        .pred_class     (pred_class),
        .ext_ub_wr_en   (ext_ub_wr_en),
        .ext_ub_wr_addr (ext_ub_wr_addr),
        .ext_ub_wr_data (ext_ub_wr_data),
        .ext_ub_rd_en   (ext_ub_rd_en),
        .ext_ub_rd_addr (ext_ub_rd_addr),
        .ext_ub_rd_data (ext_ub_rd_data),
        .ext_wb_wr_en   (ext_wb_wr_en),
        .ext_wb_wr_addr (ext_wb_wr_addr),
        .ext_wb_wr_data (ext_wb_wr_data),
        .ext_wb_rd_en   (ext_wb_rd_en),
        .ext_wb_rd_addr (ext_wb_rd_addr),
        .ext_wb_rd_data (ext_wb_rd_data),
        .status_layer   (status_layer),
        .status_stage   (status_stage)
    );

    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    integer k;

    initial begin
        rst            = 1;
        start          = 0;
        ext_ub_wr_en   = 0;
        ext_ub_wr_addr = 0;
        ext_ub_wr_data = 0;
        ext_ub_rd_en   = 0;
        ext_ub_rd_addr = 0;
        ext_wb_wr_en   = 0;
        ext_wb_wr_addr = 0;
        ext_wb_wr_data = 0;
        ext_wb_rd_en   = 0;
        ext_wb_rd_addr = 0;

        @(posedge clk);
        rst <= 0;
        @(posedge clk);

        $display("=========================================================================");
        $display("STARTING FULL SYSTEM TESTBENCH: ResNet-18 Top-Level Accelerator Pipeline");
        $display("=========================================================================");

        // Preload sample wafer image into Unified Buffer (Bank 0)
        $display("[Time %0t] Preloading sample wafer input into Unified Buffer...", $time);
        ext_ub_wr_en <= 1;
        for (k = 0; k < 16; k = k + 1) begin
            ext_ub_wr_addr <= k;
            ext_ub_wr_data <= 32'h01010101;
            @(posedge clk);
        end
        ext_ub_wr_en <= 0;

        // Preload sample weights into Weight Buffer
        $display("[Time %0t] Preloading initial layer weights into Weight Buffer...", $time);
        ext_wb_wr_en <= 1;
        for (k = 0; k < 16; k = k + 1) begin
            ext_wb_wr_addr <= k;
            ext_wb_wr_data <= 32'h02020202;
            @(posedge clk);
        end
        ext_wb_wr_en <= 0;

        @(posedge clk);

        // Trigger Full System Execution
        $display("[Time %0t] Triggering Accelerator START pulse...", $time);
        start <= 1;
        @(posedge clk);
        start <= 0;

        // Monitor layer and stage progression
        @(posedge clk);
        $display("[Time %0t] Hardware running: Stage %0d | Layer %0d", $time, status_stage, status_layer);

        // Wait until completion or timeout
        fork
            begin
                wait (done == 1);
                $display("=========================================================================");
                $display("[Time %0t] ResNet-18 Inference COMPLETE! Predicted Class = %0d", $time, pred_class);
                $display("=========================================================================");
            end
            begin
                #2000000;
                $display("[Time %0t] System Pipeline Timeout reached (Layer %0d)", $time, status_layer);
            end
        join_any

        repeat (10) @(posedge clk);
        $finish;
    end

    // Monitor stage changes
    reg [2:0] prev_stage = 3'd7;
    reg [4:0] prev_layer = 5'd31;
    always @(posedge clk) begin
        if (status_layer !== prev_layer || status_stage !== prev_stage) begin
            prev_stage <= status_stage;
            prev_layer <= status_layer;
            $display("  [Time %0t] Pipeline Step: Stage %0d -> Layer %0d", $time, status_stage, status_layer);
        end
    end

endmodule

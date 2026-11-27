`timescale 1ns / 1ps

module tb_memory;

    parameter DATA_WIDTH = 32;
    parameter DEPTH      = 1024;
    parameter ADDR_WIDTH = 10;

    reg                   clk;

    // Unified buffer signals
    reg                   ub_bank_sel;
    reg                   ub_rd_en;
    reg  [ADDR_WIDTH-1:0] ub_rd_addr;
    wire [DATA_WIDTH-1:0] ub_rd_data;
    reg                   ub_wr_en;
    reg  [ADDR_WIDTH-1:0] ub_wr_addr;
    reg  [DATA_WIDTH-1:0] ub_wr_data;

    // Weight buffer signals
    reg                   wb_wr_en;
    reg  [ADDR_WIDTH-1:0] wb_wr_addr;
    reg  [DATA_WIDTH-1:0] wb_wr_data;
    reg                   wb_rd_en;
    reg  [ADDR_WIDTH-1:0] wb_rd_addr;
    wire [DATA_WIDTH-1:0] wb_rd_data;

    // Instantiate Unified Buffer (Ping-Pong)
    unified_buffer #(
        .DATA_WIDTH (DATA_WIDTH),
        .DEPTH      (DEPTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) u_ub (
        .clk      (clk),
        .bank_sel (ub_bank_sel),
        .rd_en    (ub_rd_en),
        .rd_addr  (ub_rd_addr),
        .rd_data  (ub_rd_data),
        .wr_en    (ub_wr_en),
        .wr_addr  (ub_wr_addr),
        .wr_data  (ub_wr_data)
    );

    // Instantiate Weight Buffer with $readmemh init file
    weight_buffer #(
        .DATA_WIDTH (DATA_WIDTH),
        .DEPTH      (DEPTH),
        .ADDR_WIDTH (ADDR_WIDTH),
        .INIT_FILE  ("weights_test.hex")
    ) u_wb (
        .clk     (clk),
        .wr_en   (wb_wr_en),
        .wr_addr (wb_wr_addr),
        .wr_data (wb_wr_data),
        .rd_en   (wb_rd_en),
        .rd_addr (wb_rd_addr),
        .rd_data (wb_rd_data)
    );

    // Clock generation (100MHz, 10ns period)
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    integer err_count = 0;
    integer i;

    reg [DATA_WIDTH-1:0] test_vectors [0:3];
    reg [DATA_WIDTH-1:0] test_vectors_bank0 [0:3];
    reg [DATA_WIDTH-1:0] expected_weights [0:3];

    initial begin
        test_vectors[0] = 32'h10203040;
        test_vectors[1] = 32'h50607080;
        test_vectors[2] = 32'h01020304;
        test_vectors[3] = 32'hA1B2C3D4;

        test_vectors_bank0[0] = 32'hCAFEBABE;
        test_vectors_bank0[1] = 32'hDEADBEEF;
        test_vectors_bank0[2] = 32'hFEEDFACE;
        test_vectors_bank0[3] = 32'h12345678;

        expected_weights[0] = 32'h11223344;
        expected_weights[1] = 32'h55667788;
        expected_weights[2] = 32'h99aabbcc;
        expected_weights[3] = 32'hddeeff00;

        // Initial state
        ub_bank_sel = 0;
        ub_rd_en    = 0;
        ub_rd_addr  = 0;
        ub_wr_en    = 0;
        ub_wr_addr  = 0;
        ub_wr_data  = 0;

        wb_wr_en    = 0;
        wb_wr_addr  = 0;
        wb_wr_data  = 0;
        wb_rd_en    = 0;
        wb_rd_addr  = 0;

        @(posedge clk);
        $display("=========================================================================");
        $display("STARTING LAB 7 TESTBENCH: Ping-Pong Buffer & Weight BRAM Verification");
        $display("=========================================================================");

        // ---------------------------------------------------------------------
        // SCENARIO 1: Unified Buffer Ping-Pong Operations
        // Phase A: bank_sel = 0 -> Write 4 vectors into Bank 1 (addr 0..3)
        // ---------------------------------------------------------------------
        $display("[Time %0t] Phase A: Writing 4 vectors into Bank 1 (bank_sel = 0)...", $time);
        ub_bank_sel <= 0;
        ub_wr_en    <= 1;
        for (i = 0; i < 4; i = i + 1) begin
            ub_wr_addr <= i;
            ub_wr_data <= test_vectors[i];
            @(posedge clk);
        end
        ub_wr_en <= 0;

        // Phase B: bank_sel = 1 -> Read Bank 1 (addr 0..3) while writing to Bank 0 simultaneously
        $display("[Time %0t] Phase B: Toggling bank_sel = 1. Reading Bank 1 & Writing Bank 0 simultaneously...", $time);
        ub_bank_sel <= 1;
        ub_rd_en    <= 1;
        ub_wr_en    <= 1;

        for (i = 0; i < 4; i = i + 1) begin
            ub_rd_addr <= i;
            ub_wr_addr <= i;
            ub_wr_data <= test_vectors_bank0[i];
            @(posedge clk);
        end
        ub_rd_en <= 0;
        ub_wr_en <= 0;

        // One extra cycle to read the last pipelined word from Bank 1
        @(posedge clk);

        // ---------------------------------------------------------------------
        // SCENARIO 2: Weight Buffer $readmemh Verification
        // Read 4 initialized entries from weight_buffer (addr 0..3)
        // ---------------------------------------------------------------------
        $display("[Time %0t] Scenario 2: Reading 4 words from weight_buffer ($readmemh init)...", $time);
        wb_rd_en <= 1;
        for (i = 0; i < 4; i = i + 1) begin
            wb_rd_addr <= i;
            @(posedge clk);
            if (i > 0) begin
                // Check previous cycle's read data (1 cycle synchronous latency)
                $display("  Read weight_buffer[%0d] = %8h (Expected: %8h)", i-1, wb_rd_data, expected_weights[i-1]);
                if (wb_rd_data !== expected_weights[i-1]) begin
                    $display("  ERROR in weight_buffer[%0d]!", i-1);
                    err_count = err_count + 1;
                end
            end
        end
        wb_rd_en <= 0;
        @(posedge clk);
        // Check final word
        $display("  Read weight_buffer[3] = %8h (Expected: %8h)", wb_rd_data, expected_weights[3]);
        if (wb_rd_data !== expected_weights[3]) begin
            $display("  ERROR in weight_buffer[3]!");
            err_count = err_count + 1;
        end

        // ---------------------------------------------------------------------
        // SCENARIO 3: Verify Bank 0 read back
        // Toggle bank_sel = 0 -> Read Bank 0 to verify simultaneous write succeeded
        // ---------------------------------------------------------------------
        $display("[Time %0t] Scenario 3: Toggling bank_sel = 0 to read back Bank 0...", $time);
        ub_bank_sel <= 0;
        ub_rd_en    <= 1;
        for (i = 0; i < 4; i = i + 1) begin
            ub_rd_addr <= i;
            @(posedge clk);
            if (i > 0) begin
                $display("  Read Bank 0[%0d] = %8h (Expected: %8h)", i-1, ub_rd_data, test_vectors_bank0[i-1]);
                if (ub_rd_data !== test_vectors_bank0[i-1]) begin
                    $display("  ERROR in Bank 0[%0d]!", i-1);
                    err_count = err_count + 1;
                end
            end
        end
        ub_rd_en <= 0;
        @(posedge clk);
        $display("  Read Bank 0[3] = %8h (Expected: %8h)", ub_rd_data, test_vectors_bank0[3]);
        if (ub_rd_data !== test_vectors_bank0[3]) begin
            $display("  ERROR in Bank 0[3]!");
            err_count = err_count + 1;
        end

        repeat (5) @(posedge clk);

        if (err_count == 0) begin
            $display("=========================================================================");
            $display("PASS: Lab 7 Ping-Pong Memory & Weight BRAM verified 100%% successfully!");
            $display("=========================================================================");
        end else begin
            $display("FAIL: Lab 7 had %0d errors!", err_count);
        end

        $finish;
    end

    // Monitor Bank 1 reads in Phase B (1 cycle synchronous latency)
    integer b1_read_cnt = 0;
    always @(posedge clk) begin
        if (ub_bank_sel == 1 && ub_rd_en) begin
            b1_read_cnt = b1_read_cnt + 1;
            if (b1_read_cnt >= 2) begin
                $display("  [Phase B Read] Bank 1[%0d] = %8h (Expected: %8h)", b1_read_cnt-2, ub_rd_data, test_vectors[b1_read_cnt-2]);
                if (ub_rd_data !== test_vectors[b1_read_cnt-2]) begin
                    $display("  ERROR reading Bank 1[%0d]!", b1_read_cnt-2);
                    err_count = err_count + 1;
                end
            end
        end
    end

endmodule

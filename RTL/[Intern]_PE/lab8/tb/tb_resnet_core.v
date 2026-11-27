`timescale 1ns / 1ps

module tb_resnet_core;

    parameter ROWS       = 4;
    parameter COLS       = 4;
    parameter ADDR_WIDTH = 10;

    reg                          clk;
    reg                          rst;

    reg                          start;
    reg  [11:0]                  cfg_k;
    reg  [7:0]                   cfg_tile_m;
    reg  [7:0]                   cfg_tile_n;
    wire                         done;

    reg                          ub_bank_sel;

    reg                          ext_ub_wr_en;
    reg  [ADDR_WIDTH-1:0]        ext_ub_wr_addr;
    reg  [(ROWS*8)-1:0]          ext_ub_wr_data;
    reg                          ext_ub_rd_en;
    reg  [ADDR_WIDTH-1:0]        ext_ub_rd_addr;
    wire [(ROWS*8)-1:0]          ext_ub_rd_data;

    reg                          ext_wb_wr_en;
    reg  [ADDR_WIDTH-1:0]        ext_wb_wr_addr;
    reg  [(COLS*8)-1:0]          ext_wb_wr_data;
    reg                          ext_wb_rd_en;
    reg  [ADDR_WIDTH-1:0]        ext_wb_rd_addr;
    wire [(COLS*8)-1:0]          ext_wb_rd_data;

    reg  [(COLS*32)-1:0]         post_bias_bus;
    reg  signed [15:0]           post_mult_scale;
    reg  [4:0]                   post_shift_amt;
    reg  [(COLS*8)-1:0]          post_res_bus;
    reg                          post_res_en;
    reg                          post_relu_en;

    // Device Under Test: Complete ResNet Accelerator Core Top
    resnet_core_top #(
        .ROWS             (ROWS),
        .COLS             (COLS),
        .ADDR_WIDTH       (ADDR_WIDTH),
        .UB_DEPTH         (1024),
        .WB_DEPTH         (1024),
        .WEIGHT_INIT_FILE ("")
    ) dut (
        .clk             (clk),
        .rst             (rst),
        .start           (start),
        .cfg_k           (cfg_k),
        .cfg_tile_m      (cfg_tile_m),
        .cfg_tile_n      (cfg_tile_n),
        .done            (done),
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
        .post_bias_bus   (post_bias_bus),
        .post_mult_scale (post_mult_scale),
        .post_shift_amt  (post_shift_amt),
        .post_res_bus    (post_res_bus),
        .post_res_en     (post_res_en),
        .post_relu_en    (post_relu_en)
    );

    // 100MHz clock (10ns period)
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    // Test Matrices: A (8 x 4) and B (4 x 8)
    reg signed [7:0] mat_A [0:7][0:3];
    reg signed [7:0] mat_B [0:3][0:7];
    reg signed [31:0] mat_C [0:7][0:7];
    reg [31:0] expected_mem_C [0:15];

    integer r, c, k;
    integer err_count = 0;
    integer addr_idx;

    initial begin
        // Reset and initialization
        rst             = 1;
        start           = 0;
        cfg_k           = 4;
        cfg_tile_m      = 2;
        cfg_tile_n      = 2;
        ub_bank_sel     = 1; // bank_sel = 1 allows external writes to go directly to Bank 0
        ext_ub_wr_en    = 0;
        ext_ub_wr_addr  = 0;
        ext_ub_wr_data  = 0;
        ext_ub_rd_en    = 0;
        ext_ub_rd_addr  = 0;
        ext_wb_wr_en    = 0;
        ext_wb_wr_addr  = 0;
        ext_wb_wr_data  = 0;
        ext_wb_rd_en    = 0;
        ext_wb_rd_addr  = 0;

        // Post-processing configuration: Unity scaling (1.0) so data_out = psum directly
        post_bias_bus   = 0;
        post_mult_scale = 16'sd16384; // 2^14
        post_shift_amt  = 5'd14;      // >>> 14 -> multiply by 1.0
        post_res_bus    = 0;
        post_res_en     = 0;
        post_relu_en    = 0;

        // Populate Matrix A (8x4)
        mat_A[0][0]=1; mat_A[0][1]=2; mat_A[0][2]=1; mat_A[0][3]=1;
        mat_A[1][0]=2; mat_A[1][1]=1; mat_A[1][2]=2; mat_A[1][3]=1;
        mat_A[2][0]=1; mat_A[2][1]=1; mat_A[2][2]=2; mat_A[2][3]=2;
        mat_A[3][0]=2; mat_A[3][1]=2; mat_A[3][2]=1; mat_A[3][3]=1;
        mat_A[4][0]=1; mat_A[4][1]=2; mat_A[4][2]=3; mat_A[4][3]=1;
        mat_A[5][0]=2; mat_A[5][1]=1; mat_A[5][2]=1; mat_A[5][3]=2;
        mat_A[6][0]=3; mat_A[6][1]=1; mat_A[6][2]=2; mat_A[6][3]=1;
        mat_A[7][0]=1; mat_A[7][1]=3; mat_A[7][2]=1; mat_A[7][3]=2;

        // Populate Matrix B (4x8)
        mat_B[0][0]=1; mat_B[0][1]=2; mat_B[0][2]=1; mat_B[0][3]=3; mat_B[0][4]=2; mat_B[0][5]=1; mat_B[0][6]=2; mat_B[0][7]=1;
        mat_B[1][0]=2; mat_B[1][1]=1; mat_B[1][2]=3; mat_B[1][3]=1; mat_B[1][4]=1; mat_B[1][5]=2; mat_B[1][6]=1; mat_B[1][7]=2;
        mat_B[2][0]=1; mat_B[2][1]=3; mat_B[2][2]=1; mat_B[2][3]=2; mat_B[2][4]=2; mat_B[2][5]=1; mat_B[2][6]=3; mat_B[2][7]=1;
        mat_B[3][0]=3; mat_B[3][1]=1; mat_B[3][2]=2; mat_B[3][3]=1; mat_B[3][4]=1; mat_B[3][5]=3; mat_B[3][6]=1; mat_B[3][7]=2;

        // Software Golden Reference Matrix Multiplication C = A * B (8x8)
        for (r = 0; r < 8; r = r + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                mat_C[r][c] = 0;
                for (k = 0; k < 4; k = k + 1) begin
                    mat_C[r][c] = mat_C[r][c] + mat_A[r][k] * mat_B[k][c];
                end
            end
        end

        // Precompute expected memory words in unified_buffer Bank 1
        // Tile (0,0) -> Addrs 0..3: Rows 3, 2, 1, 0 of Tile 0
        expected_mem_C[0]  = {mat_C[3][3][7:0], mat_C[3][2][7:0], mat_C[3][1][7:0], mat_C[3][0][7:0]};
        expected_mem_C[1]  = {mat_C[2][3][7:0], mat_C[2][2][7:0], mat_C[2][1][7:0], mat_C[2][0][7:0]};
        expected_mem_C[2]  = {mat_C[1][3][7:0], mat_C[1][2][7:0], mat_C[1][1][7:0], mat_C[1][0][7:0]};
        expected_mem_C[3]  = {mat_C[0][3][7:0], mat_C[0][2][7:0], mat_C[0][1][7:0], mat_C[0][0][7:0]};

        // Tile (0,1) -> Addrs 4..7: Rows 3, 2, 1, 0 of Tile 1
        expected_mem_C[4]  = {mat_C[3][7][7:0], mat_C[3][6][7:0], mat_C[3][5][7:0], mat_C[3][4][7:0]};
        expected_mem_C[5]  = {mat_C[2][7][7:0], mat_C[2][6][7:0], mat_C[2][5][7:0], mat_C[2][4][7:0]};
        expected_mem_C[6]  = {mat_C[1][7][7:0], mat_C[1][6][7:0], mat_C[1][5][7:0], mat_C[1][4][7:0]};
        expected_mem_C[7]  = {mat_C[0][7][7:0], mat_C[0][6][7:0], mat_C[0][5][7:0], mat_C[0][4][7:0]};

        // Tile (1,0) -> Addrs 8..11: Rows 7, 6, 5, 4 of Tile 2
        expected_mem_C[8]  = {mat_C[7][3][7:0], mat_C[7][2][7:0], mat_C[7][1][7:0], mat_C[7][0][7:0]};
        expected_mem_C[9]  = {mat_C[6][3][7:0], mat_C[6][2][7:0], mat_C[6][1][7:0], mat_C[6][0][7:0]};
        expected_mem_C[10] = {mat_C[5][3][7:0], mat_C[5][2][7:0], mat_C[5][1][7:0], mat_C[5][0][7:0]};
        expected_mem_C[11] = {mat_C[4][3][7:0], mat_C[4][2][7:0], mat_C[4][1][7:0], mat_C[4][0][7:0]};

        // Tile (1,1) -> Addrs 12..15: Rows 7, 6, 5, 4 of Tile 3
        expected_mem_C[12] = {mat_C[7][7][7:0], mat_C[7][6][7:0], mat_C[7][5][7:0], mat_C[7][4][7:0]};
        expected_mem_C[13] = {mat_C[6][7][7:0], mat_C[6][6][7:0], mat_C[6][5][7:0], mat_C[6][4][7:0]};
        expected_mem_C[14] = {mat_C[5][7][7:0], mat_C[5][6][7:0], mat_C[5][5][7:0], mat_C[5][4][7:0]};
        expected_mem_C[15] = {mat_C[4][7][7:0], mat_C[4][6][7:0], mat_C[4][5][7:0], mat_C[4][4][7:0]};

        @(posedge clk);
        rst <= 0;

        $display("=========================================================================");
        $display("STARTING LAB 8 TESTBENCH: 4-Tile Matrix Multiplication A(8x4) * B(4x8)");
        $display("=========================================================================");

        // ---------------------------------------------------------------------
        // Step 1: Preload Matrix A into Unified Buffer (Bank 0)
        // (ub_bank_sel = 1 routes external writes to Bank 0)
        // ---------------------------------------------------------------------
        $display("[Time %0t] Preloading Matrix A into unified_buffer (Bank 0)...", $time);
        ext_ub_wr_en <= 1;
        // Tile m=0 (Rows 0..3)
        for (k = 0; k < 4; k = k + 1) begin
            ext_ub_wr_addr <= k;
            ext_ub_wr_data <= {mat_A[3][k], mat_A[2][k], mat_A[1][k], mat_A[0][k]};
            @(posedge clk);
        end
        // Tile m=1 (Rows 4..7)
        for (k = 0; k < 4; k = k + 1) begin
            ext_ub_wr_addr <= 4 + k;
            ext_ub_wr_data <= {mat_A[7][k], mat_A[6][k], mat_A[5][k], mat_A[4][k]};
            @(posedge clk);
        end
        ext_ub_wr_en <= 0;

        // ---------------------------------------------------------------------
        // Step 2: Preload Matrix B into Weight Buffer
        // ---------------------------------------------------------------------
        $display("[Time %0t] Preloading Matrix B into weight_buffer...", $time);
        ext_wb_wr_en <= 1;
        // Tile n=0 (Cols 0..3)
        for (k = 0; k < 4; k = k + 1) begin
            ext_wb_wr_addr <= k;
            ext_wb_wr_data <= {mat_B[k][3], mat_B[k][2], mat_B[k][1], mat_B[k][0]};
            @(posedge clk);
        end
        // Tile n=1 (Cols 4..7)
        for (k = 0; k < 4; k = k + 1) begin
            ext_wb_wr_addr <= 4 + k;
            ext_wb_wr_data <= {mat_B[k][7], mat_B[k][6], mat_B[k][5], mat_B[k][4]};
            @(posedge clk);
        end
        ext_wb_wr_en <= 0;

        @(posedge clk);

        // ---------------------------------------------------------------------
        // Step 3: Trigger FSM Controller to execute 4 Tiles
        // (ub_bank_sel = 0 reads from Bank 0, writes results to Bank 1)
        // ---------------------------------------------------------------------
        ub_bank_sel <= 0;
        $display("[Time %0t] Triggering start = 1 for 4-Tile execution...", $time);
        start <= 1;
        @(posedge clk);
        start <= 0;

        // Wait for execution completion
        wait (done == 1);
        $display("[Time %0t] Execution DONE! Reading back and verifying all 16 rows from Bank 1...", $time);

        repeat (2) @(posedge clk);

        // ---------------------------------------------------------------------
        // Step 4: Toggle Bank to read back Bank 1 and verify against Golden Reference
        // (ub_bank_sel = 1 reads from Bank 1)
        // ---------------------------------------------------------------------
        ub_bank_sel  <= 1;
        ext_ub_rd_en <= 1;
        @(posedge clk); // Allow bank_sel_d1 to synchronize to 1

        for (addr_idx = 0; addr_idx < 16; addr_idx = addr_idx + 1) begin
            ext_ub_rd_addr <= addr_idx;
            @(posedge clk);
            #1; // Synchronous 1-cycle latency data is available here
            $display("  Addr %2d: Read = 0x%8h | Expected = 0x%8h", 
                     addr_idx, ext_ub_rd_data, expected_mem_C[addr_idx]);
            if (ext_ub_rd_data !== expected_mem_C[addr_idx]) begin
                $display("  --> ERROR at address %0d!", addr_idx);
                err_count = err_count + 1;
            end
        end
        ext_ub_rd_en <= 0;

        repeat (5) @(posedge clk);

        if (err_count == 0) begin
            $display("=========================================================================");
            $display("PASS: All 4 Tiles matched Golden Reference!");
            $display("=========================================================================");
        end else begin
            $display("FAIL: Found %0d mismatches in 4-Tile multiplication!", err_count);
        end

        $finish;
    end

endmodule

`timescale 1ns / 1ps

module tb_post_proc;

    reg                   clk;
    reg                   rst;
    reg                   valid_in;
    reg  signed [31:0]    psum_in;
    reg  signed [31:0]    bias_in;
    reg  signed [15:0]    mult_scale;
    reg         [4:0]     shift_amt;
    reg  signed [7:0]     res_in;
    reg                   res_en;
    reg                   relu_en;
    wire signed [7:0]     data_out;
    wire                  valid_out;

    post_proc_lane dut (
        .clk        (clk),
        .rst        (rst),
        .valid_in   (valid_in),
        .psum_in    (psum_in),
        .bias_in    (bias_in),
        .mult_scale (mult_scale),
        .shift_amt  (shift_amt),
        .res_in     (res_in),
        .res_en     (res_en),
        .relu_en    (relu_en),
        .data_out   (data_out),
        .valid_out  (valid_out)
    );

    // 100MHz clock (10ns period)
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    integer err_count = 0;

    initial begin
        // Reset
        rst        = 1;
        valid_in   = 0;
        psum_in    = 0;
        bias_in    = 0;
        mult_scale = 0;
        shift_amt  = 0;
        res_in     = 0;
        res_en     = 0;
        relu_en    = 0;

        @(posedge clk);
        rst <= 0;

        $display("=========================================================================");
        $display("STARTING LAB 6 TESTBENCH: Post-Processing Unit Corner Case Verification");
        $display("=========================================================================");

        // ---------------------------------------------------------------------
        // Test Case 1: Normal positive number
        // (100 + 20) * 16384 >>> 15 = 120 * 0.5 = 60
        // ---------------------------------------------------------------------
        @(posedge clk);
        valid_in   <= 1;
        psum_in    <= 32'sd100;
        bias_in    <= 32'sd20;
        mult_scale <= 16'sd16384;
        shift_amt  <= 5'd15;
        res_in     <= 8'sd0;
        res_en     <= 0;
        relu_en    <= 1;

        // ---------------------------------------------------------------------
        // Test Case 2: Positive Overflow (Saturation clipping to 127)
        // (10000 + 5000) * 32767 >>> 8 = huge > 127 -> 127
        // ---------------------------------------------------------------------
        @(posedge clk);
        valid_in   <= 1;
        psum_in    <= 32'sd10000;
        bias_in    <= 32'sd5000;
        mult_scale <= 16'sd32767;
        shift_amt  <= 5'd8;
        res_in     <= 8'sd0;
        res_en     <= 0;
        relu_en    <= 1;

        // ---------------------------------------------------------------------
        // Test Case 3a: Negative number with relu_en = 1 (Expect 0)
        // (-200 + 50) * 16384 >>> 15 = -150 * 0.5 = -75 -> ReLU = 0
        // ---------------------------------------------------------------------
        @(posedge clk);
        valid_in   <= 1;
        psum_in    <= -32'sd200;
        bias_in    <= 32'sd50;
        mult_scale <= 16'sd16384;
        shift_amt  <= 5'd15;
        res_in     <= 8'sd0;
        res_en     <= 0;
        relu_en    <= 1;

        // ---------------------------------------------------------------------
        // Test Case 3b: Negative number with relu_en = 0 (Expect -75)
        // Same calculation, ReLU disabled
        // ---------------------------------------------------------------------
        @(posedge clk);
        valid_in   <= 1;
        psum_in    <= -32'sd200;
        bias_in    <= 32'sd50;
        mult_scale <= 16'sd16384;
        shift_amt  <= 5'd15;
        res_in     <= 8'sd0;
        res_en     <= 0;
        relu_en    <= 0;

        // ---------------------------------------------------------------------
        // Test Case 4: Residual Addition with Saturation (100 + 50 = 150 -> 127)
        // (100 + 0) * 16384 >>> 14 = 100
        // res_in = 50, res_en = 1 -> 100 + 50 = 150 -> Clip to 127
        // ---------------------------------------------------------------------
        @(posedge clk);
        valid_in   <= 1;
        psum_in    <= 32'sd100;
        bias_in    <= 32'sd0;
        mult_scale <= 16'sd16384;
        shift_amt  <= 5'd14;
        res_in     <= 8'sd50;
        res_en     <= 1;
        relu_en    <= 1;

        // End of input injection
        @(posedge clk);
        valid_in   <= 0;
        psum_in    <= 0;
        bias_in    <= 0;
        mult_scale <= 0;
        shift_amt  <= 0;
        res_in     <= 0;
        res_en     <= 0;
        relu_en    <= 0;

        repeat (10) @(posedge clk);

        if (err_count == 0) begin
            $display("=========================================================================");
            $display("PASS: All 4 Lab 6 Corner Cases verified successfully with 3-cycle latency!");
            $display("=========================================================================");
        end else begin
            $display("FAIL: Lab 6 had %0d errors!", err_count);
        end

        $finish;
    end

    // Monitor and verify outputs matching the 3-cycle pipeline latency
    integer cycle_out = 0;
    always @(posedge clk) begin
        if (!rst && valid_out) begin
            cycle_out = cycle_out + 1;
            case (cycle_out)
                1: begin
                    $display("[Cycle %0t] Test 1 (Normal Positive): data_out = %0d (Expected: 60)", $time, data_out);
                    if (data_out !== 8'sd60) begin
                        $display("ERROR in Test 1!");
                        err_count = err_count + 1;
                    end
                end
                2: begin
                    $display("[Cycle %0t] Test 2 (Positive Overflow): data_out = %0d (Expected: 127)", $time, data_out);
                    if (data_out !== 8'sd127) begin
                        $display("ERROR in Test 2!");
                        err_count = err_count + 1;
                    end
                end
                3: begin
                    $display("[Cycle %0t] Test 3a (Negative with ReLU): data_out = %0d (Expected: 0)", $time, data_out);
                    if (data_out !== 8'sd0) begin
                        $display("ERROR in Test 3a!");
                        err_count = err_count + 1;
                    end
                end
                4: begin
                    $display("[Cycle %0t] Test 3b (Negative without ReLU): data_out = %0d (Expected: -75)", $time, data_out);
                    if (data_out !== -8'sd75) begin
                        $display("ERROR in Test 3b!");
                        err_count = err_count + 1;
                    end
                end
                5: begin
                    $display("[Cycle %0t] Test 4 (Residual Add Overflow): data_out = %0d (Expected: 127)", $time, data_out);
                    if (data_out !== 8'sd127) begin
                        $display("ERROR in Test 4!");
                        err_count = err_count + 1;
                    end
                end
            endcase
        end
    end

endmodule

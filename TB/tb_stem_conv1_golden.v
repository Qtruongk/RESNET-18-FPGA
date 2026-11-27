`timescale 1ns / 1ps

module tb_stem_conv1_golden;

    reg clk;
    reg rst;

    // Line buffer control signals
    reg        lb_start;
    reg        lb_valid_in;
    reg signed [7:0] lb_pixel_in;
    wire       lb_valid_out;
    wire signed [71:0] lb_window_out;
    wire       lb_frame_done;

    // Memory arrays for Golden Test
    reg [7:0]         wafer_mem   [0:4095];    // 64x64 input wafer image
    reg signed [7:0]  weight_mem  [0:575];     // 64 filters * 9 kernel weights
    reg signed [31:0] bias_mem    [0:63];      // 64 output channel biases
    reg signed [7:0]  golden_mem  [0:262143];  // 64x64x64 golden output feature map

    wire signed [7:0] lb_cur_row;
    wire signed [7:0] lb_cur_col;

    // Instantiate Line Buffer
    line_buffer #(
        .DATA_WIDTH (8),
        .MAX_WIDTH  (64)
    ) u_line_buffer (
        .clk        (clk),
        .rst        (rst),
        .img_width  (7'd64),
        .img_height (7'd64),
        .stride     (2'd1),
        .pad        (1'b1),
        .start      (lb_start),
        .valid_in   (lb_valid_in),
        .pixel_in   (lb_pixel_in),
        .valid_out  (lb_valid_out),
        .window_out (lb_window_out),
        .frame_done (lb_frame_done),
        .cur_row    (lb_cur_row),
        .cur_col    (lb_cur_col)
    );

    // Unpack 3x3 window from Line Buffer
    wire signed [7:0] win_p00 = lb_window_out[71:64];
    wire signed [7:0] win_p01 = lb_window_out[63:56];
    wire signed [7:0] win_p02 = lb_window_out[55:48];
    wire signed [7:0] win_p10 = lb_window_out[47:40];
    wire signed [7:0] win_p11 = lb_window_out[39:32];
    wire signed [7:0] win_p12 = lb_window_out[31:24];
    wire signed [7:0] win_p20 = lb_window_out[23:16];
    wire signed [7:0] win_p21 = lb_window_out[15:8];
    wire signed [7:0] win_p22 = lb_window_out[7:0];

    // Compute 9-point MAC for all 64 channels
    wire signed [31:0] mac_psum [0:63];
    genvar c;
    generate
        for (c = 0; c < 64; c = c + 1) begin : gen_mac
            assign mac_psum[c] = (win_p00 * weight_mem[c*9 + 0]) +
                                 (win_p01 * weight_mem[c*9 + 1]) +
                                 (win_p02 * weight_mem[c*9 + 2]) +
                                 (win_p10 * weight_mem[c*9 + 3]) +
                                 (win_p11 * weight_mem[c*9 + 4]) +
                                 (win_p12 * weight_mem[c*9 + 5]) +
                                 (win_p20 * weight_mem[c*9 + 6]) +
                                 (win_p21 * weight_mem[c*9 + 7]) +
                                 (win_p22 * weight_mem[c*9 + 8]);
        end
    endgenerate

    // Instantiate 64 parallel post_proc_lane units (RTL under test)
    wire signed [7:0] lane_data_out  [0:63];
    wire              lane_valid_out [0:63];

    generate
        for (c = 0; c < 64; c = c + 1) begin : gen_post_proc
            post_proc_lane u_lane (
                .clk        (clk),
                .rst        (rst),
                .valid_in   (lb_valid_out),
                .psum_in    (mac_psum[c]),
                .bias_in    (bias_mem[c]),
                .mult_scale (16'd32338), // STEM_CONV1_M_CONV1
                .shift_amt  (5'd23),     // STEM_CONV1_S_CONV1
                .res_in     (8'sd0),
                .res_en     (1'b0),
                .relu_en    (1'b1),     // Stem layer has ReLU
                .data_out   (lane_data_out[c]),
                .valid_out  (lane_valid_out[c])
            );
        end
    endgenerate

    // 100MHz clock generation (10ns period)
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    integer px_in;
    integer out_pixel_idx = 0;
    integer total_compared = 0;
    integer match_count = 0;
    integer mismatch_count = 0;
    integer max_abs_diff = 0;
    integer ch_idx;
    reg signed [7:0] expected_val;
    reg signed [7:0] actual_val;
    integer diff;

    // Stimulus and Data Feeding
    initial begin
        $display("=========================================================================");
        $display("STARTING STEM CONV1 HARDWARE GOLDEN BIT-ACCURATE VERIFICATION TESTBENCH");
        $display("=========================================================================");

        // Load hex data
        $display("[Time %0t] Loading Golden Vectors from disk...", $time);
        $readmemh("TB/tb_golden_wafer_input.hex", wafer_mem);
        $readmemh("TB/tb_golden_stem_weights.hex", weight_mem);
        $readmemh("TB/tb_golden_stem_bias.hex", bias_mem);
        $readmemh("TB/tb_golden_stem_out.hex", golden_mem);

        rst         = 1;
        lb_start    = 0;
        lb_valid_in = 0;
        lb_pixel_in = 0;

        @(posedge clk);
        rst <= 0;
        @(posedge clk);

        $display("[Time %0t] Starting Line Buffer stream (64x64 Wafer Image)...", $time);
        lb_start <= 1;
        @(posedge clk);
        lb_start <= 0;

        // Stream all 4096 pixels of the wafer
        for (px_in = 0; px_in < 4096; px_in = px_in + 1) begin
            lb_valid_in <= 1;
            lb_pixel_in <= wafer_mem[px_in];
            @(posedge clk);
        end

        // Extra clock cycles to flush out the remaining pipeline rows
        for (px_in = 0; px_in < 132; px_in = px_in + 1) begin
            lb_valid_in <= 1;
            lb_pixel_in <= 8'sd0;
            @(posedge clk);
        end

        lb_valid_in <= 0;

        // Wait until all 4096 windows are processed through the 3-stage post-processing pipeline
        wait (out_pixel_idx >= 4096);
        repeat (10) @(posedge clk);

        $display("\n=========================================================================");
        $display("STEM CONV1 HARDWARE VS. PYTHON GOLDEN MODEL VERIFICATION SUMMARY");
        $display("=========================================================================");
        $display("  Total Output Values Compared : %0d (Target: 262,144)", total_compared);
        $display("  Total Exact Bit Matches      : %0d", match_count);
        $display("  Total Mismatches             : %0d", mismatch_count);
        $display("  Maximum Absolute Difference  : %0d", max_abs_diff);
        $display("  Bit-Accurate Accuracy        : %0.4f%%", (match_count * 100.0) / total_compared);
        $display("=========================================================================");

        if (mismatch_count == 0 && total_compared == 262144) begin
            $display(">>> SUCCESS: 100.0000%% BIT-ACCURATE MATCH WITH PYTORCH/PYTHON MODEL! <<<");
            $display("=========================================================================");
        end else begin
            $display(">>> FAILED: Discrepancies detected between RTL and Golden Model! <<<");
            $display("=========================================================================");
        end

        $finish;
    end

    reg signed [7:0] cur_row_d1, cur_row_d2, cur_row_d3;
    reg signed [7:0] cur_col_d1, cur_col_d2, cur_col_d3;
    always @(posedge clk) begin
        cur_row_d1 <= lb_cur_row; cur_row_d2 <= cur_row_d1; cur_row_d3 <= cur_row_d2;
        cur_col_d1 <= lb_cur_col; cur_col_d2 <= cur_col_d1; cur_col_d3 <= cur_col_d2;
    end

    // Real-time Golden Output Checker
    always @(posedge clk) begin
        if (lane_valid_out[0] && out_pixel_idx < 4096) begin
            // Check all 64 channels for the current pixel
            for (ch_idx = 0; ch_idx < 64; ch_idx = ch_idx + 1) begin
                expected_val = golden_mem[out_pixel_idx * 64 + ch_idx];
                actual_val   = lane_data_out[ch_idx];
                total_compared = total_compared + 1;

                if (actual_val === expected_val) begin
                    match_count = match_count + 1;
                end else begin
                    mismatch_count = mismatch_count + 1;
                    diff = actual_val - expected_val;
                    if (diff < 0) diff = -diff;
                    if (diff > max_abs_diff) max_abs_diff = diff;

                    if (ch_idx == 0 || ch_idx == 2) begin
                        $display("  [MISMATCH at Pixel %0d (row %0d, col %0d), Ch %0d]: RTL = %0d, Gold = %0d",
                                 out_pixel_idx, out_pixel_idx / 64, out_pixel_idx % 64, ch_idx, actual_val, expected_val);
                    end
                end
            end

            if (out_pixel_idx == 1407) begin
                $display("  [DEBUG RTL Pixel 1407 Window at cur_row=%0d, cur_col=%0d]:", cur_row_d3, cur_col_d3);
                $display("    p00=%0d, p01=%0d, p02=%0d", win_p00, win_p01, win_p02);
                $display("    p10=%0d, p11=%0d, p12=%0d", win_p10, win_p11, win_p12);
                $display("    p20=%0d, p21=%0d, p22=%0d", win_p20, win_p21, win_p22);
            end

            // Progress report every 512 pixels
            if (out_pixel_idx == 0 || out_pixel_idx == 511 || out_pixel_idx == 1023 ||
                out_pixel_idx == 2047 || out_pixel_idx == 3071 || out_pixel_idx == 4095) begin
                $display("  [Time %0t] Processed Pixel %0d / 4096 | Matches: %0d | Mismatches: %0d",
                         $time, out_pixel_idx + 1, match_count, mismatch_count);
                if (out_pixel_idx == 0) begin
                    $display("    Pixel 0 First 8 Ch: RTL = [%0d, %0d, %0d, %0d, %0d, %0d, %0d, %0d]",
                             lane_data_out[0], lane_data_out[1], lane_data_out[2], lane_data_out[3],
                             lane_data_out[4], lane_data_out[5], lane_data_out[6], lane_data_out[7]);
                    $display("    Pixel 0 Golden    : RTL = [%0d, %0d, %0d, %0d, %0d, %0d, %0d, %0d]",
                             golden_mem[0], golden_mem[1], golden_mem[2], golden_mem[3],
                             golden_mem[4], golden_mem[5], golden_mem[6], golden_mem[7]);
                end
            end

            out_pixel_idx = out_pixel_idx + 1;
        end
    end

endmodule

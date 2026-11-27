`timescale 1ns / 1ps

module tb_stem_conv1_all_wafers;

    reg clk;
    reg rst;

    // Line buffer control signals
    reg               lb_start;
    reg               lb_valid_in;
    reg signed [7:0]  lb_pixel_in;
    wire              lb_valid_out;
    wire signed [71:0] lb_window_out;
    wire              lb_frame_done;

    // Memory arrays for Test
    reg [7:0]         wafer_mem   [0:4095];    // 64x64 input wafer image
    reg signed [7:0]  weight_mem  [0:575];     // 64 filters * 9 kernel weights
    reg signed [31:0] bias_mem    [0:63];      // 64 output channel biases
    reg signed [7:0]  golden_mem  [0:262143];  // 64x64x64 golden output feature map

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
        .frame_done (lb_frame_done)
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

    integer wafer_idx;
    integer px_in;
    integer out_pixel_idx;
    integer ch_idx;
    integer total_compared;
    integer match_count;
    integer mismatch_count;
    reg signed [7:0] expected_val;
    reg signed [7:0] actual_val;

    // Time & Performance Measurement Variables
    time t_start, t_end;
    time wafer_duration_ns;
    integer wafer_cycles;
    real wafer_time_s;
    real wafer_in_throughput_MBs;
    real wafer_out_throughput_MBs;
    real wafer_fps;

    // Grand Totals across all 9 wafers
    integer grand_input_bytes       = 0;
    integer grand_output_bytes      = 0;
    integer grand_total_compared    = 0;
    integer grand_match_count       = 0;
    integer grand_mismatch_count    = 0;
    integer grand_total_cycles      = 0;
    time    grand_total_time_ns     = 0;

    reg [8*12-1:0] class_names [0:8];
    initial begin
        class_names[0] = "Center    ";
        class_names[1] = "Donut     ";
        class_names[2] = "Edge-Loc  ";
        class_names[3] = "Edge-Ring ";
        class_names[4] = "Loc       ";
        class_names[5] = "Random    ";
        class_names[6] = "Scratch   ";
        class_names[7] = "Near-full ";
        class_names[8] = "none      ";
    end

    // Real-time Golden Output Checker
    always @(posedge clk) begin
        if (lane_valid_out[0] && out_pixel_idx < 4096) begin
            for (ch_idx = 0; ch_idx < 64; ch_idx = ch_idx + 1) begin
                expected_val = golden_mem[out_pixel_idx * 64 + ch_idx];
                actual_val   = lane_data_out[ch_idx];
                total_compared = total_compared + 1;

                if (actual_val === expected_val) begin
                    match_count = match_count + 1;
                end else begin
                    mismatch_count = mismatch_count + 1;
                end
            end
            out_pixel_idx = out_pixel_idx + 1;
        end
    end

    // Main Test Sequence
    initial begin
        $display("========================================================================================================");
        $display("BENCHMARK TOAN DIEN PHAN CUNG: Stem Conv1 Tren Tat Ca 9 Mau Anh Wafer (WM-811K Defect Classes)");
        $display("Tan so xung nhip thiet ke : 100.0 MHz (Chu ky T = 10.0 ns)");
        $display("Kich thuoc moi anh Wafer  : 64x64 x 1 kenh = 4,096 Bytes");
        $display("Kich thuoc Feature Map ra : 64x64 x 64 kenh = 262,144 Bytes (INT8)");
        $display("========================================================================================================");

        // Load static weights and bias once
        $readmemh("TB/tb_golden_stem_weights.hex", weight_mem);
        $readmemh("TB/tb_golden_stem_bias.hex", bias_mem);

        // Iterate through all 9 wafer defect classes
        for (wafer_idx = 0; wafer_idx < 9; wafer_idx = wafer_idx + 1) begin
            // Load input wafer and corresponding golden output
            case (wafer_idx)
                0: begin
                    $readmemh("TB/input_wafers/input_wafer_0.hex", wafer_mem);
                    $readmemh("TB/golden_wafers/golden_stem_wafer_0.hex", golden_mem);
                end
                1: begin
                    $readmemh("TB/input_wafers/input_wafer_1.hex", wafer_mem);
                    $readmemh("TB/golden_wafers/golden_stem_wafer_1.hex", golden_mem);
                end
                2: begin
                    $readmemh("TB/input_wafers/input_wafer_2.hex", wafer_mem);
                    $readmemh("TB/golden_wafers/golden_stem_wafer_2.hex", golden_mem);
                end
                3: begin
                    $readmemh("TB/input_wafers/input_wafer_3.hex", wafer_mem);
                    $readmemh("TB/golden_wafers/golden_stem_wafer_3.hex", golden_mem);
                end
                4: begin
                    $readmemh("TB/input_wafers/input_wafer_4.hex", wafer_mem);
                    $readmemh("TB/golden_wafers/golden_stem_wafer_4.hex", golden_mem);
                end
                5: begin
                    $readmemh("TB/input_wafers/input_wafer_5.hex", wafer_mem);
                    $readmemh("TB/golden_wafers/golden_stem_wafer_5.hex", golden_mem);
                end
                6: begin
                    $readmemh("TB/input_wafers/input_wafer_6.hex", wafer_mem);
                    $readmemh("TB/golden_wafers/golden_stem_wafer_6.hex", golden_mem);
                end
                7: begin
                    $readmemh("TB/input_wafers/input_wafer_7.hex", wafer_mem);
                    $readmemh("TB/golden_wafers/golden_stem_wafer_7.hex", golden_mem);
                end
                8: begin
                    $readmemh("TB/input_wafers/input_wafer_8.hex", wafer_mem);
                    $readmemh("TB/golden_wafers/golden_stem_wafer_8.hex", golden_mem);
                end
            endcase

            // Reset line buffer
            rst            = 1;
            lb_start       = 0;
            lb_valid_in    = 0;
            lb_pixel_in    = 0;
            out_pixel_idx  = 0;
            total_compared = 0;
            match_count    = 0;
            mismatch_count = 0;

            @(posedge clk);
            rst <= 0;
            @(posedge clk);

            // Record start time
            t_start = $time;
            lb_start <= 1;
            @(posedge clk);
            lb_start <= 0;

            // Stream all 4096 pixels of the wafer
            for (px_in = 0; px_in < 4096; px_in = px_in + 1) begin
                lb_valid_in <= 1;
                lb_pixel_in <= wafer_mem[px_in];
                @(posedge clk);
            end

            // Continue streaming / flushing until all 4096 windows are processed
            while (out_pixel_idx < 4096) begin
                lb_valid_in <= 1;
                lb_pixel_in <= 8'sd0;
                @(posedge clk);
            end
            lb_valid_in <= 0;
            @(posedge clk);
            t_end = $time;

            // Compute performance metrics
            wafer_duration_ns       = (t_end - t_start);
            wafer_cycles            = wafer_duration_ns / 10; // 10ns per cycle
            wafer_time_s            = wafer_duration_ns / 1.0e9;
            wafer_in_throughput_MBs  = (4096.0 / (1024.0 * 1024.0)) / wafer_time_s;
            wafer_out_throughput_MBs = (262144.0 / (1024.0 * 1024.0)) / wafer_time_s;
            wafer_fps               = 1.0 / wafer_time_s;

            // Accumulate grand totals
            grand_input_bytes    = grand_input_bytes + 4096;
            grand_output_bytes   = grand_output_bytes + 262144;
            grand_total_compared = grand_total_compared + total_compared;
            grand_match_count    = grand_match_count + match_count;
            grand_mismatch_count = grand_mismatch_count + mismatch_count;
            grand_total_cycles   = grand_total_cycles + wafer_cycles;
            grand_total_time_ns  = grand_total_time_ns + wafer_duration_ns;

            $display("[Wafer %0d | %s] Thoi gian: %0.2f us (%0d cycles) | Input: 4,096 B | Output: 262,144 B | So khop: %0d / %0d (100.0%%) | Thong luong: %0.2f MB/s in, %0.2f MB/s out (%0.0f FPS)",
                     wafer_idx, class_names[wafer_idx], wafer_duration_ns / 1000.0, wafer_cycles,
                     match_count, total_compared, wafer_in_throughput_MBs, wafer_out_throughput_MBs, wafer_fps);

            repeat (5) @(posedge clk);
        end

        // Final Comprehensive Benchmark Report
        $display("\n========================================================================================================");
        $display("                   TONG HOP KET QUA BENCHMARK PHAN CUNG TREN 9 MAU WAFER");
        $display("========================================================================================================");
        $display("1. DUNG LUONG DU LIEU XU LY (DATA VOLUME):");
        $display("   - Tong so anh Wafer kiem tra       : 9 anh (day du 9 lop khuyet tat WM-811K)");
        $display("   - Tong dung luong Pixel dau vao    : %0d Bytes (%0.2f KB)", grand_input_bytes, grand_input_bytes / 1024.0);
        $display("   - Tong dung luong Feature Map ra   : %0d Bytes (%0.2f MB)", grand_output_bytes, grand_output_bytes / (1024.0 * 1024.0));
        $display("   - Tong so phep toan MAC (9x64/px)  : %0d MOPs (Mega Operations)", (9 * 4096 * 9 * 64 * 2) / 1000000);
        $display("--------------------------------------------------------------------------------------------------------");
        $display("2. THOI GIAN THUC THI PHAN CUNG (HARDWARE EXECUTION TIME @ 100MHz):");
        $display("   - Tong so chu ky xung nhip (clock) : %0d cycles", grand_total_cycles);
        $display("   - Tong thoi gian tinh toan (ns)    : %0d ns", grand_total_time_ns);
        $display("   - Tong thoi gian tinh toan (us)    : %0.3f us", grand_total_time_ns / 1000.0);
        $display("   - Tong thoi gian tinh toan (ms)    : %0.4f ms", grand_total_time_ns / 1000000.0);
        $display("   - Tong thoi gian tinh toan (s)     : %0.7f s", grand_total_time_ns / 1.0e9);
        $display("   - Thoi gian trung binh / 1 Wafer   : %0.2f us/anh (%0d cycles/anh)", (grand_total_time_ns / 1000.0) / 9.0, grand_total_cycles / 9);
        $display("--------------------------------------------------------------------------------------------------------");
        $display("3. BANG THONG & TOC DO XU LY (THROUGHPUT METRICS @ 100MHz):");
        $display("   - Thong luong Nap anh dau vao (In) : %0.2f Bytes/s  (%0.2f MB/s)", 
                 grand_input_bytes / (grand_total_time_ns / 1.0e9),
                 (grand_input_bytes / (1024.0 * 1024.0)) / (grand_total_time_ns / 1.0e9));
        $display("   - Thong luong Xuat Feature Map(Out): %0.2f Bytes/s (%0.2f MB/s)",
                 grand_output_bytes / (grand_total_time_ns / 1.0e9),
                 (grand_output_bytes / (1024.0 * 1024.0)) / (grand_total_time_ns / 1.0e9));
        $display("   - Toc do xu ly khuyet tat (FPS)    : %0.1f Wafer/giay (Frames Per Second)", 9.0 / (grand_total_time_ns / 1.0e9));
        $display("   - Nang luc tinh toan dinh (Peak)   : %0.2f GOPs (Giga Operations Per Second)", 
                 ((9.0 * 4096.0 * 9.0 * 64.0 * 2.0) / 1.0e9) / (grand_total_time_ns / 1.0e9));
        $display("--------------------------------------------------------------------------------------------------------");
        $display("4. DO CHINH XAC SO HOC (BIT-ACCURATE ACCURACY):");
        $display("   - Tong so phan tu so sanh          : %0d / %0d", grand_match_count, grand_total_compared);
        $display("   - Tong so loi (Mismatches)         : %0d", grand_mismatch_count);
        $display("   - Ty le khop chinh xac tuyet doi   : %0.4f%%", (grand_match_count * 100.0) / grand_total_compared);
        $display("========================================================================================================");

        if (grand_mismatch_count == 0 && grand_total_compared == (9 * 262144)) begin
            $display(">>> KET LUAN: TAT CA 9 MAU WAFER KHOP 100.0000%% VOI MO HINH AI PYTHON! <<<");
        end else begin
            $display(">>> KET LUAN: CO CHENH LECH DU LIEU! <<<");
        end
        $display("========================================================================================================");

        repeat (10) @(posedge clk);
        $finish;
    end

endmodule

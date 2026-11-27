`timescale 1ns / 1ps

module tb_global_avg_pool;

    reg                   clk;
    reg                   rst;
    reg                   start;
    reg                   valid_in;
    reg  signed [7:0]     data_in;
    reg                   last_pixel;
    wire                  valid_out;
    wire signed [7:0]     data_out;
    wire [9:0]            channel_out;
    wire                  done;

    global_avg_pool #(
        .TOTAL_CHANNELS (4),
        .PIXELS_PER_CH  (64)
    ) dut (
        .clk         (clk),
        .rst         (rst),
        .start       (start),
        .valid_in    (valid_in),
        .data_in     (data_in),
        .last_pixel  (last_pixel),
        .valid_out   (valid_out),
        .data_out    (data_out),
        .channel_out (channel_out),
        .done        (done)
    );

    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    integer c, p;
    integer err_count = 0;
    reg signed [19:0] expected_sum;
    reg signed [7:0] expected_avg [0:3];

    initial begin
        rst        = 1;
        start      = 0;
        valid_in   = 0;
        data_in    = 0;
        last_pixel = 0;

        // Channel 0: all 10 -> sum = 640. (640 + 32) >> 6 = 672 >> 6 = 10.
        // Channel 1: all 50 -> sum = 3200. (3200 + 32) >> 6 = 3232 >> 6 = 50.
        // Channel 2: all -30 -> sum = -1920. (-1920 + 32) >> 6 = -1888 >> 6 = -30.
        // Channel 3: ramp 0..63 -> sum = 63 * 64 / 2 = 2016. (2016 + 32) >> 6 = 2048 >> 6 = 32.
        expected_avg[0] = 8'sd10;
        expected_avg[1] = 8'sd50;
        expected_avg[2] = -8'sd30;
        expected_avg[3] = 8'sd32;

        @(posedge clk);
        rst <= 0;
        @(posedge clk);

        $display("=========================================================================");
        $display("STARTING TESTBENCH: Global Average Pooling (8x8) Verification");
        $display("=========================================================================");

        start <= 1;
        @(posedge clk);
        start <= 0;

        for (c = 0; c < 4; c = c + 1) begin
            for (p = 0; p < 64; p = p + 1) begin
                valid_in   <= 1;
                last_pixel <= (p == 63);
                case (c)
                    0: data_in <= 8'sd10;
                    1: data_in <= 8'sd50;
                    2: data_in <= -8'sd30;
                    3: data_in <= p[7:0];
                endcase
                @(posedge clk);
            end
        end

        valid_in   <= 0;
        last_pixel <= 0;

        wait (done == 1);
        repeat (5) @(posedge clk);

        if (err_count == 0) begin
            $display("=========================================================================");
            $display("PASS: Global Average Pooling verified 100%% with half-up rounding!");
            $display("=========================================================================");
        end else begin
            $display("FAIL: Found %0d errors in GAP!", err_count);
        end

        $finish;
    end

    // Monitor output
    always @(posedge clk) begin
        if (valid_out) begin
            $display("  [Time %0t] Channel %0d: GAP out = %0d (Expected: %0d)", 
                     $time, channel_out, data_out, expected_avg[channel_out]);
            if (data_out !== expected_avg[channel_out]) begin
                $display("  --> ERROR in channel %0d!", channel_out);
                err_count = err_count + 1;
            end
        end
    end

endmodule

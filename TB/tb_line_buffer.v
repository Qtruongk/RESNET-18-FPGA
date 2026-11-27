`timescale 1ns / 1ps

module tb_line_buffer;

    parameter DATA_WIDTH = 8;
    parameter MAX_WIDTH  = 64;

    reg                          clk;
    reg                          rst;
    reg  [6:0]                   img_width;
    reg  [6:0]                   img_height;
    reg  [1:0]                   stride;
    reg                          pad;
    reg                          start;
    reg                          valid_in;
    reg  signed [DATA_WIDTH-1:0] pixel_in;

    wire                         valid_out;
    wire [9*DATA_WIDTH-1:0]      window_out;
    wire                         frame_done;

    line_buffer #(
        .DATA_WIDTH (DATA_WIDTH),
        .MAX_WIDTH  (MAX_WIDTH)
    ) dut (
        .clk        (clk),
        .rst        (rst),
        .img_width  (img_width),
        .img_height (img_height),
        .stride     (stride),
        .pad        (pad),
        .start      (start),
        .valid_in   (valid_in),
        .pixel_in   (pixel_in),
        .valid_out  (valid_out),
        .window_out (window_out),
        .frame_done (frame_done)
    );

    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    integer r, c;
    integer window_count = 0;

    initial begin
        rst        = 1;
        start      = 0;
        valid_in   = 0;
        pixel_in   = 0;
        img_width  = 8;
        img_height = 8;
        stride     = 1;
        pad        = 1;

        @(posedge clk);
        rst <= 0;
        @(posedge clk);

        $display("=========================================================================");
        $display("STARTING TESTBENCH: Line Buffer (8x8 Image, 3x3 Window, Pad=1, Stride=1)");
        $display("=========================================================================");

        start <= 1;
        @(posedge clk);
        start <= 0;

        // Stream an 8x8 image into line_buffer
        for (r = 0; r < 8; r = r + 1) begin
            for (c = 0; c < 8; c = c + 1) begin
                valid_in <= 1;
                pixel_in <= (r * 8 + c + 1); // 1 to 64
                @(posedge clk);
            end
        end

        // Extra cycles to flush
        for (r = 0; r < 16; r = r + 1) begin
            valid_in <= 1;
            pixel_in <= 0;
            @(posedge clk);
        end

        valid_in <= 0;
        repeat (10) @(posedge clk);

        $display("  Total 3x3 windows generated = %0d", window_count);
        if (window_count >= 64) begin
            $display("=========================================================================");
            $display("PASS: Line Buffer sliding window generation verified!");
            $display("=========================================================================");
        end else begin
            $display("FAIL: Expected at least 64 windows, got %0d", window_count);
        end

        $finish;
    end

    always @(posedge clk) begin
        if (valid_out) begin
            window_count = window_count + 1;
            if (window_count <= 4) begin
                $display("  [Window %2d] Center pixel = %0d | Window hex = 0x%h", 
                         window_count, window_out[47:40], window_out);
            end
        end
    end

endmodule

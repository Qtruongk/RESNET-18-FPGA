`timescale 1ns / 1ps

module global_avg_pool #(
    parameter TOTAL_CHANNELS = 512,
    parameter PIXELS_PER_CH  = 64    // 8x8 spatial dimension
)(
    input  wire                   clk,
    input  wire                   rst,
    input  wire                   start,
    input  wire                   valid_in,
    input  wire signed [7:0]      data_in,
    input  wire                   last_pixel, // Asserted on the 64th pixel of each channel
    output reg                    valid_out,
    output reg  signed [7:0]      data_out,
    output reg  [9:0]             channel_out,
    output reg                    done
);

    reg               running;
    reg signed [19:0] acc_sum;
    reg [9:0]         ch_cnt;
    reg [5:0]         px_cnt;

    // Fixed-point Rounding Half-Up offset: +32 before arithmetic right shift >> 6 (divide by 64)
    wire signed [19:0] full_sum = acc_sum + data_in;
    wire signed [19:0] rounded_sum = full_sum + 20'sd32;
    wire signed [13:0] shifted_val = rounded_sum >>> 6;

    // Saturation clipping to INT8 [-128, 127]
    reg signed [7:0] clipped_out;
    always @(*) begin
        if (shifted_val > 14'sd127)
            clipped_out = 8'sd127;
        else if (shifted_val < -14'sd128)
            clipped_out = -8'sd128;
        else
            clipped_out = shifted_val[7:0];
    end

    always @(posedge clk) begin
        if (rst) begin
            running     <= 1'b0;
            acc_sum     <= 20'sd0;
            ch_cnt      <= 10'd0;
            px_cnt      <= 6'd0;
            valid_out   <= 1'b0;
            data_out    <= 8'sd0;
            channel_out <= 10'd0;
            done        <= 1'b0;
        end else begin
            valid_out <= 1'b0;

            if (start) begin
                running     <= 1'b1;
                acc_sum     <= 20'sd0;
                ch_cnt      <= 10'd0;
                px_cnt      <= 6'd0;
                done        <= 1'b0;
            end else if (running || valid_in) begin
                if (last_pixel || (px_cnt == PIXELS_PER_CH - 1)) begin
                    // Emit pooled output for current channel
                    valid_out   <= 1'b1;
                    data_out    <= clipped_out;
                    channel_out <= ch_cnt;
                    acc_sum     <= 20'sd0;
                    px_cnt      <= 6'd0;

                    if (ch_cnt == TOTAL_CHANNELS - 1) begin
                        running <= 1'b0;
                        ch_cnt  <= 10'd0;
                        done    <= 1'b1;
                    end else begin
                        ch_cnt <= ch_cnt + 1;
                    end
                end else begin
                    acc_sum <= acc_sum + data_in;
                    px_cnt  <= px_cnt + 1;
                end
            end
        end
    end

endmodule

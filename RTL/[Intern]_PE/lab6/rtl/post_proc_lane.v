`timescale 1ns / 1ps

module post_proc_lane (
    input  wire                   clk,
    input  wire                   rst,
    input  wire                   valid_in,
    input  wire signed [31:0]     psum_in,
    input  wire signed [31:0]     bias_in,
    input  wire signed [15:0]     mult_scale,
    input  wire        [4:0]      shift_amt,
    input  wire signed [7:0]      res_in,
    input  wire                   res_en,
    input  wire                   relu_en,
    output reg  signed [7:0]      data_out,
    output reg                    valid_out
);

    // =========================================================================
    // Stage 1 Registers: Bias Addition & Control Forwarding
    // =========================================================================
    reg signed [31:0] s1_bias_reg;
    reg               v_d1;
    reg signed [15:0] mult_scale_d1;
    reg        [4:0]  shift_amt_d1;
    reg signed [7:0]  res_d1;
    reg               res_en_d1;
    reg               relu_en_d1;

    always @(posedge clk) begin
        if (rst) begin
            s1_bias_reg   <= 32'sd0;
            v_d1          <= 1'b0;
            mult_scale_d1 <= 16'sd0;
            shift_amt_d1  <= 5'd0;
            res_d1        <= 8'sd0;
            res_en_d1     <= 1'b0;
            relu_en_d1    <= 1'b0;
        end else begin
            s1_bias_reg   <= psum_in + bias_in;
            v_d1          <= valid_in;
            mult_scale_d1 <= mult_scale;
            shift_amt_d1  <= shift_amt;
            res_d1        <= res_in;
            res_en_d1     <= res_en;
            relu_en_d1    <= relu_en;
        end
    end

    // =========================================================================
    // Stage 2 Registers: 32x16 Signed Multiplier & Control Forwarding
    // =========================================================================
    reg signed [47:0] s2_mul_reg;
    reg               v_d2;
    reg        [4:0]  shift_amt_d2;
    reg signed [7:0]  res_d2;
    reg               res_en_d2;
    reg               relu_en_d2;

    always @(posedge clk) begin
        if (rst) begin
            s2_mul_reg   <= 48'sd0;
            v_d2         <= 1'b0;
            shift_amt_d2 <= 5'd0;
            res_d2       <= 8'sd0;
            res_en_d2    <= 1'b0;
            relu_en_d2   <= 1'b0;
        end else begin
            s2_mul_reg   <= s1_bias_reg * mult_scale_d1;
            v_d2         <= v_d1;
            shift_amt_d2 <= shift_amt_d1;
            res_d2       <= res_d1;
            res_en_d2    <= res_en_d1;
            relu_en_d2   <= relu_en_d1;
        end
    end

    // =========================================================================
    // Stage 3 Logic: Arithmetic Right Shift, Saturation, Residual Add & ReLU
    // =========================================================================
    wire signed [47:0] round_offset = (shift_amt_d2 > 5'd0) ? (48'sd1 <<< (shift_amt_d2 - 1)) : 48'sd0;
    wire signed [47:0] rounded_val  = s2_mul_reg + round_offset;
    wire signed [47:0] shifted_val  = rounded_val >>> shift_amt_d2;

    // Saturation clipping to INT8 [-128, 127]
    reg signed [7:0] clipped_y2;
    always @(*) begin
        if (shifted_val > 48'sd127)
            clipped_y2 = 8'sd127;
        else if (shifted_val < -48'sd128)
            clipped_y2 = -8'sd128;
        else
            clipped_y2 = shifted_val[7:0];
    end

    // Residual Addition & Second Saturation Clipping
    wire signed [8:0] res_sum = clipped_y2 + (res_en_d2 ? res_d2 : 8'sd0);
    reg signed [7:0] res_clipped;
    always @(*) begin
        if (res_sum > 9'sd127)
            res_clipped = 8'sd127;
        else if (res_sum < -9'sd128)
            res_clipped = -8'sd128;
        else
            res_clipped = res_sum[7:0];
    end

    // Activation Function: ReLU
    reg signed [7:0] final_val;
    always @(*) begin
        if (relu_en_d2 && (res_clipped < 8'sd0))
            final_val = 8'sd0;
        else
            final_val = res_clipped;
    end

    // Output Registers
    always @(posedge clk) begin
        if (rst) begin
            data_out  <= 8'sd0;
            valid_out <= 1'b0;
        end else begin
            data_out  <= final_val;
            valid_out <= v_d2;
        end
    end

endmodule

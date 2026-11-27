`timescale 1ns / 1ps

module argmax #(
    parameter NUM_CLASSES = 9,
    parameter SCORE_WIDTH = 32
)(
    input  wire                          clk,
    input  wire                          rst,
    input  wire                          start,
    input  wire                          valid_in,
    input  wire signed [SCORE_WIDTH-1:0] score_in,
    input  wire [3:0]                    class_in,
    input  wire                          last_score,
    output reg                           done,
    output reg  [3:0]                    max_class,
    output reg  signed [SCORE_WIDTH-1:0] max_score
);

    always @(posedge clk) begin
        if (rst) begin
            done      <= 1'b0;
            max_class <= 4'd0;
            max_score <= -{1'b0, {(SCORE_WIDTH-1){1'b1}}}; // Minimum signed number
        end else begin
            if (start && !valid_in) begin
                done      <= 1'b0;
                max_class <= 4'd0;
                max_score <= -{1'b0, {(SCORE_WIDTH-1){1'b1}}};
            end

            if (valid_in) begin
                if (start || score_in > max_score || (class_in == 4'd0 && max_score == -{1'b0, {(SCORE_WIDTH-1){1'b1}}})) begin
                    max_score <= score_in;
                    max_class <= class_in;
                end

                if (last_score || (class_in == NUM_CLASSES - 1)) begin
                    done <= 1'b1;
                end
            end
        end
    end

endmodule

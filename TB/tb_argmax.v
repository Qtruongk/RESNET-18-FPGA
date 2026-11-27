`timescale 1ns / 1ps

module tb_argmax;

    reg                   clk;
    reg                   rst;
    reg                   start;
    reg                   valid_in;
    reg  signed [31:0]    score_in;
    reg  [3:0]            class_in;
    reg                   last_score;
    wire                  done;
    wire [3:0]            max_class;
    wire signed [31:0]    max_score;

    argmax #(
        .NUM_CLASSES (9),
        .SCORE_WIDTH (32)
    ) dut (
        .clk        (clk),
        .rst        (rst),
        .start      (start),
        .valid_in   (valid_in),
        .score_in   (score_in),
        .class_in   (class_in),
        .last_score (last_score),
        .done       (done),
        .max_class  (max_class),
        .max_score  (max_score)
    );

    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    integer i;
    integer err_count = 0;
    reg signed [31:0] test_scores [0:8];

    // 9 Classes: Center(0), Donut(1), Edge-Loc(2), Edge-Ring(3), Loc(4), Random(5), Scratch(6), Near-full(7), none(8)
    initial begin
        rst        = 1;
        start      = 0;
        valid_in   = 0;
        score_in   = 0;
        class_in   = 0;
        last_score = 0;

        // Set class 6 (Scratch) as highest score
        test_scores[0] = -32'sd150;
        test_scores[1] = -32'sd20;
        test_scores[2] = 32'sd45;
        test_scores[3] = 32'sd10;
        test_scores[4] = -32'sd5;
        test_scores[5] = 32'sd88;
        test_scores[6] = 32'sd120; // Highest (Scratch)
        test_scores[7] = 32'sd30;
        test_scores[8] = -32'sd200;

        @(posedge clk);
        rst <= 0;
        @(posedge clk);

        $display("=========================================================================");
        $display("STARTING TESTBENCH: Argmax (9 Classes) Verification");
        $display("=========================================================================");

        start <= 1;
        @(posedge clk);
        start <= 0;

        for (i = 0; i < 9; i = i + 1) begin
            valid_in   <= 1;
            class_in   <= i[3:0];
            score_in   <= test_scores[i];
            last_score <= (i == 8);
            @(posedge clk);
        end

        valid_in   <= 0;
        last_score <= 0;

        wait (done == 1);
        @(posedge clk);

        $display("  Argmax Result: max_class = %0d (Scratch), max_score = %0d", max_class, max_score);
        if (max_class !== 4'd6 || max_score !== 32'sd120) begin
            $display("  --> ERROR in Argmax!");
            err_count = err_count + 1;
        end

        repeat (5) @(posedge clk);

        if (err_count == 0) begin
            $display("=========================================================================");
            $display("PASS: Argmax 9-class defect decision verified successfully!");
            $display("=========================================================================");
        end else begin
            $display("FAIL: Argmax had errors!");
        end

        $finish;
    end

endmodule

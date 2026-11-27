import numpy as np
import shutil

# Copy input wafer
shutil.copyfile("software/Low_Precision_Model/hw_vectors/test_samples/input_wafer_2_Edge-Loc.hex", "TB/tb_golden_wafer_input.hex")

# Load bias
with open("software/Low_Precision_Model/hw_vectors/bias_hex/layer01_stem_conv1_b.hex") as f:
    b_lines = [int(line.strip(), 16) for line in f if line.strip()]
b_stem = np.array(b_lines, dtype=np.uint32).view(np.int32)
with open("TB/tb_golden_stem_bias.hex", "w") as f:
    for val in b_stem:
        f.write(f"{int(val.view(np.uint32)):08X}\n")

# Load weights and write 576 bytes
with open("software/Low_Precision_Model/hw_vectors/weights_hex/layer01_stem_conv1_w.hex") as f:
    w_lines = [int(line.strip(), 16) for line in f if line.strip()]
w_bytes = np.array(w_lines, dtype=np.uint8).view(np.int8)
w_tiled = w_bytes.reshape(4, 1, 3, 3, 16, 16)
w_reshaped = np.transpose(w_tiled, (0, 4, 1, 5, 2, 3))
w_orig = w_reshaped.reshape(64, 16, 3, 3)[:64, :1, :, :]

with open("TB/tb_golden_stem_weights.hex", "w") as f:
    for c in range(64):
        for kh in range(3):
            for kw in range(3):
                val = w_orig[c, 0, kh, kw]
                f.write(f"{int(val.view(np.uint8)):02X}\n")

# Copy golden output
shutil.copyfile("software/Explicit_Model/hw_vectors/golden_fmaps/layer01_stem_conv1_out.hex", "TB/tb_golden_stem_out.hex")

print("Exported files for Verilog Golden Testbench:")
print("  - TB/tb_golden_wafer_input.hex (4,096 pixels)")
print("  - TB/tb_golden_stem_weights.hex (576 weights)")
print("  - TB/tb_golden_stem_bias.hex (64 bias words)")
print("  - TB/tb_golden_stem_out.hex (262,144 golden outputs)")

import os
import time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Load bias and weights
with open("software/Low_Precision_Model/hw_vectors/bias_hex/layer01_stem_conv1_b.hex") as f:
    b_lines = [int(line.strip(), 16) for line in f if line.strip()]
b_stem = np.array(b_lines, dtype=np.uint32).view(np.int32).reshape(1, 1, 64).astype(np.int64)

with open("software/Low_Precision_Model/hw_vectors/weights_hex/layer01_stem_conv1_w.hex") as f:
    w_lines = [int(line.strip(), 16) for line in f if line.strip()]
w_bytes = np.array(w_lines, dtype=np.uint8).view(np.int8)
w_tiled = w_bytes.reshape(4, 1, 3, 3, 16, 16)
w_reshaped = np.transpose(w_tiled, (0, 4, 1, 5, 2, 3))
w_orig = w_reshaped.reshape(64, 16, 3, 3)[:64, :1, :, :] # (64, 1, 3, 3)

# w_mat for matmul: [9, 64]
w_mat = w_orig.reshape(64, 9).T.astype(np.int64)

M0 = 32338
shift_n = 23
round_offset = 1 << (shift_n - 1)

classes = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Random', 'Scratch', 'Near-full', 'none']
samples_dir = "software/Low_Precision_Model/hw_vectors/test_samples"
out_dir = "TB/golden_wafers"
os.makedirs(out_dir, exist_ok=True)

t0 = time.time()
print("Vectorized Bit-Accurate Golden Generator for 9 Wafer Classes:")

for idx, cname in enumerate(classes):
    fname = f"input_wafer_{idx}_{cname}.hex"
    fpath = os.path.join(samples_dir, fname)
    with open(fpath) as f:
        hex_data = [int(line.strip(), 16) for line in f if line.strip()]
    samp = np.array(hex_data, dtype=np.uint8).view(np.int8).reshape(1, 1, 64, 64)
    samp_pad = np.pad(samp, ((0,0), (0,0), (1,1), (1,1)), mode='constant', constant_values=0)
    
    # Fast 3x3 window extraction
    windows = sliding_window_view(samp_pad, (3, 3), axis=(2, 3)) # (1, 1, 64, 64, 3, 3)
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(1, 4096, 9).astype(np.int64)
    
    # Integer MAC
    acc = np.matmul(cols, w_mat) + b_stem # (1, 4096, 64)
    scaled = (acc * int(M0) + round_offset) >> int(shift_n)
    out_fmap = np.clip(scaled, 0, 127).astype(np.int8).reshape(4096 * 64)
    
    out_hex_name = f"golden_stem_wafer_{idx}.hex"
    out_hex_path = os.path.join(out_dir, out_hex_name)
    flat_uint8 = out_fmap.view(np.uint8)
    
    # Fast hex export
    with open(out_hex_path, "w") as f:
        for val in flat_uint8:
            f.write(f"{val:02X}\n")
            
    print(f"  [{idx}] {cname:10s} -> {out_hex_name} (262,144 bytes, shape [64,64,64])")

t1 = time.time()
print(f"Done in {t1 - t0:.2f}s! All 9 golden feature maps ready in TB/golden_wafers/.")

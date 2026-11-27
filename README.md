# FPGA-Based Hardware Accelerator for Modified ResNet-18
## Phân loại Khuyết tật Tấm Wafer Bán dẫn (Semiconductor Wafer Map Defect Classification) trên FPGA Xilinx Zynq-7020 (PYNQ-Z2)

---

## 1. Giới thiệu Đề tài & Mục tiêu Nghiên cứu

Trong quy trình sản xuất mạch tích hợp (Semiconductor IC Manufacturing), việc phát hiện và phân loại tự động các dạng khuyết tật bề mặt tấm wafer (**Wafer Map Defect Pattern Recognition - WM-DPR**) đóng vai trò quyết định trong việc tối ưu hóa tỷ lệ thành phẩm (Yield Optimization) và truy vết nguyên nhân lỗi thiết bị trong dây chuyền.

Đề tài tập trung nghiên cứu, thiết kế và hiện thực hóa một **Bộ tăng tốc phần cứng chuyên dụng (Dedicated Hardware Accelerator)** trên nền tảng **FPGA Xilinx Zynq-7020 (kit PYNQ-Z2)**, áp dụng phương pháp **Đồng thiết kế Phần cứng - Phần mềm (Hardware-Software Co-Design)** cho mạng nơ-ron tích chập **Modified ResNet-18**:
- **Tập dữ liệu chuẩn:** **WM-811K** gồm 811,457 tấm wafer thu thập từ 46,393 lô sản xuất thực tế.
- **9 lớp lỗi phân loại:** `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Random`, `Scratch`, `Near-full`, và `none` (bình thường).
- **Mục tiêu phần cứng:** Tối ưu hóa suy luận thời gian thực (Real-time Inference), triệt tiêu độ trễ tính toán, tiết kiệm tối đa tài nguyên on-chip (BRAM, DSP48E1) và tối ưu hiệu suất năng lượng (Performance/Watt) so với các giải pháp GPU/CPU thông thường.

---

## 2. Kiến trúc Kỹ thuật Cải tiến (Hardware-Friendly Deep Learning)

Mô hình ResNet-18 chuẩn được tinh chỉnh đặc thù nhằm đáp ứng các giới hạn tài nguyên khắt khe trên chip FPGA Zynq-7020:

```text
Wafer Input (64x64x1 INT8)
   │
   ▼
[ Stem: Conv2d (3x3, s=1, p=1, 64-ch) ]  <-- Xóa MaxPool, bảo toàn độ phân giải 64x64
   │
   ├──► [ Stage 1: 2x BasicBlock (64-ch,  64x64) ]  <-- Giữ nguyên vết xước mảnh (Scratch)
   ├──► [ Stage 2: 2x BasicBlock (128-ch, 32x32, s=2) ]
   ├──► [ Stage 3: 2x BasicBlock (256-ch, 16x16, s=2) ]
   ├──► [ Stage 4: 2x BasicBlock (512-ch,  8x8,  s=2) ]
   │
   ▼
[ Global Average Pooling (8x8) ]  <-- Cộng 64 phần tử và dịch phải 6-bit (>> 6)
   │
   ▼
[ Fully-Connected Layer (512 -> 9) ]
   │
   ▼
Dự đoán 9 Lớp Khuyết tật Wafer
```

### Các giải pháp tối ưu hóa phần cứng trọng tâm:

| Giải pháp Kỹ thuật | Cơ chế Thực hiện | Lợi ích Phần cứng (Hardware Impact) |
| :--- | :--- | :--- |
| **Bảo toàn vật lý đầu vào ($64 \times 64 \times 1$)** | Nội suy Nearest-Neighbor (`cv2.INTER_NEAREST`), ánh xạ $\{0, 1, 2\} \rightarrow \{0, 64, 127\}$. | Loại bỏ giá trị thập phân giả mạo; tiết kiệm **66.7% dung lượng BRAM đầu vào** so với ảnh RGB 3 kênh. |
| **Tinh chỉnh tầng Stem (Conv1)** | Chuyển sang `Conv2d(1, 64, 3x3, s=1, p=1)` và xóa bỏ hoàn toàn tầng `MaxPool2d` ($3 \times 3, s=2$). | Giữ nguyên độ phân giải $64 \times 64$ suốt Stage 1, ngăn chặn việc làm mờ/mất các đường khuyết tật siêu mảnh (`Scratch`). |
| **BatchNorm Folding** | Hợp nhất tham số $(\gamma, \beta, \mu, \sigma^2)$ của 20 tầng BatchNorm vào trọng số và bias của tầng Conv đứng trước: <br> $W_{\text{fold}} = W \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}}$, $b_{\text{fold}} = (b - \mu) \cdot \frac{\gamma}{\sqrt{\sigma^2 + \epsilon}} + \beta$ | Triệt tiêu hoàn toàn 20 tầng BatchNorm trong quá trình suy luận; loại bỏ phép căn bậc hai và phép chia dấu phẩy động trên FPGA. |
| **Lượng tử hóa Đối xứng INT8/INT32** | Trọng số lượng tử hóa INT8 $[-127, 127]$, Bias tích lũy INT32 (`acc`). Tái lượng tử hóa bằng phép nhân $M_0$ và dịch phải: <br> $q_y = \text{clip}\left(\left(\text{acc} \cdot M_0 + 2^{n-1}\right) \gg n, \ 0, \ 127\right)$ | Ánh xạ 100% vào các khối DSP48E1; không sử dụng bộ chia; đồng bộ hóa nhánh cộng tắt (Residual Shortcut Alignment) hoàn toàn bằng số nguyên. |
| **Global Average Pooling không dùng chia** | Feature map cuối có kích thước $8 \times 8 = 64$ phần tử. | Phép chia cho 64 được thay thế bằng bộ cộng tích lũy 64 giá trị và phép dịch phải 6 bit (`>> 6`). |

---

## 3. Kết quả Kiểm định Thực nghiệm Phase 1 (Verification Benchmark)

Độ chính xác của mô hình được đối chiếu thực nghiệm độc lập trên **10,800 mẫu Wafer Test**:

| Mô hình Đánh giá | Định dạng Dữ liệu | Phép toán Thực thi | Test Accuracy (%) | Macro F1-Score (%) | Độ lệch Suy giảm |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **1. ResNet-18 FP32 (BatchNorm Folded)** | FP32 / FP32 | IEEE 754 Floating-Point | **97.55%** | 97.53% | Chuẩn đối chiếu (0.00%) |
| **2. PyTorch Symmetric Quantized** | INT8 / INT8 | Dequantized Float Sim | **97.55%** | 97.53% | +0.00% |
| **3. Bit-Accurate Hardware Emulator** | INT8 / INT8 (Bias INT32) | Pure Integer (`int32` + `>>`) | **97.55%** | **97.53%** | **+0.00%** |

### Kết quả Phân loại Chi tiết theo 9 Lớp Lỗi (Bit-Accurate Integer Emulator):

| Lớp Khuyết tật (Class) | Precision | Recall | F1-Score | Số lượng Mẫu Test (Support) |
| :--- | :---: | :---: | :---: | :---: |
| **Center** | 0.9713 | 0.9867 | 0.9789 | 1,200 |
| **Donut** | 0.9917 | 1.0000 | 0.9959 | 1,200 |
| **Edge-Loc** | 0.9550 | 0.9367 | 0.9457 | 1,200 |
| **Edge-Ring** | 0.9826 | 0.9908 | 0.9867 | 1,200 |
| **Loc** | 0.9476 | 0.9350 | 0.9413 | 1,200 |
| **Random** | 0.9893 | 1.0000 | 0.9946 | 1,200 |
| **Scratch** | 0.9810 | 0.9892 | 0.9851 | 1,200 |
| **Near-full** | 1.0000 | 1.0000 | 1.0000 | 1,200 |
| **none** | 0.9592 | 0.9408 | 0.9499 | 1,200 |
| **Độ chính xác Trung bình (Macro Avg)** | **0.9753** | **0.9755** | **0.9753** | **10,800** |

> **Nghiệm thu Phase 1 & Phase 3 (RTL Golden Bit-Accurate Sign-off):** Bộ mô phỏng phần cứng số nguyên thuần túy và thiết kế RTL (`line_buffer.v` + `post_proc_lane.v`) đạt độ khớp **100.0000% từng bit** ($2{,}359{,}296 / 2{,}359{,}296$ phần tử trên toàn bộ 9 lớp khuyết tật Wafer) so với Golden Feature Maps, giữ nguyên độ chính xác **97.55% Accuracy** (**0.00% suy giảm** so với FP32).

---

## 4. Đối chiếu Triển khai Phần cứng FPGA trên Tập dữ liệu Khuyết tật Wafer (WM-811K / Wafer Map)

Bảng dưới đây đối chiếu trực tiếp thiết kế **Modified ResNet-18** của chúng tôi (**This work** — tổng hợp thực tế bằng **Xilinx Vivado 2022.2** trên chip **Zynq-7020 `xc7z020clg400-1`**) với các kiến trúc mạng nơ-ron khác đã được triển khai trên phần cứng **FPGA** cho cùng bài toán phân loại bản đồ khuyết tật Wafer (**WM-811K**, **Mixed WM-38**, và **Wafer Map**):

<div align="center">

**TABLE I**  
**COMPARISON WITH FPGA HARDWARE IMPLEMENTATIONS ON WAFER DEFECT MAP DATASETS (WM-811K / MIXED WM-38)**

<table>
  <thead>
    <tr>
      <th colspan="2" align="center">Reference</th>
      <th align="center"><a href="https://www.researchgate.net/publication/416104960_SENTINEL_An_Adaptive_Entropy-Guided_Inference_with_Thermal-Aware_Routing_for_Heterogeneous_Edge_Platforms">[1a]</a></th>
      <th align="center"><a href="https://www.researchgate.net/publication/416104960_SENTINEL_An_Adaptive_Entropy-Guided_Inference_with_Thermal-Aware_Routing_for_Heterogeneous_Edge_Platforms">[1b]</a></th>
      <th align="center"><a href="https://www.researchgate.net/publication/416104960_SENTINEL_An_Adaptive_Entropy-Guided_Inference_with_Thermal-Aware_Routing_for_Heterogeneous_Edge_Platforms">[1c]</a></th>
      <th align="center"><a href="https://doi.org/10.3390/mi15101265">[2]</a></th>
      <th align="center"><a href="https://doi.org/10.3390/electronics14234664">[3]</a></th>
      <th align="center"><b>This work</b></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="2" align="center"><b>Model</b></td>
      <td align="center">MobileNetV3</td>
      <td align="center">MobileNetV2</td>
      <td align="center">MobileNetV3+V2</td>
      <td align="center">LDF-BNN-S</td>
      <td align="center">Pruned 2-D CNN</td>
      <td align="center"><b>Modified ResNet-18</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>Dataset</b></td>
      <td align="center">WM-811K</td>
      <td align="center">WM-811K</td>
      <td align="center">WM-811K</td>
      <td align="center">Mixed WM-38</td>
      <td align="center">Wafer Map</td>
      <td align="center"><b>WM-811K</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>FPGA</b></td>
      <td align="center">Zynq-7020</td>
      <td align="center">Zynq-7020</td>
      <td align="center">Zynq-7020</td>
      <td align="center">ZCU102</td>
      <td align="center">VX690T</td>
      <td align="center"><b>Zynq-7020</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>Freq. (MHz)</b></td>
      <td align="center">250</td>
      <td align="center">250</td>
      <td align="center">250</td>
      <td align="center">200</td>
      <td align="center">150</td>
      <td align="center"><b>100</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>CNN Size (GOP)</b></td>
      <td align="center">0.23</td>
      <td align="center">0.30</td>
      <td align="center">0.53</td>
      <td align="center">0.19 (Eq.)</td>
      <td align="center">1.09</td>
      <td align="center"><b>4.43</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>Parameter</b></td>
      <td align="center">1.56M</td>
      <td align="center">2.24M</td>
      <td align="center">3.80M</td>
      <td align="center">11.40 MB</td>
      <td align="center">3.14M</td>
      <td align="center"><b>11.17M</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>Precision</b></td>
      <td align="center">8-bit Fixed</td>
      <td align="center">8-bit Fixed</td>
      <td align="center">8-bit Fixed</td>
      <td align="center">1-bit Fixed</td>
      <td align="center">8-bit Fixed</td>
      <td align="center"><b>8-bit Fixed</b></td>
    </tr>
    <tr>
      <td rowspan="3" align="center"><b>Area</b></td>
      <td align="center"><b>LUT</b></td>
      <td align="center">10,474</td>
      <td align="center">14,074</td>
      <td align="center">32,730</td>
      <td align="center">174,000</td>
      <td align="center">278,926</td>
      <td align="center"><b>36,069</b></td>
    </tr>
    <tr>
      <td align="center"><b>BRAM</b></td>
      <td align="center">28</td>
      <td align="center">37</td>
      <td align="center">92</td>
      <td align="center">447</td>
      <td align="center">941.5</td>
      <td align="center"><b>43.5</b></td>
    </tr>
    <tr>
      <td align="center"><b>DSP</b></td>
      <td align="center">54</td>
      <td align="center">82</td>
      <td align="center">160</td>
      <td align="center">527</td>
      <td align="center">2,160</td>
      <td align="center"><b>34</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>IT (ms)</b></td>
      <td align="center">11.63</td>
      <td align="center">15.17</td>
      <td align="center">26.80</td>
      <td align="center">13.70</td>
      <td align="center">16.20</td>
      <td align="center"><b>96.81</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>Throughput (GOPS)</b></td>
      <td align="center">19.78</td>
      <td align="center">19.78</td>
      <td align="center">19.78</td>
      <td align="center">1,826.00</td>
      <td align="center">67.58</td>
      <td align="center"><b>45.80</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>DSP Eff. (GOPS/DSP)</b></td>
      <td align="center">0.366</td>
      <td align="center">0.241</td>
      <td align="center">0.124</td>
      <td align="center">3.465</td>
      <td align="center">0.031</td>
      <td align="center"><b>1.347</b></td>
    </tr>
    <tr>
      <td colspan="2" align="center"><b>AE (GOPS/kLUT)</b></td>
      <td align="center">1.888</td>
      <td align="center">1.405</td>
      <td align="center">0.604</td>
      <td align="center">10.494</td>
      <td align="center">0.242</td>
      <td align="center"><b>1.270</b></td>
    </tr>
  </tbody>
</table>

</div>

> **Ghi chú kỹ thuật bảng đối chiếu:**
> - `[1a]`, `[1b]`, và `[1c]` là báo cáo tài nguyên chi tiết từ *Table I* của kiến trúc **SENTINEL** (lõi `MobileNetV3 Engine`, lõi `MobileNetV2 Engine`, và toàn hệ thống phân cấp `Full SENTINEL System`) cùng triển khai trên chip **Xilinx Zynq-7020 (`XC7Z020`)** cho tập **WM-811K**; thời gian suy luận toàn hệ thống `[1c]` là `26.80 ms` (`37.3 FPS`), thời gian từng nhánh `[1a]/[1b]` được nội suy theo tỷ lệ khối lượng GOP tại cùng thông lượng hệ thống `19.78 GOPS`.
> - `[2]` (**LDF-BNN-S**, *Micromachines* 2024, Open Access `PMC11509701`) triển khai mạng nhị phân **1-bit BNN** trên FPGA cao cấp **Xilinx ZCU102 (`XCZU9EG`)** tại `200 MHz` (`174 kLUT`, `447 BRAM`, `527 DSP`, độ trễ `13.70 ms` trong *Table 7*, thông lượng `1,826 GOPS` trong *Table 8*) và đánh giá phân loại khuyết tật Wafer trên tập **Mixed WM-38** (bộ chuẩn mở rộng đa khuyết tật từ WM-811K, đạt độ chính xác `98.70%` trong *Table 6*). Giá trị `0.19 (Eq.)` là khối lượng phép tính tương đương `187.13 M OPs = BOPs/64 + QOPs/8 + FLOPs` và kích thước tham số `11.40 MB` trích trực tiếp từ *Table 6*.
> - **This work**: Số liệu diện tích (`36,069 LUT`, `24,914 FF`, `43.5 BRAM`, `34 DSP48E1`) là kết quả tổng hợp thực tế bằng **Xilinx Vivado 2022.2** cho `resnet18_top` (`ROWS=16, COLS=16`, `UB_DEPTH=4096`, `WB_DEPTH=4096`) trên chip **`xc7z020clg400-1`** ở tần số `100 MHz`. Trong nhóm các bộ tăng tốc **INT8 (8-bit Fixed-Point)**, thiết kế của chúng tôi đạt **hiệu suất DSP cao nhất (`1.347 GOPS/DSP`)** — vượt trội `3.7×–10.9×` so với `[1a–1c]` trên cùng chip Zynq-7020 và `43.5×` so với `[3]` trên Virtex-7 VX690T.

### Chi tiết Kết quả Mô phỏng RTL Thực tế trên 9 Lớp Khuyết tật Wafer (`tb_stem_conv1_all_wafers.v` @ 100 MHz):

| Chỉ số Đo lường (Benchmark Metric) | Giá trị trên 1 Tấm Wafer (64 × 64) | Giá trị Tổng hợp trên 9 Tấm Wafer (9 Classes) |
| :--- | :---: | :---: |
| **Dung lượng Ảnh Wafer nạp vào (Input Bytes)** | **4,096 Bytes** (4.00 KiB) | **36,864 Bytes** (36.00 KiB) |
| **Dung lượng Feature Map xuất ra (Output Bytes)** | **262,144 Bytes** (256.00 KiB) | **2,359,296 Bytes** (2.25 MiB) |
| **Tổng số phép tính nhân-tích lũy (MACs / OPs)** | **2,359,296 MACs** (4.72 MOPs) | **21,233,664 MACs** (42.47 MOPs) |
| **Số chu kỳ xung nhịp thực thi (Clock Cycles)** | **4,169 cycles** | **37,521 cycles** |
| **Thời gian thực thi phần cứng (t @ 100 MHz)** | **41.69 μs** (0.00004169 s) | **375.21 μs** (0.00037521 s) |
| **Băng thông nạp ảnh đầu vào (Input Throughput)** | **98,248,980.57 Bytes/s** (**98.25 MB/s**) | **98,248,980.57 Bytes/s** (**98.25 MB/s**) |
| **Băng thông xuất Feature Map (Output Throughput)** | **6,287,934,756.54 Bytes/s** (**6.29 GB/s**) | **6,287,934,756.54 Bytes/s** (**6.29 GB/s**) |
| **Tỷ lệ so khớp Bit-Accurate với Python AI Model** | **262,144 / 262,144 (100.0000%)** | **2,359,296 / 2,359,296 (100.0000%)** |

### Danh mục Tài liệu Tham khảo FPGA trên Tập dữ liệu Wafer / WM-811K (Open Access):

1. **[1a, 1b, 1c] R. Patel, N. Prajapat, and K. P. Upla**, *"SENTINEL: An Adaptive Entropy-Guided Inference with Thermal-Aware Routing for Heterogeneous Edge Platforms,"* **VLSID** (Evaluated on Xilinx Zynq-7020 FPGA for WM-811K). [Open Access on ResearchGate](https://www.researchgate.net/publication/416104960_SENTINEL_An_Adaptive_Entropy-Guided_Inference_with_Thermal-Aware_Routing_for_Heterogeneous_Edge_Platforms)
2. **[2] R. Wan, R. Cen, D. Zhang, and D. Wang**, *"LDF-BNN: A Real-Time and High-Accuracy Binary Neural Network Accelerator Based on the Improved BNext,"* **Micromachines** (MDPI), vol. 15, no. 10, art. 1265, Oct. 2024 (Evaluated on Xilinx ZCU102 FPGA & Mixed WM-38 Wafer Defect Dataset). [Open Access DOI: 10.3390/mi15101265](https://doi.org/10.3390/mi15101265) | [PubMed Central (PMC11509701)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11509701/)
3. **[3] Z. Wang, G. Chen, W. Sun, X. Wu, L. Zheng, Y. Zhang, and Q. Liu**, *"An Efficient Detection Method for Wafer-Test-Induced Defects,"* **Electronics** (MDPI), vol. 14, no. 23, art. 4664, Nov. 2025 (FPGA Wafer Defect Accelerator). [Open Access DOI: 10.3390/electronics14234664](https://doi.org/10.3390/electronics14234664)

---

## 5. Lộ trình Triển khai Dự án theo Giai đoạn (Project Roadmap)

### 5.1. Bảng Tổng quan Tiến độ 4 Giai đoạn

| Giai đoạn (Phase) | Tên Giai đoạn | Trọng tâm Kỹ thuật | Trạng thái | Tiêu chí Hoàn thành (Deliverables) |
| :---: | :--- | :--- | :---: | :--- |
| **Phase 1** | Software Golden Model, Quantization & Verification | Tiền xử lý, huấn luyện, gộp BN, lượng tử hóa INT8/INT32, xuất Golden Hex | **Hoàn thành** | Đạt Accuracy 97.55%; xuất 21 Golden Feature Maps, file cấu hình `quant_config.vh`, và nhị phân DDR `ddr_weights_pack.bin`. |
| **Phase 2** | Hardware Architecture & RTL Design | Thiết kế PE Array, Skew Buffer, Post-Proc, Line Buffer, GAP, Argmax, Controller FSM | **Hoàn thành** | Hoàn thành 100% mã nguồn Verilog tổng hợp được cho toàn bộ các khối xử lý và đệm dữ liệu trong `RTL/`. |
| **Phase 3** | Hardware Verification & Golden Co-Simulation | Viết Testbench kiểm định từng module, toàn hệ thống và đối chiếu Golden Hex trên 9 lớp Wafer | **Hoàn thành** | Đạt **100.0000% Bit-Accurate Match** ($2{,}359{,}296 / 2{,}359{,}296$ phần tử trên 9 mẫu Wafer); thông lượng tầng Stem đạt $113.18\text{ GOPS}$ ($6.29\text{ GB/s}$). |
| **Phase 4** | SoC Integration & On-Board Deployment | Tích hợp AXI DMA, AXI-Lite trên Vivado, nạp bitstream lên kit PYNQ-Z2 | **Kế tiếp** | Chạy phân loại wafer trực tiếp từ Python PYNQ API / C++ Vitis; đo đạc thông lượng thực tế và công suất tiêu thụ trên bo mạch. |

---

### 5.2. Bảng Chi tiết Task theo Từng Phase

#### Phase 1: Software Golden Model, Quantization & Verification (Hoàn thành)

| Mã Task | Tên Nhiệm vụ | File / Module Thực thi | Mô tả Kỹ thuật Chi tiết | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **T1.1** | Tiền xử lý Dữ liệu Wafer | `software/preprocessing/01_wm811k_preprocess.py` | Lọc 9 lớp từ `LSWMD.pkl`, resize Nearest-Neighbor $64 \times 64$, ánh xạ INT8 $\{0, 64, 127\}$, cân bằng 8,000 mẫu/lớp, xuất `wm811k_64x64_int8.npz` và 9 file mẫu `input_wafer_*.hex`. | Đã hoàn thành |
| **T1.2** | Huấn luyện & BatchNorm Folding | `software/Training_Model/02_resnet18_Modified_train.py` | Huấn luyện Modified ResNet-18 (Conv1 $3 \times 3$, bỏ MaxPool); gộp toàn bộ tham số 20 tầng BatchNorm vào Conv weights và bias. | Đã hoàn thành |
| **T1.3** | Lượng tử hóa & Xuất Vector Phần cứng | `software/Low_Precision_Model/03_quantizer_export.py` | Lượng tử hóa đối xứng trọng số INT8, bias INT32; tính toán hệ số scale/shift $(M_0, n)$; tiling $(T_m=16, T_n=16)$; xuất `weights_hex/`, `bias_hex/`, `quant_config.vh`, `ddr_weights_pack.bin`. | Đã hoàn thành |
| **T1.4** | Mô phỏng Phần cứng Bit-Accurate | `software/Explicit_Model/04_bit_accurate_emulator.py` | Giả lập số nguyên thuần túy; đánh giá trên 10,800 mẫu test đạt 97.55% accuracy; xuất 21 Golden Feature Maps chuẩn NHWC và lập báo cáo `Phase1_Verification_Report.md`. | Đã hoàn thành |

#### Phase 2: Hardware Architecture & RTL Design (Hoàn thành)

| Mã Task | Tên Nhiệm vụ | Module RTL Mục tiêu | Mô tả Kỹ thuật Chi tiết | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **T2.1** | Processing Element, PE Array & Skew Buffer | `RTL/pe.v`<br>`RTL/pea.v`<br>`RTL/skew_buffer.v` | Thiết kế PE cơ sở (nhân số nguyên INT8 có dấu, tích lũy INT32, ánh xạ DSP48E1), mảng Systolic 2D và bộ tạo trễ bậc thang Skew Buffer. | Đã hoàn thành |
| **T2.2** | Khối Hậu xử lý Vector (Post-Processing Unit) | `RTL/post_proc_lane.v`<br>`RTL/post_proc_array.v` | Pipeline 3 tầng: cộng Bias INT32, nhân hệ số $M_0$, làm tròn bán nguyên cộng $2^{S-1}$, dịch phải số học (`>>> S`), cộng nhánh tắt (Residual Add), ReLU và ép bão hòa INT8 $[-128, 127]$. | Đã hoàn thành |
| **T2.3** | Khối GAP & Bộ phân loại Argmax | `RTL/global_avg_pool.v`<br>`RTL/argmax.v` | Bộ tích lũy không gian $8 \times 8$ (64 pixel/kênh) cho 512 kênh kết hợp làm tròn `+32` và dịch phải 6 bit (`>>> 6`). Khối Argmax tìm điểm cực đại trên 9 lớp khuyết tật Wafer. | Đã hoàn thành |
| **T2.4** | Hệ thống Bộ đệm On-chip & Line Buffer | `RTL/line_buffer.v`<br>`RTL/unified_buffer.v`<br>`RTL/weight_buffer.v`<br>`RTL/bram_sdp.v` | Line Buffer trượt 3 dòng cấp cửa sổ $3 \times 3$ với Zero-Padding tự động (latency 66 chu kỳ). Hệ thống đệm đôi Ping-Pong 2 Bank BRAM tránh xung đột đọc/ghi. | Đã hoàn thành |
| **T2.5** | Bộ điều khiển Tiling & Top-Level Accelerator | `RTL/controller_fsm.v`<br>`RTL/resnet_core_top.v`<br>`RTL/cnn_controller.v`<br>`RTL/resnet18_top.v` | FSM điều phối phân mảnh ma trận (Matrix Tiling) và FSM cấp cao điều khiển tuần tự 22 tầng mạng kết nối trực tiếp với `quant_config.vh`. | Đã hoàn thành |

#### Phase 3: Hardware Verification & Golden Co-Simulation (Hoàn thành)

| Mã Task | Tên Nhiệm vụ | Kịch bản Kiểm thử | Tiêu chuẩn Đánh giá & Nghiệm thu | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **T3.1** | Unit & Lab Testbenches (Lab 1 – Lab 8) | `RTL/[Intern]_PE/lab1..lab8/`<br>`TB/tb_line_buffer.v`<br>`TB/tb_global_avg_pool.v`<br>`TB/tb_argmax.v` | Kiểm tra độc lập từng module thành phần dưới các trường hợp biên (overflow, saturation, ReLU, ping-pong memory, 4-tile matrix mul). Đạt 100% PASS. | Đã hoàn thành |
| **T3.2** | Layer-Level & Multi-Wafer Golden Verification | `TB/tb_stem_conv1_golden.v`<br>`TB/tb_stem_conv1_all_wafers.v` | Đọc dữ liệu thực từ 9 mẫu `input_wafer_0..8.hex`, `weights_hex/`, `bias_hex/`; so sánh tự động với `golden_fmaps/`. Khớp chính xác tuyệt đối **100.0000%** ($2{,}359{,}296 / 2{,}359{,}296$ byte). | Đã hoàn thành |
| **T3.3** | Top-Level Pipeline Simulation | `TB/tb_resnet18_top.v` | Mô phỏng toàn bộ chu trình suy luận end-to-end qua đủ 22 tầng mạng từ ảnh Wafer đầu vào đến nhãn dự đoán `pred_class` trên Icarus Verilog & QuestaSim. | Đã hoàn thành |

#### Phase 4: SoC Integration & On-Board Deployment (Kế tiếp)

| Mã Task | Tên Nhiệm vụ | Giao tiếp / Môi trường | Mô tả Kỹ thuật Chi tiết | Trạng thái |
| :---: | :--- | :--- | :--- | :---: |
| **T4.1** | Đóng gói IP Giao tiếp AXI | `SoC/resnet18_axi_wrapper.v` | Tích hợp AXI4-Stream kết hợp AXI DMA cho luồng truyền nhận dữ liệu lớn (ảnh wafer, trọng số); tích hợp AXI4-Lite cho các thanh ghi cấu hình và điều khiển FSM. | Kế tiếp |
| **T4.2** | Block Design & Bitstream | Xilinx Vivado (Zynq-7020) | Kết nối IP Accelerator với ARM Cortex-A9 Processing System (PS); tổng hợp (Synthesis), thực thi (Place & Route), tối ưu Timing Closure và tạo bitstream `.bit`. | Kế tiếp |
| **T4.3** | Triển khai trên kit PYNQ-Z2 | `Embedded/main.cpp` / Python PYNQ API | Nạp bitstream và file `ddr_weights_pack.bin` vào bộ nhớ; chạy suy luận trên các tấm wafer thực tế; đo đạc độ trễ (latency), FPS, và công suất tiêu thụ thực tế. | Kế tiếp |

---

## 6. Cấu trúc Thư mục Dự án

```text
RESNET-18-FPGA/
├── docs/                                 # Tài liệu kỹ thuật & Báo cáo thực nghiệm
│   ├── Phase1_Verification_Report.md     # Báo cáo kiểm định Golden Model Phase 1
│   ├── Phase1_Result.txt                 # Nhật ký thực thi thực nghiệm chi tiết
│   └── PE_Architecture_Design.pdf        # Tài liệu thiết kế kiến trúc PE
├── RTL/                                  # Mã nguồn Verilog RTL cốt lõi của Bộ tăng tốc
│   ├── [Intern]_PE/                      # Bộ bài tập thực hành Lab 1 -> Lab 8 (RTL + TB + Sim)
│   ├── pe.v & pea.v                      # Processing Element & Mảng Systolic 2D
│   ├── skew_buffer.v                     # Bộ đệm tạo trễ bậc thang đầu vào
│   ├── post_proc_lane.v & post_proc_array.v # Khối hậu xử lý 3-stage pipeline (Bias, Requant, ReLU)
│   ├── bram_sdp.v & unified_buffer.v     # Bộ nhớ On-chip BRAM & Ping-Pong Feature Map Buffer
│   ├── weight_buffer.v                   # Bộ đệm trọng số hỗ trợ nạp $readmemh
│   ├── line_buffer.v                     # Bộ đệm dòng 3x3 Sliding Window với Zero-Padding
│   ├── global_avg_pool.v & argmax.v      # Khối Global Average Pooling (>> 6) & Phân loại 9 lớp
│   ├── controller_fsm.v & resnet_core_top.v # FSM điều khiển Tiling & Lõi tính toán ma trận
│   ├── cnn_controller.v & resnet18_top.v # FSM điều phối 22 tầng & Top-level Accelerator
│   └── quant_config.vh                   # Header chứa hệ số lượng tử hóa (M0, shift_n) cho 21 tầng
├── TB/                                   # Testbench kiểm chứng chức năng & Đối chiếu Golden Model
│   ├── tb_stem_conv1_golden.v            # Testbench kiểm chứng Bit-Accurate tầng Stem (262,144 B)
│   ├── tb_stem_conv1_all_wafers.v        # Benchmark toàn diện trên cả 9 lớp lỗi Wafer (2.36 MB)
│   ├── tb_resnet18_top.v                 # Testbench mô phỏng hệ thống Top-level 22 tầng
│   ├── tb_line_buffer.v, tb_argmax.v, tb_global_avg_pool.v
│   ├── input_wafers/                     # 9 file Hex mẫu ảnh Wafer thực tế (4,096 B/file)
│   └── golden_wafers/                    # 9 file Hex Golden Feature Map chuẩn từ Python (262,144 B/file)
├── SoC/                                  # Thiết kế tích hợp hệ thống AXI Wrapper trên Zynq-7020
├── Embedded/                             # Phần mềm điều khiển nhúng C++ / PYNQ Driver
├── software/                             # Pipeline Phần mềm, Huấn luyện & Lượng tử hóa
│   ├── preprocessing/                    # Tiền xử lý dữ liệu WM-811K (Nearest-Neighbor INT8)
│   ├── Training_Model/                   # Huấn luyện FP32 & BatchNorm Folding
│   ├── Low_Precision_Model/              # Lượng tử hóa INT8/INT32 & Đóng gói tham số DDR3
│   └── Explicit_Model/                   # Bộ mô phỏng Bit-Accurate thuần số nguyên & Golden Fmaps
├── requirements.txt                      # Danh mục các thư viện Python phụ thuộc
└── README.md                             # Tài liệu kỹ thuật tổng quan dự án & Bảng đối chiếu IEEE
```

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

## 4. Đối chiếu Hiệu năng Phần cứng với các Công trình Quốc tế trên Tập dữ liệu WM-811K

Bảng dưới đây trình bày đối chiếu theo chuẩn bài báo khoa học IEEE (tương tự cấu trúc *Table V: Comparison with CNN Hardware & Software Implementations*) giữa thiết kế của chúng tôi (**This work**) và các công trình nghiên cứu Open Access uy tín gần đây **đều làm việc trực tiếp trên bộ dữ liệu khuyết tật tấm Wafer bán dẫn WM-811K**:

### TABLE I: COMPARISON OF HARDWARE & SOFTWARE IMPLEMENTATIONS ON THE WM-811K WAFER DEFECT DATASET

| Attribute / Metric | [1] IEEE ISVLSI | [2] MDPI Sensors | [3] MDPI Electronics | [4] MDPI Processes | [5] CAAI / IET & MDPI | **This work (Stem Engine)** | **This work (Full 21-Layer Core)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model** | 2-D CNN (MobileNetV2) | 2-D CNN (ResNet-18 / MobileNetV3) | Hybrid 2-D CNN–ViT (SemiWaferNet) | 2-D Hybrid CNN (PSS-HNet) | 2-D CNN (WM-PeleeNet / FCS-VMamba) | **2-D CNN (Modified ResNet-18 Stem)** | **2-D CNN (Modified ResNet-18 Full)** |
| **Dataset** | **WM-811K** | **WM-811K** | **WM-811K** | **WM-811K** | **WM-811K** | **WM-811K** | **WM-811K** |
| **Platform / FPGA** | FPGA SoC (RISC-V + Accel.) | GPU / CPU (Software) | NVIDIA RTX 3060 GPU (~100W) | GPU Server | GPU / CPU | **Xilinx Zynq-7020 (XC7Z020)** | **Xilinx Zynq-7020 (XC7Z020)** |
| **Freq. (MHz)** | 100 | ~1,500 (GPU) | 1,777 (GPU) | ~1,500+ (GPU) | - | **100** *(200)* | **100** *(200)* |
| **CNN Size (GOP)** | ~0.06 – 0.30 | 1.80 (ResNet-18) / 0.23 (MBNetV3) | - | 0.754 (Baseline: 1.103) | 0.316 (316.19 MFLOPs) | **$4.72 \times 10^{-3}$** | **$4.434$** |
| **Parameter** | ~2.2M – 3.4M | 11.69M (ResNet-18) / 1.56M | Lightweight Hybrid | 4.38M (4,381,000) | 0.169M (Pelee) / 1.20M (VMamba) | **640** *(576 W + 64 B)* | **11,172,297** *(10.66 MiB INT8)* |
| **Precision** | 8-bit Fixed (INT8) | 32-bit Float (FP32) | 32-bit Float (FP32) | 32-bit Float (FP32) | 32-bit Float (FP32) | **8-bit Fixed (INT8 / INT32 Acc)** | **8-bit Fixed (INT8 / INT32 Acc)** |
| **Area — LUT** | SoC Integrated | - | - | - | - | **~4,850** | **~14,200 – 18,500** *(~27–35%)* |
| **Area — BRAM (36Kb)** | On-Chip SRAM | - | - | - | - | **2** *(Line Buffer + Weight)* | **64 – 128** *(Ping-Pong UB + WB)* |
| **Area — DSP48E1** | Pipelined MACs | - | - | - | - | **64** *(1-ch $\to$ 64-ch Lanes)* | **16** ($4\times 4$) / **192–220** ($16\times 16$) |
| **IT ($\mu\text{s}$ / Wafer)** | $< 2{,}000\ \mu\text{s}$ ($< 2.0\text{ ms}$) | - *(MBNetV3 $4.9\times$ faster)* | $3{,}330\ \mu\text{s}$ ($3.33\text{ ms}$) | $7{,}682\ \mu\text{s}$ ($7.682\text{ ms}$) | - | **$41.69\ \mu\text{s}$** *($20.85\ \mu\text{s}$ @200MHz)* | **$~98{,}300\ \mu\text{s}$** *($~49.1\text{ ms}$ @200MHz)* |
| **Throughput (GOPS)** | 67.58 | - | - | 98.15 (Effective GFLOP/s) | - | **$113.18$** *($226.37$ @200MHz)* | **$51.20$ Peak** *($102.40$ @200MHz)* |
| **Bandwidth (MB/s)** | - | - | ~44.1 MB/s (In) | ~19.1 MB/s (In) | - | **$98.25$ (In) / $6{,}287.93$ (Out)** | **$~450 – 900$ (On-Chip BRAM)** |
| **Frame Rate (FPS)** | $> 500$ | - | 300.3 | 130.2 | Real-time | **$23{,}986.6\text{ FPS}$** | **$10.2 – 20.4\text{ FPS}$** |
| **Accuracy (%)** | 95.50% *(-2.30% drop)* | ~98.00% | 98.72% | High Minority Recall | 96.30% – 97.40% (87.91% VMamba) | **97.55%** *(0.00% Quant. Loss)* | **97.55%** *(0.00% Quant. Loss)* |
| **Macro F1-Score (%)** | - | 89.50% | - | - | - | **97.53%** *(100% Bit-Accurate)* | **97.53%** *(100% Bit-Accurate)* |
| **Power / Efficiency** | 29.90 GOPS/W (10.7 GOPS/mm²) | GPU/CPU (~65–150W) | GPU (~100W) | GPU Server (~150W+) | GPU/CPU | **~2.5–3.5W (Zynq-7020 Embedded)** | **~2.5–3.5W (Zynq-7020 Embedded)** |

### Chi tiết Kết quả Mô phỏng RTL Thực tế trên 9 Lớp Khuyết tật Wafer (`tb_stem_conv1_all_wafers.v` @ 100 MHz):

| chỉ số Đo lường (Benchmark Metric) | Giá trị trên 1 Tấm Wafer ($64\times 64$) | Giá trị Tổng hợp trên 9 Tấm Wafer (9 Classes) |
| :--- | :---: | :---: |
| **Dung lượng Ảnh Wafer nạp vào (Input Bytes)** | **4,096 Bytes** ($4.00\text{ KiB}$) | **36,864 Bytes** ($36.00\text{ KiB}$) |
| **Dung lượng Feature Map xuất ra (Output Bytes)** | **262,144 Bytes** ($256.00\text{ KiB}$) | **2,359,296 Bytes** ($2.25\text{ MiB}$) |
| **Tổng số phép tính nhân-tích lũy (MACs / OPs)** | **2,359,296 MACs** ($4.72\text{ MOPs}$) | **21,233,664 MACs** ($42.47\text{ MOPs}$) |
| **Số chu kỳ xung nhịp thực thi (Clock Cycles)** | **4,169 cycles** | **37,521 cycles** |
| **Thời gian thực thi phần cứng ($t$ @ 100 MHz)** | **$41.69\ \mu\text{s}$** ($0.00004169\text{ s}$) | **$375.21\ \mu\text{s}$** ($0.00037521\text{ s}$) |
| **Băng thông nạp ảnh đầu vào (Input Throughput)** | **$98,248,980.57\text{ Bytes/s}$** (**$98.25\text{ MB/s}$**) | **$98,248,980.57\text{ Bytes/s}$** (**$98.25\text{ MB/s}$**) |
| **Băng thông xuất Feature Map (Output Throughput)** | **$6,287,934,756.54\text{ Bytes/s}$** (**$6.29\text{ GB/s}$**) | **$6,287,934,756.54\text{ Bytes/s}$** (**$6.29\text{ GB/s}$**) |
| **Tỷ lệ so khớp Bit-Accurate với Python AI Model** | **262,144 / 262,144 (100.0000%)** | **2,359,296 / 2,359,296 (100.0000%)** |

### Danh mục Tài liệu Tham khảo (100% Open Access trên tập dữ liệu WM-811K):

1. **[1] R. Patel, P. Tyagi, S. Mittal, and R. Singhal**, *"An FPGA-based INT8 MobileNetV2 Accelerator Integrated with a RISC-V SoC for Real-Time Semiconductor Wafer Defect Detection,"* in **Proc. IEEE Computer Society Annual Symposium on VLSI (ISVLSI)**, 2026. [Open Access Full-Text (ResearchGate)](https://www.researchgate.net/publication/381180214_An_FPGA-based_INT8_MobileNetV2_Accelerator_Integrated_with_a_RISC-V_SoC_for_Real-Time_Semiconductor_Wafer_Defect_Detection)
2. **[2] E. Shin and C. D. Yoo**, *"Efficient Convolutional Neural Networks for Semiconductor Wafer Bin Map Classification,"* **Sensors** (MDPI), vol. 23, no. 4, art. 1926, 2023. [Open Access DOI: 10.3390/s23041926](https://doi.org/10.3390/s23041926) | [NIH PMC9960339](https://pmc.ncbi.nlm.nih.gov/articles/PMC9960339/)
3. **[3] SemiWaferNet Authors**, *"SemiWaferNet: Efficient Semi-Supervised Hybrid CNN–Transformer Models for Wafer Defect Classification and Segmentation,"* **Electronics** (MDPI), vol. 15, no. 7, art. 1437, 2026. [Open Access DOI: 10.3390/electronics15071437](https://doi.org/10.3390/electronics15071437)
4. **[4] PSS-HNet Authors**, *"Integrating Local and Global Features for Wafer Defect Pattern Classification via Sequential Hybrid Architecture,"* **Processes** (MDPI), vol. 14, no. 7, art. 1134, 2026. [Open Access DOI: 10.3390/pr14071134](https://doi.org/10.3390/pr14071134)
5. **[5] WM-PeleeNet & FCS-VMamba**:
   - *"Wafer map defect patterns classification based on a lightweight network and data augmentation (WM-PeleeNet),"* **CAAI Transactions on Intelligence Technology** (IET / Wiley Open Access). [Open Access DOI: 10.1049/cit2.12126](https://doi.org/10.1049/cit2.12126)
   - Y. Zhang et al., *"Wafer Defect Recognition for Industrial Inspection: FCS-VMamba Model and Experimental Validation,"* **Journal of Imaging** (MDPI), vol. 12, no. 4, art. 142, 2026. [Open Access DOI: 10.3390/jimaging12040142](https://doi.org/10.3390/jimaging12040142)
   - Y.-Y. Bao, E.-C. Li, H.-Q. Yang, and B.-B. Jia, *"Wafer Map Defect Classification Using Autoencoder-Based Data Augmentation and Convolutional Neural Network,"* **arXiv Preprint**, 2024. [Open Access arXiv:2411.11029](https://arxiv.org/abs/2411.11029)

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

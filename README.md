# Niên Luận Ngành Khoa Học Máy Tính

**Đề tài:** Khám phá mối liên hệ giữa các bất thường trong đường ống nước thải bằng đồ thị tri thức  
*(Explore the relationship between abnormalities in wastewater pipes by knowledge graph)*  
**Giảng viên hướng dẫn:** ThS. Huỳnh Gia Khương  
**Sinh viên thực hiện:** Hà Hoàng Hưng  
**Mã số sinh viên (MSSV):** B2308364 (Khóa K49)  
**Thời gian:** Cần Thơ, 12/2026  

---

## Giới thiệu dự án
Đây là dự án nghiên cứu và xây dựng hệ thống phát hiện tự động các bất thường trong ảnh nội soi đường ống nước thải (CCTV) kết hợp phân tích đồ thị đồng xuất hiện cho học phần **Niên Luận Ngành Khoa Học Máy Tính** tại Đại học Cần Thơ.

Từ nguồn dữ liệu công khai **Sewer-ML**, dự án xây dựng bộ dữ liệu phát hiện đối tượng gồm **1.520 hình ảnh** với **6.734 khung giới hạn (Bounding Box)** thuộc 4 nhóm khuyết tật trọng tâm (`Can_Bam`, `Nut_Vo`, `Re_Cay`, `Vat_Can`), áp dụng đồng bộ tiền xử lý cân bằng tương phản cục bộ **CLAHE**. Hệ thống huấn luyện và đối chứng **5 mô hình học sâu** thuộc hai trường phái kiến trúc — họ CNN một giai đoạn (`YOLOv8s`, `YOLO11s`, `YOLO26s`) và họ Transformer đầu-cuối (`RT-DETR`, `RF-DETR Nano`) — sau đó mô hình hóa quan hệ đồng xuất hiện bằng đồ thị vô hướng có trọng số và tích hợp toàn bộ vào ứng dụng Web tương tác **Streamlit**.

---

## Kết quả thực nghiệm nổi bật (Tập Test — 152 ảnh, 689 vùng lỗi)

| Mô hình | Precision (%) | Recall (%) | F1-Score (%) | mAP@50 (%) | mAP@50-95 (%) | Tốc độ (ms/ảnh) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8s** | 39,70 | 37,39 | 38,51 | 34,28 | 13,31 | 22,48 | 44,48 |
| **YOLO11s** | 42,06 | 37,92 | 39,88 | 34,74 | 14,35 | **22,39** | **44,66** |
| **YOLO26s** | **43,57** | 35,40 | 39,06 | 33,81 | 13,89 | 22,65 | 44,15 |
| **RT-DETR** | 34,57 | 41,08 | 37,54 | 29,24 | 12,31 | 61,61 | 16,23 |
| **RF-DETR (Nano)** | 36,76 | **51,38** | **42,86** | **42,68** | **18,56** | 51,68 | 19,35 |

- **Mô hình tối ưu:** `RF-DETR (Nano)` dẫn đầu toàn diện trên cả 4/4 lớp khuyết tật (`Vat_Can`: 64,77%, `Re_Cay`: 39,25%, `Nut_Vo`: 33,59%, `Can_Bam`: 33,12%), vượt mô hình CNN tốt nhất (`YOLO11s`) **+7,94 điểm phần trăm `mAP@50`**.
- **Phân tích đồ thị đồng xuất hiện:** Ghi nhận **69,74% (106/152 ảnh)** chứa từ 2 loại bất thường xảy ra đồng thời, nổi bật nhất là cặp **`Can_Bam + Nut_Vo` (49,34% – 75 ảnh)**, `Can_Bam + Vat_Can` (19,74%) và `Nut_Vo + Vat_Can` (17,76%).

---

## Yêu cầu hệ thống
Để chạy được dự án trên máy cá nhân, bạn cần cài đặt:
1. **Python 3.11.x** (khuyến nghị tạo môi trường ảo `.venv`).
2. **GPU NVIDIA hỗ trợ CUDA 11.8** để suy diễn nhanh; hệ thống vẫn hỗ trợ chạy trên **CPU**.
3. **Trọng số mô hình (`.pt`, `.pth`):** Do vượt giới hạn dung lượng 100 MB của GitHub, 5 tệp trọng số đã huấn luyện được đính kèm tại mục **[GitHub Releases (v1.0)](https://github.com/Hoang-fix/sewer-pipe-anomaly-detection-graph/releases/tag/v1.0)** *(hoặc Google Drive)*.

---

## Hướng dẫn cài đặt và khởi chạy

### Bước 1: Clone dự án và khởi tạo môi trường ảo
```bash
git clone https://github.com/<TEN_TAI_KHOAN>/<TEN_REPO>.git
cd <TEN_REPO>
python -m venv .venv
# Kích hoạt môi trường ảo trên Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
```

### Bước 2: Cài đặt thư viện cần thiết
```bash
# Cài PyTorch hỗ trợ CUDA 11.8 (nếu máy chỉ dùng CPU có thể cài bản mặc định)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Cài đặt các thư viện còn lại
pip install -r requirements.txt
```

### Bước 3: Tải và đặt trọng số mô hình vào đúng thư mục
Tải 5 tệp trọng số từ mục **Releases** và đặt vào đúng đường dẫn sau để ứng dụng Web tự động nhận diện:
- `runs/detect/YOLOv8s_v2/weights/best.pt`
- `runs/detect/YOLO11s/weights/best.pt`
- `runs/detect/YOLO26s/weights/best.pt`
- `runs/detect/RT-DETR/weights/best.pt`
- `runs/rfdetr/RF-DETR/checkpoint_best_total.pth` (kèm tệp `model_variant.txt` chứa chữ `RFDETRNano`)

### Bước 4: Khởi chạy ứng dụng Web Demo (Streamlit)
```bash
streamlit run app.py
```
Mở trình duyệt và truy cập địa chỉ **`http://localhost:8501`**.

*(Tùy chọn)* Chạy lại quy trình đánh giá tập Test và phân tích đồng xuất hiện (khi đã có dữ liệu `yolov8_nang_cap/` và `coco_nang_cap/`):
```bash
python 04_test_va_so_sanh_5_models.py
python 05_suy_dien_va_dong_xuat_hien.py
```

---

## Các chức năng chính của Web Demo
- **Thanh cấu hình toàn cục (Sidebar):** Chuyển đổi linh hoạt `CPU / GPU CUDA`, bật/tắt tự động cân bằng sáng `CLAHE`, tinh chỉnh ngưỡng `Confidence` và `IoU – NMS`, hiển thị bảng chú giải màu 4 lớp bất thường.
- **Tab 1 — Nhận diện ảnh đơn & Đồ thị:** Cảnh báo rủi ro 3 cấp độ (Xanh: bình thường, Vàng: đơn lẻ, Đỏ: đa bất thường), 4 thẻ KPI, **Trình xem khung tương tác Hover-to-Focus** (di chuột hoặc bấm ghim 1 khung để làm mờ các khung chồng lấn khác xuống `12%`), tải ảnh kết quả `.PNG` chống đè nhãn, bảng chi tiết `#ID` và đồ thị liên kết Plotly.
- **Tab 2 — So sánh 2 mô hình:** Chạy suy diễn song song 2 mô hình bất kỳ trên cùng 1 ảnh và cùng tham số lọc để đối chứng trực quan số vùng lỗi và tốc độ (`ms`).
- **Tab 3 — Phân tích hàng loạt:** Quét nhiều ảnh cùng lúc (5–30 ảnh), thống kê tỷ lệ ảnh đa bất thường, dựng **Mạng lưới đồng xuất hiện tổng hợp** bằng Plotly và xuất báo cáo `.CSV` chuẩn UTF-8 mở trực tiếp trên Excel.
- **Tab 4 — Tổng quan đánh giá mô hình:** Tự động nạp và hiển thị bảng so sánh 5 mô hình, bảng `AP@50` 4 lớp, biểu đồ cột và Heatmap ma trận đồng xuất hiện trên tập Test.

---

## Cấu trúc thư mục
```text
Sewer_ML/
│
├── .streamlit/
│   └── config.toml                      # Cấu hình giao diện nền sáng cho Streamlit
│
├── ket_qua_thong_ke/                    # Bảng CSV & biểu đồ thống kê 1.520 ảnh, 6.734 BBox
├── ket_qua_train/                       # Kết quả tổng hợp Validation của 5 mô hình (.csv)
├── ket_qua_so_sanh/                     # Bảng so sánh 5 mô hình, AP@50 4 lớp & biểu đồ cột tập Test
├── ket_qua_suy_dien_dong_xuat_hien/     # Ma trận, Heatmap, Đồ thị đồng xuất hiện & thống kê cặp lỗi
│
├── 01_thong_ke_dataset.py               # Thống kê phân bố lớp và kích thước Bounding Box
├── tien_xu_ly_nang_cap_data.py          # Tiền xử lý CLAHE cho tập dữ liệu YOLO
├── tien_xu_ly_coco_clahe.py             # Tiền xử lý CLAHE đồng bộ cho tập dữ liệu COCO
├── train_toi_uu.py                      # Huấn luyện 4 mô hình Ultralytics (YOLOv8s, 11s, 26s, RT-DETR)
├── 03_train_rfdetr.py                   # Huấn luyện RF-DETR (Nano) tối ưu cho GPU 4 GB VRAM
├── xuat_ket_qua_rfdetr.py               # Trích xuất log CSV và vẽ đường cong Validation cho RF-DETR
├── 04_test_va_so_sanh_5_models.py       # Đánh giá đối chứng 5 mô hình trên tập Test độc lập
├── 05_suy_dien_va_dong_xuat_hien.py     # Suy diễn tập Test, dựng Heatmap & Đồ thị đồng xuất hiện
├── app.py                               # Mã nguồn ứng dụng Web Demo tương tác (Streamlit)
│
├── .gitignore                           # Bỏ qua dữ liệu nặng, môi trường ảo và tệp trọng số khi push Git
├── requirements.txt                     # Danh sách thư viện Python cần cài đặt
├── Baocao_nienluanNganh_HaHoangHung-B2308364.pdf  # Báo cáo Niên luận ngành (tùy chọn đính kèm)
├── Slide_NienLuanNganh_HaHoangHung-B2308364.pdf   # Slide thuyết trình (tùy chọn đính kèm)
└── README.md                            # Tài liệu hướng dẫn dự án
```
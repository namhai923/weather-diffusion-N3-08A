# Kết quả pilot mưa đêm

**Ngày chạy 09/12/2026.** WeatherGen dùng Realistic Vision + ControlNet, cấu hình Rainy + Night từ ảnh BDD100K ban ngày. Hai nhánh raw và QC dùng đúng cùng 20 JPEG. Nhánh raw kế thừa nhãn BDD, nhánh QC dùng nhãn đã duyệt.

## Vận hành QC

| Kiểm tra | Kết quả |
| --- | ---: |
| Tự động Xanh / Vàng / Đỏ | 2 / 6 / 12 |
| Người duyệt giữ nguyên / sửa nhãn / loại | 9 / 11 / 0 |
| Box BDD trước / sau QC | 376 / 353 |
| YOLO tìm lại box tham chiếu trước QC | 58,6% |
| Box nhỏ / vừa / lớn được YOLO tìm lại | 26,0% / 64,5% / 86,0% |
| CLIP đạt mô tả mưa đêm | 20 / 20 |
| Thời gian sinh trung bình | 19,34 giây/ảnh |

Tỷ lệ YOLO dựa trên các box tham chiếu mà detector đã tìm thấy trên ảnh nguồn. Cột thời gian tính bước sinh ảnh, tách khỏi tải model và kiểm định. Lượt này chưa đo thời gian QC thủ công theo ảnh, nên chưa có số phút tiết kiệm. [Số liệu nguồn](results/pilot_qc_summary.json)

![Ảnh BDD100K gốc, gợi ý bus trên ảnh sinh, và nhãn car được giữ sau QC](assets/qc-example.jpg)

Ảnh `16a98dc3-c4e841ab` cho thấy YOLO gợi ý `bus` ngay tại box BDD của một xe `car` với IoU khoảng 0,88. Người duyệt giữ một box `car` và chỉnh vị trí. Hình chỉ đánh dấu vật thể đang xét. Ảnh nguồn © 2018 Regents of the University of California. [Giấy phép dữ liệu BDD100K](BDD100K-DATA-LICENSE.rst)

## Đối chứng YOLO trên 30 ảnh test mưa đêm thật

| Tập train | Ảnh train | mAP@50 | mAP@50–95 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| BDD100K ban ngày | 200 | 33,38% | 16,94% | 64,14% | 26,88% |
| Ban ngày + ảnh sinh thô | 220 | **43,97%** | **24,39%** | **64,48%** | 33,34% |
| Ban ngày + ảnh sinh đã QC | 220 | 41,60% | 24,01% | 63,91% | **34,55%** |

So với baseline, mAP@50–95 tăng **7,45 điểm phần trăm** với nhãn thô và **7,08 điểm** với nhãn QC. So trực tiếp **QC với raw**, Recall tăng **1,21 điểm**. mAP@50 giảm **2,37 điểm**, mAP@50–95 giảm **0,37 điểm** và Precision giảm **0,57 điểm**.

Đây là tín hiệu từ 20 ảnh sinh, một seed và 30 ảnh test. So sánh hai nhánh dùng ảnh sinh đo phần thay đổi của nhãn trên cùng JPEG. Để biết mức thay đổi có ổn định, lặp qua nhiều seed và tăng tập test ảnh thật trước khi mở rộng sang điều kiện khác. [CSV kết quả](results/ablation_metrics.csv) · [Thông số thí nghiệm](results/experiment.json)

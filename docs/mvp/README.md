# WeatherGen MVP dùng Kaggle và QC cục bộ

[Kế hoạch chung](../planMVP.md) · [Slide HTML](WeatherGen-MVP.html) · [Slide PowerPoint](WeatherGen-MVP.pptx) · [Kết quả pilot và ví dụ sửa box](results.md)

Tải file slide HTML rồi mở bằng trình duyệt. File đã nhúng ảnh và số liệu. Dùng phím mũi tên để đổi slide hoặc dùng **In / lưu PDF** để xuất bản in.

## Vì sao cần QC

WeatherGen chuyển ảnh ban ngày có nhãn sang mưa đêm để bổ sung dữ liệu YOLO. Ánh sáng tối và mưa có thể che xe hoặc người, còn diffusion có thể làm đổi lớp hay hình dạng của vật thể. Box gốc chỉ nên dùng lại khi vẫn khớp ảnh sinh. YOLO và CLIP ưu tiên ca cần xem. Người duyệt quyết định giữ, sửa hoặc loại và xuất nhãn sạch.

Pilot đã chạy 20 ảnh **Rainy + Night** từ 200 ảnh ban ngày BDD100K. Ba cấu hình YOLO dùng chung **30 ảnh validation** và **30 ảnh test mưa đêm thật**. Tập train lấy từ split BDD100K `train`. Hai tập đánh giá lấy từ split `val` chính thức rồi tách theo ID video. [Tài liệu BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

## A. Chuẩn bị dữ liệu pilot

Dùng lại gói `pilot-kaggle-input.zip` của team nếu đã có. Để tái tạo đúng danh sách 20 ảnh và ba tập dữ liệu, dùng bản **100K Images** và gói nhãn **2018 theo từng ảnh**. Script xác nhận SHA-256 của từng JPEG theo [danh sách cố định](pilot-split.csv). [Nguồn BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)

```powershell
python -m pip install Pillow
python scripts/mvp/data.py prepare --images-zip "C:/data/bdd100k_images_100k.zip" --labels-zip "C:/data/bdd100k_labels.zip" --out outputs/night-rain-pilot
```

Đầu ra gồm `train/`, `pilot/`, `validation/`, `test/` và `pilot-kaggle-input.zip`. Mỗi tập có JPEG và nhãn gốc `labels.json`.

## B. Sinh ảnh bằng quota GPU miễn phí

1. Tạo notebook **Private** trên Kaggle, import [`kaggle_rain_night.ipynb`](../../notebooks/kaggle_rain_night.ipynb) và thêm `pilot-kaggle-input.zip` qua **Add Input**. Giữ tên file và quyền Private khi tải lên.
2. Bật Internet và chọn Accelerator GPU khi tài khoản còn quota. Chạy hai cell theo thứ tự. Notebook lấy 20 ảnh đầu theo file nhãn, chạy Realistic Vision + ControlNet, với **Rainy + Night**, nguồn **Day**, **seed 42**. YOLO + CLIP chấm qua `backend/verify`.
3. Tải **`kaggle-rain-night-review.zip`** từ link cuối notebook hoặc **Output → `/kaggle/working` → ⋮ → Download**. Nếu file chưa hiện trong Output, bấm Refresh hoặc dùng link tương đối cuối cell. Kiểm tra tải xong rồi dừng phiên GPU.

Quota và máy GPU tùy tài khoản Kaggle. Quy trình này phát sinh **0 credit Modal**. [Tài liệu GPU Kaggle](https://www.kaggle.com/docs/notebooks#adding-a-free-gpu)

## C. Duyệt QC bằng WeatherGen trên máy

Từ thư mục gốc repo trên Windows có Node.js 22.12+ và Python 3.11+, chạy:

```powershell
.\scripts\mvp\start-qc-local.cmd
```

Script cài dependency frontend nếu cần, build trình duyệt rồi mở `http://127.0.0.1:5197/import.html`. Sau lần cài đầu, phần duyệt và xuất ZIP chạy qua localhost. Nếu cổng 5197 đang bận, chạy `.\scripts\mvp\start-qc-local.cmd --port 5198`. Có thể chạy thủ công bằng:

```powershell
cd frontend
npm ci
$env:VITE_API_URL = "/local-only"
npm run build
cd ..
python scripts/mvp/offline_review.py
```

1. Chọn **ZIP nguyên gói** `kaggle-rain-night-review.zip` và bấm **Nhập ảnh vào Review Queue**.
2. Dùng **Before / After / Flick**. Rà ca Đỏ và Vàng trước, ưu tiên vật thể nhỏ và xe hoặc người bị che. Khung chấm là gợi ý tự động. Chỉ thêm box nếu xác nhận được vật thể và chưa có nhãn tương ứng.
3. Chọn **Keep as is**, **Keep with fixed labels** hoặc **Dump**. Xuất **Download decisions (.zip)** thành `weathergen-review.zip`.

Ảnh trong Review Queue của địa chỉ localhost được giữ trong trình duyệt đang dùng. Giữ bản ZIP kết quả Kaggle và ZIP quyết định QC cùng nhau.

## D. Train đối chứng và xem demo

Đóng gói ba cấu hình YOLO từ đúng dữ liệu nguồn và hai ZIP:

```powershell
python scripts/mvp/data.py pack --pilot outputs/night-rain-pilot --generated "C:/path/kaggle-rain-night-review.zip" --review "C:/path/weathergen-review.zip" --out outputs/night-rain-pilot/yolo-ablation-rain-night.zip
```

Import [`kaggle_yolo_ablation.ipynb`](../../notebooks/kaggle_yolo_ablation.ipynb) vào Kaggle với input **`yolo-ablation-rain-night.zip`** ở chế độ Private. Bật GPU miễn phí và chạy ba cell. Notebook dùng cùng checkpoint YOLO11n, 30 epoch, ảnh 640, batch 8 và seed 42. Đầu ra `rain-night-ablation-results.zip` có bảng điểm, log và ba checkpoint `best.pt`.

Xem demo pilot ngay trên máy, không cần các ZIP hay GPU:

```powershell
python -m pip install streamlit==1.52.2
python -m streamlit run scripts/mvp/demo.py
```

Demo dùng số liệu và ảnh minh họa đã lưu trong repo. Máy không có CUDA vẫn duyệt, đóng gói và xem demo được. Dùng Kaggle GPU trong các bước sinh ảnh và train. [Kết quả pilot](results.md)

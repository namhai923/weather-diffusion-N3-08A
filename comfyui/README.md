# ComfyUI D+ cho BDD100K

[Weather Studio](bdd_augment/web_ui/index.html) có hai trang: **Chuyển ảnh** để nạp ảnh, chọn thời tiết, so sánh và duyệt nhãn; **Benchmark** để xem số liệu tham chiếu A/B/C/D v2 và đọc `pilot_report.json` từ lần chạy D+. UI chạy qua API cục bộ theo lệnh bên dưới.

| Thành phần | Luồng MVP |
| --- | --- |
| D · img2img | Đồ thị ComfyUI dùng Canny/Depth từ ảnh gốc và Tile từ ảnh đã chuẩn bị ánh sáng. |
| D1, D6 · giữ vật thể | Differential Diffusion và mask từ GT giảm denoise trong bbox. Bbox nhỏ hơn 96 × 96 px được bảo vệ mạnh hơn. Bbox lớn được khóa trong phần đầu của chuỗi denoise. |
| D2, D5 · vật lý và mưa/tuyết B | Mưa dùng SegFormer để làm ướt mặt đường, giữ vạch kẻ và thêm phản xạ mềm. Vệt mưa từ B mờ dần theo độ sâu và được giảm quanh vật thể có nhãn. Tuyết bám trên lề, vỉa hè và mép đường. |
| D3, D4 · ánh sáng và prompt | Dùng prior cho ngày, đêm và chạng vạng. Từ khóa thời tiết đứng đầu; mỗi prompt giới hạn 77 token CLIP, gồm token đầu và cuối. |
| Nhãn và QA | Giữ kích thước ảnh và toàn bộ `labels` gốc, gồm `box2d`, `poly2d`, ID và thuộc tính từng đối tượng. Khi xuất, cập nhật tên ảnh, thời tiết và thời điểm. Bật YOLO và CLIP để đo benchmark. |

### Chạy Weather Studio trên Windows

1. Cài [ComfyUI](https://docs.comfy.org/installation/manual_install) trên máy có GPU. Đặt `v1-5-pruned-emaonly.safetensors` trong `ComfyUI/models/checkpoints/`. Đặt `control_v11p_sd15_canny.pth`, `control_v11f1p_sd15_depth.pth` và `control_v11f1e_sd15_tile.pth` trong `ComfyUI/models/controlnet/`. Chọn các tệp đúng tên từ [checkpoint SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/main) và [ControlNet 1.1](https://huggingface.co/lllyasviel/ControlNet-v1-1/tree/main).
2. Khởi động ComfyUI qua launcher của nó hoặc chạy `python main.py --listen 127.0.0.1 --port 8188` **trong thư mục ComfyUI**. Nếu cài ở máy GPU khác, đặt `COMFY_URL` thành địa chỉ mà Weather Studio truy cập được. Có thể đặt tên model bằng `COMFY_CHECKPOINT`, `COMFY_CANNY`, `COMFY_DEPTH` và `COMFY_TILE`. Checkpoint và các ControlNet phải cùng kiến trúc.
3. Mở PowerShell **trong thư mục `comfyui/` của repo** và chạy:

```powershell
python -m pip install -r requirements-comfy.txt
python -m uvicorn bdd_augment.web:app --host 127.0.0.1 --port 8000
```

4. Mở [Chuyển ảnh](http://127.0.0.1:8000/#studio) và nạp JPEG/PNG/WebP cùng JSON BDD100K. JSON có thể là một bản ghi hoặc danh sách, miễn có đúng một bản ghi trùng tên ảnh. Với ảnh chưa có nhãn, đặt điều kiện nguồn trong phần tham số. Mặc định nguồn là ban ngày trời quang khi thiếu metadata. Sau khi sinh ảnh, bật **Hiện nhãn** để đối chiếu ảnh trước/sau, rồi chọn **Duyệt ảnh và nhãn** để tải ZIP. Ảnh chưa có nhãn vẫn tải được dưới dạng JPG.

Lần đầu, Python tải [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) và bộ tách token CLIP. Bộ xử lý depth chạy CPU mặc định để dành VRAM cho ComfyUI. Đặt `BDD_DEPTH_DEVICE=cuda` nếu GPU còn tài nguyên. Mỗi lượt lưu `workflow_api.json`, `manifest.json`, ảnh gốc và ảnh kết quả trong `output/comfy_web/`. Workflow tham chiếu các ảnh điều kiện đã tải lên thư mục `ComfyUI/input/bdd-weather/` của phiên đó. Đóng gói ZIP chỉ chứa ảnh và nhãn đã được người dùng duyệt.

### Notebook và benchmark Kaggle T4

**Chạy trực tiếp trên Kaggle.** Import notebook, gắn dataset `solesensei/solesensei_bdd100k`, chọn GPU T4 x2 và bật Internet. Chạy ô **Thiết lập chuyển ảnh** để chọn thời tiết, thời điểm, mức mưa/tuyết, điều kiện nguồn và số ảnh. Mở **Sinh ảnh theo cấu hình** để chạy lựa chọn hiện tại hoặc sửa `DEFAULTS` rồi chọn **Save & Run All**. Mỗi lượt lưu ảnh, nhãn ứng viên, workflow và báo cáo trong một thư mục mới dưới `/kaggle/working/bdd_weather/`. Có thể chọn **So sánh mưa và tuyết** để tạo hai phiên bản cho mỗi ảnh nguồn. Chỉ định `BENCHMARK_FRAMES` để chạy 44 cặp. [Notebook Kaggle](../notebooks/bdd100k_comfyui_kaggle.ipynb) · [Dataset BDD100K](https://www.kaggle.com/datasets/solesensei/solesensei_bdd100k).

Khi chạy tối đa 5 ảnh nguồn, mục **Duyệt nhãn** cho phép xem ảnh trước lớp hiệu ứng cuối. Lần chạy Mưa hoặc Tuyết đầu tiên tải thêm SegFormer B0.

**Demo từ kết quả Kaggle.** Ô **Xuất trang demo HTML** tạo `weather_demo.html` trong thư mục lượt chạy. Tải file từ **Output** của Kaggle và mở trực tiếp trong trình duyệt. Chọn ảnh nguồn, thời tiết, thời điểm và mức độ trong các kết quả đã xuất để xem ảnh và bật hộp, polygon. Nút **Nạp HTML từ Kaggle** thêm ảnh từ lượt chạy khác vào tab hiện tại. Mỗi lần xuất lấy tối đa 8 cặp ảnh. Đặt `KAGGLE_OUTPUT_URL` thành URL có `scriptVersionId` để nút mở kết quả dẫn tới phiên cụ thể. [Notebook đang dùng](https://www.kaggle.com/code/quangtruongkiu/bdd100k-comfyui-kaggle).

**Mưa theo notebook B.** Với đích **Mưa**, chọn **Notebook B · Diffusers** để dùng Realistic Vision V5.1, VAE ft-mse và UniPC 30 bước. B đưa lớp mưa vào ảnh điều kiện trước khuếch tán và dùng Canny tăng chi tiết trong bbox. Đặt `B_RAIN_MODEL = "sd15"` để dùng checkpoint SD 1.5 như một lượt chạy cũ. Chọn **ComfyUI D+** để chạy mưa bằng ComfyUI. Giữ cùng `SOURCE_IMAGE_NAME` và `SEED` khi đối chiếu các lượt. Benchmark 44 cặp tiếp tục dùng ComfyUI.

Nếu đã có ZIP pilot chứa ảnh nguồn, có thể xuất lại demo bằng `python -m bdd_augment.kaggle_demo pilot_candidates.zip weather_demo.html`. Dùng `--add-archive pilot_khac.zip` để gộp thêm một lượt chạy.

**Sinh ảnh từ trình duyệt.** Sau khi chạy mục 1–3 trong phiên Kaggle có GPU và Internet, chạy ô **Sinh ảnh trực tiếp từ trình duyệt**. Nhập mật khẩu riêng cho demo và bấm **Mở link sinh ảnh**. Mở URL Gradio với tên đăng nhập `bdd`, hoặc dán URL vào mục **Sinh ảnh mới trên Kaggle** của trang HTML. Chọn ảnh BDD100K, thời tiết, thời điểm và mức độ rồi bấm **Chuyển ảnh trên Kaggle**. Trang trả ảnh trước và sau cùng các tệp JPEG, JSON nhãn và HTML có overlay. Giữ phiên Kaggle chạy trong khi demo và bấm **Đóng link** khi xong.

**Chạy qua ComfyUI đang có sẵn.**

Mở [bdd100k_comfyui_dplus.ipynb](../notebooks/bdd100k_comfyui_dplus.ipynb). Notebook giữ cấu hình đường dẫn, ảnh kiểm thử, sinh ảnh theo lô, QA có overlay, KPI và tải kết quả. Trên Kaggle, đặt `PROJECT_ROOT` thành thư mục chứa `bdd_augment/`, bật T4 và chạy ComfyUI từ môi trường GPU mà kernel có thể kết nối. Đặt `OUTPUT_DIR` thành đường dẫn ghi được, ví dụ `/kaggle/working/d_plus_pilot`.

Để chạy phép đo theo [benchmark A/B/C/D gốc](https://claude.ai/artifact/A7CpjvShZWgDygcTQw5Lhp), tạo `benchmark_frames.json` có hai mảng tên ảnh chính xác: `clear_day` chứa 8 ảnh `daytime` + `clear`, `night` chứa 4 ảnh `night` có nhãn thời tiết. Dùng danh sách ảnh gốc và cùng checkpoint, YOLO, CLIP, seed và tập ảnh thật để so sánh trực tiếp với số tham chiếu. Khi dùng danh sách khác, báo cáo vẫn có 44 cặp theo cùng giao thức.

```powershell
python -m pip install ultralytics
$env:BDD_YOLO_WEIGHTS = "yolo11n.pt"
$env:BDD_CLIP_MODEL = "openai/clip-vit-base-patch32"
python -m bdd_augment.comfy_batch --input-dir ./data/bdd100k/images/100k/val --json-path ./data/bdd100k/labels/bdd100k_labels_images_val.json --output ./output/d_plus_benchmark --benchmark-frames ./benchmark_frames.json --seed 42
```

YOLO so GT với ảnh trước lớp vật lý theo lớp, ghép một-một tại IoU ≥ 0,5 và báo tỷ lệ riêng cho vật thể nhỏ. YOLO COCO chỉ tính các lớp BDD100K có ánh xạ, nên báo cáo kèm số hộp được đo và tổng số hộp. CLIP so ảnh cuối với hai mô tả đích và nguồn. Ảnh hữu ích/giờ yêu cầu tỷ lệ giữ hộp ≥ 0,7 và điểm CLIP đích cao hơn nguồn. Các mục chưa đủ mô hình hoặc dữ liệu hiển thị **Chưa đo**. Dùng `--reference-dir ./data/bdd100k_real_targets` để tính KID × 1000 từ đặc trưng CLIP cho từng nhóm thật, ví dụ `daytime_rainy/` hay `dawn_dusk_clear/`, rồi lấy trung bình các nhóm có đủ ảnh. Ghi thời gian xử lý từ sau bước kiểm tra kết nối và model, gồm tiền xử lý, suy luận và QA cho từng ảnh.

Để chạy pilot thay cho 44 cặp, dùng `--weather rainy --limit 6` thay `--benchmark-frames ...`. Sau khi chạy, mở [Benchmark](http://127.0.0.1:8000/#benchmark) và chọn `pilot_report.json`. Duyệt trong notebook để tạo `dataset_approved.zip`. `labels_candidates.json` là toàn bộ nhãn ứng viên; chỉ các cặp đã duyệt mới được công bố cùng ảnh và nhãn trong ZIP.

Slide thiết kế ghi các số liệu tham chiếu và mục tiêu. Báo cáo của mỗi lần chạy D+ được ghi trong `pilot_report.json`. [Slide ComfyUI](../docs/slides/comfyui-bdd100k.html).

## Kiểm thử cục bộ

Trong `comfyui/`, cài `requirements-dev.txt` và chạy `python -m pytest`. Kiểm thử dùng ComfyUI mô phỏng để xác minh luồng chuyển, duyệt và xuất nhãn.

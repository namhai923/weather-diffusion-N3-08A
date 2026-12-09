# Kế hoạch thu thập QC cho MVP WeatherGen

## Trạng thái pilot

Pilot đã hoàn tất 20 ảnh với điều kiện kết hợp **Rainy + Night**, 200 ảnh gốc train và hai tập validation/test mưa đêm thật, mỗi tập 30 ảnh. Đã QC thủ công toàn bộ 20 ảnh, tạo nhãn YOLO và chạy đủ ba nhánh đối chứng. Số liệu pilot thuộc cấu hình này. Các lượt Rainy + Day, Clear + Night, tuyết ngày/đêm, mây và sương bên dưới là kế hoạch mở rộng.

- [Chạy Kaggle, QC cục bộ và mở demo](mvp/README.md)
- [Bảng đối chứng và ví dụ ảnh trước/sau QC](mvp/results.md)


## Vì sao cần QC

Các biến thể thời tiết và ánh sáng được sinh từ ảnh BDD100K và kế thừa các bounding box gốc. Sau khi đổi thời tiết, vật thể có thể bị che, biến dạng hoặc dịch vị trí. Nếu box cũ không còn khớp, YOLO sẽ học từ nhãn sai.

QC xác nhận ảnh nào dùng được, box nào cần sửa và ảnh nào cần loại. Kết quả cho biết **cần bao nhiêu công duyệt** và **dữ liệu đã QC ảnh hưởng thế nào đến khả năng nhận diện trên ảnh thời tiết thật**.

## Chọn dữ liệu và chia lượt

- Dùng **200 ảnh BDD100K trời quang ban ngày có nhãn** làm tập train gốc, trải đều thành phố, cao tốc và khu dân cư. Chọn cả cảnh đông xe, người đi bộ và vật thể nhỏ ở xa.
- Giữ riêng **60 ảnh validation** để chọn checkpoint và **100 ảnh test** để đánh giá. Mỗi tập chia đều giữa mưa ban ngày thật và đêm quang thật. Khóa danh sách theo video trước khi sinh ảnh. Chỉ dùng ảnh train làm nguồn sinh.

| Lượt | Ảnh nguồn từ train | Cách chạy | Ảnh sinh dự kiến |
| --- | ---: | --- | ---: |
| **01 Pilot QC** | 10 | Cùng 10 ảnh chạy **Rainy + Day**, rồi **Clear + Night** | **20** |
| **02 Đo MVP** | 40 ảnh mới | Lặp lại hai cấu hình của lượt 01. Gộp hai lượt nếu cấu hình giống nhau. | **80**, tổng **100** |
| **03 Tuyết ngày và đêm** | 30 | Cùng 30 ảnh chạy **Snowy + Day** và **Snowy + Night** | **60** |
| **04 Mây và sương mù** | 10 | Cùng 10 ảnh chạy **Cloudy + Day** và **Foggy + Day** | **20** |

### Cách sinh và QC tuyết, sương mù và nhiều mây

Chạy các batch này sau MVP mưa/đêm. Giữ cùng ảnh nguồn cho hai biến thể trong mỗi lượt và lưu Batch ZIP cùng số liệu QC riêng theo điều kiện.

| Điều kiện | Cấu hình sinh | Cần rà khi QC | Ảnh BDD100K thật để đánh giá |
| --- | --- | --- | --- |
| **Tuyết ban ngày** | **Snowy + Day**, Snow 80, góc nắng +45° | Rà ranh giới xe và người khi nền tuyết sáng. Kiểm tra biển báo hoặc vật thể bị tuyết che. | `snowy + daytime` |
| **Tuyết ban đêm** | **Snowy + Night**, Snow 80, góc nắng −25° | Rà vật thể xa, vùng tối và box quanh đèn xe. Loại ảnh nếu quầng đèn hoặc tuyết làm vật thể không còn nhận dạng được. | `snowy + night` |
| **Sương mù ban ngày** | **Foggy + Day**, Fog density 80, góc nắng +45° | Rà xe và người ở xa vì tương phản giảm theo khoảng cách. Kiểm tra trực tiếp những box YOLO báo mất. | `foggy + daytime` |
| **Trời nhiều mây ban ngày** | **Clear + Day**, chỉnh **Cloudiness 80**. Giữ mưa, sương, tuyết và độ ướt ở 0. | Kiểm trời nhiều mây, bóng dịu và mặt đường khô. Rà xem vị trí và ranh giới vật thể còn khớp box nguồn. | `overcast + daytime` |

Chạy một ảnh thử cho mỗi cấu hình trước khi sinh cả batch. Báo số ảnh giữ, sửa và loại riêng cho từng điều kiện, cùng với số ảnh thật có nhãn khi chấm YOLO.

## Duyệt Xanh Vàng Đỏ và lưu kết quả

| Nhóm tự động | Cách duyệt |
| --- | --- |
| **Xanh** | Giữ ít nhất 90% box tham chiếu, không mất vật thể lớn và đạt kiểm tra thời tiết. Duyệt mẫu theo điều kiện, ưu tiên ảnh có box nhỏ hoặc lớp YOLO không kiểm tra được. |
| **Vàng** | Duyệt từng ảnh. So nhãn BDD gốc với ảnh sinh để kiểm tra vị trí, kích thước và lớp. Sửa box khi còn thấy vật thể đủ rõ. |
| **Đỏ** | Ưu tiên duyệt ảnh giữ dưới 70% box tham chiếu. Giữ hoặc sửa nếu nhãn vẫn xác nhận được. Loại ảnh khi vật thể hoặc bố cục bị biến dạng đến mức nhãn không còn đáng tin. |

Quyết định cuối của người duyệt là **giữ nguyên, giữ sau khi sửa, loại hoặc chờ duyệt**. YOLO giúp sắp hàng chờ. Mẫu số của nó chỉ gồm các box kiểm tra được trên ảnh gốc, nên người duyệt vẫn cần nhìn cả bộ nhãn BDD.

Mỗi lượt lưu **Batch ZIP trước QC, Review ZIP sau QC và nhãn BDD gốc**. Ghi ID ảnh nguồn, điều kiện sinh, quyết định tự động và thủ công, lý do, box trước/sau và thời gian duyệt. Thống kê số ảnh giữ, sửa, loại và chờ. Đo một mẫu duyệt toàn bộ cùng lô nếu cần ước tính số phút QC tiết kiệm.

## Hoàn thành MVP

1. **Tạo `Synthetic_Cleaned`.** Hợp nhất ảnh Xanh hợp lệ với ảnh được người duyệt giữ hoặc sửa. Áp dụng quyết định thủ công trước kết quả tự động. Giữ riêng bản thô để làm đối chứng.
2. **Train ba mô hình YOLO.** Dùng cùng checkpoint khởi tạo và cấu hình cho **nắng gốc**, **nắng + ảnh sinh thô** và **nắng + ảnh sinh đã QC**.
3. **So sánh trên cùng 100 ảnh mưa/đêm thật.** Báo **mAP@50, mAP@50-95, Precision và Recall**. So nhóm đã QC với nhóm thô để đo hiệu quả của quy trình QC. Nếu đánh giá các lượt mở rộng, dùng ảnh thật có nhãn giữ riêng cho từng nhóm **tuyết ngày, tuyết đêm, trời nhiều mây và sương mù**.
4. **Demo Streamlit.** Hiện box trước/sau trên cùng ảnh sinh, thống kê QC và biểu đồ so sánh ba mô hình.

Mốc đầu tiên là **20 ảnh sinh của lượt 01 đã qua Review Queue**, kèm Batch ZIP, Review ZIP và nhãn nguồn. Dùng lô này để kiểm tra phần ghép nhãn trước khi chạy thêm 80 ảnh.

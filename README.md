# Hệ thống nhận biết mã QR từ ảnh, webcam và video

Đồ án môn Thị giác máy tính, Khoa Điện tử – Viễn thông.

| Họ và tên | MSSV |
|---|---|
| Trần Quốc Thái | 23200139 |
| Nguyễn Trọng Thức | 23200149 |
| Nguyễn Thành Vũ | 23200166 |
| Phạm Trọng Khiêm | 23200093 |

Chương trình đọc video MP4, phát hiện và theo dõi từng mã QR, giải mã nội dung, rồi xuất video chú thích, file CSV và ảnh bằng chứng. Phần phát hiện dùng xử lý ảnh cổ điển (tỷ lệ 1:1:3:1:1 của cụm định vị, Canny, Harris) kết hợp đặc trưng HOG + LBP và bộ phân loại hồi quy logistic, không dùng mạng nơ-ron.

## 1. Cài đặt

Cần Python 3.11 trở lên. Trên Windows (PowerShell):

```powershell
git clone https://github.com/Thai356ok/Do_An_Nhan_Biet_Ma_QR.git
cd Do_An_Nhan_Biet_Ma_QR
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

- Nếu PowerShell chặn lệnh `activate`, chạy `Set-ExecutionPolicy -Scope Process RemoteSigned` rồi thử lại.
- `pyzbar` trên Windows cần Visual C++ Redistributable 2013. Nếu không nạp được, chương trình tự chuyển sang bộ giải mã của OpenCV (đọc kém hơn một chút).
- Trên Ubuntu cần thêm `sudo apt install libzbar0`.

## 2. Chạy demo

```powershell
# Xử lý một video, kết quả nằm trong outputs/video_02/
python main.py --input data/videos/video_02.mp4

# Xem trực tiếp khi chạy (nhấn q để dừng), hoặc chỉ chạy thử 300 khung đầu
python main.py --input data/videos/video_02.mp4 --show
python main.py --input data/videos/video_02.mp4 --max-frames 300

# Giao diện web: ảnh tĩnh, webcam, đánh giá, xử lý video
streamlit run app.py
```

Mỗi video cho ra:

| File | Nội dung |
|---|---|
| `*_annotated.mp4` | Video có khung bao, ID, nội dung, quỹ đạo và bảng thống kê |
| `*_detections.csv` | Mỗi dòng là 1 mã QR trong 1 khung hình: ID, 4 góc, tâm, điểm bộ phân loại, nội dung |
| `*_events.csv` | Mỗi dòng là 1 lượt mã QR: nội dung, thời điểm vào/ra, số phiếu, ảnh bằng chứng |
| `*_timeline.png` | Biểu đồ số mã QR và các lượt theo thời gian |
| `*_summary.json` | Thống kê, FPS, thời gian từng khâu, cấu hình đã dùng |
| `evidence/*.jpg` | Ảnh rõ nhất của từng lượt |

Màu khung: xanh lá là đã đọc, vàng là vị trí suy ra bằng quang lưu, cam là chưa đọc được.

## 3. Cấu trúc thư mục

```
├── main.py                    Chạy trên video từ dòng lệnh
├── app.py                     Giao diện Streamlit
├── config/
│   ├── config.json            Cấu hình đang dùng (đã bật các cải tiến)
│   └── baseline.json          Cấu hình trước cải tiến, dùng để so sánh
├── src/
│   ├── preprocessing.py       CLAHE, lọc nhiễu, nhị phân hoá
│   ├── detector.py            Tìm cụm định vị, Canny/Harris, nắn phối cảnh
│   ├── ml_classifier.py       Đặc trưng HOG/LBP và bộ phân loại
│   ├── decoder.py             Giải mã (pyzbar, OpenCV)
│   ├── pipeline.py            Ghép các khâu cho một khung hình
│   ├── tracker.py             Theo dõi nhiều mã QR, bỏ phiếu nội dung, quang lưu
│   ├── video_processor.py     Đọc MP4, xuất video/CSV/ảnh bằng chứng
│   ├── evaluate.py            Đánh giá bộ phân loại
│   ├── evaluate_video.py      Đánh giá trên video có ground truth
│   └── evaluate_images.py     Đánh giá trên ảnh chụp thật
├── tools/make_test_videos.py  Sinh video kiểm thử kèm ground truth
├── tests/                     Kiểm thử tự động
├── data/                      Video, ground truth, ảnh thật, ảnh nền
├── models/                    Bộ phân loại đã huấn luyện
├── results/                   Bảng số liệu và hình dùng trong báo cáo
└── outputs/                   Kết quả chạy main.py
```

## 4. Cấu hình

Mọi tham số nằm trong `config/config.json`, gồm năm mục: `pipeline` (tiền xử lý, phân loại, giải mã), `detector` (tham số chi tiết của bộ phát hiện), `tracking`, `video`, `paths` (thư mục dữ liệu và kết quả). Tên tham số viết sai sẽ được cảnh báo khi chạy. Các tham số hay chỉnh:

| Tham số | Ý nghĩa |
|---|---|
| `pipeline.multi_binarize` | Tìm cụm định vị trên 3 ảnh nhị phân thay vì 1 |
| `pipeline.decode_verify` | Ứng viên bị bộ phân loại loại vẫn được nhận nếu giải mã thành công |
| `pipeline.ml_threshold` | Ngưỡng xác suất của bộ phân loại |
| `detector.max_finder_aspect_diff` | Độ dẹt tối đa của cụm định vị (0,35 nghĩa là tỷ lệ cạnh tối đa 1,35) |
| `detector.ratio_tolerance` | Sai số cho phép của tỷ lệ 1:1:3:1:1 |
| `detector.harris_k`, `detector.harris_threshold_ratio` | Tham số góc Harris ở bước dự phòng |
| `tracking.enabled` | Bật/tắt theo dõi |
| `tracking.max_lost_frames` | Mất dấu quá số khung này thì kết thúc lượt |
| `tracking.redecode_interval` | Số khung giữa hai lần giải mã lại mã đã đọc ổn định |
| `video.codec` | `h264` (qua ffmpeg) hoặc `mp4v` |
| `paths.videos_dir`, `paths.ground_truth_dir`, `paths.output_dir` | Thư mục video, ground truth và kết quả |

## 5. Đánh giá lại số liệu trong báo cáo

```powershell
python src/evaluate_video.py --ablation   # video_02, video_03: trước, từng cải tiến, sau (khoảng 25 phút)
python src/evaluate_video.py              # chỉ trước và sau
python src/evaluate_images.py             # 56 ảnh chụp, 85 mã QR
python src/evaluate.py                    # bộ phân loại HOG/LBP
```

Kết quả ghi vào `results/video_eval/`, `results/image_eval/`. File `metrics.json` lưu cả cấu hình phần cứng của máy chạy.

Kiểm thử tự động:

```powershell
python tests/test_detector.py
python tests/test_ml_classifier.py
python tests/test_app_demo.py
python tests/test_video.py
```

## 6. Dữ liệu

- `video_01` dùng để tinh chỉnh; `video_02`, `video_03` dùng để kiểm thử. Đây là **video mô phỏng**: thẻ QR được chiếu phối cảnh 3D lên nền ảnh/video thật rồi thêm mờ chuyển động, thiếu sáng, bóng đổ, nhiễu, che khuất. Nhờ vậy ground truth 4 góc chính xác ở từng khung hình.
- `data/real_images`: ảnh chụp mã QR từ bộ dữ liệu kiểm thử của OpenCV ([opencv_extra](https://github.com/opencv/opencv_extra/tree/4.x/testdata/cv/qrcode)).
- `data/backgrounds`: ảnh và video nền từ [thư mục mẫu của OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/data).

### Thêm video tự quay

1. Chép video vào `data/videos/`, ví dụ `quay_that_01.mp4`.
2. Xem video và ghi các lượt mã QR vào `data/ground_truth/quay_that_01_events.csv` (khung = giây × FPS):

   ```csv
   gt_id,payload,condition,start_frame,end_frame
   0,https://hcmus.edu.vn,trong_nha,40,210
   1,SP-0147,thieu_sang,260,400
   ```
3. Chạy `python src/evaluate_video.py --videos quay_that_01 --event-only --out results/quay_that`.

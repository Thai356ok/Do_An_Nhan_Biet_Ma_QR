"""
Kiểm thử phần xử lý video: tracking, xuất kết quả, đọc cấu hình và xử lý lỗi đầu vào.
Chạy từ thư mục gốc dự án:
    python tests/test_video.py
"""

from __future__ import annotations

import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decoder import generate_real_qr_image
from src.evaluate_video import edit_distance, eval_events, eval_frames
from src.pipeline import QRRecognitionPipeline, load_pipeline_config
from src.tracker import QRTracker, TrackerConfig, quad_iou
from src.video_processor import load_path_config, load_video_configs, process_video


def _box(x: float, y: float, s: float = 100) -> np.ndarray:
    return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)


def test_tracker_logic() -> None:
    assert abs(quad_iou(_box(0, 0), _box(50, 0)) - 1 / 3) < 1e-3

    rng = np.random.default_rng(0)
    img_a = cv2.resize(rng.integers(0, 255, (24, 32), np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
    img_b = cv2.resize(rng.integers(0, 255, (24, 32), np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)

    # Mã di chuyển đều phải giữ nguyên ID, nội dung lấy theo đa số phiếu
    trk = QRTracker(TrackerConfig())
    for i in range(10):
        trk.update(i, img_a, [{"box": _box(100 + 5 * i, 100), "text": "A" if i % 2 == 0 else "", "score": 0.9}])
    shown = trk.visible_tracks()
    assert len(shown) == 1 and shown[0].track_id == 1 and shown[0].text == "A"

    # Hai khung ứng viên chồng nhau cho cùng một mã chỉ tạo một track
    trk = QRTracker(TrackerConfig())
    trk.update(0, img_a, [{"box": _box(100, 100), "text": "A", "score": 0.9},
                          {"box": _box(110, 105), "text": "A", "score": 0.2}])
    assert len(trk.tracks) == 1

    # Mã khác (chưa đọc được) xuất hiện đúng chỗ mã cũ vừa mất không được mang nội dung cũ
    trk = QRTracker(TrackerConfig())
    for i in range(5):
        trk.update(i, img_a, [{"box": _box(200, 150), "text": "MA-CU", "score": 0.9}])
    for i in range(5, 10):
        trk.update(i, img_b, [])
    for i in range(10, 18):
        trk.update(i, img_b, [{"box": _box(200, 150), "text": "", "score": 0.9}])
    assert [t.text for t in trk.visible_tracks()] == [""], "Track mới đã thừa hưởng nội dung của mã cũ."


def test_metrics() -> None:
    assert edit_distance("QR-123", "QR-124") == 1 and edit_distance("", "abc") == 3
    xy = dict(zip(["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"], map(str, _box(10, 10).ravel())))
    gt = [{"frame": str(f), "gt_id": "0", "payload": "A", "condition": "chuan", "visible": "1", **xy} for f in range(4)]
    det = [{"frame": str(f), "track_id": "1", "text": "A" if f else "", "source": "detect", **xy} for f in range(3)]
    m = eval_frames(gt, det)
    assert (m["tp"], m["fp"], m["fn"], m["exact_read"]) == (3, 0, 1, 2)
    ev = eval_events([{"payload": "A", "start_frame": "0", "end_frame": "3"}],
                     [{"text": "A", "start_frame": "1", "end_frame": "2"}, {"text": "B", "start_frame": "1", "end_frame": "2"}],
                     det, 25.0)
    assert (ev["tp"], ev["fp"], ev["fn"]) == (1, 1, 0)


def test_end_to_end() -> None:
    payload = "KIEM-THU-VIDEO-01"
    qr = generate_real_qr_image(payload, size=220)
    qr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR) if qr.ndim == 2 else qr
    pipe_cfg, track_cfg, video_cfg = load_video_configs("config/config.json")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "clip thử nghiệm.mp4"
        # Ghi vào tên ASCII rồi đổi tên để kiểm tra cả đường dẫn có dấu tiếng Việt
        raw = Path(tmp) / "raw.mp4"
        vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
        for i in range(40):
            frame = np.full((480, 640, 3), 200, np.uint8)
            if 5 <= i < 35:
                x = 60 + 5 * i
                frame[120:120 + qr.shape[0], x:x + qr.shape[1]] = qr
            vw.write(frame)
        vw.release()
        raw.rename(src)
        s = process_video(src, Path(tmp) / "out", pipe_cfg, track_cfg, replace(video_cfg, log_every=0))
        out = Path(tmp) / "out" / src.stem
        assert s["frames"] == 40 and s["events_total"] == 1 and s["events_read"] == 1, s
        with open(out / f"{src.stem}_events.csv", encoding="utf-8-sig", newline="") as f:
            ev = list(csv.DictReader(f))
        assert ev[0]["text"] == payload and int(ev[0]["start_frame"]) <= 6
        assert (out / ev[0]["evidence"]).exists()
        cap = cv2.VideoCapture(str(out / f"{src.stem}_annotated.mp4"))
        n = 0
        while cap.read()[0]:
            n += 1
        cap.release()
        assert n == 40, f"Video đầu ra thiếu khung: {n}/40"


def test_bad_inputs() -> None:
    cfgs = load_video_configs("config/config.json")
    with tempfile.TemporaryDirectory() as tmp:
        fake = Path(tmp) / "hong.mp4"
        fake.write_bytes(b"khong phai video")
        for path, err in ((Path(tmp) / "khong_co.mp4", FileNotFoundError), (fake, ValueError)):
            try:
                process_video(path, tmp, *cfgs)
            except err:
                continue
            raise AssertionError(f"Kỳ vọng {err.__name__} với {path.name}")
        bad = Path(tmp) / "bad.json"
        bad.write_text("{sai json", encoding="utf-8")
        try:
            load_video_configs(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Kỳ vọng ValueError khi file cấu hình sai cú pháp.")


def test_config_is_used() -> None:
    """Sửa file cấu hình phải thật sự làm thay đổi hành vi, không chỉ được đọc vào."""
    base = json.loads((PROJECT_ROOT / "config" / "config.json").read_text(encoding="utf-8"))
    qr = generate_real_qr_image("CAU-HINH-01", size=260)
    qr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR) if qr.ndim == 2 else qr
    frame = np.full((480, 640, 3), 200, np.uint8)
    frame[100:100 + qr.shape[0], 180:180 + qr.shape[1]] = qr
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cfg.json"

        def finders(**detector: float) -> int:
            raw = {**base, "detector": {**base["detector"], **detector}}
            path.write_text(json.dumps(raw), encoding="utf-8")
            cfg = load_pipeline_config(path)
            return len(QRRecognitionPipeline(config=cfg).process(frame)[1]["finder_patterns"])

        assert finders() >= 3
        assert finders(min_finder_area=1e6) == 0, "Tham số mục 'detector' chưa có tác dụng."

        path.write_text(json.dumps({**base, "paths": {"output_dir": tmp, "videos_dir": "video_khac"}}), encoding="utf-8")
        paths = load_path_config(path)
        assert paths.resolve("output_dir") == Path(tmp)
        assert paths.resolve("videos_dir") == PROJECT_ROOT / "video_khac"
        assert paths.resolve("ground_truth_dir") == PROJECT_ROOT / "data" / "ground_truth"


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for fn in (test_tracker_logic, test_metrics, test_end_to_end, test_bad_inputs, test_config_is_used):
        fn()
        print(f"[PASS] {fn.__name__}")

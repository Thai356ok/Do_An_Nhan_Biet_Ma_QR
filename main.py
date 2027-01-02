"""
Chạy nhận biết mã QR trên video MP4 từ dòng lệnh.

Ví dụ:
    python main.py --input data/videos/video_02.mp4
    python main.py --input video_02.mp4                # tự tìm trong paths.videos_dir
    python main.py --input data/videos/video_02.mp4 data/videos/video_03.mp4
    python main.py --input my_clip.mp4 --config config/baseline.json --output outputs/baseline
    python main.py --input my_clip.mp4 --show          # xem trực tiếp, nhấn q để dừng
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import cv2

from src.pipeline import QRRecognitionPipeline
from src.video_processor import load_path_config, load_video_configs, process_video


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nhận biết và theo dõi mã QR trong video MP4")
    ap.add_argument("--input", "-i", nargs="+", required=True, help="Một hoặc nhiều file video")
    ap.add_argument("--config", "-c", default="config/config.json", help="File cấu hình JSON")
    ap.add_argument("--output", "-o", help="Thư mục kết quả (mặc định: paths.output_dir trong file cấu hình)")
    ap.add_argument("--max-frames", type=int, help="Chỉ xử lý N khung đầu (chạy thử nhanh)")
    ap.add_argument("--no-video", action="store_true", help="Không ghi video chú thích, chỉ ghi CSV")
    ap.add_argument("--show", action="store_true", help="Hiển thị cửa sổ xem trực tiếp")
    return ap.parse_args()


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()

    def show(idx: int, total: int, vis) -> bool:
        cv2.imshow("QR video (q: thoat)", vis)
        return (cv2.waitKey(1) & 0xFF) != ord("q")

    try:
        pipe_cfg, track_cfg, video_cfg = load_video_configs(args.config)
        paths = load_path_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        logging.error("%s", exc)
        return 2
    if args.no_video:
        video_cfg.save_video = False
    output_dir = Path(args.output) if args.output else paths.resolve("output_dir")
    pipe = QRRecognitionPipeline(config=pipe_cfg)

    failed = 0
    for path in args.input:
        in_videos_dir = paths.resolve("videos_dir") / path
        if not Path(path).exists() and in_videos_dir.exists():
            path = in_videos_dir
        try:
            s = process_video(path, output_dir, pipe_cfg, track_cfg, video_cfg, pipeline=pipe,
                              max_frames=args.max_frames, on_frame=show if args.show else None)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            logging.error("%s", exc)
            failed += 1
            continue
        print(f"\n{s['video']}: {s['frames']} khung ({s['duration_s']} s), {s['events_total']} lượt QR, "
              f"đọc được {s['events_read']} | {s['fps_processing']} FPS xử lý, {s['fps_end_to_end']} FPS cả đọc/ghi")
        print(f"Kết quả: {output_dir / Path(path).stem}")
    if args.show:
        cv2.destroyAllWindows()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

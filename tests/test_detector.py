"""
Kiểm thử nhanh module phát hiện mã QR và biến đổi phối cảnh (src/detector.py).
Chạy từ thư mục gốc dự án:
    python tests/test_detector.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import (
    DetectorConfig,
    _create_tilted_synthetic_qr,
    compute_auto_canny,
    compute_harris_corner_map,
    detect_and_warp_candidates,
    detect_with_steps,
)


def _binarize_for_test(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dùng module preprocessing nếu sẵn có trong dự án, ngược lại dùng Otsu tiêu chuẩn."""
    try:
        from src.preprocessing import preprocess_with_steps

        steps = preprocess_with_steps(image)
        return steps["resized"], steps["denoised"], steps["binary"]
    except ImportError:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return image, blurred, binary


def run_tests() -> None:
    # 1. Kiểm thử trên ảnh QR giả lập có biến dạng phối cảnh
    tilted_qr = _create_tilted_synthetic_qr(canvas_size=500)
    img_aligned, gray, binary = _binarize_for_test(tilted_qr)

    edges = compute_auto_canny(gray)
    assert edges.shape == gray.shape, "Kích thước ảnh biên Canny không khớp."

    _, corner_mask = compute_harris_corner_map(gray)
    assert corner_mask.shape == gray.shape, "Kích thước bản đồ góc Harris không khớp."
    assert np.count_nonzero(corner_mask) > 0, "Harris không phát hiện được điểm góc nào."

    cfg = DetectorConfig(output_size=256)
    steps = detect_with_steps(img_aligned, binary, gray=gray, config=cfg)
    candidates = detect_and_warp_candidates(img_aligned, binary, gray=gray, config=cfg)

    assert len(steps["finder_patterns"]) >= 3, (
        f"Kỳ vọng >= 3 cụm định vị, thực tế: {len(steps['finder_patterns'])}"
    )
    assert len(candidates) >= 1, "Không phát hiện được ứng viên mã QR nào."

    box, warped = candidates[0]
    assert box.shape == (4, 2), f"Sai kích thước khung tứ giác: {box.shape}"
    assert warped.shape[:2] == (256, 256), f"Sai kích thước ảnh sau nắn phẳng: {warped.shape}"

    # 2. Kiểm thử trên ảnh nền trơn không chứa mã QR (không được crash)
    blank = np.full((320, 320, 3), 235, dtype=np.uint8)
    b_aligned, b_gray, b_bin = _binarize_for_test(blank)
    blank_candidates = detect_and_warp_candidates(b_aligned, b_bin, gray=b_gray, config=cfg)
    assert isinstance(blank_candidates, list), "Kết quả trả về phải là danh sách."

    print("[PASS] Tất cả bài kiểm thử cho src/detector.py đều đạt yêu cầu!")
    print(f" - Số cụm định vị phát hiện trên ảnh nghiêng: {len(steps['finder_patterns'])}")
    print(f" - Phương pháp sử dụng: {steps['method_used']}")
    print(f" - Số ứng viên QR trên ảnh nền trơn: {len(blank_candidates)}")


if __name__ == "__main__":
    run_tests()

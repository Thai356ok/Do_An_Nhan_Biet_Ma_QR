"""
Module giải mã chuỗi ký tự QR và hiển thị kết quả lên ảnh (QR Decoding & Post-processing).

Chức năng chính:
1. Giải mã nội dung văn bản từ mảnh ảnh QR đã được nắn thẳng bằng pyzbar (nếu có sẵn)
   kết hợp tầng giải mã OpenCV QRCodeDetector qua nhiều biến thể tiền xử lý cục bộ.
2. Cung cấp bộ giải mã cơ sở (Baseline) gọi trực tiếp cv2.QRCodeDetector trên ảnh gốc
   để phục vụ so sánh hiệu năng.
3. Vẽ khung bao, nhãn độ tin cậy và chuỗi nội dung giải mã lên ảnh/khung hình video.
4. Sinh ảnh mã QR thật bằng OpenCV QRCodeEncoder phục vụ kiểm thử tự động và benchmark.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

try:
    from pyzbar.pyzbar import ZBarSymbol, decode as pyzbar_decode

    HAS_PYZBAR = True
except Exception:
    ZBarSymbol = None  # type: ignore[assignment]
    pyzbar_decode = None  # type: ignore[assignment]
    HAS_PYZBAR = False


_CV2_QR_DETECTOR = cv2.QRCodeDetector()


def _add_quiet_zone(image: np.ndarray, border: int = 20) -> np.ndarray:
    """Bổ sung vùng lề trắng (Quiet Zone) xung quanh mảnh ảnh QR giúp bộ giải mã định vị ổn định."""
    color: Any = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.copyMakeBorder(
        image,
        border,
        border,
        border,
        border,
        cv2.BORDER_CONSTANT,
        value=color,
    )


def _prepare_decode_variants(patch: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """
    Tạo danh sách các biến thể ảnh gọn nhẹ từ mảnh QR đã nắn thẳng để tăng tỷ lệ
    giải mã thành công khi ảnh bị bóng đổ, mờ nhẹ hoặc còn sót nhiễu hạt.
    """
    if patch.ndim == 3:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    else:
        gray = patch.copy()

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    variants: list[tuple[str, np.ndarray]] = []
    variants.append(("padded_gray", _add_quiet_zone(gray, border=20)))

    # Khử nhiễu trung vị nhẹ + CLAHE + nhị phân hóa Otsu (hiệu quả với nhiễu muối tiêu / tương phản thấp)
    med = cv2.medianBlur(gray, 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    med_eq = clahe.apply(med)
    _, otsu = cv2.threshold(med_eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("median_clahe_otsu", _add_quiet_zone(otsu, border=20)))

    # Phân ngưỡng thích nghi (hiệu quả khi mảnh QR vẫn còn chênh lệch sáng cục bộ)
    block_size = max(15, (min(gray.shape[:2]) // 8) | 1)
    adaptive = cv2.adaptiveThreshold(
        med_eq,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        6,
    )
    variants.append(("adaptive", _add_quiet_zone(adaptive, border=20)))

    # Làm sắc nét nhẹ + Otsu cho ảnh hơi mờ
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    sharpened = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)
    _, sharp_otsu = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("sharpened_otsu", _add_quiet_zone(sharp_otsu, border=20)))

    # Phóng to nếu mảnh QR có độ phân giải nhỏ
    if min(gray.shape[:2]) < 240:
        upscaled = cv2.resize(otsu, (320, 320), interpolation=cv2.INTER_NEAREST)
        variants.append(("upscaled_otsu", _add_quiet_zone(upscaled, border=24)))

    return variants


def _decode_with_pyzbar(img: np.ndarray) -> tuple[str, np.ndarray | None]:
    """Giải mã bằng thư viện pyzbar (chỉ lọc chuẩn QRCODE); trả về (nội dung, đa giác vị trí)."""
    if not HAS_PYZBAR or pyzbar_decode is None:
        return "", None
    try:
        decoded_objs = pyzbar_decode(img, symbols=[ZBarSymbol.QRCODE])
    except Exception:
        return "", None
    for obj in decoded_objs:
        raw = obj.data
        if raw:
            pts = np.array([[p.x, p.y] for p in obj.polygon], dtype=np.float32)
            return raw.decode("utf-8", errors="replace").strip(), (pts if len(pts) == 4 else None)
    return "", None


def _decode_with_opencv(img: np.ndarray) -> tuple[str, np.ndarray | None]:
    """Giải mã bằng tầng OpenCV QRCodeDetector; trả về (nội dung, đa giác vị trí)."""
    try:
        text, pts, _ = _CV2_QR_DETECTOR.detectAndDecode(img)
        if text:
            poly = np.asarray(pts, dtype=np.float32).reshape(-1, 2) if pts is not None else None
            return text.strip(), (poly if poly is not None and len(poly) == 4 else None)
    except cv2.error:
        pass
    return "", None


def _polygon_to_patch(polygon: np.ndarray | None, variant: str, patch: np.ndarray) -> np.ndarray | None:
    """Đổi đa giác từ toạ độ ảnh biến thể (có lề, có phóng to) về toạ độ mảnh QR gốc."""
    if polygon is None:
        return None
    if variant == "upscaled_otsu":
        h, w = patch.shape[:2]
        return (polygon - 24.0) * np.array([w / 320.0, h / 320.0], dtype=np.float32)
    return polygon - 20.0


def decode_qr_with_info(patch: np.ndarray) -> dict[str, Any]:
    """
    Giải mã chuỗi ký tự từ mảnh ảnh QR và trả về thông tin chi tiết về bộ giải mã
    cùng biến thể ảnh đã đọc thành công.
    """
    if patch is None or patch.size == 0:
        return {"text": "", "backend": "none", "variant": "empty", "success": False}

    variants = _prepare_decode_variants(patch)

    # Ưu tiên pyzbar trước (nếu có sẵn trên máy) vì chịu mờ và biến dạng nhẹ rất tốt
    if HAS_PYZBAR:
        for variant_name, img_var in variants:
            text, polygon = _decode_with_pyzbar(img_var)
            if text:
                return {
                    "text": text,
                    "backend": "pyzbar",
                    "variant": variant_name,
                    "success": True,
                    "polygon": _polygon_to_patch(polygon, variant_name, patch),
                }

    # Dùng tầng giải mã OpenCV trên các biến thể đã chuẩn hóa
    for variant_name, img_var in variants:
        text, polygon = _decode_with_opencv(img_var)
        if text:
            return {
                "text": text,
                "backend": "opencv",
                "variant": variant_name,
                "success": True,
                "polygon": _polygon_to_patch(polygon, variant_name, patch),
            }

    return {"text": "", "backend": "none", "variant": "failed", "success": False}


def decode_qr_patch(patch: np.ndarray) -> str:
    """
    Hàm giao tiếp chuẩn: nhận mảnh ảnh QR đã nắn thẳng và trả về chuỗi văn bản giải mã.
    Trả về chuỗi rỗng "" nếu không đọc được nội dung.
    """
    info = decode_qr_with_info(patch)
    return str(info["text"])


def decode_baseline_opencv(image: np.ndarray) -> list[dict[str, Any]]:
    """
    Bộ giải mã cơ sở (Baseline): gọi trực tiếp cv2.QRCodeDetector trên ảnh gốc
    không qua chuỗi tiền xử lý và phát hiện tùy chỉnh, dùng làm mốc đối chiếu.
    """
    if image is None or image.size == 0:
        return []

    results: list[dict[str, Any]] = []
    try:
        retval, decoded_info, points, _ = _CV2_QR_DETECTOR.detectAndDecodeMulti(image)
        if retval and points is not None:
            for idx, pts in enumerate(points):
                text = decoded_info[idx].strip() if idx < len(decoded_info) else ""
                results.append(
                    {
                        "box": np.asarray(pts, dtype=np.float32).reshape(4, 2),
                        "text": text,
                    }
                )
            if any(item["text"] for item in results):
                return results
    except cv2.error:
        pass

    try:
        text, pts, _ = _CV2_QR_DETECTOR.detectAndDecode(image)
        if pts is not None and text:
            return [
                {
                    "box": np.asarray(pts, dtype=np.float32).reshape(4, 2),
                    "text": text.strip(),
                }
            ]
    except cv2.error:
        pass

    return results


def draw_decoded_results(
    image: np.ndarray,
    results: list[dict[str, Any]],
    fps: float | None = None,
) -> np.ndarray:
    """
    Vẽ khung tứ giác bao quanh mã QR, điểm tin cậy ML và nội dung giải mã lên ảnh.
    - Màu xanh lá: xác thực QR và giải mã thành công.
    - Màu vàng cam: xác thực QR nhưng chưa đọc được chuỗi ký tự.
    """
    vis = image.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    h, w = vis.shape[:2]

    for idx, item in enumerate(results, start=1):
        box = np.asarray(item["box"], dtype=np.float32).reshape(4, 2)
        box_int = np.round(box).astype(np.int32)
        text = str(item.get("text", "")).strip()
        score = float(item.get("score", 1.0))

        color = (0, 210, 60) if text else (0, 180, 255)
        cv2.polylines(vis, [box_int], isClosed=True, color=color, thickness=3)

        for pt in box_int:
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 4, (0, 60, 255), -1)

        preview = text if len(text) <= 42 else f"{text[:39]}..."
        label = f"QR #{idx} ({score:.2f}): {preview}" if preview else f"QR #{idx} ({score:.2f}) [Chua giai ma]"

        # Tạo nền tối phía sau nhãn chữ giúp dễ đọc trên mọi loại nền ảnh
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        x_anchor = max(4, min(int(box_int[0][0]), max(4, w - tw - 12)))
        y_anchor = max(th + 10, int(box_int[:, 1].min()) - 8)

        cv2.rectangle(
            vis,
            (x_anchor - 4, y_anchor - th - 6),
            (min(w - 1, x_anchor + tw + 6), min(h - 1, y_anchor + baseline + 4)),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            vis,
            label,
            (x_anchor, y_anchor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    if fps is not None and fps > 0:
        fps_text = f"FPS: {fps:.1f}"
        cv2.rectangle(vis, (8, 8), (125, 38), (20, 20, 20), -1)
        cv2.putText(
            vis,
            fps_text,
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 120),
            2,
            cv2.LINE_AA,
        )

    return vis


def generate_real_qr_image(
    payload: str = "https://github.com/Do_An_Nhan_Biet_Ma_QR",
    size: int = 280,
    border_modules: int = 4,
) -> np.ndarray:
    """
    Sinh ảnh mã QR chuẩn có thể giải mã thật bằng OpenCV QRCodeEncoder
    (dùng cho kiểm thử tự động và benchmark kịch bản).
    """
    if not hasattr(cv2, "QRCodeEncoder_create"):
        raise RuntimeError("Phiên bản OpenCV hiện tại không hỗ trợ QRCodeEncoder_create.")

    encoder = cv2.QRCodeEncoder_create()
    qr_raw = encoder.encode(payload)
    qr_padded = cv2.copyMakeBorder(
        qr_raw,
        border_modules,
        border_modules,
        border_modules,
        border_modules,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    qr_resized = cv2.resize(qr_padded, (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(qr_resized, cv2.COLOR_GRAY2BGR)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    sample_text = "CV-QR-PROJECT-2026"
    qr_img = generate_real_qr_image(sample_text, size=256)
    decoded_info = decode_qr_with_info(qr_img)
    print(f"Nội dung gốc     : {sample_text}")
    print(f"Kết quả giải mã  : {decoded_info}")
    print(f"Hỗ trợ pyzbar    : {HAS_PYZBAR}")

"""
Module phát hiện vùng chứa mã QR và biến đổi phối cảnh (QR Detection & Perspective Rectification).

Chuỗi xử lý chính:
1. Dò biên tự động bằng Canny Edge Detector (ngưỡng động theo giá trị trung vị).
2. Phát hiện cụm định vị (Finder Patterns) dựa trên cấu trúc đường viền lồng nhau
   và kiểm chứng tỷ lệ băng đen-trắng 1:1:3:1:1.
3. Đánh giá mật độ góc bằng Harris Corner Detector để hỗ trợ lọc và đề xuất vùng ứng viên.
4. Ước lượng tứ giác bao quanh mã QR và áp dụng phép biến đổi phối cảnh (Perspective Transform)
   để nắn thẳng mã QR về dạng hình vuông chuẩn.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class DetectorConfig:
    """Cấu hình tham số cho bộ phát hiện và nắn thẳng mã QR."""

    canny_sigma: float = 0.33
    harris_block_size: int = 2
    harris_ksize: int = 3
    harris_k: float = 0.04
    harris_threshold_ratio: float = 0.01

    min_finder_area: float = 40.0
    max_finder_aspect_diff: float = 0.35
    min_nested_depth: int = 2
    ratio_tolerance: float = 0.55

    max_leg_ratio_diff: float = 0.35
    right_angle_tolerance_deg: float = 28.0
    quiet_zone_scale: float = 0.14

    enable_fallback_quad: bool = True
    min_quad_area_ratio: float = 0.008
    min_harris_corner_density: float = 0.002

    output_size: int = 256
    dedup_iou_threshold: float = 0.45

    # Cải tiến: tìm cụm định vị trên nhiều ảnh nhị phân (cửa sổ nhỏ + cửa sổ lớn + Otsu)
    multi_binarize: bool = False
    large_block_ratio: float = 0.16
    # Tối ưu tốc độ cho video: chỉ tính Canny/Harris khi thật sự phải dùng tới bước dự phòng
    lazy_fallback_maps: bool = False


def compute_auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """
    Phát hiện biên bằng thuật toán Canny với cặp ngưỡng kép tự động
    dựa trên giá trị trung vị cường độ mức xám.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 1.0)
    median_val = float(np.median(blurred))
    lower = int(max(0, (1.0 - sigma) * median_val))
    upper = int(min(255, (1.0 + sigma) * median_val))
    if upper <= lower:
        lower, upper = 50, 150
    return cv2.Canny(blurred, lower, upper)


def compute_harris_corner_map(
    gray: np.ndarray,
    block_size: int = 2,
    ksize: int = 3,
    k: float = 0.04,
    threshold_ratio: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tính đáp ứng góc Harris (Harris Corner Detector).

    Returns:
        Tuple (response, corner_mask):
            - response: Ma trận đáp ứng Harris kiểu float32.
            - corner_mask: Mặt nạ nhị phân uint8 ({0, 255}) đánh dấu các điểm góc mạnh.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    gray_f32 = np.float32(gray)
    response = cv2.cornerHarris(gray_f32, blockSize=block_size, ksize=ksize, k=k)
    response_dilated = cv2.dilate(response, None)

    max_val = float(response_dilated.max())
    corner_mask = np.zeros(gray.shape, dtype=np.uint8)
    if max_val > 0:
        corner_mask[response_dilated > threshold_ratio * max_val] = 255
    return response_dilated, corner_mask


def _extract_run_lengths(line_binary: np.ndarray) -> list[tuple[int, int]]:
    """Đếm độ dài liên tiếp các đoạn pixel đen (0) và trắng (1) trên một lát cắt 1D."""
    if line_binary.size == 0:
        return []
    bits = (line_binary > 127).astype(np.uint8)
    changes = np.flatnonzero(np.diff(bits)) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [bits.size]))
    return [(int(bits[s]), int(e - s)) for s, e in zip(starts, ends)]


def _matches_11311_ratio(runs: list[tuple[int, int]], tolerance: float = 0.55) -> bool:
    """
    Kiểm tra chuỗi các đoạn đen-trắng có chứa mẫu tỷ lệ 1:1:3:1:1
    (Đen - Trắng - Đen - Trắng - Đen) đặc trưng của cụm định vị QR hay không.
    """
    if len(runs) < 5:
        return False

    for i in range(len(runs) - 4):
        window = runs[i : i + 5]
        colors = [c for c, _ in window]
        if colors != [0, 1, 0, 1, 0]:
            continue

        lengths = np.array([length for _, length in window], dtype=np.float32)
        total = float(lengths.sum())
        if total < 7.0:
            continue

        unit = total / 7.0
        expected = np.array([1.0, 1.0, 3.0, 1.0, 1.0], dtype=np.float32) * unit
        max_dev = tolerance * unit

        # Cho phép sai số rộng hơn một chút ở lõi đen trung tâm (3*unit)
        deviations = np.abs(lengths - expected)
        limits = np.array([max_dev, max_dev, 2.0 * max_dev, max_dev, max_dev], dtype=np.float32)
        if np.all(deviations <= limits):
            return True
    return False


def verify_finder_ratio(
    binary: np.ndarray,
    center: tuple[float, float],
    size: float,
    tolerance: float = 0.55,
) -> bool:
    """
    Kiểm chứng mẫu tỷ lệ 1:1:3:1:1 theo cả phương ngang và phương dọc
    đi qua tâm của một cụm định vị ứng viên.
    """
    h, w = binary.shape[:2]
    cx, cy = int(round(center[0])), int(round(center[1]))
    if not (0 <= cx < w and 0 <= cy < h):
        return False

    half_span = max(6, int(round(size * 0.72)))
    x0, x1 = max(0, cx - half_span), min(w, cx + half_span + 1)
    y0, y1 = max(0, cy - half_span), min(h, cy + half_span + 1)

    h_runs = _extract_run_lengths(binary[cy, x0:x1])
    v_runs = _extract_run_lengths(binary[y0:y1, cx])
    return _matches_11311_ratio(h_runs, tolerance) and _matches_11311_ratio(v_runs, tolerance)


def _contour_nesting_depth(hierarchy: np.ndarray, idx: int) -> int:
    """Đếm số tầng đường viền con lồng nhau tính từ chỉ số contour hiện tại."""
    depth = 0
    child = int(hierarchy[idx][2])
    while child != -1:
        depth += 1
        child = int(hierarchy[child][2])
        if depth > 6:
            break
    return depth


def _deduplicate_finders(
    finders: list[dict[str, Any]],
    dist_ratio: float = 0.5,
) -> list[dict[str, Any]]:
    """Gộp các cụm định vị trùng tâm do cùng thuộc một hệ đường viền lồng nhau."""
    sorted_finders = sorted(finders, key=lambda item: item["area"], reverse=True)
    kept: list[dict[str, Any]] = []

    for candidate in sorted_finders:
        c_pos = np.array(candidate["center"], dtype=np.float32)
        is_dup = False
        for existing in kept:
            e_pos = np.array(existing["center"], dtype=np.float32)
            min_dist = dist_ratio * max(candidate["size"], existing["size"])
            if float(np.linalg.norm(c_pos - e_pos)) < min_dist:
                is_dup = True
                break
        if not is_dup:
            kept.append(candidate)
    return kept


def find_finder_patterns(
    binary: np.ndarray,
    config: DetectorConfig | None = None,
) -> list[dict[str, Any]]:
    """
    Tìm các cụm định vị (Finder Patterns) trên ảnh nhị phân bằng cách:
    1. Trích xuất cây phân cấp đường viền (cv2.RETR_TREE).
    2. Lọc các đường viền gần vuông có độ sâu lồng nhau >= min_nested_depth.
    3. Kiểm chứng tỷ lệ đen-trắng 1:1:3:1:1 theo phương ngang và dọc.
    """
    cfg = config or DetectorConfig()
    if binary.ndim == 3:
        binary = cv2.cvtColor(binary, cv2.COLOR_BGR2GRAY)

    # Đảm bảo ảnh nhị phân có nền trắng (255), nét QR đen (0) để khớp cấu trúc phân cấp
    inv_binary = cv2.bitwise_not(binary)
    contours, hierarchy = cv2.findContours(
        inv_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None or len(contours) == 0:
        return []

    hier = hierarchy[0]
    raw_finders: list[dict[str, Any]] = []

    for idx, cnt in enumerate(contours):
        # Phần lớn đường viền không có viền con: loại sớm để tiết kiệm thời gian
        if cfg.min_nested_depth > 0 and hier[idx][2] == -1:
            continue
        area = float(cv2.contourArea(cnt))
        if area < cfg.min_finder_area:
            continue

        depth = _contour_nesting_depth(hier, idx)
        if depth < cfg.min_nested_depth:
            continue

        rect = cv2.minAreaRect(cnt)
        (cx, cy), (rw, rh), angle = rect
        if rw <= 1.0 or rh <= 1.0:
            continue

        aspect_ratio = max(rw, rh) / min(rw, rh)
        if aspect_ratio > (1.0 + cfg.max_finder_aspect_diff):
            continue

        box_area = rw * rh
        if box_area <= 0 or (area / box_area) < 0.55:
            continue

        size = 0.5 * (rw + rh)
        if not verify_finder_ratio(binary, (cx, cy), size, cfg.ratio_tolerance):
            continue

        box_pts = cv2.boxPoints(rect).astype(np.float32)
        raw_finders.append(
            {
                "center": (float(cx), float(cy)),
                "size": float(size),
                "area": area,
                "angle": float(angle),
                "box": box_pts,
                "depth": depth,
            }
        )

    return _deduplicate_finders(raw_finders)


def find_finder_patterns_multi(
    binary: np.ndarray,
    gray: np.ndarray,
    config: DetectorConfig,
) -> list[dict[str, Any]]:
    """
    Tìm cụm định vị trên 3 ảnh nhị phân rồi gộp kết quả.

    Phân ngưỡng thích nghi với cửa sổ nhỏ (31 px) làm rỗng lõi đen của cụm định vị khi mã QR
    chiếm nhiều pixel (lõi 3 module lớn hơn cửa sổ), nên tỷ lệ 1:1:3:1:1 không còn đúng.
    Cửa sổ lớn (tỷ lệ theo cạnh ngắn của ảnh) và Otsu bù cho trường hợp đó; cửa sổ nhỏ vẫn
    được giữ vì nhạy hơn với mã QR nhỏ.
    """
    block = max(31, int(round(min(gray.shape[:2]) * config.large_block_ratio)) | 1)
    large = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 7
    )
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    merged: list[dict[str, Any]] = []
    for img in (binary, large, otsu):
        merged.extend(find_finder_patterns(img, config=config))
    return _deduplicate_finders(merged)


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """
    Sắp xếp 4 đỉnh tứ giác theo thứ tự cố định:
    [Top-Left, Top-Right, Bottom-Right, Bottom-Left].
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]  # Top-Left
    ordered[2] = pts[np.argmax(s)]  # Bottom-Right

    d = np.diff(pts, axis=1).ravel()
    ordered[1] = pts[np.argmin(d)]  # Top-Right
    ordered[3] = pts[np.argmax(d)]  # Bottom-Left
    return ordered


def _identify_triplet_roles(
    f0: dict[str, Any],
    f1: dict[str, Any],
    f2: dict[str, Any],
    config: DetectorConfig,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    """
    Xác định vai trò 3 cụm định vị trong một mã QR (Top-Left, Top-Right, Bottom-Left)
    dựa trên tam giác gần vuông cân tạo bởi tâm 3 cụm.
    """
    items = [f0, f1, f2]
    centers = [np.array(item["center"], dtype=np.float32) for item in items]

    # Kiểm tra kích thước 3 cụm định vị phải tương đương nhau
    sizes = np.array([item["size"] for item in items], dtype=np.float32)
    if float(sizes.max() / max(sizes.min(), 1e-6)) > 1.75:
        return None

    # Tính độ dài 3 cạnh của tam giác tạo bởi 3 tâm
    d01 = float(np.linalg.norm(centers[0] - centers[1]))
    d12 = float(np.linalg.norm(centers[1] - centers[2]))
    d20 = float(np.linalg.norm(centers[2] - centers[0]))

    min_leg = 1.6 * float(sizes.mean())
    if min(d01, d12, d20) < min_leg:
        return None

    # Đỉnh đối diện cạnh huyền (cạnh dài nhất) là cụm góc Top-Left (đỉnh góc vuông)
    edges = [(d12, 0, 1, 2), (d20, 1, 2, 0), (d01, 2, 0, 1)]
    _, tl_idx, a_idx, b_idx = max(edges, key=lambda item: item[0])

    v_a = centers[a_idx] - centers[tl_idx]
    v_b = centers[b_idx] - centers[tl_idx]
    len_a = float(np.linalg.norm(v_a))
    len_b = float(np.linalg.norm(v_b))
    if len_a < 1e-6 or len_b < 1e-6:
        return None

    leg_ratio = max(len_a, len_b) / min(len_a, len_b)
    if leg_ratio > (1.0 + config.max_leg_ratio_diff):
        return None

    cos_angle = float(np.clip(np.dot(v_a, v_b) / (len_a * len_b), -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_angle)))
    if abs(angle_deg - 90.0) > config.right_angle_tolerance_deg:
        return None

    # Trong hệ trục ảnh (x sang phải, y xuống dưới), tích có hướng v_TR x v_BL > 0
    cross_z = float(v_a[0] * v_b[1] - v_a[1] * v_b[0])
    if cross_z > 0:
        tr_idx, bl_idx = a_idx, b_idx
    else:
        tr_idx, bl_idx = b_idx, a_idx

    return items[tl_idx], items[tr_idx], items[bl_idx]


def _estimate_qr_quad_from_triplet(
    tl: dict[str, Any],
    tr: dict[str, Any],
    bl: dict[str, Any],
    image_shape: tuple[int, int],
    quiet_zone_scale: float = 0.14,
) -> np.ndarray:
    """
    Từ 3 cụm định vị (Top-Left, Top-Right, Bottom-Left), ước lượng 4 góc ngoài cùng
    của toàn bộ mã QR kèm khoảng lề an toàn (Quiet Zone) để phục vụ giải mã.
    """
    c_tl = np.array(tl["center"], dtype=np.float32)
    c_tr = np.array(tr["center"], dtype=np.float32)
    c_bl = np.array(bl["center"], dtype=np.float32)

    v_x = c_tr - c_tl
    v_y = c_bl - c_tl
    len_x = max(float(np.linalg.norm(v_x)), 1e-6)
    len_y = max(float(np.linalg.norm(v_y)), 1e-6)

    u_x = v_x / len_x
    u_y = v_y / len_y

    # Mở rộng từ tâm cụm định vị ra mép ngoài cùng của khối 7x7 + vùng Quiet Zone
    avg_finder = float(np.mean([tl["size"], tr["size"], bl["size"]]))
    expand_x = 0.5 * avg_finder + quiet_zone_scale * len_x
    expand_y = 0.5 * avg_finder + quiet_zone_scale * len_y

    p_tl = c_tl - u_x * expand_x - u_y * expand_y
    p_tr = c_tr + u_x * expand_x - u_y * expand_y
    p_bl = c_bl - u_x * expand_x + u_y * expand_y
    p_br = c_tr + c_bl - c_tl + u_x * expand_x + u_y * expand_y

    quad = np.array([p_tl, p_tr, p_br, p_bl], dtype=np.float32)
    h, w = image_shape[:2]
    quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
    return quad


def _quad_bbox_iou(quad_a: np.ndarray, quad_b: np.ndarray) -> float:
    """Tính chỉ số giao trên hợp (IoU) gần đúng theo hình chữ nhật bao ngoài của hai tứ giác."""
    ax0, ay0 = quad_a.min(axis=0)
    ax1, ay1 = quad_a.max(axis=0)
    bx0, by0 = quad_b.min(axis=0)
    bx1, by1 = quad_b.max(axis=0)

    inter_x0 = max(float(ax0), float(bx0))
    inter_y0 = max(float(ay0), float(by0))
    inter_x1 = min(float(ax1), float(bx1))
    inter_y1 = min(float(ay1), float(by1))

    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h

    area_a = max(0.0, float(ax1 - ax0)) * max(0.0, float(ay1 - ay0))
    area_b = max(0.0, float(bx1 - bx0)) * max(0.0, float(by1 - by0))
    union_area = area_a + area_b - inter_area
    if union_area <= 1e-6:
        return 0.0
    return inter_area / union_area


def _find_fallback_quads_by_edges_and_harris(
    edges: np.ndarray,
    corner_mask: np.ndarray,
    config: DetectorConfig,
) -> list[np.ndarray]:
    """
    Cơ chế đề xuất vùng ứng viên bổ sung khi mã QR bị nghiêng mạnh hoặc mờ khiến
    phân cấp đường viền bị đứt: kết hợp nối biên Canny bằng phép đóng hình thái học
    và kiểm tra mật độ góc Harris bên trong vùng ứng viên.
    """
    h, w = edges.shape[:2]
    img_area = float(h * w)
    kernel_size = max(5, int(round(min(h, w) * 0.02)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads: list[np.ndarray] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < config.min_quad_area_ratio * img_area or area > 0.92 * img_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = order_quad_points(approx.reshape(4, 2))
        else:
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            if rw <= 1 or rh <= 1 or (max(rw, rh) / min(rw, rh)) > 1.65:
                continue
            quad = order_quad_points(cv2.boxPoints(rect))

        # Kiểm tra mật độ góc Harris trong vùng ứng viên (mã QR có mật độ góc rất cao)
        x, y, bw, bh = cv2.boundingRect(quad.astype(np.int32))
        roi_corners = corner_mask[max(0, y) : min(h, y + bh), max(0, x) : min(w, x + bw)]
        if roi_corners.size == 0:
            continue
        corner_density = float(np.count_nonzero(roi_corners)) / float(roi_corners.size)
        if corner_density >= config.min_harris_corner_density:
            quads.append(quad)

    return quads


def warp_qr_region(
    image: np.ndarray,
    quad_points: np.ndarray,
    output_size: int = 256,
) -> np.ndarray:
    """
    Áp dụng phép biến đổi phối cảnh (Perspective Transformation) để nắn thẳng
    vùng tứ giác chứa mã QR về ảnh hình vuông kích thước (output_size x output_size).
    """
    src_pts = np.asarray(quad_points, dtype=np.float32).reshape(4, 2)
    dst_pts = np.array(
        [
            [0.0, 0.0],
            [float(output_size - 1), 0.0],
            [float(output_size - 1), float(output_size - 1)],
            [0.0, float(output_size - 1)],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped


def draw_detection_overlay(
    image: np.ndarray,
    finder_patterns: list[dict[str, Any]],
    candidates: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Vẽ các cụm định vị và khung bao tứ giác ứng viên lên bản sao ảnh gốc."""
    vis = image.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    for finder in finder_patterns:
        box_int = np.round(finder["box"]).astype(np.int32)
        cv2.polylines(vis, [box_int], isClosed=True, color=(0, 165, 255), thickness=2)
        cx, cy = int(round(finder["center"][0])), int(round(finder["center"][1]))
        cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)

    for idx, (quad, _) in enumerate(candidates, start=1):
        quad_int = np.round(quad).astype(np.int32)
        cv2.polylines(vis, [quad_int], isClosed=True, color=(0, 220, 0), thickness=3)
        anchor = (int(quad_int[0][0]), max(20, int(quad_int[0][1]) - 8))
        cv2.putText(
            vis,
            f"QR #{idx}",
            anchor,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
    return vis


def detect_with_steps(
    image: np.ndarray,
    binary: np.ndarray,
    gray: np.ndarray | None = None,
    config: DetectorConfig | None = None,
) -> dict[str, Any]:
    """
    Thực thi đầy đủ bước phát hiện mã QR và trả về toàn bộ dữ liệu trung gian
    phục vụ trực quan hóa và kiểm thử.
    """
    cfg = config or DetectorConfig()
    if gray is None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

    def fallback_maps() -> tuple[np.ndarray, np.ndarray]:
        canny = compute_auto_canny(gray, sigma=cfg.canny_sigma)
        _, corners = compute_harris_corner_map(
            gray,
            block_size=cfg.harris_block_size,
            ksize=cfg.harris_ksize,
            k=cfg.harris_k,
            threshold_ratio=cfg.harris_threshold_ratio,
        )
        return canny, corners

    if cfg.lazy_fallback_maps:
        edges = np.zeros(gray.shape[:2], dtype=np.uint8)
        harris_mask = np.zeros(gray.shape[:2], dtype=np.uint8)
    else:
        edges, harris_mask = fallback_maps()

    if cfg.multi_binarize:
        finder_patterns = find_finder_patterns_multi(binary, gray, cfg)
    else:
        finder_patterns = find_finder_patterns(binary, config=cfg)
    # Nếu ảnh nhị phân thích nghi làm rỗng tâm cụm định vị lớn, kết hợp kiểm tra thêm bằng Otsu
    if not cfg.multi_binarize and len(finder_patterns) < 3:
        _, otsu_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu_finders = find_finder_patterns(otsu_bin, config=cfg)
        if len(otsu_finders) > len(finder_patterns):
            finder_patterns = otsu_finders
        elif otsu_finders:
            finder_patterns = _deduplicate_finders(finder_patterns + otsu_finders)

    quads: list[np.ndarray] = []

    # Ghép bộ 3 cụm định vị hợp lệ thành ứng viên mã QR
    num_finders = len(finder_patterns)
    if num_finders >= 3:
        for i in range(num_finders):
            for j in range(i + 1, num_finders):
                for k in range(j + 1, num_finders):
                    roles = _identify_triplet_roles(
                        finder_patterns[i],
                        finder_patterns[j],
                        finder_patterns[k],
                        cfg,
                    )
                    if roles is None:
                        continue
                    tl, tr, bl = roles
                    quad = _estimate_qr_quad_from_triplet(
                        tl,
                        tr,
                        bl,
                        image.shape[:2],
                        quiet_zone_scale=cfg.quiet_zone_scale,
                    )
                    if all(_quad_bbox_iou(quad, existing) < cfg.dedup_iou_threshold for existing in quads):
                        quads.append(quad)

    # Dùng cơ chế fallback Canny + Harris nếu chưa tìm được bộ 3 cụm định vị hoàn chỉnh
    method_used = "finder_patterns"
    if not quads and cfg.enable_fallback_quad:
        method_used = "canny_harris_fallback"
        if cfg.lazy_fallback_maps:
            edges, harris_mask = fallback_maps()
        for quad in _find_fallback_quads_by_edges_and_harris(edges, harris_mask, cfg):
            if all(_quad_bbox_iou(quad, existing) < cfg.dedup_iou_threshold for existing in quads):
                quads.append(quad)

    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    for quad in quads:
        warped = warp_qr_region(image, quad, output_size=cfg.output_size)
        candidates.append((quad, warped))

    annotated = draw_detection_overlay(image, finder_patterns, candidates)
    return {
        "edges": edges,
        "harris_mask": harris_mask,
        "finder_patterns": finder_patterns,
        "candidates": candidates,
        "annotated": annotated,
        "method_used": method_used,
    }


def detect_and_warp_candidates(
    image: np.ndarray,
    binary: np.ndarray,
    gray: np.ndarray | None = None,
    config: DetectorConfig | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Hàm giao tiếp chuẩn của module phát hiện QR.

    Args:
        image: Ảnh gốc BGR (H, W, 3) hoặc ảnh mức xám (H, W) đã đồng bộ kích thước với binary.
        binary: Ảnh nhị phân {0, 255} thu được từ bước tiền xử lý.
        gray: Ảnh mức xám đã khử nhiễu (tùy chọn; tự chuyển đổi từ image nếu bỏ trống).
        config: Cấu hình tham số phát hiện QR.

    Returns:
        Danh sách các cặp (box_4x2, warped_patch):
            - box_4x2: Mảng float32 kích thước (4, 2) chứa 4 đỉnh theo thứ tự TL, TR, BR, BL.
            - warped_patch: Ảnh mã QR đã nắn phẳng về hình vuông chuẩn.
    """
    result = detect_with_steps(image, binary, gray=gray, config=config)
    return result["candidates"]


def _create_tilted_synthetic_qr(canvas_size: int = 480) -> np.ndarray:
    """Tạo ảnh mã QR giả lập bị nghiêng phối cảnh để kiểm thử độc lập."""
    qr_size = 250
    qr = np.full((qr_size, qr_size, 3), 245, dtype=np.uint8)
    m = qr_size // 25

    def draw_finder(top: int, left: int) -> None:
        cv2.rectangle(qr, (left, top), (left + 7 * m, top + 7 * m), (10, 10, 10), -1)
        cv2.rectangle(qr, (left + m, top + m), (left + 6 * m, top + 6 * m), (245, 245, 245), -1)
        cv2.rectangle(qr, (left + 2 * m, top + 2 * m), (left + 5 * m, top + 5 * m), (10, 10, 10), -1)

    pad = 2 * m
    draw_finder(pad, pad)
    draw_finder(pad, qr_size - pad - 7 * m)
    draw_finder(qr_size - pad - 7 * m, pad)

    rng = np.random.default_rng(2026)
    for r in range(2, 23):
        for c in range(2, 23):
            in_tl = r < 10 and c < 10
            in_tr = r < 10 and c >= 15
            in_bl = r >= 15 and c < 10
            if in_tl or in_tr or in_bl:
                continue
            if rng.random() > 0.48:
                cv2.rectangle(qr, (c * m, r * m), ((c + 1) * m, (r + 1) * m), (10, 10, 10), -1)

    src = np.array(
        [[0, 0], [qr_size - 1, 0], [qr_size - 1, qr_size - 1], [0, qr_size - 1]],
        dtype=np.float32,
    )
    dst = np.array(
        [[115, 75], [375, 110], [345, 395], [85, 355]],
        dtype=np.float32,
    )
    bg = np.full((canvas_size, canvas_size, 3), 210, dtype=np.uint8)
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(qr, matrix, (canvas_size, canvas_size), borderValue=(210, 210, 210))
    mask = cv2.warpPerspective(
        np.full((qr_size, qr_size), 255, dtype=np.uint8),
        matrix,
        (canvas_size, canvas_size),
    )
    bg[mask > 0] = warped[mask > 0]
    return bg


def visualize_detection(
    steps: dict[str, Any],
    save_path: str | Path | None = None,
) -> None:
    """Hiển thị 4 giai đoạn phát hiện QR: Biên Canny, Góc Harris, Khung bao và Ảnh đã nắn thẳng."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    annotated_rgb = cv2.cvtColor(steps["annotated"], cv2.COLOR_BGR2RGB)
    if steps["candidates"]:
        warped_first = steps["candidates"][0][1]
        warped_rgb = (
            cv2.cvtColor(warped_first, cv2.COLOR_BGR2RGB)
            if warped_first.ndim == 3
            else warped_first
        )
        warped_cmap = None if warped_first.ndim == 3 else "gray"
    else:
        warped_rgb = np.zeros((256, 256), dtype=np.uint8)
        warped_cmap = "gray"

    panels = [
        ("1. Canny Edges", steps["edges"], "gray"),
        ("2. Harris Corners", steps["harris_mask"], "gray"),
        (f"3. Phát hiện ({steps['method_used']})", annotated_rgb, None),
        ("4. Ảnh QR sau nắn phẳng", warped_rgb, warped_cmap),
    ]

    for ax, (title, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Đã lưu hình kết quả tại: {out}")
    plt.show()


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    try:
        from src.preprocessing import preprocess_with_steps, read_image_safe
    except ImportError:
        preprocess_with_steps = None
        read_image_safe = None

    sample_dir = project_root / "data" / "sample_images"
    sample_files = (
        list(sample_dir.glob("*.jpg"))
        + list(sample_dir.glob("*.png"))
        + list(sample_dir.glob("*.jpeg"))
        if sample_dir.exists()
        else []
    )

    if sample_files and read_image_safe is not None:
        print(f"Đang kiểm thử trên ảnh thật: {sample_files[0]}")
        img_raw = read_image_safe(sample_files[0])
    else:
        print("Không có ảnh mẫu trong data/sample_images/ -> Tạo ảnh QR nghiêng giả lập để kiểm thử.")
        img_raw = _create_tilted_synthetic_qr()

    if preprocess_with_steps is not None:
        pre = preprocess_with_steps(img_raw)
        img_aligned = pre["resized"]
        gray_in = pre["denoised"]
        binary_in = pre["binary"]
    else:
        img_aligned = img_raw
        gray_in = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)
        _, binary_in = cv2.threshold(gray_in, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    det_steps = detect_with_steps(img_aligned, binary_in, gray=gray_in)
    print(f"Số cụm định vị (Finder Patterns) tìm được: {len(det_steps['finder_patterns'])}")
    print(f"Số ứng viên QR sau nắn phẳng: {len(det_steps['candidates'])} (phương pháp: {det_steps['method_used']})")
    for idx, (box, patch) in enumerate(det_steps["candidates"], start=1):
        print(f"  Ứng viên #{idx} -> patch shape: {patch.shape}, góc TL: {box[0].round(1).tolist()}")

    visualize_detection(det_steps, save_path=project_root / "results" / "detector_demo.png")

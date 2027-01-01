"""
Module điều phối luồng xử lý nhận biết mã QR hoàn chỉnh (End-to-End Pipeline).

Chuỗi 4 giai đoạn:
1. Tiền xử lý ảnh (Grayscale, cân bằng sáng, khử nhiễu, nhị phân hóa).
2. Phát hiện vùng ứng viên mã QR và biến đổi phối cảnh nắn thẳng (Canny, Harris, Finder Patterns).
3. Trích xuất đặc trưng (HOG / Uniform LBP) và xác thực bằng mô hình Học máy (SVM / RF / K-NN).
4. Giải mã chuỗi ký tự và vẽ khung hiển thị kết quả kèm đo thời gian thực thi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Callable

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decoder import (
    decode_baseline_opencv,
    decode_qr_with_info,
    draw_decoded_results,
    generate_real_qr_image,
)

# Nạp các module thành phần (tự động kích hoạt dự phòng nhẹ nếu một module chưa được gộp vào nhánh hiện tại)
try:
    from src.preprocessing import (
        PreprocessConfig,
        add_salt_and_pepper_noise,
        preprocess_with_steps,
        simulate_shadow_and_low_light,
    )

    HAS_PREPROCESSING_MODULE = True
except ImportError:
    HAS_PREPROCESSING_MODULE = False
    PreprocessConfig = None  # type: ignore[assignment]
    preprocess_with_steps = None  # type: ignore[assignment]
    add_salt_and_pepper_noise = None  # type: ignore[assignment]
    simulate_shadow_and_low_light = None  # type: ignore[assignment]

try:
    from src.detector import DetectorConfig, detect_with_steps

    HAS_DETECTOR_MODULE = True
except ImportError:
    HAS_DETECTOR_MODULE = False
    DetectorConfig = None  # type: ignore[assignment]
    detect_with_steps = None  # type: ignore[assignment]

try:
    from src.ml_classifier import load_or_train_default_model, verify_qr_patch

    HAS_ML_MODULE = True
except ImportError:
    HAS_ML_MODULE = False
    load_or_train_default_model = None  # type: ignore[assignment]
    verify_qr_patch = None  # type: ignore[assignment]


@dataclass
class PipelineConfig:
    """Cấu hình hợp nhất cho toàn bộ chuỗi nhận biết mã QR."""

    # Tham số tiền xử lý
    max_width: int | None = 1280
    enhance_method: str = "clahe"
    clahe_clip_limit: float = 2.0
    gamma: float = 1.5
    denoise_method: str = "median_gaussian"
    median_ksize: int = 3
    gaussian_ksize: int = 5
    threshold_method: str = "adaptive"
    adaptive_block_size: int = 31
    adaptive_c: int = 7
    use_morphology: bool = False

    # Tham số phát hiện & nắn phẳng
    canny_sigma: float = 0.33
    output_patch_size: int = 256
    enable_fallback_quad: bool = True
    multi_binarize: bool = False  # tìm cụm định vị trên nhiều ảnh nhị phân
    lazy_fallback_maps: bool = False  # chỉ tính Canny/Harris khi cần dự phòng (nhanh hơn cho video)

    # Tham số xác thực Học máy
    use_ml_filter: bool = True
    ml_threshold: float = 0.50
    decode_verify: bool = False  # ứng viên bị bộ phân loại loại vẫn được nhận nếu giải mã thành công

    # Tham số chung
    extra_params: dict[str, Any] = field(default_factory=dict)

    # Tham số chi tiết của bộ phát hiện (mục "detector" trong file cấu hình)
    detector_params: dict[str, Any] = field(default_factory=dict)


def load_pipeline_config(config_path: str | Path = "config/config.json") -> PipelineConfig:
    """Đọc mục "pipeline" và "detector" trong file JSON; đường dẫn tương đối tính từ thư mục gốc dự án."""
    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path
    if not path.exists():
        return PipelineConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"File cấu hình sai cú pháp JSON ({path}): {exc}") from exc
    params = raw.get("pipeline", raw)
    valid_fields = set(PipelineConfig.__dataclass_fields__) - {"detector_params"}
    filtered = {k: v for k, v in params.items() if k in valid_fields}
    if "pipeline" in raw:
        _warn_unknown("pipeline", set(params) - valid_fields)
    return PipelineConfig(**filtered, detector_params=_read_detector_params(raw.get("detector", {})))


# Các tham số của bộ phát hiện đã được đặt trong mục "pipeline"
_DETECTOR_KEYS_IN_PIPELINE = {
    "canny_sigma", "output_size", "enable_fallback_quad", "multi_binarize", "lazy_fallback_maps",
}


def _warn_unknown(section: str, names: set[str]) -> None:
    if names:
        logging.getLogger("qr_config").warning(
            "Bỏ qua tham số không hợp lệ trong mục '%s': %s", section, ", ".join(sorted(names))
        )


def _read_detector_params(section: dict[str, Any]) -> dict[str, Any]:
    """Lọc mục "detector": chỉ giữ các tham số có trong DetectorConfig và chưa có ở mục "pipeline"."""
    if DetectorConfig is None:
        return {}
    valid = set(DetectorConfig.__dataclass_fields__) - _DETECTOR_KEYS_IN_PIPELINE
    _warn_unknown("detector", set(section) - valid)
    return {k: v for k, v in section.items() if k in valid}


def _fallback_preprocess_with_steps(image: np.ndarray, cfg: PipelineConfig) -> dict[str, Any]:
    """Chuỗi tiền xử lý dự phòng khi chạy kiểm thử độc lập chưa có src/preprocessing.py."""
    resized = image.copy()
    if cfg.max_width is not None and resized.shape[1] > cfg.max_width:
        scale = cfg.max_width / float(resized.shape[1])
        resized = cv2.resize(
            resized,
            (cfg.max_width, max(1, int(round(resized.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized.copy()

    if cfg.enhance_method == "clahe":
        clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
    elif cfg.enhance_method == "global_hist":
        enhanced = cv2.equalizeHist(gray)
    else:
        enhanced = gray.copy()

    k_med = max(3, int(cfg.median_ksize) | 1)
    k_gau = max(3, int(cfg.gaussian_ksize) | 1)
    if cfg.denoise_method == "median":
        denoised = cv2.medianBlur(enhanced, k_med)
    elif cfg.denoise_method == "gaussian":
        denoised = cv2.GaussianBlur(enhanced, (k_gau, k_gau), 0)
    elif cfg.denoise_method == "median_gaussian":
        denoised = cv2.GaussianBlur(cv2.medianBlur(enhanced, k_med), (k_gau, k_gau), 0)
    else:
        denoised = enhanced.copy()

    if cfg.threshold_method in ("otsu", "otsu_manual"):
        thresh_val, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        bs = max(3, int(cfg.adaptive_block_size) | 1)
        binary = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            bs,
            cfg.adaptive_c,
        )
        thresh_val = None

    return {
        "resized": resized,
        "gray": gray,
        "enhanced": enhanced,
        "denoised": denoised,
        "binary": binary,
        "threshold_value": thresh_val,
    }


def _fallback_detect_with_steps(
    image: np.ndarray,
    binary: np.ndarray,
    gray: np.ndarray,
    cfg: PipelineConfig,
) -> dict[str, Any]:
    """Bộ phát hiện dự phòng dùng Canny, Harris và OpenCV QRCodeDetector.detect()."""
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 1.0), 50, 150)
    harris_resp = cv2.dilate(cv2.cornerHarris(np.float32(gray), 2, 3, 0.04), None)
    harris_mask = np.zeros(gray.shape, dtype=np.uint8)
    if float(harris_resp.max()) > 0:
        harris_mask[harris_resp > 0.01 * float(harris_resp.max())] = 255

    qr_det = cv2.QRCodeDetector()
    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    out_sz = cfg.output_patch_size
    dst_pts = np.array(
        [[0, 0], [out_sz - 1, 0], [out_sz - 1, out_sz - 1], [0, out_sz - 1]],
        dtype=np.float32,
    )

    found_boxes: list[np.ndarray] = []
    for probe in (binary, gray, image):
        try:
            ok, pts = qr_det.detectMulti(probe)
            if ok and pts is not None:
                for quad in pts:
                    found_boxes.append(np.asarray(quad, dtype=np.float32).reshape(4, 2))
                if found_boxes:
                    break
        except cv2.error:
            pass

    for box in found_boxes:
        center = box.mean(axis=0)
        expanded = center + (box - center) * 1.15
        expanded[:, 0] = np.clip(expanded[:, 0], 0, image.shape[1] - 1)
        expanded[:, 1] = np.clip(expanded[:, 1], 0, image.shape[0] - 1)
        mat = cv2.getPerspectiveTransform(expanded.astype(np.float32), dst_pts)
        warped = cv2.warpPerspective(
            image, mat, (out_sz, out_sz), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        candidates.append((expanded, warped))

    annotated = image.copy()
    for box, _ in candidates:
        cv2.polylines(annotated, [np.round(box).astype(np.int32)], True, (0, 220, 0), 3)

    return {
        "edges": edges,
        "harris_mask": harris_mask,
        "finder_patterns": [],
        "candidates": candidates,
        "annotated": annotated,
        "method_used": "fallback_detector",
    }


def _fallback_verify_qr_patch(patch: np.ndarray, threshold: float = 0.5) -> tuple[bool, float]:
    """Bộ kiểm định ứng viên dự phòng dựa trên mật độ biên và độ tương phản cục bộ."""
    if patch is None or patch.size == 0:
        return False, 0.0
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    contrast = float(np.std(resized)) / 128.0
    edges = cv2.Canny(resized, 60, 160)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)
    score = float(np.clip(0.65 * min(1.0, edge_density * 4.5) + 0.35 * min(1.0, contrast * 1.4), 0.0, 1.0))
    return bool(score >= threshold), score


def _tighten_loose_box(
    box: np.ndarray,
    patch: np.ndarray,
    polygon: np.ndarray | None,
    min_coverage: float = 0.30,
) -> np.ndarray:
    """
    Khung dự phòng Canny + Harris đôi khi phủ cả cảnh mà vẫn giải mã được vì mã QR nằm lọt
    bên trong. Khi mã QR chỉ chiếm phần nhỏ của mảnh ảnh, thay khung bằng vị trí thật do bộ
    giải mã trả về (đưa ngược từ mảnh đã nắn về ảnh gốc).
    """
    if polygon is None:
        return box
    h, w = patch.shape[:2]
    hull = cv2.convexHull(polygon.astype(np.float32))
    if cv2.contourArea(hull) >= min_coverage * float(h * w):
        return box
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src, np.asarray(box, dtype=np.float32).reshape(4, 2))
    pts = cv2.perspectiveTransform(polygon.astype(np.float32).reshape(1, -1, 2), mat).reshape(-1, 2)
    return cv2.boxPoints(cv2.minAreaRect(pts)) if len(pts) != 4 else pts.astype(np.float32)


class QRRecognitionPipeline:
    """
    Lớp điều phối toàn bộ 4 giai đoạn nhận biết mã QR, hỗ trợ lưu đệm mô hình ML
    để đạt tốc độ khung hình cao khi chạy webcam thời gian thực.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        model_bundle: dict[str, Any] | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.model_bundle = model_bundle
        self.loaded_modules = {
            "preprocessing": HAS_PREPROCESSING_MODULE,
            "detector": HAS_DETECTOR_MODULE,
            "ml_classifier": HAS_ML_MODULE,
            "decoder": True,
        }
        if self.model_bundle is None and HAS_ML_MODULE and load_or_train_default_model is not None:
            self.model_bundle = load_or_train_default_model()

    def _run_preprocessing(self, frame: np.ndarray, cfg: PipelineConfig) -> dict[str, Any]:
        if HAS_PREPROCESSING_MODULE and PreprocessConfig is not None and preprocess_with_steps is not None:
            pre_cfg = PreprocessConfig(
                max_width=cfg.max_width,
                enhance_method=cfg.enhance_method,  # type: ignore[arg-type]
                clahe_clip_limit=cfg.clahe_clip_limit,
                gamma=cfg.gamma,
                denoise_method=cfg.denoise_method,  # type: ignore[arg-type]
                median_ksize=cfg.median_ksize,
                gaussian_ksize=cfg.gaussian_ksize,
                threshold_method=cfg.threshold_method,  # type: ignore[arg-type]
                adaptive_block_size=cfg.adaptive_block_size,
                adaptive_c=cfg.adaptive_c,
                use_morphology=cfg.use_morphology,
            )
            return preprocess_with_steps(frame, pre_cfg)
        return _fallback_preprocess_with_steps(frame, cfg)

    def _run_detection(
        self,
        image_aligned: np.ndarray,
        binary: np.ndarray,
        gray_denoised: np.ndarray,
        cfg: PipelineConfig,
    ) -> dict[str, Any]:
        if HAS_DETECTOR_MODULE and DetectorConfig is not None and detect_with_steps is not None:
            det_cfg = DetectorConfig(
                canny_sigma=cfg.canny_sigma,
                output_size=cfg.output_patch_size,
                enable_fallback_quad=cfg.enable_fallback_quad,
                multi_binarize=cfg.multi_binarize,
                lazy_fallback_maps=cfg.lazy_fallback_maps,
                **cfg.detector_params,
            )
            return detect_with_steps(image_aligned, binary, gray=gray_denoised, config=det_cfg)
        return _fallback_detect_with_steps(image_aligned, binary, gray_denoised, cfg)

    def _run_classification(
        self,
        patch: np.ndarray,
        cfg: PipelineConfig,
    ) -> tuple[bool, float]:
        if HAS_ML_MODULE and verify_qr_patch is not None:
            return verify_qr_patch(
                patch,
                model_bundle=self.model_bundle,
                threshold=cfg.ml_threshold,
            )
        return _fallback_verify_qr_patch(patch, threshold=cfg.ml_threshold)

    def process(
        self,
        frame: np.ndarray,
        config: PipelineConfig | None = None,
        fps: float | None = None,
        skip_decode: Callable[[np.ndarray], bool] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Thực thi trọn vẹn 4 giai đoạn trên một khung hình BGR và trả về:
        - results: Danh sách các mã QR đã vượt qua bộ lọc xác thực (kèm chuỗi giải mã).
        - artifacts: Từ điển ảnh trung gian và thống kê thời gian xử lý từng khâu.

        skip_decode(box) -> True cho phép bộ theo dõi video bỏ qua khâu giải mã với mã QR
        đã có nội dung ổn định, để tiết kiệm thời gian.
        """
        cfg = config or self.config
        t0 = time.perf_counter()

        # Giai đoạn 1: Tiền xử lý
        t_pre0 = time.perf_counter()
        pre_steps = self._run_preprocessing(frame, cfg)
        t_pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        img_aligned: np.ndarray = pre_steps["resized"]
        gray_denoised: np.ndarray = pre_steps["denoised"]
        binary: np.ndarray = pre_steps["binary"]

        # Giai đoạn 2: Phát hiện & nắn phẳng phối cảnh
        t_det0 = time.perf_counter()
        det_steps = self._run_detection(img_aligned, binary, gray_denoised, cfg)
        t_det_ms = (time.perf_counter() - t_det0) * 1000.0

        # Giai đoạn 3 & 4: Xác thực Học máy và Giải mã chuỗi QR
        t_ml_ms = 0.0
        t_dec_ms = 0.0
        accepted_results: list[dict[str, Any]] = []
        all_candidates_info: list[dict[str, Any]] = []

        for box, warped_patch in det_steps["candidates"]:
            t_m0 = time.perf_counter()
            is_qr, score = self._run_classification(warped_patch, cfg)
            t_ml_ms += (time.perf_counter() - t_m0) * 1000.0

            passed = True if not cfg.use_ml_filter else is_qr
            dec_info = {"text": "", "backend": "skipped", "variant": "filtered_out", "success": False}

            if passed and skip_decode is not None and skip_decode(box):
                dec_info = {"text": "", "backend": "skipped", "variant": "tracked", "success": False}
            elif passed or cfg.decode_verify:
                t_d0 = time.perf_counter()
                dec_info = decode_qr_with_info(warped_patch)
                t_dec_ms += (time.perf_counter() - t_d0) * 1000.0
                # Mã QR có mã sửa lỗi Reed-Solomon nên giải mã được là bằng chứng chắc chắn
                passed = passed or bool(dec_info["success"])
                if cfg.decode_verify:
                    box = _tighten_loose_box(box, warped_patch, dec_info.get("polygon"))

            candidate_entry = {
                "box": box,
                "patch": warped_patch,
                "is_qr": is_qr,
                "passed_filter": passed,
                "score": score,
                "text": dec_info["text"],
                "backend": dec_info["backend"],
                "variant": dec_info["variant"],
                "decoded": bool(dec_info["success"]),
            }
            all_candidates_info.append(candidate_entry)
            if passed:
                accepted_results.append(candidate_entry)

        final_annotated = draw_decoded_results(img_aligned, accepted_results, fps=fps)
        total_ms = (time.perf_counter() - t0) * 1000.0

        artifacts: dict[str, Any] = {
            "resized": img_aligned,
            "gray": pre_steps["gray"],
            "enhanced": pre_steps["enhanced"],
            "denoised": gray_denoised,
            "binary": binary,
            "threshold_value": pre_steps.get("threshold_value"),
            "edges": det_steps["edges"],
            "harris_mask": det_steps["harris_mask"],
            "finder_patterns": det_steps["finder_patterns"],
            "method_used": det_steps["method_used"],
            "detector_annotated": det_steps["annotated"],
            "final_annotated": final_annotated,
            "all_candidates": all_candidates_info,
            "loaded_modules": dict(self.loaded_modules),
            "timings_ms": {
                "preprocessing": round(t_pre_ms, 2),
                "detection": round(t_det_ms, 2),
                "ml_classification": round(t_ml_ms, 2),
                "decoding": round(t_dec_ms, 2),
                "total": round(total_ms, 2),
            },
        }
        return accepted_results, artifacts


_DEFAULT_PIPELINE_INSTANCE: QRRecognitionPipeline | None = None


def run_pipeline(
    frame: np.ndarray,
    config: PipelineConfig | None = None,
    model_bundle: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Hàm giao tiếp rút gọn để chạy toàn bộ pipeline trên một ảnh đơn lẻ."""
    global _DEFAULT_PIPELINE_INSTANCE
    if model_bundle is not None:
        pipe = QRRecognitionPipeline(config=config, model_bundle=model_bundle)
        return pipe.process(frame, config=config)

    if _DEFAULT_PIPELINE_INSTANCE is None:
        _DEFAULT_PIPELINE_INSTANCE = QRRecognitionPipeline(config=config)
    return _DEFAULT_PIPELINE_INSTANCE.process(frame, config=config)


# ==============================================================================
# TẠO CÁC KỊCH BẢN KIỂM THỬ & BENCHMARK SO SÁNH VỚI BASELINE OPENCV
# ==============================================================================

def _apply_perspective_tilt(qr_img: np.ndarray, canvas_size: int = 520) -> np.ndarray:
    """Đặt ảnh mã QR lên nền sáng và biến dạng phối cảnh nghiêng."""
    h, w = qr_img.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.array([[105, 70], [405, 110], [370, 440], [80, 395]], dtype=np.float32)
    bg = np.full((canvas_size, canvas_size, 3), 225, dtype=np.uint8)
    mat = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(qr_img, mat, (canvas_size, canvas_size), borderValue=(225, 225, 225))
    mask = cv2.warpPerspective(
        np.full((h, w), 255, dtype=np.uint8),
        mat,
        (canvas_size, canvas_size),
    )
    bg[mask > 0] = warped[mask > 0]
    return bg


def _local_salt_and_pepper(image: np.ndarray, amount: float = 0.035, seed: int = 42) -> np.ndarray:
    """Tạo nhiễu muối tiêu nếu chưa có hàm từ src/preprocessing.py."""
    if add_salt_and_pepper_noise is not None:
        return add_salt_and_pepper_noise(image, amount=amount, seed=seed)
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    h, w = noisy.shape[:2]
    n_pts = int(h * w * amount)
    ys = rng.integers(0, h, size=n_pts)
    xs = rng.integers(0, w, size=n_pts)
    noisy[ys[: n_pts // 2], xs[: n_pts // 2]] = 255
    noisy[ys[n_pts // 2 :], xs[n_pts // 2 :]] = 0
    return noisy


def _local_shadow_low_light(image: np.ndarray) -> np.ndarray:
    """Tạo bóng đổ và thiếu sáng nếu chưa có hàm từ src/preprocessing.py."""
    if simulate_shadow_and_low_light is not None:
        return simulate_shadow_and_low_light(image)
    h, w = image.shape[:2]
    gx = np.linspace(0.32, 0.95, w, dtype=np.float32)
    gy = np.linspace(0.42, 0.98, h, dtype=np.float32)
    mask = np.outer(gy, gx)[:, :, np.newaxis]
    return np.clip(image.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def build_benchmark_scenarios(payload: str = "CV-QR-BENCHMARK-2026") -> list[dict[str, Any]]:
    """
    Tạo 5 kịch bản ảnh kiểm thử có chứa mã QR thật (biết trước nội dung chuẩn)
    để đo tỷ lệ giải mã đúng của Pipeline đề xuất so với OpenCV QRCodeDetector mặc định.
    """
    base_qr = generate_real_qr_image(payload, size=300, border_modules=4)
    framed = cv2.copyMakeBorder(base_qr, 70, 70, 70, 70, cv2.BORDER_CONSTANT, value=(230, 230, 230))
    tilted = _apply_perspective_tilt(base_qr, canvas_size=500)

    return [
        {
            "scenario": "1. Ảnh chuẩn (đủ sáng, thẳng góc)",
            "expected": payload,
            "image": framed,
        },
        {
            "scenario": "2. Thiếu sáng & bóng đổ cục bộ",
            "expected": payload,
            "image": _local_shadow_low_light(framed),
        },
        {
            "scenario": "3. Nghiêng phối cảnh (Perspective)",
            "expected": payload,
            "image": tilted,
        },
        {
            "scenario": "4. Nhiễu muối tiêu (Salt & Pepper 3.5%)",
            "expected": payload,
            "image": _local_salt_and_pepper(framed, amount=0.035, seed=42),
        },
        {
            "scenario": "5. Hỗn hợp (Nghiêng + Bóng đổ + Nhiễu)",
            "expected": payload,
            "image": _local_salt_and_pepper(_local_shadow_low_light(tilted), amount=0.025, seed=99),
        },
    ]


def run_scenario_benchmark(
    pipeline: QRRecognitionPipeline | None = None,
    scenarios: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Chạy đối chiếu hiệu năng giữa Pipeline đề xuất và OpenCV QRCodeDetector mặc định
    trên bộ kịch bản ảnh kiểm thử.
    """
    pipe = pipeline or QRRecognitionPipeline()
    cases = scenarios or build_benchmark_scenarios()
    rows: list[dict[str, Any]] = []

    for case in cases:
        img = case["image"]
        expected = case["expected"]

        # Pipeline đề xuất
        t_c0 = time.perf_counter()
        custom_res, custom_art = pipe.process(img)
        custom_ms = (time.perf_counter() - t_c0) * 1000.0
        custom_texts = [r["text"] for r in custom_res if r["text"]]
        custom_ok = expected in custom_texts

        # Baseline OpenCV trực tiếp trên ảnh gốc
        t_b0 = time.perf_counter()
        base_res = decode_baseline_opencv(img)
        base_ms = (time.perf_counter() - t_b0) * 1000.0
        base_texts = [r["text"] for r in base_res if r["text"]]
        base_ok = expected in base_texts

        rows.append(
            {
                "scenario": case["scenario"],
                "expected": expected,
                "custom_ok": custom_ok,
                "custom_text": custom_texts[0] if custom_texts else "",
                "custom_ms": round(custom_ms, 2),
                "custom_method": custom_art["method_used"],
                "baseline_ok": base_ok,
                "baseline_text": base_texts[0] if base_texts else "",
                "baseline_ms": round(base_ms, 2),
            }
        )
    return rows


if __name__ == "__main__":
    pipe_demo = QRRecognitionPipeline()
    print("Trạng thái các module đã nạp:", pipe_demo.loaded_modules)
    bench_rows = run_scenario_benchmark(pipe_demo)
    print("\n=== ĐỐI CHIẾU PIPELINE ĐỀ XUẤT vs. OPENCV BASELINE ===")
    for row in bench_rows:
        c_tag = "OK" if row["custom_ok"] else "FAIL"
        b_tag = "OK" if row["baseline_ok"] else "FAIL"
        print(
            f"{row['scenario']:<42} | Pipeline: {c_tag:<4} ({row['custom_ms']:>6.1f} ms) "
            f"| Baseline: {b_tag:<4} ({row['baseline_ms']:>6.1f} ms)"
        )

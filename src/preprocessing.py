"""
Module tiền xử lý ảnh (Pre-processing) 
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import matplotlib.pyplot as plt
import numpy as np


FilterType = Literal["median", "gaussian", "bilateral", "median_gaussian", "none"]
EnhanceType = Literal["clahe", "global_hist", "gamma", "stretch", "none"]
ThresholdType = Literal["otsu", "otsu_manual", "adaptive"]


@dataclass
class PreprocessConfig:
    """Cấu hình tham số cho chuỗi tiền xử lý ảnh QR."""

    max_width: int | None = 1280  # Thu nhỏ ảnh quá lớn để đảm bảo tốc độ real-time
    enhance_method: EnhanceType = "clahe"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    gamma: float = 1.5  # > 1 làm sáng vùng tối (áp dụng khi enhance_method="gamma")

    denoise_method: FilterType = "median_gaussian"
    median_ksize: int = 3
    gaussian_ksize: int = 5
    gaussian_sigma: float = 0.0
    bilateral_d: int = 7
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0

    threshold_method: ThresholdType = "adaptive"
    adaptive_block_size: int = 31  # Số lẻ >= 3, phù hợp với ảnh bị bóng đổ cục bộ
    adaptive_c: int = 7

    use_morphology: bool = False  # Bật nếu muốn xóa chấm nhiễu siêu nhỏ sau nhị phân
    morph_ksize: int = 3


def _ensure_odd(ksize: int, minimum: int = 3) -> int:
    """Đảm bảo kích thước mặt nạ (kernel) luôn là số lẻ dương."""
    k = max(int(ksize), minimum)
    return k if k % 2 == 1 else k + 1


def read_image_safe(image_path: str | Path) -> np.ndarray:
    """Đọc ảnh an toàn trên Windows kể cả khi đường dẫn chứa tiếng Việt có dấu."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Không thể giải mã tệp ảnh: {path}")
    return image


def resize_if_needed(image: np.ndarray, max_width: int | None) -> np.ndarray:
    """Thu nhỏ ảnh giữ nguyên tỷ lệ khung hình nếu chiều rộng vượt ngưỡng max_width."""
    if max_width is None:
        return image
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    scale = max_width / float(w)
    new_size = (max_width, max(1, int(round(h * scale))))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR/BGRA sang ảnh mức xám 8-bit đơn kênh."""
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def enhance_color_ycrcb(image_bgr: np.ndarray, use_clahe: bool = True) -> np.ndarray:
    """
    Cân bằng sáng cho ảnh màu qua hệ YCrCb (chỉ xử lý kênh độ chói Y,
    giữ nguyên thông tin sắc độ Cr, Cb theo nội dung bài giảng).
    """
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
    else:
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def apply_gamma_correction(gray: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    """Hiệu chỉnh Gamma phi tuyến: g(x) = [f(x)]^(1/gamma) giúp làm sáng vùng tối."""
    if gamma <= 0:
        raise ValueError("Hệ số gamma phải lớn hơn 0.")
    inv_gamma = 1.0 / gamma
    lut = np.array(
        [((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(gray, lut)


def apply_contrast_stretching(gray: np.ndarray) -> np.ndarray:
    """Kéo giãn độ tương phản từ [p_min, p_max] ra toàn bộ dải [0, 255]."""
    p_min = int(gray.min())
    p_max = int(gray.max())
    if p_max <= p_min:
        return gray.copy()
    stretched = (gray.astype(np.float32) - p_min) * (255.0 / (p_max - p_min))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def enhance_contrast(gray: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Tăng cường độ tương phản và cân bằng ánh sáng trên ảnh mức xám."""
    method = config.enhance_method
    if method == "clahe":
        clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=config.clahe_tile_grid_size,
        )
        return clahe.apply(gray)
    if method == "global_hist":
        return cv2.equalizeHist(gray)
    if method == "gamma":
        return apply_gamma_correction(gray, gamma=config.gamma)
    if method == "stretch":
        return apply_contrast_stretching(gray)
    if method == "none":
        return gray.copy()
    raise ValueError(f"Phương pháp cân bằng sáng không hợp lệ: {method}")


def denoise_image(gray: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """
    Khử nhiễu ảnh mức xám:
    - median: khử nhiễu muối tiêu (Salt & Pepper)
    - gaussian: làm mịn nhiễu Gaussian trước khi dò biên Canny / Otsu
    - bilateral: lọc song phương làm mịn vùng phẳng nhưng bảo toàn cạnh sắc nét
    - median_gaussian: kết hợp lọc trung vị rồi làm mịn Gaussian nhẹ
    """
    method = config.denoise_method
    if method == "median":
        k = _ensure_odd(config.median_ksize)
        return cv2.medianBlur(gray, k)
    if method == "gaussian":
        k = _ensure_odd(config.gaussian_ksize)
        return cv2.GaussianBlur(gray, (k, k), config.gaussian_sigma)
    if method == "bilateral":
        return cv2.bilateralFilter(
            gray,
            d=config.bilateral_d,
            sigmaColor=config.bilateral_sigma_color,
            sigmaSpace=config.bilateral_sigma_space,
        )
    if method == "median_gaussian":
        k_med = _ensure_odd(config.median_ksize)
        k_gau = _ensure_odd(config.gaussian_ksize)
        med = cv2.medianBlur(gray, k_med)
        return cv2.GaussianBlur(med, (k_gau, k_gau), config.gaussian_sigma)
    if method == "none":
        return gray.copy()
    raise ValueError(f"Phương pháp lọc nhiễu không hợp lệ: {method}")


def compute_otsu_threshold_manual(gray: np.ndarray) -> int:
    """
    Tự cài đặt thuật toán tìm ngưỡng nhị phân tối ưu Otsu bằng NumPy:
    Tối đa hóa phương sai giữa 2 lớp (Between-class variance):
        sigma_b^2(t) = w0(t) * w1(t) * (mu1(t) - mu0(t))^2
    """
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    prob = hist / gray.size
    bins = np.arange(256, dtype=np.float64)

    w0 = np.cumsum(prob)
    w1 = 1.0 - w0

    cum_mean = np.cumsum(prob * bins)
    total_mean = cum_mean[-1]

    # Tránh chia cho 0 tại các ngưỡng có w0 == 0 hoặc w1 == 0
    valid = (w0 > 0) & (w1 > 0)
    between_var = np.zeros(256, dtype=np.float64)
    mu0 = cum_mean[valid] / w0[valid]
    mu1 = (total_mean - cum_mean[valid]) / w1[valid]
    between_var[valid] = w0[valid] * w1[valid] * ((mu1 - mu0) ** 2)

    return int(np.argmax(between_var))


def binarize_image(gray: np.ndarray, config: PreprocessConfig) -> tuple[np.ndarray, float | None]:
    """
    Nhị phân hóa ảnh mức xám thành 2 giá trị {0, 255}.
    Trả về (binary_image, threshold_value).
    """
    method = config.threshold_method
    if method == "otsu":
        thresh_val, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return binary, float(thresh_val)

    if method == "otsu_manual":
        thresh_val = compute_otsu_threshold_manual(gray)
        _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        return binary, float(thresh_val)

    if method == "adaptive":
        block_size = _ensure_odd(config.adaptive_block_size, minimum=3)
        binary = cv2.adaptiveThreshold(
            gray,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresholdType=cv2.THRESH_BINARY,
            blockSize=block_size,
            C=config.adaptive_c,
        )
        return binary, None

    raise ValueError(f"Phương pháp nhị phân hóa không hợp lệ: {method}")


def clean_binary_morphology(binary: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Loại bỏ chấm nhiễu trắng/đen nhỏ lẻ trên ảnh nhị phân bằng phép hình thái học."""
    k = _ensure_odd(ksize)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed


def preprocess_with_steps(
    image: np.ndarray,
    config: PreprocessConfig | None = None,
) -> dict[str, np.ndarray | float | None]:
    """
    Chạy đầy đủ chuỗi tiền xử lý và lưu lại toàn bộ ảnh trung gian
    để trực quan hóa trên giao diện Streamlit hoặc viết báo cáo.
    """
    cfg = config or PreprocessConfig()

    resized = resize_if_needed(image, cfg.max_width)
    gray = to_grayscale(resized)
    enhanced = enhance_contrast(gray, cfg)
    denoised = denoise_image(enhanced, cfg)
    binary, thresh_val = binarize_image(denoised, cfg)

    if cfg.use_morphology:
        binary = clean_binary_morphology(binary, cfg.morph_ksize)

    return {
        "resized": resized,
        "gray": gray,
        "enhanced": enhanced,
        "denoised": denoised,
        "binary": binary,
        "threshold_value": thresh_val,
    }


def preprocess_image(
    image: np.ndarray,
    config: PreprocessConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Hàm giao tiếp chuẩn (Interface Contract).

    Args:
        image: Ảnh đầu vào BGR (H, W, 3) hoặc Grayscale (H, W) kiểu uint8.
        config: Cấu hình tiền xử lý (dùng mặc định nếu truyền None).

    Returns:
        Tuple (gray_denoised, binary):
            - gray_denoised: Ảnh mức xám đã cân bằng sáng & khử nhiễu (dùng cho Canny/Harris/ML).
            - binary: Ảnh nhị phân {0, 255} (dùng cho tìm Contours / Finder Patterns).
    """
    steps = preprocess_with_steps(image, config=config)
    return steps["denoised"], steps["binary"]  # type: ignore[return-value]


# ==============================================================================
# CÁC HÀM TIỆN ÍCH GIẢ LẬP ẢNH ĐIỀU KIỆN XẤU (PHỤC VỤ TEST & BENCHMARK NHÓM)
# ==============================================================================

def add_salt_and_pepper_noise(
    image: np.ndarray,
    amount: float = 0.04,
    seed: int = 42,
) -> np.ndarray:
    """Thêm nhiễu muối tiêu (Salt & Pepper) để kiểm thử hiệu quả lọc Median."""
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    h, w = noisy.shape[:2]
    num_pixels = int(h * w * amount)

    # Muối (255)
    ys = rng.integers(0, h, size=num_pixels // 2)
    xs = rng.integers(0, w, size=num_pixels // 2)
    noisy[ys, xs] = 255

    # Tiêu (0)
    ys = rng.integers(0, h, size=num_pixels // 2)
    xs = rng.integers(0, w, size=num_pixels // 2)
    noisy[ys, xs] = 0
    return noisy


def simulate_shadow_and_low_light(image: np.ndarray) -> np.ndarray:
    """Giả lập ánh sáng không đều (bóng đổ chéo) để kiểm thử CLAHE và Adaptive Threshold."""
    h, w = image.shape[:2]
    x_grad = np.linspace(0.35, 1.0, w, dtype=np.float32)
    y_grad = np.linspace(0.45, 1.0, h, dtype=np.float32)
    mask = np.outer(y_grad, x_grad)
    if image.ndim == 3:
        mask = mask[:, :, np.newaxis]
    shaded = np.clip(image.astype(np.float32) * mask, 0, 255).astype(np.uint8)
    return shaded


def _create_synthetic_qr_pattern(size: int = 300) -> np.ndarray:
    """Tạo ảnh mẫu giống cấu trúc 3 cụm định vị QR để tự test khi chưa có ảnh thật."""
    canvas = np.full((size, size, 3), 240, dtype=np.uint8)
    module = size // 25

    def draw_finder(top: int, left: int) -> None:
        cv2.rectangle(canvas, (left, top), (left + 7 * module, top + 7 * module), (15, 15, 15), -1)
        cv2.rectangle(
            canvas,
            (left + module, top + module),
            (left + 6 * module, top + 6 * module),
            (240, 240, 240),
            -1,
        )
        cv2.rectangle(
            canvas,
            (left + 2 * module, top + 2 * module),
            (left + 5 * module, top + 5 * module),
            (15, 15, 15),
            -1,
        )

    pad = 2 * module
    draw_finder(pad, pad)
    draw_finder(pad, size - pad - 7 * module)
    draw_finder(size - pad - 7 * module, pad)

    rng = np.random.default_rng(7)
    for r in range(10, 22):
        for c in range(10, 22):
            if rng.random() > 0.5:
                y0, x0 = r * module, c * module
                cv2.rectangle(canvas, (x0, y0), (x0 + module, y0 + module), (15, 15, 15), -1)
    return canvas


def visualize_steps(
    steps: dict[str, np.ndarray | float | None],
    save_path: str | Path | None = None,
) -> None:
    """Hiển thị 4 giai đoạn tiền xử lý cạnh nhau bằng Matplotlib."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    orig_rgb = cv2.cvtColor(steps["resized"], cv2.COLOR_BGR2RGB)  # type: ignore[arg-type]
    panels = [
        ("1. Ảnh đầu vào", orig_rgb, None),
        ("2. Cân bằng sáng (CLAHE)", steps["enhanced"], "gray"),
        ("3. Khử nhiễu (Median+Gauss)", steps["denoised"], "gray"),
        ("4. Nhị phân hóa", steps["binary"], "gray"),
    ]

    for ax, (title, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Đã lưu hình kết quả tại: {out}")
    plt.show()


if __name__ == "__main__":
    # Tự tìm ảnh mẫu trong data/sample_images/, nếu chưa có thì tự sinh ảnh giả lập bị tối + nhiễu
    sample_dir = Path("data/sample_images")
    sample_files = (
        list(sample_dir.glob("*.jpg"))
        + list(sample_dir.glob("*.png"))
        + list(sample_dir.glob("*.jpeg"))
        if sample_dir.exists()
        else []
    )

    if sample_files:
        print(f"Đang chạy thử trên ảnh thật: {sample_files[0]}")
        img_input = read_image_safe(sample_files[0])
    else:
        print("Chưa có ảnh trong data/sample_images/ -> Tạo ảnh mẫu có bóng đổ & nhiễu muối tiêu để test.")
        clean_qr = _create_synthetic_qr_pattern()
        img_input = add_salt_and_pepper_noise(simulate_shadow_and_low_light(clean_qr), amount=0.04)

    # So sánh nhanh ngưỡng Otsu tự cài đặt vs OpenCV Otsu
    gray_tmp = to_grayscale(img_input)
    t_manual = compute_otsu_threshold_manual(gray_tmp)
    t_cv2, _ = cv2.threshold(gray_tmp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print(f"Kiểm tra Otsu -> Tự cài đặt: {t_manual} | OpenCV: {int(t_cv2)}")

    # Chạy pipeline tiền xử lý chuẩn
    cfg = PreprocessConfig(
        enhance_method="clahe",
        denoise_method="median_gaussian",
        threshold_method="adaptive",
    )
    all_steps = preprocess_with_steps(img_input, cfg)
    gray_out, bin_out = preprocess_image(img_input, cfg)
    print(f"Output shape -> gray_denoised: {gray_out.shape}, binary: {bin_out.shape}")

    visualize_steps(all_steps, save_path="results/preprocessing_demo.png")
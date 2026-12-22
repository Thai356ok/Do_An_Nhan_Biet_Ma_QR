"""
Module trích xuất đặc trưng và phân loại vùng ảnh mã QR bằng Học máy cổ điển.

Chuỗi xử lý chính:
1. Chuẩn hóa vùng ảnh ứng viên về ảnh mức xám kích thước chuẩn (64x64).
2. Trích xuất vector đặc trưng kết hợp:
   - HOG (Histogram of Oriented Gradients) với chuẩn hóa khối L2-Hys chống biến đổi độ sáng.
   - Uniform LBP (Local Binary Patterns) bất biến xoay (10 bin) hoặc chuẩn (59 bin) theo lưới không gian.
3. Huấn luyện, lưu trữ và suy luận phân loại nhị phân (QR vs. Non-QR) hỗ trợ các mô hình:
   Linear SVM, RBF SVM, Random Forest, Logistic Regression và K-NN (Euclid / Chi-Square),
   có tùy chọn giảm chiều dữ liệu bằng PCA.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any, Literal

import cv2
import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC


FeatureMode = Literal["hog", "lbp", "hog_lbp"]
LbpMethod = Literal["uniform", "nri_uniform"]
ModelType = Literal[
    "linear_svm",
    "rbf_svm",
    "random_forest",
    "logistic_regression",
    "knn_euclid",
    "knn_chisquare",
]

DEFAULT_MODEL_RELATIVE_PATH = Path("models") / "qr_classifier.joblib"
_CACHED_DEFAULT_BUNDLE: dict[str, Any] | None = None


@dataclass
class ClassifierConfig:
    """Cấu hình trích xuất đặc trưng và huấn luyện bộ phân loại QR."""

    patch_size: int = 64
    feature_mode: FeatureMode = "hog_lbp"

    hog_orientations: int = 9
    hog_pixels_per_cell: tuple[int, int] = (8, 8)
    hog_cells_per_block: tuple[int, int] = (2, 2)

    lbp_points: int = 8
    lbp_radius: int = 1
    lbp_method: LbpMethod = "uniform"  # "uniform": 10 bins bất biến xoay; "nri_uniform": 59 bins
    lbp_grid: tuple[int, int] = (4, 4)

    model_type: ModelType = "linear_svm"
    use_pca: bool = False
    pca_variance: float = 0.95
    svm_c: float = 1.0
    knn_neighbors: int = 5
    rf_estimators: int = 150
    random_state: int = 42


def chi_square_distance(u: np.ndarray, v: np.ndarray) -> float:
    """
    Tính khoảng cách Chi-Square giữa hai vector histogram không âm:
        d(u, v) = 0.5 * sum((u_i - v_i)^2 / (u_i + v_i + eps))
    """
    eps = 1e-10
    denom = u + v + eps
    return float(0.5 * np.sum(((u - v) ** 2) / denom))


def prepare_patch(patch: np.ndarray, patch_size: int = 64) -> np.ndarray:
    """Chuyển mảnh ảnh ứng viên về ảnh mức xám uint8 kích thước chuẩn (patch_size x patch_size)."""
    if patch is None or patch.size == 0:
        raise ValueError("Mảnh ảnh đầu vào rỗng hoặc không hợp lệ.")
    if patch.ndim == 3:
        if patch.shape[2] == 4:
            gray = cv2.cvtColor(patch, cv2.COLOR_BGRA2GRAY)
        else:
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    else:
        gray = patch.copy()

    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    if gray.shape != (patch_size, patch_size):
        interp = cv2.INTER_AREA if gray.shape[0] > patch_size else cv2.INTER_CUBIC
        gray = cv2.resize(gray, (patch_size, patch_size), interpolation=interp)

    # Cân bằng tương phản cục bộ nhẹ giúp giảm khác biệt ánh sáng giữa các mẫu
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return clahe.apply(gray)


def extract_hog_features(
    gray_patch: np.ndarray,
    config: ClassifierConfig | None = None,
) -> np.ndarray:
    """Trích xuất vector đặc trưng HOG có chuẩn hóa khối L2-Hys."""
    cfg = config or ClassifierConfig()
    feat = hog(
        gray_patch,
        orientations=cfg.hog_orientations,
        pixels_per_cell=cfg.hog_pixels_per_cell,
        cells_per_block=cfg.hog_cells_per_block,
        block_norm="L2-Hys",
        transform_sqrt=True,
        feature_vector=True,
    )
    return feat.astype(np.float32)


def extract_lbp_features(
    gray_patch: np.ndarray,
    config: ClassifierConfig | None = None,
) -> np.ndarray:
    """
    Trích xuất histogram Uniform LBP trên lưới không gian (Spatial Grid)
    nhằm bảo toàn thông tin vị trí cục bộ của 3 cụm định vị QR.
    """
    cfg = config or ClassifierConfig()
    lbp_map = local_binary_pattern(
        gray_patch,
        P=cfg.lbp_points,
        R=cfg.lbp_radius,
        method=cfg.lbp_method,
    )

    if cfg.lbp_method == "uniform":
        num_bins = cfg.lbp_points + 2  # 10 bins (9 uniform bất biến xoay + 1 non-uniform)
    else:
        num_bins = cfg.lbp_points * (cfg.lbp_points - 1) + 3  # 59 bins với P=8

    h, w = lbp_map.shape
    rows, cols = cfg.lbp_grid
    cell_h = max(1, h // rows)
    cell_w = max(1, w // cols)

    histograms: list[np.ndarray] = []
    for r in range(rows):
        y0 = r * cell_h
        y1 = h if r == rows - 1 else (r + 1) * cell_h
        for c in range(cols):
            x0 = c * cell_w
            x1 = w if c == cols - 1 else (c + 1) * cell_w
            cell = lbp_map[y0:y1, x0:x1]
            hist, _ = np.histogram(
                cell.ravel(),
                bins=np.arange(0, num_bins + 1),
                range=(0, num_bins),
            )
            hist_f = hist.astype(np.float32)
            hist_sum = float(hist_f.sum())
            if hist_sum > 0:
                hist_f /= hist_sum
            histograms.append(hist_f)

    return np.concatenate(histograms, axis=0).astype(np.float32)


def extract_feature_vector(
    patch: np.ndarray,
    config: ClassifierConfig | None = None,
) -> np.ndarray:
    """Trích xuất vector đặc trưng 1D từ mảnh ảnh ứng viên theo cấu hình đã chọn."""
    cfg = config or ClassifierConfig()
    gray = prepare_patch(patch, patch_size=cfg.patch_size)

    if cfg.feature_mode == "hog":
        return extract_hog_features(gray, cfg)
    if cfg.feature_mode == "lbp":
        return extract_lbp_features(gray, cfg)
    if cfg.feature_mode == "hog_lbp":
        hog_vec = extract_hog_features(gray, cfg)
        lbp_vec = extract_lbp_features(gray, cfg)
        return np.concatenate([hog_vec, lbp_vec], axis=0).astype(np.float32)
    raise ValueError(f"Chế độ trích xuất đặc trưng không hợp lệ: {cfg.feature_mode}")


def extract_feature_matrix(
    patches: list[np.ndarray],
    config: ClassifierConfig | None = None,
) -> np.ndarray:
    """Chuyển danh sách N mảnh ảnh thành ma trận đặc trưng X kích thước (N, D)."""
    cfg = config or ClassifierConfig()
    vectors = [extract_feature_vector(p, cfg) for p in patches]
    return np.vstack(vectors).astype(np.float32)


def build_classifier_pipeline(config: ClassifierConfig) -> Pipeline:
    """Khởi tạo sklearn Pipeline gồm bước chuẩn hóa, tùy chọn PCA và bộ phân loại."""
    steps: list[tuple[str, Any]] = []

    if config.model_type == "knn_chisquare":
        # Chi-Square yêu cầu đầu vào không âm -> chuẩn hóa về [0, 1] và không dùng PCA mang dấu âm
        steps.append(("scaler", MinMaxScaler()))
        steps.append(
            (
                "clf",
                KNeighborsClassifier(
                    n_neighbors=config.knn_neighbors,
                    metric=chi_square_distance,
                    weights="distance",
                ),
            )
        )
        return Pipeline(steps)

    if config.model_type != "random_forest":
        steps.append(("scaler", StandardScaler()))

    if config.use_pca:
        steps.append(
            ("pca", PCA(n_components=config.pca_variance, random_state=config.random_state))
        )

    if config.model_type == "linear_svm":
        clf: Any = SVC(
            kernel="linear",
            C=config.svm_c,
            probability=True,
            class_weight="balanced",
            random_state=config.random_state,
        )
    elif config.model_type == "rbf_svm":
        clf = SVC(
            kernel="rbf",
            C=config.svm_c,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=config.random_state,
        )
    elif config.model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=config.rf_estimators,
            max_depth=None,
            class_weight="balanced",
            random_state=config.random_state,
            n_jobs=-1,
        )
    elif config.model_type == "logistic_regression":
        clf = LogisticRegression(
            C=config.svm_c,
            max_iter=1000,
            class_weight="balanced",
            random_state=config.random_state,
        )
    elif config.model_type == "knn_euclid":
        clf = KNeighborsClassifier(
            n_neighbors=config.knn_neighbors,
            metric="euclidean",
            weights="distance",
        )
    else:
        raise ValueError(f"Loại mô hình không hợp lệ: {config.model_type}")

    steps.append(("clf", clf))
    return Pipeline(steps)


def train_qr_classifier(
    patches: list[np.ndarray],
    labels: np.ndarray | list[int],
    config: ClassifierConfig | None = None,
) -> dict[str, Any]:
    """
    Huấn luyện mô hình phân loại nhị phân (1: mã QR, 0: vùng nhiễu/nền)
    và đóng gói thành model_bundle để lưu hoặc suy luận.
    """
    cfg = config or ClassifierConfig()
    y = np.asarray(labels, dtype=np.int32)
    X = extract_feature_matrix(patches, cfg)

    pipeline = build_classifier_pipeline(cfg)
    pipeline.fit(X, y)

    return {
        "pipeline": pipeline,
        "config": asdict(cfg),
        "feature_dim": int(X.shape[1]),
        "classes": [0, 1],
    }


def save_model_bundle(bundle: dict[str, Any], path: str | Path) -> Path:
    """Lưu gói mô hình đã huấn luyện bằng joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return out_path


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    """Tải gói mô hình đã huấn luyện từ ổ đĩa."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp mô hình: {model_path}")
    return joblib.load(model_path)


# ==============================================================================
# TẠO / ĐỌC TẬP DỮ LIỆU MẢNH ẢNH (QR vs. NON-QR)
# ==============================================================================

def _read_image_unicode(path: Path) -> np.ndarray | None:
    """Đọc ảnh an toàn với đường dẫn chứa ký tự Unicode trên Windows."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def load_patch_dataset_from_dir(
    root_dir: str | Path,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """
    Đọc tập dữ liệu mảnh ảnh thực tế theo cấu trúc thư mục:
        root_dir/
            qr/      -> nhãn 1
            non_qr/  -> nhãn 0

    Trả về (patches, labels, groups), trong đó groups trích từ tiền tố tên file
    (trước dấu '__') giúp chia tập dữ liệu không bị rò rỉ giữa các khung hình cùng nguồn.
    """
    root = Path(root_dir)
    qr_dir = root / "qr"
    neg_dir = root / "non_qr"
    if not (qr_dir.exists() and neg_dir.exists()):
        raise FileNotFoundError(
            f"Thư mục dữ liệu cần có hai thư mục con 'qr/' và 'non_qr/': {root}"
        )

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    patches: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []

    for folder, label in [(qr_dir, 1), (neg_dir, 0)]:
        for file_path in sorted(folder.iterdir()):
            if file_path.suffix.lower() not in exts:
                continue
            img = _read_image_unicode(file_path)
            if img is None:
                continue
            patches.append(img)
            labels.append(label)
            group_name = file_path.stem.split("__")[0]
            groups.append(f"{label}_{group_name}")

    return patches, np.asarray(labels, dtype=np.int32), np.asarray(groups)


def _apply_random_imaging_effects(
    img: np.ndarray,
    rng: np.random.Generator,
    max_shift: float = 0.06,
) -> np.ndarray:
    """Áp dụng biến đổi phối cảnh nhẹ, độ sáng, bóng đổ, làm mờ và nhiễu cảm biến."""
    h, w = img.shape[:2]
    out = img.copy()

    # Dịch chuyển nhẹ 4 góc mô phỏng sai số khung bao từ bước detector
    jitter = max_shift * min(h, w)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = src + rng.uniform(-jitter, jitter, size=(4, 2)).astype(np.float32)
    mat = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    # Biến thiên độ sáng, độ tương phản và bóng đổ tuyến tính
    alpha = float(rng.uniform(0.65, 1.3))
    beta = float(rng.uniform(-35, 35))
    out_f = out.astype(np.float32) * alpha + beta

    if rng.random() < 0.45:
        gx = np.linspace(rng.uniform(0.55, 1.0), rng.uniform(0.55, 1.0), w, dtype=np.float32)
        gy = np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0), h, dtype=np.float32)
        shadow = np.outer(gy, gx)
        out_f *= shadow

    # Nhiễu Gaussian nhẹ
    if rng.random() < 0.6:
        sigma = float(rng.uniform(3.0, 14.0))
        out_f += rng.normal(0.0, sigma, size=out_f.shape).astype(np.float32)

    out = np.clip(out_f, 0, 255).astype(np.uint8)

    # Làm mờ nhẹ hoặc nhiễu muối tiêu
    if rng.random() < 0.35:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)

    if rng.random() < 0.25:
        n_pts = int(h * w * rng.uniform(0.005, 0.025))
        ys = rng.integers(0, h, size=n_pts)
        xs = rng.integers(0, w, size=n_pts)
        out[ys[: n_pts // 2], xs[: n_pts // 2]] = 255
        out[ys[n_pts // 2 :], xs[n_pts // 2 :]] = 0

    return out


def _generate_single_qr_patch(rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """Sinh mẫu mảnh ảnh QR chuẩn hóa với cấu trúc 3 cụm định vị, timing pattern và vùng dữ liệu."""
    grid_n = int(rng.choice([21, 25, 29]))
    quiet = int(rng.choice([2, 3, 4]))
    total = grid_n + 2 * quiet
    grid = np.ones((total, total), dtype=np.uint8) * 245

    def stamp_finder(r0: int, c0: int) -> None:
        grid[r0 : r0 + 7, c0 : c0 + 7] = 15
        grid[r0 + 1 : r0 + 6, c0 + 1 : c0 + 6] = 245
        grid[r0 + 2 : r0 + 5, c0 + 2 : c0 + 5] = 15

    # 3 cụm định vị chuẩn tại TL, TR, BL
    stamp_finder(quiet, quiet)
    stamp_finder(quiet, quiet + grid_n - 7)
    stamp_finder(quiet + grid_n - 7, quiet)

    # Timing patterns (xen kẽ đen-trắng tại hàng 6 và cột 6)
    for k in range(8, grid_n - 8):
        val = 15 if k % 2 == 0 else 245
        grid[quiet + 6, quiet + k] = val
        grid[quiet + k, quiet + 6] = val

    # Cụm canh chỉnh (Alignment Pattern) cho phiên bản >= 25
    if grid_n >= 25:
        ar = quiet + grid_n - 9
        ac = quiet + grid_n - 9
        grid[ar : ar + 5, ac : ac + 5] = 15
        grid[ar + 1 : ar + 4, ac + 1 : ac + 4] = 245
        grid[ar + 2, ac + 2] = 15

    # Vùng bit dữ liệu ngẫu nhiên
    for r in range(grid_n):
        for c in range(grid_n):
            in_tl = r < 8 and c < 8
            in_tr = r < 8 and c >= grid_n - 8
            in_bl = r >= grid_n - 8 and c < 8
            on_timing = r == 6 or c == 6
            in_align = grid_n >= 25 and (grid_n - 9 <= r < grid_n - 4) and (grid_n - 9 <= c < grid_n - 4)
            if in_tl or in_tr or in_bl or on_timing or in_align:
                continue
            if rng.random() > 0.48:
                grid[quiet + r, quiet + c] = 15

    # Xoay ngẫu nhiên bội số 90 độ mô phỏng QR xoay hướng
    k_rot = int(rng.integers(0, 4))
    grid = np.rot90(grid, k=k_rot)

    patch = cv2.resize(grid, (size, size), interpolation=cv2.INTER_NEAREST)
    return _apply_random_imaging_effects(patch, rng, max_shift=0.05)


def _generate_single_negative_patch(rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """
    Sinh các mẫu âm khó (Hard Negatives): bàn cờ, sọc mã vạch, lưới cửa sổ,
    khung vuông lồng nhau đơn lẻ, văn bản giả lập và kết cấu nhiễu.
    """
    kind = int(rng.integers(0, 6))
    canvas = np.full((size, size), int(rng.integers(180, 245)), dtype=np.uint8)

    if kind == 0:
        # Bàn cờ vua / họa tiết caro (dễ gây nhầm với mật độ cạnh cao của QR)
        step = int(rng.integers(6, 18))
        for y in range(0, size, step):
            for x in range(0, size, step):
                if ((y // step) + (x // step)) % 2 == 0:
                    canvas[y : y + step, x : x + step] = int(rng.integers(10, 60))
    elif kind == 1:
        # Sọc song song / mã vạch 1D
        vertical = bool(rng.random() > 0.5)
        pos = 4
        while pos < size - 4:
            thickness = int(rng.integers(2, 9))
            if rng.random() > 0.45:
                if vertical:
                    canvas[:, pos : pos + thickness] = int(rng.integers(10, 50))
                else:
                    canvas[pos : pos + thickness, :] = int(rng.integers(10, 50))
            pos += thickness + int(rng.integers(2, 8))
    elif kind == 2:
        # Lưới ô vuông / khung cửa sổ
        step = int(rng.integers(14, 30))
        color = int(rng.integers(15, 70))
        thick = int(rng.integers(2, 5))
        for y in range(0, size, step):
            cv2.line(canvas, (0, y), (size - 1, y), color, thick)
        for x in range(0, size, step):
            cv2.line(canvas, (x, 0), (x, size - 1), color, thick)
    elif kind == 3:
        # Hình tròn hoặc hình vuông đồng tâm đơn lẻ (logo / biểu tượng)
        center = (size // 2, size // 2)
        for radius in range(size // 2 - 6, 8, -int(rng.integers(10, 18))):
            color = int(rng.integers(15, 65))
            if rng.random() > 0.5:
                cv2.circle(canvas, center, radius, color, int(rng.integers(2, 5)))
            else:
                cv2.rectangle(
                    canvas,
                    (center[0] - radius, center[1] - radius),
                    (center[0] + radius, center[1] + radius),
                    color,
                    int(rng.integers(2, 5)),
                )
    elif kind == 4:
        # Dòng chữ giả lập (các đoạn gạch ngang đứt quãng)
        y = 12
        while y < size - 10:
            x = 8
            while x < size - 16:
                seg_w = int(rng.integers(8, 28))
                cv2.rectangle(
                    canvas,
                    (x, y),
                    (min(size - 6, x + seg_w), y + int(rng.integers(4, 8))),
                    int(rng.integers(10, 70)),
                    -1,
                )
                x += seg_w + int(rng.integers(5, 14))
            y += int(rng.integers(12, 20))
    else:
        # Vùng kết cấu nhiễu ngẫu nhiên / nền tự nhiên có gradient
        low_res = rng.integers(20, 235, size=(16, 16), dtype=np.uint8)
        canvas = cv2.resize(low_res, (size, size), interpolation=cv2.INTER_CUBIC)
        for _ in range(int(rng.integers(3, 10))):
            x0, y0 = int(rng.integers(0, size - 10)), int(rng.integers(0, size - 10))
            x1, y1 = int(rng.integers(x0 + 5, size)), int(rng.integers(y0 + 5, size))
            cv2.rectangle(canvas, (x0, y0), (x1, y1), int(rng.integers(0, 255)), int(rng.integers(1, 3)))

    return _apply_random_imaging_effects(canvas, rng, max_shift=0.06)


def generate_synthetic_patch_dataset(
    n_positive: int = 240,
    n_negative: int = 240,
    patch_size: int = 128,
    seed: int = 42,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """
    Sinh tập dữ liệu cân bằng gồm các mảnh ảnh QR (nhãn 1) và mẫu âm khó (nhãn 0)
    kèm mã nhóm (groups) để phục vụ huấn luyện ban đầu và kiểm thử chéo.
    """
    rng = np.random.default_rng(seed)
    patches: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[str] = []

    for i in range(n_positive):
        patches.append(_generate_single_qr_patch(rng, size=patch_size))
        labels.append(1)
        groups.append(f"pos_grp_{i // 3}")

    for i in range(n_negative):
        patches.append(_generate_single_negative_patch(rng, size=patch_size))
        labels.append(0)
        groups.append(f"neg_grp_{i // 3}")

    return patches, np.asarray(labels, dtype=np.int32), np.asarray(groups)


def load_or_train_default_model(
    model_path: str | Path | None = None,
    save_if_trained: bool = True,
) -> dict[str, Any]:
    """
    Tải mô hình mặc định từ đĩa; nếu chưa tồn tại thì tự huấn luyện bộ phân loại
    cơ sở (HOG + Uniform LBP + Linear SVM) để đảm bảo hệ thống chạy ngay không lỗi.
    """
    global _CACHED_DEFAULT_BUNDLE

    project_root = Path(__file__).resolve().parent.parent
    resolved_path = Path(model_path) if model_path is not None else (project_root / DEFAULT_MODEL_RELATIVE_PATH)

    if model_path is None and _CACHED_DEFAULT_BUNDLE is not None:
        return _CACHED_DEFAULT_BUNDLE

    if resolved_path.exists():
        bundle = load_model_bundle(resolved_path)
    else:
        data_dir = project_root / "data" / "patches"
        if (data_dir / "qr").exists() and (data_dir / "non_qr").exists():
            patches, labels, _ = load_patch_dataset_from_dir(data_dir)
            if len(patches) < 20 or len(np.unique(labels)) < 2:
                patches, labels, _ = generate_synthetic_patch_dataset(180, 180, seed=42)
        else:
            patches, labels, _ = generate_synthetic_patch_dataset(180, 180, seed=42)

        cfg = ClassifierConfig(
            feature_mode="hog_lbp",
            lbp_method="uniform",
            model_type="linear_svm",
            use_pca=False,
        )
        bundle = train_qr_classifier(patches, labels, config=cfg)
        if save_if_trained:
            save_model_bundle(bundle, resolved_path)

    if model_path is None:
        _CACHED_DEFAULT_BUNDLE = bundle
    return bundle


def verify_qr_patch(
    patch: np.ndarray,
    model_bundle: dict[str, Any] | None = None,
    threshold: float = 0.5,
) -> tuple[bool, float]:
    """
    Hàm giao tiếp chuẩn xác thực một mảnh ảnh ứng viên đã nắn phẳng có phải mã QR hay không.

    Args:
        patch: Mảnh ảnh BGR hoặc mức xám cắt ra từ bước phát hiện.
        model_bundle: Gói mô hình đã huấn luyện (tự tải/huấn luyện mặc định nếu truyền None).
        threshold: Ngưỡng xác suất để kết luận là mã QR (mặc định 0.5).

    Returns:
        Tuple (is_qr, score):
            - is_qr: True nếu mảnh ảnh được xác thực là mã QR.
            - score: Độ tin cậy (xác suất thuộc lớp QR nằm trong [0.0, 1.0]).
    """
    if patch is None or patch.size == 0:
        return False, 0.0

    bundle = model_bundle if model_bundle is not None else load_or_train_default_model()
    cfg = ClassifierConfig(**bundle["config"])
    feat = extract_feature_vector(patch, cfg).reshape(1, -1)

    pipeline: Pipeline = bundle["pipeline"]
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(feat)[0]
        score = float(probs[1])
    else:
        pred = int(pipeline.predict(feat)[0])
        score = float(pred)

    return bool(score >= threshold), score


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    model_file = project_root / DEFAULT_MODEL_RELATIVE_PATH
    print("Đang huấn luyện và lưu mô hình phân loại QR mặc định (HOG + Uniform LBP + Linear SVM)...")
    patches_train, labels_train, _ = generate_synthetic_patch_dataset(220, 220, seed=42)
    cfg_default = ClassifierConfig(
        feature_mode="hog_lbp",
        lbp_method="uniform",
        model_type="linear_svm",
    )
    bundle_trained = train_qr_classifier(patches_train, labels_train, config=cfg_default)
    saved_path = save_model_bundle(bundle_trained, model_file)
    print(f"Đã lưu mô hình tại: {saved_path} (số chiều đặc trưng: {bundle_trained['feature_dim']})")

    # Kiểm thử nhanh trên 2 mẫu mới độc lập (1 QR, 1 nhiễu)
    rng_test = np.random.default_rng(999)
    sample_qr = _generate_single_qr_patch(rng_test)
    sample_neg = _generate_single_negative_patch(rng_test)

    is_qr_pos, score_pos = verify_qr_patch(sample_qr, bundle_trained)
    is_qr_neg, score_neg = verify_qr_patch(sample_neg, bundle_trained)
    print(f"Mẫu QR thật     -> is_qr={is_qr_pos}, score={score_pos:.4f}")
    print(f"Mẫu nền nhiễu   -> is_qr={is_qr_neg}, score={score_neg:.4f}")

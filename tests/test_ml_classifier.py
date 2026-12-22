"""
Kiểm thử tự động cho module trích xuất đặc trưng, huấn luyện và đánh giá (src/ml_classifier.py & src/evaluate.py).
Chạy từ thư mục gốc dự án:
    python tests/test_ml_classifier.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml_classifier import (
    ClassifierConfig,
    _generate_single_negative_patch,
    _generate_single_qr_patch,
    chi_square_distance,
    extract_feature_vector,
    extract_hog_features,
    extract_lbp_features,
    generate_synthetic_patch_dataset,
    load_model_bundle,
    prepare_patch,
    save_model_bundle,
    train_qr_classifier,
    verify_qr_patch,
)
from src.evaluate import group_stratified_split, evaluate_single_experiment


def run_tests() -> None:
    rng = np.random.default_rng(123)

    # 1. Kiểm thử kích thước vector đặc trưng HOG & Uniform LBP
    sample_qr = _generate_single_qr_patch(rng, size=128)
    gray64 = prepare_patch(sample_qr, patch_size=64)
    assert gray64.shape == (64, 64), f"Kích thước sau chuẩn hóa không đúng: {gray64.shape}"

    cfg_default = ClassifierConfig(feature_mode="hog_lbp", lbp_method="uniform", lbp_grid=(4, 4))
    hog_vec = extract_hog_features(gray64, cfg_default)
    lbp_vec = extract_lbp_features(gray64, cfg_default)
    comb_vec = extract_feature_vector(sample_qr, cfg_default)

    assert hog_vec.shape == (1764,), f"Kỳ vọng HOG 1764 chiều trên ảnh 64x64, thực tế: {hog_vec.shape}"
    assert lbp_vec.shape == (160,), f"Kỳ vọng Uniform LBP (4x4x10) = 160 chiều, thực tế: {lbp_vec.shape}"
    assert comb_vec.shape == (1924,), f"Kỳ vọng vector ghép 1924 chiều, thực tế: {comb_vec.shape}"

    # 2. Kiểm thử độ đo Chi-Square (tính đối xứng và bằng 0 với chính nó)
    u = np.array([0.2, 0.5, 0.3], dtype=np.float32)
    v = np.array([0.1, 0.6, 0.3], dtype=np.float32)
    assert abs(chi_square_distance(u, u)) < 1e-8
    assert abs(chi_square_distance(u, v) - chi_square_distance(v, u)) < 1e-8

    # 3. Kiểm thử huấn luyện, lưu/tải mô hình và hàm giao tiếp verify_qr_patch
    patches, labels, groups = generate_synthetic_patch_dataset(60, 60, patch_size=96, seed=7)
    train_idx, test_idx = group_stratified_split(labels, groups, test_ratio=0.25, random_state=7)

    # Kiểm tra chống rò rỉ dữ liệu theo nhóm (Data Leakage check)
    overlap_groups = set(groups[train_idx]).intersection(set(groups[test_idx]))
    assert len(overlap_groups) == 0, f"Phát hiện rò rỉ nhóm giữa Train và Test: {overlap_groups}"

    bundle = train_qr_classifier(
        [patches[i] for i in train_idx],
        labels[train_idx],
        config=cfg_default,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        model_path = Path(tmp_dir) / "test_model.joblib"
        save_model_bundle(bundle, model_path)
        reloaded = load_model_bundle(model_path)

    is_qr_pos, score_pos = verify_qr_patch(_generate_single_qr_patch(rng), reloaded)
    is_qr_neg, score_neg = verify_qr_patch(_generate_single_negative_patch(rng), reloaded)
    assert 0.0 <= score_pos <= 1.0 and 0.0 <= score_neg <= 1.0
    assert is_qr_pos is True, f"Kỳ vọng nhận đúng mẫu QR thật (score={score_pos:.3f})"

    # 4. Kiểm thử đánh giá 2 đại diện mô hình (Linear SVM và K-NN Chi-Square trên LBP)
    res_svm = evaluate_single_experiment(
        "Linear SVM", cfg_default, patches, labels, train_idx, test_idx, groups, cv_folds=3
    )
    cfg_knn_chi = ClassifierConfig(feature_mode="lbp", lbp_method="uniform", model_type="knn_chisquare")
    res_knn = evaluate_single_experiment(
        "KNN Chi-Square", cfg_knn_chi, patches, labels, train_idx, test_idx, groups, cv_folds=3
    )

    assert res_svm["f1_score"] >= 0.85, f"F1-Score của Linear SVM quá thấp: {res_svm['f1_score']:.3f}"
    assert res_knn["accuracy"] >= 0.70, f"Accuracy của K-NN Chi-Square quá thấp: {res_knn['accuracy']:.3f}"

    # 5. Kiểm thử đầu vào rỗng không gây crash
    empty_flag, empty_score = verify_qr_patch(np.array([], dtype=np.uint8), reloaded)
    assert empty_flag is False and empty_score == 0.0

    print("[PASS] Tất cả bài kiểm thử cho nhánh ml_classifier đều đạt yêu cầu!")
    print(f" - Vector đặc trưng kết hợp: {comb_vec.shape[0]} chiều (HOG=1764, Uniform LBP=160)")
    print(f" - Linear SVM (HOG+LBP) -> F1={res_svm['f1_score']:.3f}, Acc={res_svm['accuracy']:.3f}")
    print(f" - K-NN Chi-Square (LBP) -> F1={res_knn['f1_score']:.3f}, Acc={res_knn['accuracy']:.3f}")
    print(f" - Dự đoán mẫu QR: {is_qr_pos} ({score_pos:.3f}) | Mẫu nhiễu: {is_qr_neg} ({score_neg:.3f})")


if __name__ == "__main__":
    run_tests()

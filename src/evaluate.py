"""
Module đánh giá và so sánh các mô hình Học máy cho bài toán xác thực mã QR.

Nội dung thực nghiệm:
1. Phân chia dữ liệu theo nhóm (Group-aware Stratified Split) tránh rò rỉ dữ liệu (Data Leakage)
   theo tỷ lệ Train / Validation / Test.
2. So sánh các tổ hợp đặc trưng (HOG, Uniform LBP, HOG+LBP) và các mô hình phân loại cổ điển
   (Linear SVM, RBF SVM, Random Forest, Logistic Regression, K-NN Euclid, K-NN Chi-Square).
3. Tính các thước đo chuẩn: Accuracy, Precision, Recall, F1-Score, ROC-AUC, thời gian suy luận
   và xuất biểu đồ báo cáo (Confusion Matrix + Biểu đồ so sánh mô hình).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ml_classifier import (
    ClassifierConfig,
    DEFAULT_MODEL_RELATIVE_PATH,
    build_classifier_pipeline,
    extract_feature_matrix,
    generate_synthetic_patch_dataset,
    load_patch_dataset_from_dir,
    save_model_bundle,
)


def group_stratified_split(
    labels: np.ndarray,
    groups: np.ndarray | None = None,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Chia tập Train / Test giữ cân bằng tỷ lệ lớp và không tách cùng một nhóm ảnh
    vào cả hai tập (tránh Data Leakage khi các frame trích từ cùng một video/nguồn).
    """
    n_splits = max(2, int(round(1.0 / test_ratio)))
    indices = np.arange(len(labels))

    if groups is not None and len(np.unique(groups)) >= n_splits:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        train_idx, test_idx = next(splitter.split(indices, labels, groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        train_idx, test_idx = next(splitter.split(indices, labels))
    return train_idx, test_idx


def evaluate_single_experiment(
    name: str,
    config: ClassifierConfig,
    patches: list[np.ndarray],
    labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    groups: np.ndarray | None = None,
    cv_folds: int = 5,
) -> dict[str, Any]:
    """Huấn luyện, thẩm định chéo K-Fold trên tập Train và chấm điểm trên tập Test độc lập."""
    X_all = extract_feature_matrix(patches, config)
    X_train, y_train = X_all[train_idx], labels[train_idx]
    X_test, y_test = X_all[test_idx], labels[test_idx]

    # Thẩm định chéo trên tập Train
    cv_scores: list[float] = []
    if groups is not None and len(np.unique(groups[train_idx])) >= cv_folds:
        cv = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=config.random_state)
        splits = cv.split(X_train, y_train, groups[train_idx])
    else:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.random_state)
        splits = cv.split(X_train, y_train)

    for tr_i, val_i in splits:
        pipe_cv = build_classifier_pipeline(config)
        pipe_cv.fit(X_train[tr_i], y_train[tr_i])
        pred_val = pipe_cv.predict(X_train[val_i])
        cv_scores.append(float(f1_score(y_train[val_i], pred_val, zero_division=0)))

    # Huấn luyện chính thức trên toàn bộ tập Train và đo hiệu năng trên tập Test
    pipeline = build_classifier_pipeline(config)
    t_fit_start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time_ms = (time.perf_counter() - t_fit_start) * 1000.0

    t_pred_start = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred.astype(np.float32)
    infer_ms_per_patch = ((time.perf_counter() - t_pred_start) * 1000.0) / max(1, len(X_test))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    return {
        "name": name,
        "config": asdict(config),
        "feature_dim": int(X_all.shape[1]),
        "cv_f1_mean": float(np.mean(cv_scores)),
        "cv_f1_std": float(np.std(cv_scores)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "train_time_ms": float(train_time_ms),
        "infer_ms_per_patch": float(infer_ms_per_patch),
        "confusion_matrix": cm.tolist(),
        "pipeline": pipeline,
    }


def run_benchmark(
    data_dir: str | Path | None = None,
    save_best_model: bool = True,
    save_report_dir: str | Path | None = None,
    show_plot: bool = False,
) -> list[dict[str, Any]]:
    """
    Chạy thực nghiệm so sánh nhiều mô hình phân loại và đặc trưng,
    tự động lưu mô hình tốt nhất cùng biểu đồ báo cáo.
    """
    dataset_source = "synthetic"
    if data_dir is not None and (Path(data_dir) / "qr").exists() and (Path(data_dir) / "non_qr").exists():
        patches, labels, groups = load_patch_dataset_from_dir(data_dir)
        if len(patches) >= 40 and len(np.unique(labels)) == 2:
            dataset_source = str(data_dir)
        else:
            patches, labels, groups = generate_synthetic_patch_dataset(240, 240, seed=42)
    else:
        patches, labels, groups = generate_synthetic_patch_dataset(240, 240, seed=42)

    train_idx, test_idx = group_stratified_split(labels, groups, test_ratio=0.2, random_state=42)

    experiments: list[tuple[str, ClassifierConfig]] = [
        (
            "HOG + LBP | Linear SVM",
            ClassifierConfig(feature_mode="hog_lbp", lbp_method="uniform", model_type="linear_svm"),
        ),
        (
            "HOG + LBP + PCA | RBF SVM",
            ClassifierConfig(feature_mode="hog_lbp", lbp_method="uniform", model_type="rbf_svm", use_pca=True),
        ),
        (
            "HOG + LBP | Random Forest",
            ClassifierConfig(feature_mode="hog_lbp", lbp_method="uniform", model_type="random_forest"),
        ),
        (
            "HOG | K-NN (Euclid)",
            ClassifierConfig(feature_mode="hog", model_type="knn_euclid", knn_neighbors=5),
        ),
        (
            "LBP | K-NN (Chi-Square)",
            ClassifierConfig(feature_mode="lbp", lbp_method="uniform", model_type="knn_chisquare", knn_neighbors=5),
        ),
        (
            "HOG + LBP | Logistic Reg",
            ClassifierConfig(feature_mode="hog_lbp", lbp_method="uniform", model_type="logistic_regression"),
        ),
    ]

    results: list[dict[str, Any]] = []
    for exp_name, cfg in experiments:
        res = evaluate_single_experiment(
            name=exp_name,
            config=cfg,
            patches=patches,
            labels=labels,
            train_idx=train_idx,
            test_idx=test_idx,
            groups=groups,
            cv_folds=5,
        )
        results.append(res)

    # Sắp xếp ưu tiên F1-Score Test cao nhất, sau đó tới CV F1 và tốc độ suy luận
    results.sort(key=lambda r: (r["f1_score"], r["cv_f1_mean"], -r["infer_ms_per_patch"]), reverse=True)
    best = results[0]

    print(f"\n=== KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH PHÂN LOẠI QR (Nguồn dữ liệu: {dataset_source}) ===")
    print(f"Tổng số mẫu: {len(patches)} (Train: {len(train_idx)} | Test: {len(test_idx)})")
    header = f"{'Mô hình':<28} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'CV-F1':>6} | {'ms/patch':>8}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<28} | "
            f"{r['accuracy']:>6.3f} | "
            f"{r['precision']:>6.3f} | "
            f"{r['recall']:>6.3f} | "
            f"{r['f1_score']:>6.3f} | "
            f"{r['cv_f1_mean']:>6.3f} | "
            f"{r['infer_ms_per_patch']:>8.3f}"
        )
    print("-" * len(header))
    print(f"Mô hình tốt nhất: {best['name']} (F1 = {best['f1_score']:.4f}, AUC = {best['roc_auc']:.4f})")

    if save_best_model:
        # Huấn luyện lại mô hình tốt nhất trên toàn bộ tập mẫu để dùng cho suy luận thực tế
        best_cfg = ClassifierConfig(**best["config"])
        X_full = extract_feature_matrix(patches, best_cfg)
        final_pipeline = build_classifier_pipeline(best_cfg)
        final_pipeline.fit(X_full, labels)
        bundle = {
            "pipeline": final_pipeline,
            "config": best["config"],
            "feature_dim": best["feature_dim"],
            "classes": [0, 1],
            "benchmark_metrics": {
                k: best[k]
                for k in ["name", "accuracy", "precision", "recall", "f1_score", "roc_auc", "cv_f1_mean"]
            },
        }
        saved_model = save_model_bundle(bundle, PROJECT_ROOT / DEFAULT_MODEL_RELATIVE_PATH)
        print(f"Đã lưu mô hình tốt nhất tại: {saved_model}")

    out_dir = Path(save_report_dir) if save_report_dir is not None else (PROJECT_ROOT / "results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Xuất tệp JSON lưu bảng số liệu phục vụ giao diện demo và báo cáo
    json_payload = [
        {k: v for k, v in r.items() if k != "pipeline"}
        for r in results
    ]
    metrics_path = out_dir / "ml_metrics.json"
    metrics_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Đã lưu bảng chỉ số tại: {metrics_path}")

    plot_evaluation_report(results, save_path=out_dir / "ml_evaluation_report.png", show=show_plot)
    return results


def plot_evaluation_report(
    results: list[dict[str, Any]],
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    """Vẽ song song biểu đồ so sánh F1-Score giữa các mô hình và Confusion Matrix của mô hình tốt nhất."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    names = [r["name"] for r in results][::-1]
    f1s = [r["f1_score"] for r in results][::-1]
    accs = [r["accuracy"] for r in results][::-1]

    y_pos = np.arange(len(names))
    bar_h = 0.36
    ax1.barh(y_pos + bar_h / 2, f1s, height=bar_h, label="F1-Score", color="#2563eb")
    ax1.barh(y_pos - bar_h / 2, accs, height=bar_h, label="Accuracy", color="#60a5fa")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9)
    ax1.set_xlim(0.0, 1.08)
    ax1.set_xlabel("Điểm số (0.0 - 1.0)")
    ax1.set_title("So sánh hiệu năng các mô hình phân loại QR")
    ax1.legend(loc="lower right")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    for idx, val in enumerate(f1s):
        ax1.text(min(1.03, val + 0.01), y_pos[idx] + bar_h / 2, f"{val:.3f}", va="center", fontsize=8)

    # Confusion Matrix của mô hình đứng đầu
    best = results[0]
    cm = np.asarray(best["confusion_matrix"], dtype=np.int32)
    im = ax2.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    class_labels = ["Non-QR (0)", "QR (1)"]
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(class_labels)
    ax2.set_yticklabels(class_labels)
    ax2.set_xlabel("Nhãn dự đoán (Predicted)")
    ax2.set_ylabel("Nhãn thực tế (Actual)")
    ax2.set_title(f"Confusion Matrix - {best['name']}")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax2.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=13, fontweight="bold")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Đã lưu biểu đồ đánh giá tại: {out}")

    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    data_patches_dir = PROJECT_ROOT / "data" / "patches"
    run_benchmark(
        data_dir=data_patches_dir,
        save_best_model=True,
        save_report_dir=PROJECT_ROOT / "results",
        show_plot=True,
    )

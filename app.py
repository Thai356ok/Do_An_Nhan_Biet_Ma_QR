"""
Giao diện ứng dụng nhận biết mã QR chạy cục bộ bằng Streamlit.

Khởi chạy từ thư mục gốc dự án (sau khi kích hoạt môi trường ảo):
    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decoder import HAS_PYZBAR, decode_baseline_opencv
from src.pipeline import (
    PipelineConfig,
    QRRecognitionPipeline,
    build_benchmark_scenarios,
    load_pipeline_config,
    run_scenario_benchmark,
)
from src.video_processor import load_path_config, load_video_configs, process_video


st.set_page_config(
    page_title="Hệ thống Nhận biết Mã QR - Thị giác Máy tính",
    page_icon="🔍",
    layout="wide",
)


def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Chuyển đổi ảnh BGR sang RGB để hiển thị đúng màu trên Streamlit."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _decode_uploaded_bytes(file_bytes: bytes) -> np.ndarray | None:
    """Giải mã mảng byte ảnh tải lên từ giao diện web thành ma trận BGR."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _read_image_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


@st.cache_resource
def get_pipeline() -> QRRecognitionPipeline:
    """Khởi tạo và lưu đệm pipeline (bao gồm mô hình ML) giữa các lần tương tác giao diện."""
    return QRRecognitionPipeline(config=load_pipeline_config())


def build_sidebar_config(pipeline: QRRecognitionPipeline) -> PipelineConfig:
    """Tạo thanh cấu hình bên trái, lấy giá trị khởi tạo mặc định từ config/config.json."""
    st.sidebar.title("Cấu hình Pipeline")
    default_cfg = load_pipeline_config()

    with st.sidebar.expander("Trạng thái các module", expanded=False):
        for mod_name, loaded in pipeline.loaded_modules.items():
            icon = "✅" if loaded else "⚠️ (dự phòng)"
            st.write(f"- `{mod_name}`: {icon}")
        st.write(f"- `pyzbar`: {'✅' if HAS_PYZBAR else 'ℹ️ dùng OpenCV'}")

    st.sidebar.subheader("1. Tiền xử lý ảnh")
    enhance_opts = ["clahe", "global_hist", "gamma", "stretch", "none"]
    enhance_idx = enhance_opts.index(default_cfg.enhance_method) if default_cfg.enhance_method in enhance_opts else 0
    enhance_method = st.sidebar.selectbox(
        "Cân bằng sáng / tương phản",
        options=enhance_opts,
        index=enhance_idx,
    )
    clahe_clip = st.sidebar.slider("CLAHE Clip Limit", 1.0, 5.0, float(default_cfg.clahe_clip_limit), 0.5)
    gamma_val = st.sidebar.slider("Hệ số Gamma", 0.5, 3.0, float(default_cfg.gamma), 0.1)

    denoise_opts = ["median_gaussian", "median", "gaussian", "bilateral", "none"]
    denoise_idx = denoise_opts.index(default_cfg.denoise_method) if default_cfg.denoise_method in denoise_opts else 0
    denoise_method = st.sidebar.selectbox(
        "Bộ lọc khử nhiễu",
        options=denoise_opts,
        index=denoise_idx,
    )
    k_opts = [3, 5, 7]
    median_default = default_cfg.median_ksize if default_cfg.median_ksize in k_opts else 3
    gaussian_default = default_cfg.gaussian_ksize if default_cfg.gaussian_ksize in k_opts else 5
    median_k = st.sidebar.select_slider("Kích thước lọc Median", options=k_opts, value=median_default)
    gaussian_k = st.sidebar.select_slider("Kích thước lọc Gaussian", options=k_opts, value=gaussian_default)

    thresh_opts = ["adaptive", "otsu", "otsu_manual"]
    thresh_idx = thresh_opts.index(default_cfg.threshold_method) if default_cfg.threshold_method in thresh_opts else 0
    threshold_method = st.sidebar.selectbox(
        "Phương pháp nhị phân hóa",
        options=thresh_opts,
        index=thresh_idx,
    )
    adaptive_block = st.sidebar.slider("Adaptive Block Size", 11, 61, int(default_cfg.adaptive_block_size), 2)
    adaptive_c = st.sidebar.slider("Adaptive C", 0, 15, int(default_cfg.adaptive_c), 1)
    use_morph = st.sidebar.checkbox("Hậu xử lý hình thái học (Open/Close)", value=bool(default_cfg.use_morphology))

    st.sidebar.subheader("2. Phát hiện & Nắn phẳng")
    canny_sigma = st.sidebar.slider("Canny Sigma (ngưỡng tự động)", 0.10, 0.60, float(default_cfg.canny_sigma), 0.01)
    enable_fallback = st.sidebar.checkbox("Bật dự phòng Canny + Harris", value=bool(default_cfg.enable_fallback_quad))
    multi_bin = st.sidebar.checkbox("Tìm cụm định vị trên nhiều ảnh nhị phân", value=bool(default_cfg.multi_binarize))
    patch_opts = [192, 256, 320]
    patch_default = default_cfg.output_patch_size if default_cfg.output_patch_size in patch_opts else 256
    patch_size = st.sidebar.select_slider("Kích thước ảnh QR sau nắn", options=patch_opts, value=patch_default)

    st.sidebar.subheader("3. Xác thực Học máy (ML)")
    use_ml = st.sidebar.checkbox("Bật bộ lọc xác thực HOG/LBP + ML", value=bool(default_cfg.use_ml_filter))
    ml_thresh = st.sidebar.slider("Ngưỡng xác suất QR", 0.10, 0.95, float(default_cfg.ml_threshold), 0.05)

    decode_verify = st.sidebar.checkbox(
        "Nhận ứng viên bị bộ phân loại loại nếu giải mã được", value=bool(default_cfg.decode_verify)
    )

    return PipelineConfig(
        max_width=default_cfg.max_width,
        detector_params=default_cfg.detector_params,
        multi_binarize=multi_bin,
        decode_verify=decode_verify,
        enhance_method=enhance_method,
        clahe_clip_limit=clahe_clip,
        gamma=gamma_val,
        denoise_method=denoise_method,
        median_ksize=median_k,
        gaussian_ksize=gaussian_k,
        threshold_method=threshold_method,
        adaptive_block_size=adaptive_block,
        adaptive_c=adaptive_c,
        use_morphology=use_morph,
        canny_sigma=canny_sigma,
        output_patch_size=patch_size,
        enable_fallback_quad=enable_fallback,
        use_ml_filter=use_ml,
        ml_threshold=ml_thresh,
    )


def render_static_inspector_tab(pipeline: QRRecognitionPipeline, cfg: PipelineConfig) -> None:
    """Tab 1: Phân tích chi tiết từng bước trên ảnh tĩnh."""
    st.header("Phân tích ảnh tĩnh theo từng công đoạn (Pipeline Inspector)")

    source_mode = st.radio(
        "Chọn nguồn ảnh đầu vào",
        options=["Tải ảnh từ máy tính", "Ảnh mẫu trong dự án", "Sinh ảnh kiểm thử có biến dạng"],
        horizontal=True,
    )

    input_image: np.ndarray | None = None

    if source_mode == "Tải ảnh từ máy tính":
        uploaded = st.file_uploader("Chọn tệp ảnh chứa mã QR (JPG, PNG, JPEG)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            input_image = _decode_uploaded_bytes(uploaded.read())

    elif source_mode == "Ảnh mẫu trong dự án":
        sample_dir = PROJECT_ROOT / "data" / "sample_images"
        sample_files = (
            sorted(
                list(sample_dir.glob("*.jpg"))
                + list(sample_dir.glob("*.jpeg"))
                + list(sample_dir.glob("*.png"))
            )
            if sample_dir.exists()
            else []
        )
        if not sample_files:
            st.info("Thư mục `data/sample_images/` chưa có ảnh. Bạn hãy thêm ảnh vào thư mục này hoặc chọn nguồn khác.")
        else:
            selected_name = st.selectbox("Chọn tệp ảnh mẫu", options=[f.name for f in sample_files])
            chosen_path = sample_dir / selected_name
            input_image = _read_image_unicode(chosen_path)

    else:
        col_p1, col_p2 = st.columns([2, 2])
        with col_p1:
            custom_payload = st.text_input("Nội dung nhúng vào mã QR", value="https://hcmus.edu.vn/cv-qr-demo")
        scenarios = build_benchmark_scenarios(payload=custom_payload.strip() or "CV-QR-DEMO")
        with col_p2:
            scenario_label = st.selectbox("Chọn điều kiện ảnh giả lập", options=[s["scenario"] for s in scenarios])
        chosen = next(s for s in scenarios if s["scenario"] == scenario_label)
        input_image = chosen["image"]

    if input_image is None:
        return

    results, artifacts = pipeline.process(input_image, config=cfg)
    baseline_res = decode_baseline_opencv(artifacts["resized"])
    timings = artifacts["timings_ms"]

    # Hàng chỉ số tổng quan
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Cụm định vị tìm được", len(artifacts["finder_patterns"]))
    m2.metric("Ứng viên đề xuất", len(artifacts["all_candidates"]))
    m3.metric("Đạt bộ lọc ML", len(results))
    m4.metric("Giải mã thành công", sum(1 for r in results if r["decoded"]))
    m5.metric("Tổng thời gian", f"{timings['total']:.1f} ms")

    # Kết quả đầu ra chính & so sánh Baseline
    st.subheader("Kết quả nhận diện & Giải mã")
    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.image(
            _bgr_to_rgb(artifacts["final_annotated"]),
            caption=f"Kết quả đầu ra (phương pháp phát hiện: {artifacts['method_used']})",
            use_container_width=True,
        )
    with c_right:
        st.markdown("**Danh sách mã QR đọc được (Pipeline đề xuất):**")
        if not results:
            st.warning("Chưa phát hiện hoặc chưa có vùng ứng viên nào vượt qua ngưỡng xác thực.")
        else:
            for idx, item in enumerate(results, start=1):
                status = "Thành công" if item["decoded"] else "Chưa giải mã được"
                st.markdown(
                    f"**QR #{idx}** — Xác suất ML: `{item['score']:.3f}` | Trạng thái: **{status}**"
                )
                if item["text"]:
                    st.code(item["text"], language=None)
                    st.caption(f"Bộ giải mã: `{item['backend']}` (biến thể: `{item['variant']}`)")

        st.divider()
        base_texts = [b["text"] for b in baseline_res if b["text"]]
        st.markdown("**Đối chiếu nhanh với `cv2.QRCodeDetector` mặc định (ảnh gốc):**")
        if base_texts:
            for t in base_texts:
                st.success(f"Baseline đọc được: `{t}`")
        else:
            st.error("Baseline không đọc được mã QR trên ảnh gốc này.")

        st.caption(
            f"Chi tiết thời gian: Tiền xử lý `{timings['preprocessing']} ms` | "
            f"Phát hiện `{timings['detection']} ms` | ML `{timings['ml_classification']} ms` | "
            f"Giải mã `{timings['decoding']} ms`"
        )

    # Hiển thị từng bước trung gian của pipeline
    st.subheader("Trực quan hóa các bước xử lý trung gian")
    row1 = st.columns(4)
    row1[0].image(_bgr_to_rgb(artifacts["resized"]), caption="1. Ảnh đầu vào", use_container_width=True)
    row1[1].image(artifacts["enhanced"], caption=f"2. Cân bằng sáng ({cfg.enhance_method})", use_container_width=True)
    row1[2].image(artifacts["denoised"], caption=f"3. Khử nhiễu ({cfg.denoise_method})", use_container_width=True)
    row1[3].image(artifacts["binary"], caption=f"4. Nhị phân hóa ({cfg.threshold_method})", use_container_width=True)

    row2 = st.columns(3)
    row2[0].image(artifacts["edges"], caption="5. Biên Canny tự động", use_container_width=True)
    row2[1].image(artifacts["harris_mask"], caption="6. Bản đồ góc Harris", use_container_width=True)
    row2[2].image(
        _bgr_to_rgb(artifacts["detector_annotated"]),
        caption="7. Cụm định vị & Khung ứng viên",
        use_container_width=True,
    )

    # Hiển thị các mảnh ảnh đã nắn thẳng sau bước Perspective Transform
    all_cands = artifacts["all_candidates"]
    if all_cands:
        st.subheader("Các mảnh ảnh ứng viên sau nắn phẳng phối cảnh (Perspective Warp)")
        cols = st.columns(min(4, len(all_cands)))
        for idx, cand in enumerate(all_cands):
            col = cols[idx % len(cols)]
            badge = "Đạt ML" if cand["passed_filter"] else "Loại bởi ML"
            col.image(
                _bgr_to_rgb(cand["patch"]),
                caption=f"Ứng viên #{idx + 1} | {badge} ({cand['score']:.3f})",
                use_container_width=True,
            )


def render_webcam_tab(pipeline: QRRecognitionPipeline, cfg: PipelineConfig) -> None:
    """Tab 2: Quét mã QR thời gian thực bằng webcam hoặc chụp nhanh từ camera."""
    st.header("Quét mã QR Thời gian thực (Webcam)")

    if "qr_history" not in st.session_state:
        st.session_state["qr_history"] = []

    cam_mode = st.radio(
        "Chế độ camera",
        options=["Luồng Webcam trực tiếp (OpenCV)", "Chụp nhanh từ Camera trình duyệt"],
        horizontal=True,
    )

    if cam_mode == "Chụp nhanh từ Camera trình duyệt":
        snap = st.camera_input("Đưa mã QR vào khung hình và bấm chụp")
        if snap is not None:
            frame = _decode_uploaded_bytes(snap.getvalue())
            if frame is not None:
                results, artifacts = pipeline.process(frame, config=cfg)
                st.image(_bgr_to_rgb(artifacts["final_annotated"]), use_container_width=True)
                for item in results:
                    if item["text"]:
                        st.success(f"Nội dung QR (score={item['score']:.3f}): `{item['text']}`")
                        if item["text"] not in st.session_state["qr_history"]:
                            st.session_state["qr_history"].insert(0, item["text"])
        return

    c1, c2, c3 = st.columns([1, 1, 2])
    cam_index = c1.number_input("Chỉ số Camera (0: Laptop, 1/2: Camera ngoài)", min_value=0, max_value=5, value=0, step=1)
    run_cam = c2.toggle("Bật Webcam", value=False)
    if c3.button("Xóa lịch sử quét"):
        st.session_state["qr_history"] = []

    col_video, col_log = st.columns([3, 2])
    frame_placeholder = col_video.empty()
    log_placeholder = col_log.empty()

    def _render_history() -> None:
        with log_placeholder.container():
            st.subheader("Lịch sử mã QR đã đọc")
            if not st.session_state["qr_history"]:
                st.caption("Chưa có mã QR nào được giải mã trong phiên này.")
            else:
                for idx, val in enumerate(st.session_state["qr_history"][:15], start=1):
                    st.markdown(f"{idx}. `{val}`")

    _render_history()

    if not run_cam:
        frame_placeholder.info("Bật công tắc **Bật Webcam** phía trên để bắt đầu quét thời gian thực.")
        return

    # Trên Windows ưu tiên DirectShow để mở camera nhanh hơn
    cap = cv2.VideoCapture(int(cam_index), cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(int(cam_index))
    if not cap.isOpened():
        st.error(f"Không thể mở camera chỉ số {cam_index}. Hãy kiểm tra kết nối webcam hoặc thử chỉ số khác.")
        return

    try:
        prev_time = time.perf_counter()
        smooth_fps = 0.0
        while run_cam:
            ok, frame = cap.read()
            if not ok or frame is None:
                st.warning("Mất tín hiệu khung hình từ webcam.")
                break

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            smooth_fps = inst_fps if smooth_fps == 0.0 else (0.8 * smooth_fps + 0.2 * inst_fps)

            results, artifacts = pipeline.process(frame, config=cfg, fps=smooth_fps)
            frame_placeholder.image(_bgr_to_rgb(artifacts["final_annotated"]), channels="RGB", use_container_width=True)

            updated = False
            for item in results:
                txt = item["text"]
                if txt and txt not in st.session_state["qr_history"]:
                    st.session_state["qr_history"].insert(0, txt)
                    updated = True
            if updated:
                _render_history()
    finally:
        cap.release()


def render_video_tab(pipeline: QRRecognitionPipeline, cfg: PipelineConfig) -> None:
    """Tab xử lý video MP4: tracking, xuất video chú thích, CSV và ảnh bằng chứng."""
    st.header("Nhận biết mã QR trong video MP4")
    paths = load_path_config("config/config.json")
    output_root = paths.resolve("output_dir")
    sample_dir = paths.resolve("videos_dir")
    samples = sorted(sample_dir.glob("*.mp4")) if sample_dir.exists() else []
    source = st.radio("Nguồn video", ["Video trong dự án", "Tải video lên"], horizontal=True)

    video_path: Path | None = None
    if source == "Tải video lên":
        up = st.file_uploader("Chọn video MP4", type=["mp4", "avi", "mov"])
        if up is not None:
            upload_dir = output_root / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            video_path = upload_dir / Path(up.name).name
            video_path.write_bytes(up.getbuffer())
    elif samples:
        video_path = st.selectbox("Chọn video", samples, format_func=lambda p: p.name)
    else:
        st.info(f"Chưa có video trong `{sample_dir}`. Chạy `python tools/make_test_videos.py` để tạo.")

    limit = st.number_input("Số khung tối đa (0 = cả video)", min_value=0, value=0, step=100)
    if video_path is not None and st.button("Xử lý video", type="primary"):
        _, track_cfg, video_cfg = load_video_configs("config/config.json")
        run_cfg = replace(cfg, lazy_fallback_maps=True)
        bar = st.progress(0.0)
        preview = st.empty()

        def on_frame(idx: int, total: int, vis: np.ndarray) -> None:
            if idx % 10 == 0:
                bar.progress(min(1.0, (idx + 1) / max(total, 1)), text=f"Khung {idx + 1}/{total or '?'}")
                preview.image(_bgr_to_rgb(vis), use_container_width=True)

        try:
            summary = process_video(
                video_path, output_root, run_cfg, track_cfg, video_cfg,
                pipeline=pipeline, max_frames=int(limit) or None, on_frame=on_frame,
            )
            st.session_state["video_result"] = (video_path.stem, summary)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
        bar.empty()
        preview.empty()

    if "video_result" not in st.session_state:
        return
    name, summary = st.session_state["video_result"]
    out_dir = output_root / name
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng lượt mã QR", summary["events_total"])
    c2.metric("Đã đọc được", summary["events_read"])
    c3.metric("Thời lượng", f"{summary['duration_s']:.1f} s")
    c4.metric("Tốc độ xử lý", f"{summary['fps_processing']:.1f} FPS")

    video_out = out_dir / f"{name}_annotated.mp4"
    if video_out.exists():
        st.video(str(video_out))
    events_csv = out_dir / f"{name}_events.csv"
    if events_csv.exists():
        st.subheader("Các lượt mã QR")
        st.dataframe(pd.read_csv(events_csv, encoding="utf-8-sig"), use_container_width=True, hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("Tải events.csv", events_csv.read_bytes(), events_csv.name, "text/csv")
        det_csv = out_dir / f"{name}_detections.csv"
        d2.download_button("Tải detections.csv", det_csv.read_bytes(), det_csv.name, "text/csv")
    timeline = out_dir / f"{name}_timeline.png"
    if timeline.exists():
        st.image(str(timeline), use_container_width=True)
    evidence = sorted((out_dir / "evidence").glob("*.jpg"))
    if evidence:
        st.subheader("Ảnh bằng chứng")
        cols = st.columns(3)
        for i, img in enumerate(evidence):
            cols[i % 3].image(str(img), caption=img.name, use_container_width=True)


def render_benchmark_tab(pipeline: QRRecognitionPipeline) -> None:
    """Tab 3: Đánh giá so sánh Pipeline vs. Baseline và kết quả đánh giá mô hình Học máy."""
    st.header("Đánh giá & So sánh Hiệu năng (Benchmark)")

    st.subheader("1. So sánh Pipeline đề xuất với OpenCV QRCodeDetector mặc định")
    st.write(
        "Chạy kiểm thử tự động trên 5 điều kiện chụp (ảnh chuẩn, thiếu sáng/bóng đổ, nghiêng phối cảnh, "
        "nhiễu muối tiêu và kịch bản hỗn hợp) với cùng một mã QR đầu vào để so sánh khả năng giải mã."
    )

    if st.button("Chạy Benchmark 5 kịch bản ngay", type="primary"):
        with st.spinner("Đang thực thi kiểm thử trên 5 kịch bản..."):
            rows = run_scenario_benchmark(pipeline)
        st.session_state["scenario_bench_rows"] = rows

    rows = st.session_state.get("scenario_bench_rows")
    if rows:
        custom_rate = 100.0 * sum(1 for r in rows if r["custom_ok"]) / len(rows)
        base_rate = 100.0 * sum(1 for r in rows if r["baseline_ok"]) / len(rows)
        avg_custom_ms = float(np.mean([r["custom_ms"] for r in rows]))
        avg_base_ms = float(np.mean([r["baseline_ms"] for r in rows]))

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tỷ lệ đọc đúng (Pipeline)", f"{custom_rate:.0f}%")
        k2.metric("Tỷ lệ đọc đúng (Baseline)", f"{base_rate:.0f}%", delta=f"{custom_rate - base_rate:+.0f}% cải thiện")
        k3.metric("Thời gian TB (Pipeline)", f"{avg_custom_ms:.1f} ms")
        k4.metric("Thời gian TB (Baseline)", f"{avg_base_ms:.1f} ms")

        table_data = [
            {
                "Kịch bản kiểm thử": r["scenario"],
                "Pipeline đề xuất": "Đọc đúng" if r["custom_ok"] else "Thất bại",
                "Thời gian Pipeline (ms)": r["custom_ms"],
                "OpenCV Baseline": "Đọc đúng" if r["baseline_ok"] else "Thất bại",
                "Thời gian Baseline (ms)": r["baseline_ms"],
            }
            for r in rows
        ]
        st.dataframe(table_data, use_container_width=True, hide_index=True)

        # Vẽ biểu đồ đối chiếu trực quan
        fig, ax = plt.subplots(figsize=(9, 3.6))
        labels = [f"KB {i + 1}" for i in range(len(rows))]
        x = np.arange(len(rows))
        width = 0.35
        ax.bar(x - width / 2, [1 if r["custom_ok"] else 0 for r in rows], width, label="Pipeline đề xuất", color="#16a34a")
        ax.bar(x + width / 2, [1 if r["baseline_ok"] else 0 for r in rows], width, label="OpenCV Baseline", color="#94a3b8")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Thất bại", "Đọc đúng"])
        ax.set_title("Kết quả giải mã theo từng kịch bản điều kiện chụp")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.subheader("2. Kết quả đánh giá các mô hình Học máy (HOG / LBP)")

    metrics_file = PROJECT_ROOT / "results" / "ml_metrics.json"
    report_img = PROJECT_ROOT / "results" / "ml_evaluation_report.png"

    if st.button("Chạy lại đánh giá mô hình ML (`src/evaluate.py`)"):
        try:
            from src.evaluate import run_benchmark

            with st.spinner("Đang huấn luyện và thẩm định chéo K-Fold các mô hình ML..."):
                run_benchmark(
                    data_dir=PROJECT_ROOT / "data" / "patches",
                    save_best_model=True,
                    save_report_dir=PROJECT_ROOT / "results",
                    show_plot=False,
                )
            st.success("Hoàn tất đánh giá mô hình ML và cập nhật biểu đồ.")
        except ImportError:
            st.warning("Chưa tìm thấy `src/evaluate.py` trong nhánh hiện tại.")

    if metrics_file.exists():
        ml_rows = json.loads(metrics_file.read_text(encoding="utf-8"))
        display_ml = [
            {
                "Mô hình": r["name"],
                "Accuracy": round(r["accuracy"], 4),
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "F1-Score": round(r["f1_score"], 4),
                "CV F1": round(r["cv_f1_mean"], 4),
                "ROC-AUC": round(r["roc_auc"], 4),
                "ms / patch": round(r["infer_ms_per_patch"], 3),
            }
            for r in ml_rows
        ]
        st.dataframe(display_ml, use_container_width=True, hide_index=True)
    else:
        st.info("Chưa có tệp `results/ml_metrics.json`. Hãy bấm nút trên hoặc chạy `python src/evaluate.py`.")

    if report_img.exists():
        st.image(str(report_img), caption="Biểu đồ so sánh F1-Score và Confusion Matrix", use_container_width=True)


def main() -> None:
    st.title("🔍 Hệ thống Nhận biết Mã QR — Thị giác Máy tính")
    st.caption("Pipeline xử lý ảnh cổ điển kết hợp Học máy: Tiền xử lý → Canny/Harris & Biến đổi phối cảnh → HOG/LBP + Hồi quy logistic → Giải mã")

    pipeline = get_pipeline()
    cfg = build_sidebar_config(pipeline)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🖼️ 1. Phân tích ảnh tĩnh",
            "📷 2. Quét Webcam Real-time",
            "📊 3. Đánh giá & So sánh",
            "🎬 4. Xử lý video MP4",
        ]
    )

    with tab1:
        render_static_inspector_tab(pipeline, cfg)
    with tab2:
        render_webcam_tab(pipeline, cfg)
    with tab3:
        render_benchmark_tab(pipeline)
    with tab4:
        render_video_tab(pipeline, cfg)


if __name__ == "__main__":
    main()

"""
Kiểm thử tự động cho module giải mã, pipeline ghép nối và giao diện demo
(src/decoder.py, src/pipeline.py, app.py).

Chạy từ thư mục gốc dự án:
    python tests/test_app_demo.py
"""

from __future__ import annotations

from pathlib import Path
import py_compile
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decoder import (
    decode_qr_patch,
    decode_qr_with_info,
    draw_decoded_results,
    generate_real_qr_image,
)
from src.pipeline import (
    PipelineConfig,
    QRRecognitionPipeline,
    build_benchmark_scenarios,
    run_pipeline,
    run_scenario_benchmark,
)


def run_tests() -> None:
    # 1. Kiểm tra cú pháp Python cho tất cả tệp trong nhánh app-demo
    for rel_path in ["src/decoder.py", "src/pipeline.py", "app.py"]:
        file_path = PROJECT_ROOT / rel_path
        assert file_path.exists(), f"Thiếu tệp nguồn: {file_path}"
        py_compile.compile(str(file_path), doraise=True)

    # 2. Kiểm thử giải mã trực tiếp trên ảnh QR thật
    expected_text = "HCMUS-CV-QR-TEST-2026"
    qr_clean = generate_real_qr_image(expected_text, size=256)
    dec_info = decode_qr_with_info(qr_clean)
    assert dec_info["success"] is True, "Không giải mã được mã QR chuẩn."
    assert dec_info["text"] == expected_text, f"Sai nội dung giải mã: {dec_info['text']}"
    assert decode_qr_patch(qr_clean) == expected_text

    # 3. Kiểm thử đầu vào rỗng không gây lỗi
    assert decode_qr_patch(np.array([], dtype=np.uint8)) == ""

    # 4. Kiểm thử pipeline hoàn chỉnh trên bộ kịch bản kiểm thử
    pipe = QRRecognitionPipeline(config=PipelineConfig())
    scenarios = build_benchmark_scenarios(payload=expected_text)
    bench_rows = run_scenario_benchmark(pipe, scenarios=scenarios)

    assert len(bench_rows) == 5, "Cần đủ 5 kịch bản benchmark."
    custom_passed = sum(1 for r in bench_rows if r["custom_ok"])
    assert custom_passed >= 3, f"Số kịch bản pipeline giải mã đúng quá thấp: {custom_passed}/5"

    # 5. Kiểm thử hàm giao tiếp run_pipeline và vẽ khung kết quả
    results, artifacts = run_pipeline(scenarios[0]["image"])
    assert len(results) >= 1, "Pipeline không phát hiện được mã QR ở ảnh chuẩn."
    assert results[0]["text"] == expected_text
    assert "final_annotated" in artifacts and "timings_ms" in artifacts

    drawn = draw_decoded_results(scenarios[0]["image"], results, fps=30.0)
    assert drawn.shape == scenarios[0]["image"].shape

    # 6. Kiểm thử trên ảnh nền trơn không có mã QR (không được crash)
    blank = np.full((320, 320, 3), 235, dtype=np.uint8)
    blank_res, _ = pipe.process(blank)
    assert isinstance(blank_res, list)
    assert all(not r["text"] for r in blank_res)

    print("[PASS] Tất cả bài kiểm thử cho nhánh app-demo đều đạt yêu cầu!")
    print(f" - Trạng thái nạp module: {pipe.loaded_modules}")
    print(f" - Giải mã đúng trên kịch bản kiểm thử: {custom_passed}/{len(bench_rows)}")
    for r in bench_rows:
        print(
            f"   * {r['scenario']}: Pipeline={'OK' if r['custom_ok'] else 'FAIL'} ({r['custom_ms']} ms) "
            f"| Baseline={'OK' if r['baseline_ok'] else 'FAIL'} ({r['baseline_ms']} ms)"
        )


if __name__ == "__main__":
    run_tests()

"""
Đánh giá trên tập ảnh CHỤP THẬT (data/real_images, lấy từ bộ dữ liệu kiểm thử của OpenCV).

Tập này độc lập hoàn toàn: không dùng để huấn luyện bộ phân loại hay chọn tham số.
Chỉ số: tỷ lệ mã QR đọc đúng toàn chuỗi, số chuỗi đọc sai, thời gian mỗi ảnh.

Chạy:
    python src/evaluate_images.py
"""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decoder import decode_baseline_opencv
from src.pipeline import QRRecognitionPipeline, load_pipeline_config
from src.preprocessing import read_image_safe


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = PROJECT_ROOT / "data" / "real_images"
    truth: dict[str, tuple[str, list[str]]] = {}
    with open(root / "ground_truth.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            truth.setdefault(r["image"], (r["group"], []))[1].append(r["payload"])

    pipe = QRRecognitionPipeline(config=load_pipeline_config("config/config.json"))
    cfgs = {"baseline": load_pipeline_config("config/baseline.json"), "improved": load_pipeline_config("config/config.json")}

    def by_pipeline(cfg):
        return lambda img: [r["text"] for r in pipe.process(img, config=cfg)[0] if r["text"]]

    methods = {name: by_pipeline(cfg) for name, cfg in cfgs.items()}
    methods["opencv_direct"] = lambda img: [r["text"] for r in decode_baseline_opencv(img) if r["text"]]

    details: list[dict] = []
    summary: dict[str, dict] = {}
    for name, fn in methods.items():
        groups: dict[str, list[int]] = {}
        wrong, times = 0, []
        for image, (group, payloads) in truth.items():
            img = read_image_safe(root / image)
            t0 = time.perf_counter()
            texts = fn(img)
            times.append((time.perf_counter() - t0) * 1000.0)
            want, got = Counter(payloads), Counter(set(texts)) if len(set(payloads)) == len(payloads) else Counter(texts)
            ok = sum((want & got).values())
            bad = sum(1 for t in set(texts) if t not in want)
            wrong += bad
            g = groups.setdefault(group, [0, 0])
            g[0] += ok
            g[1] += len(payloads)
            details.append({"method": name, "image": image, "group": group, "qr_total": len(payloads),
                            "qr_correct": ok, "wrong_text": bad})
        ok_all, n_all = (sum(v[i] for v in groups.values()) for i in (0, 1))
        summary[name] = {"correct": ok_all, "total": n_all, "rate": ok_all / n_all, "wrong_text": wrong,
                         "ms_per_image": float(np.mean(times)),
                         "groups": {k: {"correct": v[0], "total": v[1]} for k, v in groups.items()}}
        print(f"{name:<14} {ok_all}/{n_all} = {ok_all / n_all:.1%} | đọc sai {wrong} | {np.mean(times):.1f} ms/ảnh | "
              + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in groups.items()))

    out = PROJECT_ROOT / "results" / "image_eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(details[0]))
        w.writeheader()
        w.writerows(details)
    print(f"Đã lưu: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

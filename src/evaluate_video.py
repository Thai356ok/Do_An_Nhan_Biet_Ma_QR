"""
Đánh giá định lượng trên video có ground truth và so sánh trước - sau cải tiến.

Chỉ số:
- Mức khung hình: Precision / Recall / F1 phát hiện (IoU >= 0.5), tỷ lệ đọc đúng toàn chuỗi, CER.
- Mức sự kiện (lượt QR): Precision / Recall / F1, số lần đổi ID, độ trễ đọc được lần đầu.
- Tốc độ: ms/khung và FPS.

Chạy:
    python src/evaluate_video.py                                # video_02, video_03: baseline vs cải tiến
    python src/evaluate_video.py --ablation                     # thêm từng cải tiến một
    python src/evaluate_video.py --videos my_clip --event-only  # video tự quay, chỉ có file *_events.csv
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
import logging
from pathlib import Path
import platform
import sys
import time
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.decoder import decode_baseline_opencv
from src.pipeline import QRRecognitionPipeline
from src.tracker import QRTracker, quad_iou
from src.video_processor import _write_image, draw_items, load_path_config, load_video_configs, process_video

IOU_THR = 0.5
XY = ["x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"]


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def quad_of(row: dict[str, str]) -> np.ndarray:
    return np.array([float(row[k]) for k in XY], np.float32).reshape(4, 2)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def eval_frames(gt: list[dict[str, str]], det: list[dict[str, str]]) -> dict[str, Any]:
    """Ghép phát hiện với ground truth theo từng khung hình."""
    gt_by: dict[int, list] = {}
    det_by: dict[int, list] = {}
    for g in gt:
        gt_by.setdefault(int(g["frame"]), []).append(g)
    for d in det:
        det_by.setdefault(int(d["frame"]), []).append(d)

    tp = fp = fn = exact = read = 0
    edits = chars = 0
    ious: list[float] = []
    per_cond: dict[str, dict[str, int]] = {}
    ids: dict[str, list[int]] = {}
    errors: list[dict[str, Any]] = []
    for fr in sorted(set(gt_by) | set(det_by)):
        gs, ds = gt_by.get(fr, []), det_by.get(fr, [])
        pairs = sorted(
            ((quad_iou(quad_of(g), quad_of(d)), i, j) for i, g in enumerate(gs) for j, d in enumerate(ds)),
            reverse=True,
        )
        used_g: dict[int, int] = {}
        used_d: set[int] = set()
        for iou, i, j in pairs:
            if iou < IOU_THR:
                break
            if i in used_g or j in used_d:
                continue
            used_g[i] = j
            used_d.add(j)
            if gs[i]["visible"] == "1":
                ious.append(iou)
        for i, g in enumerate(gs):
            if g["visible"] != "1":
                continue
            c = per_cond.setdefault(g["condition"], {"n": 0, "detected": 0, "exact": 0})
            c["n"] += 1
            if i not in used_g:
                fn += 1
                errors.append({"frame": fr, "type": "bo_sot", "condition": g["condition"], "payload": g["payload"], "text": ""})
                continue
            d = ds[used_g[i]]
            tp += 1
            c["detected"] += 1
            tid = int(d["track_id"])
            if tid > 0:
                seq = ids.setdefault(g["gt_id"], [])
                if not seq or seq[-1] != tid:
                    seq.append(tid)
            if d["text"]:
                read += 1
                edits += edit_distance(d["text"], g["payload"])
                chars += len(g["payload"])
            if d["text"] == g["payload"]:
                exact += 1
                c["exact"] += 1
            else:
                errors.append({"frame": fr, "type": "doc_sai" if d["text"] else "khong_doc_duoc",
                               "condition": g["condition"], "payload": g["payload"], "text": d["text"]})
        for j, d in enumerate(ds):
            if j not in used_d:
                fp += 1
                errors.append({"frame": fr, "type": "bao_sai", "condition": "", "payload": "", "text": d["text"]})
    n = tp + fn
    return {
        "gt_boxes": n, "tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "exact_read": exact, "exact_read_rate": exact / n if n else 0.0,
        "cer_on_read": edits / chars if chars else 0.0, "read": read,
        "id_switches": sum(len(v) - 1 for v in ids.values()),
        "per_condition": per_cond, "errors": errors,
    }


def eval_events(gt: list[dict[str, str]], pred: list[dict[str, str]], det: list[dict[str, str]], fps: float) -> dict[str, Any]:
    """
    Một lượt đúng = đúng nội dung và có giao nhau về thời gian; lượt thừa hoặc trùng là báo sai.

    Chỉ xét các lượt đã đọc được nội dung, vì khi tắt tracking hệ thống không ghi lượt chưa đọc
    được. Số lượt "chưa đọc được" của bản có tracking được báo riêng ở unread_events.
    """
    unread = sum(1 for p in pred if not p["text"])
    pred = [p for p in pred if p["text"]]
    used: set[int] = set()
    delays: list[float] = []
    missed: list[str] = []
    for g in gt:
        a, b = int(g["start_frame"]), int(g["end_frame"])
        hit = next((i for i, p in enumerate(pred) if i not in used and p["text"] == g["payload"]
                    and int(p["start_frame"]) <= b and int(p["end_frame"]) >= a), None)
        if hit is None:
            missed.append(g["payload"])
            continue
        used.add(hit)
        frames = [int(d["frame"]) for d in det if d["text"] == g["payload"] and a <= int(d["frame"]) <= b]
        if frames:
            delays.append((min(frames) - a) / fps)
    tp = len(used)
    return {
        "gt_events": len(gt), "tp": tp, "fp": len(pred) - tp, "fn": len(gt) - tp,
        **prf(tp, len(pred) - tp, len(gt) - tp),
        "mean_first_read_delay_s": float(np.mean(delays)) if delays else None,
        "unread_events": unread,
        "missed": missed,
        "extra": [p["text"] for i, p in enumerate(pred) if i not in used],
    }


def eval_opencv_direct(video: Path, gt: list[dict[str, str]]) -> dict[str, Any]:
    """Mốc tham chiếu: gọi thẳng cv2.QRCodeDetector trên từng khung, không qua pipeline của nhóm."""
    by: dict[int, list[str]] = {}
    for g in gt:
        if g["visible"] == "1":
            by.setdefault(int(g["frame"]), []).append(g["payload"])
    cap = cv2.VideoCapture(str(video))
    n = ok = idx = 0
    ms = 0.0
    while True:
        got, frame = cap.read()
        if not got:
            break
        t0 = cv2.getTickCount()
        texts = {r["text"] for r in decode_baseline_opencv(frame) if r["text"]}
        ms += (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0
        for p in by.get(idx, []):
            n += 1
            ok += p in texts
        idx += 1
    cap.release()
    return {"exact_read_rate": ok / n if n else 0.0, "exact_read": ok, "gt_boxes": n,
            "ms_per_frame": ms / max(idx, 1), "fps": 1000.0 * idx / ms if ms else 0.0}


def measure_speed(video: Path, runs: dict[str, tuple], pipe: QRRecognitionPipeline, with_opencv: bool) -> dict[str, dict]:
    """
    Đo tốc độ có đối chứng: mọi cấu hình xử lý CÙNG một khung hình ngay sát nhau, thứ tự luân phiên
    theo khung, nên máy bận hay rảnh ảnh hưởng như nhau. Chỉ tính thời gian xử lý (tiền xử lý ->
    phát hiện -> phân loại -> giải mã -> tracking), không tính đọc/ghi video.
    """
    names = list(runs) + (["opencv_direct"] if with_opencv else [])
    trackers = {n: QRTracker(runs[n][1]) for n in runs}
    ms: dict[str, list[float]] = {n: [] for n in names}
    cap = cv2.VideoCapture(str(video))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        shift = idx % len(names)
        for n in names[shift:] + names[:shift]:
            t0 = time.perf_counter()
            if n == "opencv_direct":
                decode_baseline_opencv(frame)
            else:
                pc, tc = runs[n]
                trk = trackers[n]
                skip = (lambda b, i=idx, t=trk: t.should_skip_decode(b, i)) if tc.enabled else None
                res, art = pipe.process(frame, config=pc, skip_decode=skip)
                if tc.enabled:
                    trk.update(idx, art["gray"], res)
            ms[n].append((time.perf_counter() - t0) * 1000.0)
        idx += 1
    cap.release()
    return {n: {"ms": float(np.mean(v)), "ms_p95": float(np.percentile(v, 95)), "fps": 1000.0 / float(np.mean(v))}
            for n, v in ms.items()}


def group_errors(errors: list[dict[str, Any]], video: str, fps: float, max_gap: int = 12) -> list[dict[str, Any]]:
    """Gộp các khung lỗi liên tiếp cùng loại thành một đoạn lỗi."""
    groups: list[dict[str, Any]] = []
    open_: dict[tuple, dict[str, Any]] = {}
    for e in errors:
        key = (e["type"], e["payload"])
        g = open_.get(key)
        if g is None or e["frame"] - g["end_frame"] > max_gap:
            g = {"video": video, "type": e["type"], "condition": e["condition"], "payload": e["payload"],
                 "start_frame": e["frame"], "end_frame": e["frame"], "n_frames": 0, "frames": []}
            open_[key] = g
            groups.append(g)
        g["end_frame"] = e["frame"]
        g["n_frames"] += 1
        g["frames"].append(e["frame"])
    for g in groups:
        g["start_s"], g["end_s"] = round(g["start_frame"] / fps, 2), round(g["end_frame"] / fps, 2)
    return sorted(groups, key=lambda g: -g["n_frames"])


def save_error_images(video: Path, groups: list[dict[str, Any]], gt: list[dict[str, str]],
                      det: list[dict[str, str]], out_dir: Path, limit: int = 12) -> None:
    """Lưu một khung lỗi ở giữa mỗi đoạn: viền đỏ là ground truth, màu khác là kết quả hệ thống."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    for g in groups[:limit]:
        mid = g["frames"][len(g["frames"]) // 2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, img = cap.read()
        if not ok:
            continue
        for r in gt:
            if int(r["frame"]) == mid:
                cv2.polylines(img, [np.round(quad_of(r)).astype(np.int32)], True, (0, 0, 255), 2, cv2.LINE_AA)
        items = [{"track_id": int(d["track_id"]), "box": quad_of(d), "text": d["text"], "source": d["source"]}
                 for d in det if int(d["frame"]) == mid]
        g["image"] = f"{g['video']}_{g['type']}_f{mid:05d}.jpg"
        _write_image(out_dir / g["image"], draw_items(img, items, draw_trail=False))
    cap.release()


def hardware_info() -> dict[str, str]:
    cpu = platform.processor() or platform.machine()
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        elif Path("/proc/cpuinfo").exists():
            cpu = next(ln.split(":")[1].strip() for ln in open("/proc/cpuinfo", encoding="utf-8") if "model name" in ln)
    except (OSError, StopIteration):
        pass
    import os

    return {"cpu": cpu, "logical_cores": str(os.cpu_count()), "os": platform.platform(),
            "python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__}


def plot_comparison(rows: list[dict[str, Any]], runs: list[str], path: Path) -> None:
    """Biểu đồ tỷ lệ đọc đúng theo điều kiện chụp, gộp mọi video kiểm thử."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    first, last = runs[0], runs[-1]
    agg: dict[str, dict[str, list[int]]] = {}
    for r in rows:
        if r["run"] in (first, last) and "frame" in r:
            for cond, c in r["frame"]["per_condition"].items():
                a = agg.setdefault(cond, {first: [0, 0], last: [0, 0]})[r["run"]]
                a[0] += c["exact"]
                a[1] += c["n"]
    if not agg:
        return
    names = {"chuan": "Chuẩn", "nghieng": "Nghiêng", "thieu_sang": "Thiếu sáng", "bong_do": "Bóng đổ",
             "nhieu": "Nhiễu", "rung_lac": "Rung lắc", "xa_nho": "Xa / nhỏ", "nhieu_ma": "Nhiều mã",
             "che_khuat": "Che khuất", "mo_net": "Mất nét", "xoay": "Xoay 360°", "dao_mau": "Đảo màu"}
    rate = lambda v: 100.0 * v[0] / v[1] if v[1] else 0.0
    conds = sorted(agg, key=lambda c: rate(agg[c][last]) - rate(agg[c][first]))
    fig = Figure(figsize=(9, 0.55 * len(conds) + 1.6))
    ax = fig.subplots()
    y = np.arange(len(conds))
    for off, run, color, label in ((0.2, first, "#a8b3bf", "Trước cải tiến"), (-0.2, last, "#1f6fb2", "Sau cải tiến")):
        vals = [rate(agg[c][run]) for c in conds]
        ax.barh(y + off, vals, 0.38, color=color, label=label)
        for yi, v in zip(y + off, vals):
            ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=8)
    ax.set_yticks(y, [names.get(c, c) for c in conds])
    ax.set_xlim(0, 112)
    ax.margins(y=0.01)
    ax.set_xlabel("Tỷ lệ mã QR đọc đúng toàn chuỗi theo khung hình (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    ap = argparse.ArgumentParser(description="Đánh giá video QR so với ground truth")
    ap.add_argument("--videos", nargs="+", default=["video_02", "video_03"], help="Tên video trong paths.videos_dir (không đuôi)")
    ap.add_argument("--ablation", action="store_true", help="Chạy thêm cấu hình bật lần lượt từng cải tiến")
    ap.add_argument("--event-only", action="store_true", help="Chỉ đánh giá mức sự kiện (không cần *_boxes.csv)")
    ap.add_argument("--no-opencv", action="store_true", help="Bỏ qua mốc tham chiếu cv2.QRCodeDetector")
    ap.add_argument("--no-speed", action="store_true", help="Bỏ qua phép đo tốc độ có đối chứng")
    ap.add_argument("--out", default="results/video_eval", help="Thư mục lưu bảng số liệu và hình")
    args = ap.parse_args()

    out = Path(args.out) if Path(args.out).is_absolute() else PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    base_p, base_t, vcfg = load_video_configs("config/baseline.json")
    best_p, best_t, _ = load_video_configs("config/config.json")
    paths = load_path_config("config/config.json")
    videos_dir, gt_dir = paths.resolve("videos_dir"), paths.resolve("ground_truth_dir")
    vcfg = replace(vcfg, save_video=False, save_evidence=False, log_every=0)
    runs: dict[str, tuple] = {"baseline": (base_p, base_t)}
    if args.ablation:
        runs["+multi_binarize"] = (replace(base_p, multi_binarize=True), base_t)
        runs["+decode_verify"] = (replace(base_p, multi_binarize=True, decode_verify=True), base_t)
    runs["improved"] = (best_p, best_t)

    pipe = QRRecognitionPipeline(config=base_p)
    rows: list[dict[str, Any]] = []
    all_groups: list[dict[str, Any]] = []
    for name in args.videos:
        video = videos_dir / f"{name}.mp4"
        gt_ev = gt_dir / f"{name}_events.csv"
        gt_bx = gt_dir / f"{name}_boxes.csv"
        if not video.exists() or not gt_ev.exists():
            logging.error("Thiếu %s hoặc %s, bỏ qua.", video, gt_ev)
            continue
        events = read_csv(gt_ev)
        boxes = [] if args.event_only or not gt_bx.exists() else read_csv(gt_bx)
        for run, (pc, tc) in runs.items():
            run_dir = out / "runs" / run.strip("+")
            s = process_video(video, run_dir, pc, tc, vcfg, pipeline=pipe)
            det = read_csv(run_dir / name / f"{name}_detections.csv")
            pred = read_csv(run_dir / name / f"{name}_events.csv")
            row: dict[str, Any] = {"video": name, "run": run, "frames": s["frames"], "fps": s["fps_processing"],
                                   "ms": s["processing_ms_mean"], "stage_ms": s["stage_ms_mean"],
                                   "event": eval_events(events, pred, det, s["source_fps"])}
            if boxes:
                fr = eval_frames(boxes, det)
                errs = fr.pop("errors")
                row["frame"] = fr
                if run == "improved":
                    groups = group_errors(errs, name, s["source_fps"])
                    save_error_images(video, groups, boxes, det, out / "errors")
                    all_groups += groups
            rows.append(row)
            f = row.get("frame", {})
            e = row["event"]
            line = f"{name} | {run:<16} | "
            if f:
                line += (f"phát hiện P={f['precision']:.3f} R={f['recall']:.3f} F1={f['f1']:.3f} "
                         f"| đọc đúng={f['exact_read_rate']:.3f} CER={f['cer_on_read']:.4f} | IDsw={f['id_switches']} | ")
            line += f"lượt P={e['precision']:.3f} R={e['recall']:.3f} F1={e['f1']:.3f} | {row['fps']:.1f} FPS"
            print(line)
        if boxes and not args.no_opencv:
            cvr = eval_opencv_direct(video, boxes)
            rows.append({"video": name, "run": "opencv_direct", "fps": cvr["fps"], "ms": cvr["ms_per_frame"], "opencv": cvr})
            print(f"{name} | OpenCV trực tiếp  | đọc đúng={cvr['exact_read_rate']:.3f} | {cvr['fps']:.1f} FPS")
        if not args.no_speed:
            speed = measure_speed(video, runs, pipe, bool(boxes) and not args.no_opencv)
            for r in rows:
                if r["video"] == name and r["run"] in speed:
                    r.update(speed[r["run"]])
            print(f"{name} | tốc độ có đối chứng: " + ", ".join(f"{k} {v['fps']:.1f} FPS" for k, v in speed.items()))

    (out / "metrics.json").write_text(
        json.dumps({"hardware": hardware_info(), "iou_threshold": IOU_THR, "results": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    with open(out / "summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "run", "det_precision", "det_recall", "det_f1", "exact_read_rate", "cer_on_read",
                    "event_precision", "event_recall", "event_f1", "id_switches", "ms_per_frame", "fps"])
        for r in rows:
            f, e = r.get("frame", {}), r.get("event", {})
            vals = [f.get("precision"), f.get("recall"), f.get("f1"),
                    f.get("exact_read_rate", r.get("opencv", {}).get("exact_read_rate")), f.get("cer_on_read"),
                    e.get("precision"), e.get("recall"), e.get("f1")]
            w.writerow([r["video"], r["run"], *["" if v is None else round(v, 4) for v in vals],
                        f.get("id_switches", ""), round(r["ms"], 2), round(r["fps"], 2)])
    with open(out / "error_segments.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, ["video", "type", "condition", "payload", "start_s", "end_s", "start_frame",
                                "end_frame", "n_frames", "image"], extrasaction="ignore")
        w.writeheader()
        w.writerows(all_groups)
    plot_comparison(rows, list(runs), out / "comparison.png")
    print(f"\nĐã lưu: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

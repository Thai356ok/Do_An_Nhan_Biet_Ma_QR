"""
Xử lý video MP4: đọc từng khung, nhận biết + theo dõi mã QR, xuất video chú thích và dữ liệu.

Đầu ra cho mỗi video <tên> trong thư mục outputs/<tên>/:
    <tên>_annotated.mp4    video có khung bao, ID, nội dung, quỹ đạo và bảng thống kê
    <tên>_detections.csv   mỗi dòng = 1 mã QR trong 1 khung hình
    <tên>_events.csv       mỗi dòng = 1 lượt mã QR xuất hiện (nội dung, bắt đầu, kết thúc...)
    <tên>_timeline.png     biểu đồ số mã QR theo thời gian
    <tên>_summary.json     thống kê tổng hợp, FPS, cấu hình đã dùng
    evidence/*.jpg         ảnh bằng chứng rõ nhất của từng lượt
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable
import unicodedata

import cv2
import numpy as np

from src.pipeline import PROJECT_ROOT, PipelineConfig, QRRecognitionPipeline, load_pipeline_config
from src.tracker import QRTracker, Track, TrackerConfig

log = logging.getLogger("qr_video")

DETECTION_FIELDS = [
    "frame", "time_s", "track_id", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4",
    "center_x", "center_y", "ml_score", "source", "text",
]
EVENT_FIELDS = [
    "event_id", "track_id", "text", "status", "start_frame", "end_frame", "start_time_s", "end_time_s",
    "duration_s", "frames_detected", "frames_flow", "votes", "vote_ratio", "mean_ml_score", "evidence",
]


@dataclass
class VideoConfig:
    """Tham số xuất kết quả (mục "video" trong config/config.json)."""

    codec: str = "h264"          # "h264" (cần ffmpeg, có sẵn qua gói imageio-ffmpeg) hoặc FourCC của OpenCV
    bitrate_kbps: int = 2200     # chỉ áp dụng cho h264
    save_video: bool = True
    save_evidence: bool = True
    draw_trail: bool = True
    log_every: int = 250


def find_ffmpeg() -> str | None:
    """Tìm ffmpeg trong PATH, nếu không có thì dùng bản đi kèm gói imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


class VideoSink:
    """Ghi MP4 dạng H.264 (nhẹ, mở được bằng trình duyệt); không có ffmpeg thì tự chuyển sang mp4v."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], cfg: VideoConfig) -> None:
        self.path = path
        self._proc: subprocess.Popen | None = None
        self._writer: cv2.VideoWriter | None = None
        ffmpeg = find_ffmpeg() if cfg.codec.lower() == "h264" else None
        if ffmpeg:
            cmd = [
                ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.6f}", "-i", "-", "-an",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
                "-b:v", f"{cfg.bitrate_kbps}k", "-maxrate", f"{int(cfg.bitrate_kbps * 1.5)}k",
                "-bufsize", f"{cfg.bitrate_kbps * 2}k", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            return
        fourcc = cfg.codec if len(cfg.codec) == 4 and cfg.codec.lower() != "h264" else "mp4v"
        if fourcc != cfg.codec:
            log.warning("Không có ffmpeg, ghi video bằng codec mp4v (file lớn hơn).")
        self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Không tạo được video đầu ra {path} với codec '{fourcc}'.")

    def write(self, frame: np.ndarray) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(f"ffmpeg dừng giữa chừng khi ghi {self.path}: {exc}") from exc
        elif self._writer is not None:
            self._writer.write(frame)

    def release(self) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            if self._proc.wait() != 0:
                log.error("ffmpeg báo lỗi khi ghi %s", self.path)
        if self._writer is not None:
            self._writer.release()


@dataclass
class PathConfig:
    """Các thư mục dữ liệu (mục "paths"); đường dẫn tương đối tính từ thư mục gốc dự án."""

    videos_dir: str = "data/videos"
    ground_truth_dir: str = "data/ground_truth"
    output_dir: str = "outputs"

    def resolve(self, name: str) -> Path:
        path = Path(getattr(self, name))
        return path if path.is_absolute() else PROJECT_ROOT / path


def _section(raw: dict[str, Any], name: str, cls: type) -> Any:
    valid = cls.__dataclass_fields__
    values = raw.get(name, {})
    unknown = sorted(set(values) - set(valid))
    if unknown:
        log.warning("Bỏ qua tham số không hợp lệ trong mục '%s': %s", name, ", ".join(unknown))
    return cls(**{k: v for k, v in values.items() if k in valid})


def _read_config(path: str | Path) -> tuple[Path, dict[str, Any]]:
    """Đọc file JSON; báo lỗi rõ ràng khi thiếu file hoặc sai cú pháp."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = PROJECT_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {path}")
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"File cấu hình sai cú pháp JSON ({cfg_path}): {exc}") from exc
    return cfg_path, raw


def load_path_config(path: str | Path = "config/config.json") -> PathConfig:
    """Đọc mục "paths"."""
    return _section(_read_config(path)[1], "paths", PathConfig)


def load_video_configs(path: str | Path) -> tuple[PipelineConfig, TrackerConfig, VideoConfig]:
    """Đọc cấu hình xử lý: mục "pipeline" (kèm "detector"), "tracking" và "video"."""
    cfg_path, raw = _read_config(path)
    return (
        load_pipeline_config(cfg_path),
        _section(raw, "tracking", TrackerConfig),
        _section(raw, "video", VideoConfig),
    )


def _ascii(text: str) -> str:
    """cv2.putText chỉ vẽ được ASCII nên bỏ dấu tiếng Việt khi vẽ (CSV vẫn giữ nguyên dấu)."""
    text = text.replace("đ", "d").replace("Đ", "D")
    norm = unicodedata.normalize("NFKD", text)
    return "".join(c if ord(c) < 128 else "?" for c in norm if not unicodedata.combining(c))


def _write_image(path: Path, image: np.ndarray) -> None:
    """Ghi ảnh an toàn với đường dẫn Unicode trên Windows."""
    ok, buf = cv2.imencode(path.suffix, image)
    if ok:
        buf.tofile(str(path))


def _label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = int(np.clip(org[0], 0, max(0, img.shape[1] - tw - 8)))
    y = int(np.clip(org[1], th + 8, img.shape[0] - base - 2))
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 8, y + base), color, -1)
    cv2.putText(img, text, (x + 4, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)


def draw_items(frame: np.ndarray, items: list[dict[str, Any]], draw_trail: bool = True) -> np.ndarray:
    """Vẽ khung bao, ID, nội dung. Xanh lá: đã đọc; cam: chưa đọc; vàng: vị trí suy ra từ quang lưu."""
    vis = frame.copy()
    k = vis.shape[1] / 1280.0
    for it in items:
        color = (0, 180, 255) if not it["text"] else ((0, 230, 255) if it["source"] == "flow" else (60, 220, 60))
        pts = np.round(it["box"]).astype(np.int32)
        cv2.polylines(vis, [pts], True, color, max(2, round(3 * k)), cv2.LINE_AA)
        if draw_trail and len(it.get("trail", [])) > 1:
            cv2.polylines(vis, [np.array(it["trail"], np.int32)], False, color, max(1, round(2 * k)), cv2.LINE_AA)
        name = f"ID {it['track_id']}: " if it["track_id"] > 0 else ""
        text = _ascii(it["text"]) if it["text"] else "chua doc duoc"
        _label(vis, name + (text if len(text) <= 42 else text[:39] + "..."),
               (int(pts[:, 0].min()), int(pts[:, 1].min()) - 6), color, 0.62 * k)
    return vis


def draw_panel(vis: np.ndarray, t: float, n_now: int, n_events: int, fps: float) -> None:
    """Bảng thống kê góc trên trái."""
    k = vis.shape[1] / 1280.0
    lines = [f"Thoi gian: {t:6.1f} s", f"QR trong khung: {n_now}", f"Tong luot QR: {n_events}", f"Xu ly: {fps:5.1f} FPS"]
    w, h = int(250 * k), int(112 * k)
    roi = vis[:h, :w]
    roi[:] = (roi * 0.35).astype(np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(vis, line, (int(10 * k), int((25 + 25 * i) * k)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62 * k, (255, 255, 255), max(1, round(2 * k)), cv2.LINE_AA)


class EventBook:
    """Gom các lượt mã QR thành sự kiện và giữ ảnh rõ nhất làm bằng chứng."""

    def __init__(self, fps: float, evidence_dir: Path | None) -> None:
        self.fps = fps
        self.dir = evidence_dir
        self.events: list[dict[str, Any]] = []
        self._best: dict[int, tuple[float, np.ndarray]] = {}

    def offer_evidence(self, trk: Track, frame: np.ndarray, box: np.ndarray, text: str) -> None:
        """Lưu tạm ảnh nét nhất (phương sai Laplacian của mảnh QR) của từng track."""
        if self.dir is None or trk.source != "detect" or trk.patch is None:
            return
        sharp = float(cv2.Laplacian(trk.patch, cv2.CV_32F).var()) * (2.0 if text else 1.0)
        old = self._best.get(trk.track_id)
        if old is None or sharp > 1.15 * old[0]:
            item = {"box": box, "text": text, "track_id": trk.track_id, "source": "detect"}
            self._best[trk.track_id] = (sharp, draw_items(frame, [item]))

    def close(self, trk: Track) -> None:
        evidence = ""
        best = self._best.pop(trk.track_id, None)
        if self.dir is not None and best is not None:
            evidence = f"evidence/id{trk.track_id:03d}_f{trk.first_frame:05d}.jpg"
            _write_image(self.dir / Path(evidence).name, best[1])
        self.events.append({
            "track_id": trk.track_id,
            "text": trk.text,
            "status": "da_doc" if trk.text else "chua_doc_duoc",
            "start_frame": trk.first_frame,
            "end_frame": trk.last_frame,
            "start_time_s": round(trk.first_frame / self.fps, 2),
            "end_time_s": round(trk.last_frame / self.fps, 2),
            "duration_s": round((trk.last_frame - trk.first_frame + 1) / self.fps, 2),
            "frames_detected": trk.hits,
            "frames_flow": trk.flow_total,
            "votes": trk.votes[trk.text] if trk.text else 0,
            "vote_ratio": round(trk.vote_ratio, 3),
            "mean_ml_score": round(float(np.mean(trk.scores)), 3) if trk.scores else 0.0,
            "evidence": evidence,
        })


def _naive_events(rows: list[dict[str, Any]], fps: float) -> list[dict[str, Any]]:
    """Khi tắt tracking: gộp theo nội dung duy nhất, giống lịch sử quét của giao diện ban đầu."""
    seen: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r["text"]:
            seen.setdefault(r["text"], []).append(r)
    events = []
    for text, group in seen.items():
        a, b = group[0]["frame"], group[-1]["frame"]
        events.append({
            "track_id": 0, "text": text, "status": "da_doc", "start_frame": a, "end_frame": b,
            "start_time_s": round(a / fps, 2), "end_time_s": round(b / fps, 2),
            "duration_s": round((b - a + 1) / fps, 2), "frames_detected": len(group), "frames_flow": 0,
            "votes": len(group), "vote_ratio": 1.0,
            "mean_ml_score": round(float(np.mean([g["ml_score"] for g in group])), 3), "evidence": "",
        })
    return events


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _plot_timeline(path: Path, rows: list[dict[str, Any]], events: list[dict[str, Any]], duration: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 2.2 + 0.28 * max(4, len(events))))
    ax1, ax2 = fig.subplots(2, 1, sharex=True, height_ratios=[1, max(1.6, 0.22 * len(events))])
    secs = np.zeros(int(duration) + 1)
    per_frame: dict[int, int] = {}
    for r in rows:
        per_frame[r["frame"]] = per_frame.get(r["frame"], 0) + 1
    times = {r["frame"]: r["time_s"] for r in rows}
    for fr, n in per_frame.items():
        s = int(times[fr])
        secs[s] = max(secs[s], n)
    ax1.step(np.arange(len(secs)), secs, where="post", color="#1f6fb2")
    ax1.set_ylabel("Số mã QR")
    ax1.set_ylim(0, max(1, secs.max()) + 0.5)
    ax1.set_title("Số mã QR trong khung hình theo thời gian")
    for i, ev in enumerate(events):
        ok = ev["status"] == "da_doc"
        ax2.barh(i, max(ev["duration_s"], 0.1), left=ev["start_time_s"], color="#2f9e62" if ok else "#e08a1e")
        label = ev["text"] if ok else "(chưa đọc được)"
        ax2.text(ev["end_time_s"] + 0.4, i, label if len(label) <= 32 else label[:29] + "...", va="center", fontsize=8)
    ax2.set_yticks(range(len(events)), [f"#{e['event_id']}" for e in events], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, duration * 1.22)
    ax2.set_xlabel("Thời gian (giây)")
    ax2.set_title("Các lượt mã QR")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def process_video(
    video_path: str | Path,
    output_dir: str | Path,
    pipeline_cfg: PipelineConfig,
    tracker_cfg: TrackerConfig,
    video_cfg: VideoConfig,
    pipeline: QRRecognitionPipeline | None = None,
    max_frames: int | None = None,
    on_frame: Callable[[int, int, np.ndarray], bool | None] | None = None,
) -> dict[str, Any]:
    """
    Xử lý trọn một video và ghi toàn bộ kết quả vào output_dir/<tên video>/.

    on_frame(chỉ số khung, tổng số khung, ảnh đã vẽ) được gọi sau mỗi khung (dùng cho giao diện);
    trả về False để dừng sớm. Hàm trả về từ điển thống kê (cũng được lưu ra *_summary.json).
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Không mở được video (sai định dạng hoặc thiếu codec): {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1.0 <= fps <= 240.0:
        log.warning("Video không ghi FPS hợp lệ (%s), dùng mặc định 25.", fps)
        fps = 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    if max_frames is not None:
        total = min(total, max_frames) if total else max_frames

    name = video_path.stem
    out_dir = Path(output_dir) / name
    evidence_dir = out_dir / "evidence" if video_cfg.save_evidence and tracker_cfg.enabled else None
    (evidence_dir or out_dir).mkdir(parents=True, exist_ok=True)
    if evidence_dir is not None:
        for old in evidence_dir.glob("id*_f*.jpg"):
            try:
                old.unlink()
            except OSError:
                log.warning("Không xoá được ảnh cũ: %s", old)

    writer = None
    if video_cfg.save_video:
        try:
            writer = VideoSink(out_dir / f"{name}_annotated.mp4", fps, (width, height), video_cfg)
        except (RuntimeError, OSError):
            cap.release()
            raise

    pipe = pipeline or QRRecognitionPipeline(config=pipeline_cfg)
    tracker = QRTracker(tracker_cfg)
    book = EventBook(fps, evidence_dir)
    rows: list[dict[str, Any]] = []
    stage = {"preprocessing": 0.0, "detection": 0.0, "ml_classification": 0.0, "decoding": 0.0, "tracking": 0.0}
    proc_ms: list[float] = []
    failed_frames = 0
    seen_texts: set[str] = set()
    t_start = time.perf_counter()
    idx = -1
    try:
        while max_frames is None or idx + 1 < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            t0 = time.perf_counter()
            try:
                skip = (lambda b, i=idx: tracker.should_skip_decode(b, i)) if tracker_cfg.enabled else None
                results, art = pipe.process(frame, config=pipeline_cfg, skip_decode=skip)
            except (cv2.error, ValueError) as exc:
                failed_frames += 1
                log.warning("Bỏ qua khung %d do lỗi xử lý: %s", idx, exc)
                results, art = [], None

            t1 = time.perf_counter()
            scale = 1.0
            if art is not None:
                scale = frame.shape[1] / float(art["resized"].shape[1])
                for key in stage:
                    stage[key] += art["timings_ms"].get(key, 0.0)
            if tracker_cfg.enabled:
                gray = art["gray"] if art is not None else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                for trk in tracker.update(idx, gray, results):
                    book.close(trk)
                shown = tracker.visible_tracks()
                items = [{
                    "track_id": t.track_id, "box": t.box * scale, "text": t.text, "source": t.source,
                    "score": t.scores[-1] if t.scores else 0.0,
                    "trail": [(int(x * scale), int(y * scale)) for x, y in t.trail],
                } for t in shown]
            else:
                shown = []
                items = [{"track_id": 0, "box": r["box"] * scale, "text": r["text"], "source": "detect",
                          "score": r["score"]} for r in results]
                seen_texts.update(r["text"] for r in results if r["text"])
            t2 = time.perf_counter()
            stage["tracking"] += (t2 - t1) * 1000.0
            proc_ms.append((t2 - t0) * 1000.0)

            for it in items:
                q = np.round(it["box"], 1)
                c = q.mean(axis=0)
                rows.append({
                    "frame": idx, "time_s": round(idx / fps, 3), "track_id": it["track_id"],
                    **{f"{ax}{i + 1}": float(q[i][j]) for i in range(4) for j, ax in enumerate("xy")},
                    "center_x": round(float(c[0]), 1), "center_y": round(float(c[1]), 1),
                    "ml_score": round(float(it["score"]), 3), "source": it["source"], "text": it["text"],
                })
            for trk, it in zip(shown, items):
                book.offer_evidence(trk, frame, it["box"], it["text"])

            if writer is not None or on_frame is not None:
                vis = draw_items(frame, items, video_cfg.draw_trail)
                n_ev = len(book.events) + sum(tracker.is_confirmed(t) for t in tracker.tracks) + len(seen_texts)
                draw_panel(vis, idx / fps, len(items), n_ev, 1000.0 / max(float(np.mean(proc_ms[-25:])), 1e-6))
                if writer is not None:
                    writer.write(vis)
                if on_frame is not None and on_frame(idx, total, vis) is False:
                    break
            if video_cfg.log_every and (idx + 1) % video_cfg.log_every == 0:
                log.info("%s: %d/%s khung, %.1f FPS", name, idx + 1, total or "?", 1000.0 / np.mean(proc_ms))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    wall_s = time.perf_counter() - t_start
    if idx < 0:
        raise ValueError(f"Video không có khung hình nào đọc được: {video_path}")

    for trk in tracker.flush():
        book.close(trk)
    events = book.events if tracker_cfg.enabled else _naive_events(rows, fps)
    events.sort(key=lambda e: (e["start_frame"], e["track_id"]))
    for i, ev in enumerate(events, start=1):
        ev["event_id"] = i

    n = idx + 1
    _write_csv(out_dir / f"{name}_detections.csv", DETECTION_FIELDS, rows)
    _write_csv(out_dir / f"{name}_events.csv", EVENT_FIELDS, events)
    _plot_timeline(out_dir / f"{name}_timeline.png", rows, events, n / fps)
    summary = {
        "video": video_path.name,
        "resolution": f"{width}x{height}",
        "source_fps": round(fps, 3),
        "frames": n,
        "failed_frames": failed_frames,
        "duration_s": round(n / fps, 2),
        "events_total": len(events),
        "events_read": sum(e["status"] == "da_doc" for e in events),
        "unique_payloads": len({e["text"] for e in events if e["text"]}),
        "frames_with_qr": len({r["frame"] for r in rows}),
        "processing_ms_mean": round(float(np.mean(proc_ms)), 2),
        "processing_ms_p95": round(float(np.percentile(proc_ms, 95)), 2),
        "fps_processing": round(1000.0 / float(np.mean(proc_ms)), 2),
        "fps_end_to_end": round(n / wall_s, 2),
        "stage_ms_mean": {k: round(v / n, 2) for k, v in stage.items()},
        "config": {"pipeline": asdict(pipeline_cfg), "tracking": asdict(tracker_cfg), "video": asdict(video_cfg)},
    }
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary

"""
Sinh bộ video kiểm thử MP4 kèm ground truth chính xác cho hệ thống nhận biết mã QR.

Video là VIDEO MÔ PHỎNG: thẻ chứa mã QR thật (đọc được) được chiếu phối cảnh 3D lên ảnh/video
nền thật, sau đó thêm mờ chuyển động, thiếu sáng, bóng đổ, nhiễu cảm biến, che khuất và nén H.264.
Vì vị trí từng góc QR được tính từ phép chiếu nên ground truth không có sai số gán nhãn tay.

Đầu ra:
    data/videos/<tên>.mp4
    data/ground_truth/<tên>_boxes.csv    mỗi dòng = 1 mã QR trong 1 khung hình (4 góc, nội dung, cờ visible)
    data/ground_truth/<tên>_events.csv   mỗi dòng = 1 lượt QR xuất hiện (nội dung, khung đầu/cuối)

Chạy:
    python tools/make_test_videos.py                 # tạo cả 3 video
    python tools/make_test_videos.py --only video_01
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.video_processor import load_path_config

_PATHS = load_path_config("config/config.json")
BG_DIR = ROOT / "data" / "backgrounds"
VIDEO_DIR = _PATHS.resolve("videos_dir")
GT_DIR = _PATHS.resolve("ground_truth_dir")

W, H, FPS = 1280, 720, 25
FOCAL = 1100.0
SUBFRAMES = 4  # số vị trí con trong một lần phơi sáng để tạo mờ chuyển động


@dataclass
class Card:
    """Một lượt xuất hiện của thẻ QR (hoặc vật gây nhiễu nếu payload rỗng)."""

    payload: str
    condition: str
    start: float
    end: float
    p0: tuple[float, float]              # tâm thẻ lúc đầu (theo tỷ lệ khung hình)
    p1: tuple[float, float]              # tâm thẻ lúc cuối
    size: tuple[float, float] = (230, 230)  # cạnh vùng mã QR (pixel) lúc đầu / cuối
    yaw: tuple[float, float] = (0, 0)
    pitch: tuple[float, float] = (0, 0)
    roll: tuple[float, float] = (0, 0)
    shake: float = 0.0                   # biên độ rung lắc (pixel)
    shake_hz: float = 1.5
    defocus: float = 0.0
    occlude: float = 0.0                 # phần mã QR bị ngón tay che (theo cạnh)
    distractor: str = ""
    invert: bool = False                 # mã QR đảo màu (nét trắng trên nền đen)


@dataclass
class Scene:
    """Điều kiện nền và ánh sáng của một đoạn thời gian."""

    start: float
    end: float
    background: str
    gain: float = 1.0
    shadow: float = 0.0
    noise: float = 3.0
    salt_pepper: float = 0.0


@dataclass
class VideoSpec:
    name: str
    duration: float
    seed: int
    scenes: list[Scene] = field(default_factory=list)
    cards: list[Card] = field(default_factory=list)


def _imread(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh nền: {path}")
    return img


def make_qr_texture(card: Card) -> tuple[np.ndarray, float]:
    """Trả về (ảnh thẻ vuông, tỷ lệ cạnh mã QR / cạnh thẻ). Lề trắng 4 module theo chuẩn."""
    params = cv2.QRCodeEncoder_Params()
    params.correction_level = cv2.QRCODE_ENCODER_CORRECT_LEVEL_M
    raw = cv2.QRCodeEncoder_create(params).encode(card.payload)
    dark = np.argwhere(raw < 128)
    (y0, x0), (y1, x1) = dark.min(axis=0), dark.max(axis=0) + 1
    code = raw[y0:y1, x0:x1]
    n = code.shape[0]
    total = n + 8
    grid = np.full((total, total), 242, np.uint8)
    grid[4:4 + n, 4:4 + n] = np.where(code < 128, 22, 242)
    if card.invert:
        grid = (264 - grid.astype(np.int16)).astype(np.uint8)
    scale = max(4, 720 // total)
    tex = cv2.resize(grid, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR), n / total


def make_distractor_texture(kind: str, rng: np.random.Generator) -> np.ndarray:
    """Vật gây nhiễu: bàn cờ, ô sudoku, trang chữ, mã vạch 1D hoặc ô vuông lồng nhau."""
    if kind == "chessboard":
        return cv2.resize(_imread(BG_DIR / "chessboard.png")[60:1180, 80:1560], (700, 700))
    if kind == "sudoku":
        return cv2.resize(_imread(BG_DIR / "sudoku.png")[20:540, 40:540], (700, 700))
    if kind == "text":
        return cv2.resize(_imread(BG_DIR / "imageTextN.png"), (700, 700))
    canvas = np.full((700, 700, 3), 240, np.uint8)
    if kind == "barcode":
        x = 70
        while x < 620:
            w = int(rng.choice([6, 6, 12, 18]))
            cv2.rectangle(canvas, (x, 160), (x + w, 540), (20, 20, 20), -1)
            x += w + int(rng.choice([6, 12, 18]))
        return canvas
    # "squares": ba ô vuông lồng nhau giống finder pattern nhưng không có dữ liệu QR
    for cx, cy in [(170, 170), (530, 170), (170, 530)]:
        cv2.rectangle(canvas, (cx - 105, cy - 105), (cx + 105, cy + 105), (20, 20, 20), -1)
        cv2.rectangle(canvas, (cx - 75, cy - 75), (cx + 75, cy + 75), (240, 240, 240), -1)
        cv2.rectangle(canvas, (cx - 45, cy - 45), (cx + 45, cy + 45), (20, 20, 20), -1)
    return canvas


def _lerp(pair: tuple[float, float], u: float) -> float:
    return pair[0] + (pair[1] - pair[0]) * u


def card_pose(card: Card, t: float) -> np.ndarray:
    """Phép chiếu H (3x3) đưa toạ độ mặt thẻ (đơn vị: cạnh mã QR, gốc ở tâm) lên ảnh."""
    u = float(np.clip((t - card.start) / (card.end - card.start), 0, 1))
    size = _lerp(card.size, u)
    yaw, pitch, roll = (np.radians(_lerp(a, u)) for a in (card.yaw, card.pitch, card.roll))
    cx = _lerp((card.p0[0], card.p1[0]), u) * W
    cy = _lerp((card.p0[1], card.p1[1]), u) * H
    phase = 2 * np.pi * card.shake_hz * t
    cx += card.shake * np.sin(phase)
    cy += 0.6 * card.shake * np.sin(1.7 * phase + 0.8)

    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    rz = np.array([[np.cos(roll), -np.sin(roll), 0], [np.sin(roll), np.cos(roll), 0], [0, 0, 1]])
    rot = rx @ ry @ rz
    depth = FOCAL / size
    trans = np.array([(cx - W / 2) * depth / FOCAL, (cy - H / 2) * depth / FOCAL, depth])
    cam = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1]])
    return cam @ np.column_stack([rot[:, 0], rot[:, 1], trans])


def project(hom: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = (hom @ np.column_stack([pts, np.ones(len(pts))]).T).T
    return q[:, :2] / q[:, 2:]


CODE_CORNERS = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])


class Background:
    """Nền thật: ảnh tĩnh lia/zoom chậm, hoặc video người đi bộ phóng lên 720p."""

    def __init__(self, name: str) -> None:
        path = BG_DIR / name
        self.cap = cv2.VideoCapture(str(path)) if path.suffix == ".mp4" else None
        self.img = None if self.cap is not None else _imread(path)

    def frame(self, t: float) -> np.ndarray:
        if self.cap is not None:
            ok, img = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = self.cap.read()
            dx = dy = 0.5
            zoom = 1.0
        else:
            img = self.img
            dx = 0.5 + 0.45 * np.sin(0.23 * t)
            dy = 0.5 + 0.45 * np.cos(0.17 * t)
            zoom = 1.18
        h, w = img.shape[:2]
        crop_w = min(w, h * W / H) / zoom
        crop_h = crop_w * H / W
        x0, y0 = dx * (w - crop_w), dy * (h - crop_h)
        s = W / crop_w
        mat = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]])
        return cv2.warpAffine(img, mat, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _render_card(frame: np.ndarray, card: Card, tex: np.ndarray, ratio: float, t: float) -> np.ndarray:
    """Vẽ thẻ lên khung hình (khử răng cưa x2, cộng trung bình các vị trí con khi phơi sáng)."""
    half = 0.5 / ratio
    outer = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    times = [t + 0.5 / FPS * (k / (SUBFRAMES - 1) - 0.5) for k in range(SUBFRAMES)]
    homs = [card_pose(card, ti) for ti in times]
    quads = [project(h, outer) for h in homs]
    allq = np.vstack(quads)
    x0, y0 = np.floor(np.maximum(allq.min(axis=0) - 8, 0)).astype(int)
    x1, y1 = np.ceil(np.minimum(allq.max(axis=0) + 8, [W, H])).astype(int)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return frame
    rw, rh = x1 - x0, y1 - y0
    acc = np.zeros((rh, rw, 4), np.float32)
    th, tw = tex.shape[:2]
    tex_a = np.dstack([tex, np.full((th, tw), 255, np.uint8)])
    longest = max(np.linalg.norm(quads[0][i] - quads[0][(i + 1) % 4]) for i in range(4))
    shrink = max(1.0, tw / (2.0 * longest))
    if shrink > 1.0:
        tex_a = cv2.resize(tex_a, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
        th, tw = tex_a.shape[:2]
    src = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], np.float32)
    for quad in quads:
        dst = ((quad - [x0, y0]) * 2).astype(np.float32)
        big = cv2.warpPerspective(tex_a, cv2.getPerspectiveTransform(src, dst), (rw * 2, rh * 2))
        acc += cv2.resize(big, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
    acc /= len(quads)

    if card.occlude > 0:
        # "Ngón tay" che từ cạnh phải vào mã QR
        hom = homs[len(homs) // 2]
        tip = project(hom, np.array([[0.5 - card.occlude, 0.12], [0.95, 0.30], [0.60, 0.12]])) - [x0, y0]
        thick = int(0.17 * np.linalg.norm(quads[0][1] - quads[0][0]))
        layer = np.zeros((rh, rw), np.uint8)
        cv2.line(layer, tuple(int(v) for v in tip[0]), tuple(int(v) for v in tip[1]), 255, thick, cv2.LINE_AA)
        m = (cv2.GaussianBlur(layer, (5, 5), 0).astype(np.float32) / 255.0)[..., None]
        acc[..., :3] = acc[..., :3] * (1 - m) + np.array([128, 160, 205], np.float32) * m
        acc[..., 3:] = np.maximum(acc[..., 3:], m * 255)

    if card.defocus > 0:
        acc = cv2.GaussianBlur(acc, (0, 0), card.defocus)
    alpha = acc[..., 3:] / 255.0
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    # warpPerspective nền 0 nên màu đã nhân sẵn alpha
    frame[y0:y1, x0:x1] = np.clip(roi * (1 - alpha) + acc[..., :3], 0, 255).astype(np.uint8)
    return frame


def _apply_scene(frame: np.ndarray, sc: Scene, rng: np.random.Generator) -> np.ndarray:
    out = frame.astype(np.float32) * sc.gain
    if sc.shadow > 0:
        xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :] + 0.5 * np.linspace(-1, 1, H, dtype=np.float32)[:, None]
        edge = 1.0 / (1.0 + np.exp(-xx * 14))
        out *= (1.0 - sc.shadow * edge)[..., None]
    out += (rng.standard_normal((H, W, 1), dtype=np.float32) * sc.noise)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if sc.salt_pepper > 0:
        r = rng.random((H, W), dtype=np.float32)
        out[r < sc.salt_pepper / 2] = 0
        out[r > 1 - sc.salt_pepper / 2] = 255
    return out


class H264Writer:
    """Ghi MP4: dùng ffmpeg (H.264) nếu có, ngược lại dùng OpenCV mp4v."""

    def __init__(self, path: Path) -> None:
        self.proc = None
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                   "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-b:v", "3500k", "-maxrate", "5000k", "-bufsize", "7000k",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    def write(self, frame: np.ndarray) -> None:
        if self.proc is not None:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.vw.write(frame)

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.vw.release()


def build_specs() -> list[VideoSpec]:
    """Kịch bản của 3 video. video_01 dùng để tinh chỉnh; video_02, video_03 chỉ dùng để kiểm thử."""
    v1 = VideoSpec("video_01", 70, 101)
    v1.scenes = [
        Scene(0, 14, "rgbd-color.jpg"),
        Scene(14, 28, "leuvenA.jpg", gain=0.42, noise=7),
        Scene(28, 42, "stuff.jpg", shadow=0.62),
        Scene(42, 56, "building.jpg", noise=5, salt_pepper=0.012),
        Scene(56, 70, "pedestrians.mp4"),
    ]
    v1.cards = [
        Card("https://hcmus.edu.vn", "chuan", 0.6, 6.4, (.30, .50), (.52, .48), (230, 260), (0, 12), (0, 5)),
        Card("SP-0001|But bi xanh|5000", "nghieng", 7.0, 13.4, (.35, .5), (.62, .5), (250, 260), (-20, 48), (10, -15)),
        Card("PHONG-THI-NGHIEM-DTVT-A301", "thieu_sang", 14.6, 20.6, (.62, .5), (.4, .5), (240, 250), (15, -15), (0, 10)),
        Card("https://github.com/opencv/opencv", "thieu_sang", 21.2, 27.4, (.3, .42), (.6, .6), (220, 250), (0, 20), (0, 0), (0, 60)),
        Card("SV-23200139", "bong_do", 28.6, 34.4, (.38, .5), (.66, .5), (230, 230), (0, 10), (0, 0)),
        Card("", "gay_nhieu", 35.0, 41.4, (.28, .5), (.36, .5), (300, 320), (0, 25), distractor="chessboard"),
        Card("VE-XEM-PHIM-A12-20H30", "bong_do", 35.2, 41.6, (.74, .5), (.60, .5), (210, 230), (-20, 10), (5, 0)),
        Card("KHO-B2-KE-07", "nhieu", 42.6, 48.6, (.32, .5), (.55, .5), (220, 240), (0, 15), (0, 0), (0, 25)),
        Card("https://vi.wikipedia.org/wiki/QR", "nhieu", 49.2, 55.4, (.66, .5), (.4, .5), (250, 250), (10, -20), (0, 0)),
        Card("DON-HANG-88213", "rung_lac", 56.6, 62.6, (.40, .5), (.55, .5), (220, 230), (0, 10), shake=48, shake_hz=1.3),
        Card("MA-SO-XE-59X3-12345", "xa_nho", 63.2, 69.4, (.30, .45), (.62, .5), (150, 72), (0, 10)),
        Card("CONG-RA-VAO-SO-2", "nhieu_ma", 63.2, 69.4, (.72, .5), (.84, .5), (180, 200), (0, -15)),
    ]

    v2 = VideoSpec("video_02", 76, 202)
    v2.scenes = [
        Scene(0, 15, "pedestrians.mp4"),
        Scene(15, 30, "castle.jpg", gain=0.36, noise=8),
        Scene(30, 46, "rgbd-color.jpg", shadow=0.66, noise=4),
        Scene(46, 61, "board.jpg"),
        Scene(61, 76, "leuvenA.jpg", noise=6, salt_pepper=0.018),
    ]
    v2.cards = [
        Card("https://www.hcmus.edu.vn/tuyen-sinh", "chuan", 0.6, 7.0, (.62, .45), (.40, .52), (240, 250), (8, -14), (0, 8)),
        Card("SP-0147|Dien tro 10k|200", "nghieng", 7.8, 14.4, (.40, .5), (.60, .5), (260, 240), (30, -52), (-12, 14)),
        Card("PHIEU-MUON-SACH-2026-0931", "thieu_sang", 15.6, 22.0, (.36, .5), (.58, .48), (230, 250), (-18, 18), (6, -6)),
        Card("TAI-SAN-OSC-DS1054Z", "thieu_sang", 22.8, 29.4, (.66, .52), (.42, .5), (210, 190), (0, -28), (0, 0), (0, -80)),
        Card("BAN-SO-12", "bong_do", 30.6, 37.4, (.32, .5), (.64, .5), (220, 230), (0, 16), (0, 6)),
        Card("", "gay_nhieu", 38.2, 45.4, (.27, .5), (.33, .5), (330, 330), (0, 20), distractor="sudoku"),
        Card("https://docs.python.org/3/", "bong_do", 38.2, 45.4, (.76, .5), (.62, .5), (210, 220), (-24, 6), (0, 0)),
        Card("VACCINE-LO-7781", "nhieu_ma", 46.6, 53.2, (.20, .5), (.26, .5), (200, 210), (0, 14)),
        Card("VACCINE-LO-7782", "nhieu_ma", 46.6, 53.2, (.50, .5), (.52, .5), (200, 205), (0, -10)),
        Card("VACCINE-LO-7783", "nhieu_ma", 46.6, 53.2, (.80, .5), (.78, .5), (200, 210), (0, -18)),
        Card("THE-GUI-XE-0456", "che_khuat", 54.0, 60.4, (.42, .5), (.56, .5), (250, 260), (0, 10), occlude=0.20),
        Card("GHE-C07-RAP-3", "nhieu", 61.6, 68.0, (.64, .5), (.42, .5), (230, 230), (12, -18), (0, 0), (0, 40)),
        Card("https://opencv.org", "nhieu", 68.8, 75.4, (.34, .5), (.60, .5), (210, 240), (-10, 22), (8, 0)),
    ]

    v3 = VideoSpec("video_03", 76, 303)
    v3.scenes = [
        Scene(0, 16, "building.jpg"),
        Scene(16, 32, "pedestrians.mp4", gain=0.7, noise=5),
        Scene(32, 47, "stuff.jpg", gain=0.30, noise=9),
        Scene(47, 62, "castle.jpg", shadow=0.70, noise=5),
        Scene(62, 76, "board.jpg", noise=4),
    ]
    v3.cards = [
        Card("DON-HANG-90177", "rung_lac", 0.6, 7.6, (.42, .5), (.58, .5), (220, 230), (0, 12), shake=60, shake_hz=1.5),
        Card("TRAM-BUS-Q5-018", "xa_nho", 8.4, 15.6, (.36, .5), (.62, .48), (160, 58), (0, 12)),
        Card("THIET-BI-MAY-CHIEU-E204", "mo_net", 16.6, 23.4, (.60, .5), (.42, .5), (230, 240), (0, 14), defocus=2.6),
        Card("KIEN-HANG-VN-552190", "xoay", 24.2, 31.4, (.40, .5), (.58, .5), (220, 230), (10, -10), (0, 0), (0, 360)),
        Card("HOA-DON-0000427", "thieu_sang", 32.6, 39.2, (.36, .5), (.56, .5), (230, 230), (0, 22), (0, 8)),
        Card("https://streamlit.io", "nghieng", 40.0, 46.4, (.60, .5), (.44, .5), (250, 250), (-35, 56), (0, 12)),
        Card("", "gay_nhieu", 47.4, 54.2, (.26, .5), (.30, .5), (260, 280), (0, 12), distractor="squares"),
        Card("MAU-XET-NGHIEM-3391", "bong_do", 47.4, 54.2, (.74, .5), (.56, .5), (220, 230), (-14, 14), (0, 0)),
        Card("", "gay_nhieu", 55.0, 61.4, (.70, .5), (.74, .5), (280, 280), (0, -15), distractor="barcode"),
        Card("CA-PHE-TRUNG-NGUYEN-250G", "dao_mau", 55.0, 61.4, (.28, .5), (.36, .5), (220, 230), (0, 10), invert=True),
        Card("VE-TAU-SE1-TOA5-GHE32", "che_khuat", 62.6, 68.6, (.56, .5), (.42, .5), (260, 260), (8, -8), occlude=0.30),
        Card("NHA-THUOC-LO-A1", "nhieu_ma", 69.2, 75.4, (.24, .5), (.34, .5), (190, 210), (0, 20)),
        Card("NHA-THUOC-LO-A2", "nhieu_ma", 69.2, 75.4, (.76, .5), (.66, .5), (190, 210), (0, -20)),
    ]
    return [v1, v2, v3]


def render_video(spec: VideoSpec) -> None:
    rng = np.random.default_rng(spec.seed)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)
    textures = [
        (make_distractor_texture(c.distractor, rng), 0.92) if c.distractor else make_qr_texture(c)
        for c in spec.cards
    ]
    bgs = [Background(s.background) for s in spec.scenes]
    writer = H264Writer(VIDEO_DIR / f"{spec.name}.mp4")
    box_rows: list[list] = []
    for i in range(int(spec.duration * FPS)):
        t = i / FPS
        s_idx = next(k for k, s in enumerate(spec.scenes) if s.start <= t < s.end)
        frame = bgs[s_idx].frame(t)
        for idx, card in enumerate(spec.cards):
            if not card.start <= t < card.end:
                continue
            frame = _render_card(frame, card, *textures[idx], t)
            if card.payload:
                quad = project(card_pose(card, t), CODE_CORNERS)
                inside = bool(np.all((quad >= 0) & (quad < [W, H])))
                box_rows.append([i, idx, card.payload, card.condition, int(inside), *np.round(quad.ravel(), 1)])
        writer.write(_apply_scene(frame, spec.scenes[s_idx], rng))
    writer.close()

    with open(GT_DIR / f"{spec.name}_boxes.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["frame", "gt_id", "payload", "condition", "visible",
                    "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"])
        w.writerows(box_rows)
    with open(GT_DIR / f"{spec.name}_events.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["gt_id", "payload", "condition", "start_frame", "end_frame"])
        for idx, card in enumerate(spec.cards):
            fr = [r[0] for r in box_rows if r[1] == idx]
            if fr:
                w.writerow([idx, card.payload, card.condition, min(fr), max(fr)])
    print(f"[OK] {spec.name}: {int(spec.duration * FPS)} khung, {len(box_rows)} nhãn hộp, "
          f"{sum(1 for c in spec.cards if c.payload)} lượt QR")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sinh video kiểm thử QR kèm ground truth")
    ap.add_argument("--only", help="Chỉ sinh một video, ví dụ video_01")
    args = ap.parse_args()
    for spec in build_specs():
        if args.only is None or spec.name == args.only:
            render_video(spec)


if __name__ == "__main__":
    main()

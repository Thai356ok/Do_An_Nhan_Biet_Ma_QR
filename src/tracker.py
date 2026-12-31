"""
Theo dõi nhiều mã QR qua các khung hình video (QR Tracking & Temporal Voting).

Ý tưởng:
1. Ghép phát hiện mới với track cũ theo IoU / khoảng cách tâm, dự phòng bằng nội dung giải mã.
2. Bỏ phiếu nội dung (voting) qua nhiều khung để chuỗi kết quả ổn định.
3. Khung nào bộ phát hiện bỏ sót (mờ chuyển động, che khuất) thì dùng quang lưu Lucas-Kanade
   kết hợp homography RANSAC để suy ra vị trí mã QR từ khung trước.
4. Mã đã đọc ổn định thì không giải mã lại ở mọi khung, giúp giảm thời gian xử lý.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class TrackerConfig:
    """Tham số bộ theo dõi (mục "tracking" trong config/config.json)."""

    enabled: bool = True
    min_iou: float = 0.20
    max_center_dist: float = 0.60     # tính theo cạnh mã QR
    min_hits_unread: int = 5          # số khung tối thiểu để công nhận mã chưa đọc được
    max_lost_frames: int = 20         # mất quá số khung này thì kết thúc lượt
    max_flow_frames: int = 15         # số khung liên tiếp tối đa được suy ra bằng quang lưu
    min_flow_inliers: int = 12
    min_flow_similarity: float = 0.55  # tương quan (NCC) giữa mảnh QR suy ra và mảnh gần nhất
    min_relink_similarity: float = 0.80  # NCC tối thiểu để nối lại track đã mất khi chưa đọc được nội dung
    stable_votes: int = 3             # đủ số phiếu này thì nội dung coi là ổn định
    redecode_interval: int = 10       # số khung giữa hai lần giải mã lại khi đã ổn định


def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU chính xác giữa hai tứ giác lồi."""
    qa = cv2.convexHull(np.asarray(a, dtype=np.float32).reshape(-1, 2))
    qb = cv2.convexHull(np.asarray(b, dtype=np.float32).reshape(-1, 2))
    inter = float(cv2.intersectConvexConvex(qa, qb)[0])
    union = float(cv2.contourArea(qa) + cv2.contourArea(qb)) - inter
    return inter / union if union > 1e-6 else 0.0


def quad_side(quad: np.ndarray) -> float:
    """Cạnh trung bình của tứ giác."""
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    return float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]))


@dataclass
class Track:
    """Trạng thái của một lượt mã QR."""

    track_id: int
    box: np.ndarray
    first_frame: int
    last_frame: int                   # khung cuối cùng có vị trí (phát hiện hoặc quang lưu)
    votes: Counter = field(default_factory=Counter)
    hits: int = 0
    flow_total: int = 0
    flow_streak: int = 0
    lost: int = 0
    last_decode: int = -10_000
    scores: list[float] = field(default_factory=list)
    trail: list[tuple[int, int]] = field(default_factory=list)
    source: str = "detect"            # "detect" hoặc "flow"
    patch: np.ndarray | None = None

    @property
    def text(self) -> str:
        return self.votes.most_common(1)[0][0] if self.votes else ""

    @property
    def vote_ratio(self) -> float:
        total = sum(self.votes.values())
        return self.votes.most_common(1)[0][1] / total if total else 0.0


class QRTracker:
    """Bộ theo dõi nhiều mã QR, cập nhật tuần tự theo từng khung hình."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.cfg = config or TrackerConfig()
        self.tracks: list[Track] = []
        self._next_id = 1
        self._prev_gray: np.ndarray | None = None

    # ---------------------------------------------------------------- truy vấn
    def is_confirmed(self, trk: Track) -> bool:
        """Đọc được nội dung thì công nhận ngay; chưa đọc được thì cần đủ số khung."""
        return bool(trk.votes) or trk.hits >= self.cfg.min_hits_unread

    def visible_tracks(self) -> list[Track]:
        """Các track đã công nhận và có vị trí ở khung hiện tại."""
        return [t for t in self.tracks if t.lost == 0 and self.is_confirmed(t)]

    def should_skip_decode(self, box: np.ndarray, frame_idx: int) -> bool:
        """True nếu vùng này thuộc một track đã đọc ổn định và chưa tới lượt kiểm tra lại."""
        for trk in self.tracks:
            if sum(trk.votes.values()) < self.cfg.stable_votes:
                continue
            if frame_idx - trk.last_decode >= self.cfg.redecode_interval:
                continue
            if quad_iou(trk.box, box) >= 0.5:
                return True
        return False

    # ---------------------------------------------------------------- cập nhật
    def update(self, frame_idx: int, gray: np.ndarray, detections: list[dict[str, Any]]) -> list[Track]:
        """Cập nhật track với các phát hiện của khung hiện tại; trả về các track vừa kết thúc."""
        detections = self._suppress_duplicates(detections)
        free_det = set(range(len(detections)))
        free_trk = set(range(len(self.tracks)))

        for t_i, d_i in self._match(detections, gray):
            if t_i in free_trk and d_i in free_det:
                self._assign(self.tracks[t_i], detections[d_i], frame_idx, gray)
                free_trk.discard(t_i)
                free_det.discard(d_i)

        for t_i in free_trk:
            self._bridge_or_lose(self.tracks[t_i], frame_idx, gray)

        for d_i in sorted(free_det):
            det = detections[d_i]
            trk = Track(self._next_id, det["box"], frame_idx, frame_idx)
            self._next_id += 1
            self._assign(trk, det, frame_idx, gray)
            self.tracks.append(trk)

        ended = [t for t in self.tracks if t.lost > self.cfg.max_lost_frames]
        self.tracks = [t for t in self.tracks if t.lost <= self.cfg.max_lost_frames]
        self._prev_gray = gray
        return [t for t in ended if self.is_confirmed(t)]

    def flush(self) -> list[Track]:
        """Kết thúc video: trả về mọi track còn lại đã được công nhận."""
        remaining = [t for t in self.tracks if self.is_confirmed(t)]
        self.tracks = []
        return remaining

    # ---------------------------------------------------------------- nội bộ
    @staticmethod
    def _suppress_duplicates(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Một mã QR đôi khi sinh hai khung ứng viên lệch nhau: chỉ giữ khung đáng tin nhất."""
        ranked = sorted(detections, key=lambda d: (bool(d.get("text")), float(d.get("score", 0.0))), reverse=True)
        kept: list[dict[str, Any]] = []
        for det in ranked:
            text = det.get("text", "")
            same = any(
                quad_iou(det["box"], k["box"]) > 0.1 and (not text or not k.get("text") or text == k["text"])
                for k in kept
            )
            if not same:
                kept.append(det)
        return kept

    def _match(self, detections: list[dict[str, Any]], gray: np.ndarray) -> list[tuple[int, int]]:
        """Danh sách cặp (track, phát hiện) xếp từ tốt đến kém; hàm gọi lấy tham lam."""
        pairs: list[tuple[float, int, int]] = []
        for t_i, trk in enumerate(self.tracks):
            side = max(quad_side(trk.box), 1.0)
            center = trk.box.mean(axis=0)
            for d_i, det in enumerate(detections):
                text = det.get("text", "")
                conflict = bool(text and trk.votes and text != trk.text)
                if conflict:
                    continue
                # Mã khác xuất hiện đúng chỗ mã cũ vừa biến mất: không được thừa hưởng nội dung cũ
                if trk.lost > 0 and trk.votes and not text and not self._looks_same(trk, det["box"], gray):
                    continue
                iou = quad_iou(trk.box, det["box"])
                dist = float(np.linalg.norm(center - det["box"].mean(axis=0))) / side
                if iou >= self.cfg.min_iou or dist <= self.cfg.max_center_dist:
                    pairs.append((2.0 + iou - 0.1 * dist, t_i, d_i))
                elif text and text == trk.text and dist <= 3.0:
                    pairs.append((1.0 - 0.1 * dist, t_i, d_i))
        pairs.sort(reverse=True)
        return [(t, d) for _, t, d in pairs]

    def _looks_same(self, trk: Track, box: np.ndarray, gray: np.ndarray) -> bool:
        if trk.patch is None:
            return False
        patch = self._sample_patch(gray, np.asarray(box, dtype=np.float32).reshape(4, 2))
        ncc = float(cv2.matchTemplate(patch, trk.patch, cv2.TM_CCOEFF_NORMED)[0, 0])
        return ncc >= self.cfg.min_relink_similarity

    def _assign(self, trk: Track, det: dict[str, Any], frame_idx: int, gray: np.ndarray) -> None:
        trk.box = np.asarray(det["box"], dtype=np.float32).reshape(4, 2)
        trk.last_frame = frame_idx
        trk.hits += 1
        trk.lost = 0
        trk.flow_streak = 0
        trk.source = "detect"
        trk.scores.append(float(det.get("score", 0.0)))
        if det.get("text"):
            trk.votes[det["text"]] += 1
            trk.last_decode = frame_idx
        trk.patch = self._sample_patch(gray, trk.box)
        self._push_trail(trk)

    def _bridge_or_lose(self, trk: Track, frame_idx: int, gray: np.ndarray) -> None:
        """Bộ phát hiện bỏ sót: thử suy ra vị trí bằng quang lưu, không được thì tính là mất."""
        can_flow = trk.lost == 0 and trk.votes and trk.flow_streak < self.cfg.max_flow_frames
        new_box = self._flow_box(trk, gray) if can_flow else None
        if new_box is None:
            trk.lost += 1
            return
        trk.box = new_box
        trk.last_frame = frame_idx
        trk.flow_streak += 1
        trk.flow_total += 1
        trk.source = "flow"
        self._push_trail(trk)

    def _flow_box(self, trk: Track, gray: np.ndarray) -> np.ndarray | None:
        prev = self._prev_gray
        if prev is None or prev.shape != gray.shape:
            return None
        mask = np.zeros(prev.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(trk.box).astype(np.int32), 255)
        pts = cv2.goodFeaturesToTrack(prev, 120, 0.02, 5, mask=mask)
        if pts is None or len(pts) < self.cfg.min_flow_inliers:
            return None
        nxt, st1, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, winSize=(21, 21), maxLevel=3)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, nxt, None, winSize=(21, 21), maxLevel=3)
        err = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (err < 1.5)
        if int(good.sum()) < self.cfg.min_flow_inliers:
            return None
        hom, inl = cv2.findHomography(pts[good], nxt[good], cv2.RANSAC, 3.0)
        if hom is None or int(inl.sum()) < max(self.cfg.min_flow_inliers, 0.6 * int(good.sum())):
            return None
        box = cv2.perspectiveTransform(trk.box.reshape(1, 4, 2), hom).reshape(4, 2).astype(np.float32)
        if not cv2.isContourConvex(box.reshape(-1, 1, 2)):
            return None
        if not 0.7 < quad_side(box) / max(quad_side(trk.box), 1.0) < 1.4:
            return None
        # Mảnh ảnh tại vị trí mới phải còn giống mã QR vừa thấy (tránh bám theo nền khi mã đã rời đi)
        if trk.patch is not None:
            ncc = float(cv2.matchTemplate(self._sample_patch(gray, box), trk.patch, cv2.TM_CCOEFF_NORMED)[0, 0])
            if ncc < self.cfg.min_flow_similarity:
                return None
        return box

    @staticmethod
    def _sample_patch(gray: np.ndarray, box: np.ndarray, size: int = 48) -> np.ndarray:
        dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
        mat = cv2.getPerspectiveTransform(box.astype(np.float32), dst)
        return cv2.warpPerspective(gray, mat, (size, size), borderMode=cv2.BORDER_REPLICATE)

    @staticmethod
    def _push_trail(trk: Track) -> None:
        c = trk.box.mean(axis=0)
        trk.trail.append((int(c[0]), int(c[1])))
        if len(trk.trail) > 40:
            trk.trail.pop(0)

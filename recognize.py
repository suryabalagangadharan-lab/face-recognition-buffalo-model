"""
recognize.py
------------
Real-time face recognition from webcam.

Usage:
    python recognize.py
    python recognize.py --camera 1        # alternate camera
    python recognize.py --threshold 0.45  # relax matching threshold

Pipeline per frame:
    1. RetinaFace  → detect all faces  (deep learning detector)
    2. ArcFace     → embed each face   (deep learning embedder)
    3. Cosine sim  → match vs DB
    4. Tracker     → smooth labels across frames (avoids flicker)
"""

import argparse
import time
import collections
import cv2
import numpy as np

from face_engine import (
    load_engine,
    load_db,
    get_all_faces,
    identify,
    COSINE_THRESHOLD,
)


# ── per-face smoothing tracker ────────────────────────────────────────────────
class LabelSmoother:
    """
    Keeps a rolling vote of the last N predictions for a face region.
    Prevents label flickering between frames.
    """
    def __init__(self, window: int = 8):
        self.window  = window
        self.history = collections.deque(maxlen=window)

    def update(self, name: str) -> str:
        self.history.append(name)
        counts = collections.Counter(self.history)
        return counts.most_common(1)[0][0]


# ── drawing helpers ────────────────────────────────────────────────────────────
KNOWN_COLOR   = (0, 230,  80)
UNKNOWN_COLOR = (0,  60, 220)
TEXT_BG_ALPHA = 0.55


def draw_face(frame, bbox, name, dist, smoothed_name):
    x1, y1, x2, y2 = bbox
    is_known = smoothed_name != "Unknown"
    color    = KNOWN_COLOR if is_known else UNKNOWN_COLOR

    # bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # label background
    label    = f"{smoothed_name}  ({1 - dist:.2f})" if is_known else "Unknown"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    lx, ly   = x1, max(y1 - th - 10, 0)

    overlay  = frame.copy()
    cv2.rectangle(overlay, (lx, ly), (lx + tw + 8, ly + th + 8), color, -1)
    cv2.addWeighted(overlay, TEXT_BG_ALPHA, frame, 1 - TEXT_BG_ALPHA, 0, frame)

    # label text
    cv2.putText(frame, label, (lx + 4, ly + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


def draw_hud(frame, fps, n_faces, db_size):
    h, w = frame.shape[:2]
    info = f"FPS: {fps:.1f}   Faces: {n_faces}   DB: {db_size} person(s)"
    cv2.putText(frame, info, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3)
    cv2.putText(frame, info, (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 230, 200), 1)
    cv2.putText(frame, "Press Q to quit", (w - 180, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)


# ── simple IoU-based face tracker ─────────────────────────────────────────────
def iou(a, b):
    """Intersection over Union for two bboxes [x1,y1,x2,y2]."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (area_a + area_b - inter + 1e-6)


class FaceTracker:
    """
    Lightweight tracker: matches current detections to previous ones by IoU.
    Each track has its own LabelSmoother.
    """
    IOU_THRESH = 0.35

    def __init__(self):
        self.tracks = {}   # track_id → {"bbox": ..., "smoother": LabelSmoother}
        self._next  = 0

    def update(self, detections):
        """
        detections : list of (embedding, bbox, raw_name, raw_dist)
        Returns    : list of (bbox, smoothed_name, dist)
        """
        assigned = {}   # track_id → detection idx
        used_det = set()

        # match detections to existing tracks
        for tid, track in self.tracks.items():
            best_iou, best_d = 0, -1
            for di, (_, bbox, _, _) in enumerate(detections):
                if di in used_det:
                    continue
                score = iou(track["bbox"], bbox)
                if score > best_iou:
                    best_iou, best_d = score, di
            if best_iou >= self.IOU_THRESH and best_d >= 0:
                assigned[tid] = best_d
                used_det.add(best_d)

        # update matched tracks
        new_tracks = {}
        for tid, di in assigned.items():
            _, bbox, name, dist = detections[di]
            smoother = self.tracks[tid]["smoother"]
            smoothed = smoother.update(name)
            new_tracks[tid] = {"bbox": bbox, "smoother": smoother,
                               "smoothed": smoothed, "dist": dist}

        # create new tracks for unmatched detections
        for di, (_, bbox, name, dist) in enumerate(detections):
            if di in used_det:
                continue
            smoother = LabelSmoother()
            smoothed = smoother.update(name)
            new_tracks[self._next] = {"bbox": bbox, "smoother": smoother,
                                      "smoothed": smoothed, "dist": dist}
            self._next += 1

        self.tracks = new_tracks

        return [(t["bbox"], t["smoothed"], t["dist"]) for t in self.tracks.values()]


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Real-time face recognition.")
    parser.add_argument("--camera",    type=int,   default=0,              help="Camera index")
    parser.add_argument("--threshold", type=float, default=COSINE_THRESHOLD, help="Cosine distance threshold")
    parser.add_argument("--skip",      type=int,   default=2,              help="Run detection every N frames (1=every frame, 2=every other)")
    args = parser.parse_args()

    print("\n[Recognize] Loading model and database...")
    app     = load_engine("buffalo_l")
    db      = load_db()
    tracker = FaceTracker()

    if not db:
        print("[Recognize] WARNING: Database is empty! Register faces first with register_face.py")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # override threshold if passed
    import face_engine
    face_engine.COSINE_THRESHOLD = args.threshold

    frame_idx    = 0
    fps_timer    = time.time()
    fps_counter  = 0
    fps          = 0.0
    last_results = []   # cached results for skipped frames

    print("[Recognize] Running. Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        run_detection = (frame_idx % args.skip == 0)

        if run_detection:
            faces = get_all_faces(app, frame)

            raw_detections = []
            for embedding, bbox in faces:
                name, dist = identify(db, embedding)
                raw_detections.append((embedding, bbox, name, dist))

            last_results = tracker.update(raw_detections)

        # draw results
        for bbox, smoothed_name, dist in last_results:
            draw_face(frame, bbox, smoothed_name, dist, smoothed_name)

        # FPS counter
        fps_counter += 1
        if time.time() - fps_timer >= 1.0:
            fps        = fps_counter / (time.time() - fps_timer)
            fps_timer  = time.time()
            fps_counter = 0

        draw_hud(frame, fps, len(last_results), len(db))
        cv2.imshow("Face Recognition  |  buffalo_l (ArcFace + RetinaFace)", frame)

        frame_idx += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[Recognize] Stopped.")


if __name__ == "__main__":
    main()

"""
register_face.py
----------------
Live webcam enrollment.

Usage:
    python register_face.py --name "Alice" --samples 20

Steps:
    1. Opens webcam.
    2. Detects your face in real-time using RetinaFace.
    3. Captures N good embedding samples automatically.
    4. Saves them into face_db.pkl.
"""

import argparse
import time
import cv2
import numpy as np

from face_engine import (
    load_engine,
    load_db,
    save_db,
    add_embedding,
    get_embedding,
)


# ── UI helpers ────────────────────────────────────────────────────────────────
def draw_bbox(frame, bbox, color=(0, 255, 0), label=""):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def draw_status(frame, text, color=(255, 255, 255), y=30):
    cv2.putText(frame, text, (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)   # shadow
    cv2.putText(frame, text, (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)


def draw_progress_bar(frame, current, total, y=60, color=(0, 200, 100)):
    bar_w = 300
    filled = int(bar_w * current / total)
    cv2.rectangle(frame, (10, y), (10 + bar_w, y + 18), (50, 50, 50), -1)
    cv2.rectangle(frame, (10, y), (10 + filled, y + 18), color, -1)
    cv2.putText(frame, f"{current}/{total} samples", (320, y + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Register a face into the database.")
    parser.add_argument("--name",    required=True,       help="Person's name")
    parser.add_argument("--samples", type=int, default=20, help="Number of embedding samples to capture")
    parser.add_argument("--camera",  type=int, default=0,  help="Camera index (default 0)")
    args = parser.parse_args()

    name        = args.name.strip()
    total_needed = args.samples

    print(f"\n[Register] Enrolling: '{name}'  |  Target samples: {total_needed}")

    # ── load model & DB ───────────────────────────────────────────────────────
    app = load_engine("buffalo_l")
    db  = load_db()

    existing = len(db.get(name, []))
    if existing:
        print(f"[Register] '{name}' already has {existing} sample(s). Adding more.")

    # ── open webcam ───────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {args.camera}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    captured     = 0
    last_capture = 0.0
    CAPTURE_INTERVAL = 0.3   # seconds between captures (avoid near-duplicate frames)

    print("[Register] Press  Q  to quit early.")

    while captured < total_needed:
        ret, frame = cap.read()
        if not ret:
            print("[Register] Failed to read frame.")
            break

        display = frame.copy()
        embedding, bbox = get_embedding(app, frame)

        now = time.time()

        if embedding is not None:
            # auto-capture if enough time has passed
            if now - last_capture >= CAPTURE_INTERVAL:
                add_embedding(db, name, embedding)
                captured    += 1
                last_capture = now
                print(f"[Register] Captured {captured}/{total_needed}")

            draw_bbox(display, bbox, color=(0, 255, 0), label=f"Capturing... {captured}/{total_needed}")
            draw_status(display, f"Enrolling: {name}", color=(0, 255, 100))
        else:
            draw_status(display, "No face detected — look at camera", color=(0, 100, 255))

        draw_progress_bar(display, captured, total_needed)
        draw_status(display, "Press Q to quit", color=(200, 200, 200), y=display.shape[0] - 15)

        cv2.imshow("Register Face", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[Register] Quit early.")
            break

    cap.release()
    cv2.destroyAllWindows()

    # ── save ──────────────────────────────────────────────────────────────────
    if captured > 0:
        save_db(db)
        print(f"\n[Register] Done! Saved {captured} sample(s) for '{name}'.")
        print(f"[Register] Total people in DB: {len(db)}  →  {list(db.keys())}")
    else:
        print("[Register] No samples captured. Database unchanged.")


if __name__ == "__main__":
    main()

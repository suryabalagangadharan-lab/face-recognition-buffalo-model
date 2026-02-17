"""
face_engine.py
--------------
Core deep learning engine.
- Detection  : RetinaFace  (deep learning, from InsightFace)
- Embedding  : ArcFace     (ResNet50, buffalo_l pack, from InsightFace)
- Matching   : Cosine similarity
"""

import os
import pickle
import numpy as np
import insightface
from insightface.app import FaceAnalysis


# ── constants ────────────────────────────────────────────────────────────────
DB_PATH          = "face_db.pkl"
COSINE_THRESHOLD = 0.40   # lower  → stricter match  (good starting point)
MIN_FACE_SIZE    = 40      # px — ignore tiny faces


# ── engine init ───────────────────────────────────────────────────────────────
def load_engine(model_pack: str = "buffalo_l") -> FaceAnalysis:
    """
    Load InsightFace FaceAnalysis pipeline.
    buffalo_l  → RetinaFace detector  +  ArcFace ResNet50 embedder
    ctx_id=-1  → CPU inference
    """
    app = FaceAnalysis(
        name=model_pack,
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    print(f"[Engine] Loaded model pack: {model_pack} (CPU)")
    return app


# ── database helpers ──────────────────────────────────────────────────────────
def load_db() -> dict:
    """Load face database from disk. Returns {name: [embedding, ...]}."""
    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as f:
            db = pickle.load(f)
        print(f"[DB] Loaded {sum(len(v) for v in db.values())} embeddings "
              f"for {len(db)} person(s): {list(db.keys())}")
        return db
    print("[DB] No database found — starting fresh.")
    return {}


def save_db(db: dict) -> None:
    """Persist face database to disk."""
    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)
    print(f"[DB] Saved {sum(len(v) for v in db.values())} embeddings "
          f"for {len(db)} person(s).")


def add_embedding(db: dict, name: str, embedding: np.ndarray) -> None:
    """Add one embedding to the in-memory database."""
    db.setdefault(name, []).append(embedding)


# ── embedding helpers ─────────────────────────────────────────────────────────
def get_embedding(app: FaceAnalysis, frame: np.ndarray) -> tuple:
    """
    Detect faces in frame and return (embedding, bbox) of the largest face.
    Returns (None, None) if no face found.

    frame : BGR numpy array (from OpenCV)
    """
    faces = app.get(frame)
    if not faces:
        return None, None

    # pick the largest detected face
    best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    # reject faces that are too small
    w = best.bbox[2] - best.bbox[0]
    h = best.bbox[3] - best.bbox[1]
    if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
        return None, None

    return best.normed_embedding, best.bbox.astype(int)


def get_all_faces(app: FaceAnalysis, frame: np.ndarray) -> list:
    """
    Detect ALL faces in frame.
    Returns list of (embedding, bbox) tuples.
    """
    faces = app.get(frame)
    results = []
    for face in faces:
        w = face.bbox[2] - face.bbox[0]
        h = face.bbox[3] - face.bbox[1]
        if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
            continue
        results.append((face.normed_embedding, face.bbox.astype(int)))
    return results


# ── matching ──────────────────────────────────────────────────────────────────
def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """1 - cosine_similarity.  Range [0, 2].  Smaller = more similar."""
    return 1.0 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))


def identify(db: dict, query_embedding: np.ndarray) -> tuple:
    """
    Compare query_embedding against every stored embedding.
    Returns (name, distance) of best match, or ("Unknown", dist) if above threshold.
    """
    if not db:
        return "Unknown", float("inf")

    best_name = "Unknown"
    best_dist = float("inf")

    for name, embeddings in db.items():
        for emb in embeddings:
            dist = cosine_distance(query_embedding, emb)
            if dist < best_dist:
                best_dist = dist
                best_name = name

    if best_dist > COSINE_THRESHOLD:
        return "Unknown", best_dist

    return best_name, best_dist

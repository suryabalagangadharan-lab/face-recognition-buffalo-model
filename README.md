<<<<<<< HEAD
# Face Recognition — ArcFace + RetinaFace (InsightFace)

A clean, modern real-time face recognition system built entirely on deep learning.

---

## Architecture

| Stage | Model | Description |
|---|---|---|
| **Detection** | RetinaFace | DL face detector — far superior to SSD caffemodel |
| **Embedding** | ArcFace ResNet50 (`buffalo_l`) | 512-dim embeddings, SOTA accuracy |
| **Matching** | Cosine Similarity | No SVM, no retraining when adding new people |
| **Tracking** | IoU + Vote Smoother | Prevents label flickering between frames |

### Why this is better than the old OpenFace repo
- OpenFace gives 128-dim embeddings from a 2015 model
- ArcFace (2018+) gives 512-dim embeddings with angular margin loss — much more discriminative
- RetinaFace detects faces at multiple scales far more reliably than the SSD model
- **No retraining needed** when adding new people — just register and go

---

## Project Structure

```
face_recognition_project/
├── face_engine.py      # Core DL engine (detection + embedding + matching)
├── register_face.py    # Enroll a new person via webcam
├── recognize.py        # Real-time recognition
├── manage_db.py        # Inspect / delete DB entries
├── face_db.pkl         # Auto-generated face database (created on first register)
└── requirements.txt
```

---

## Installation

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# buffalo_l model (~300MB) downloads automatically on first run
```

---

## Usage

### Step 1 — Register a person
```bash
python register_face.py --name "Alice"
# Default: captures 20 samples. Adjust with --samples 30
```
- Look at the camera and move slightly — varied angles help accuracy
- A green box + progress bar shows capture progress
- Captures automatically, no button press needed

### Step 2 — Register more people (repeat for each person)
```bash
python register_face.py --name "Bob" --samples 25
python register_face.py --name "Carol"
```

### Step 3 — Run real-time recognition
```bash
python recognize.py
# Press Q to quit
```

Optional flags:
```bash
python recognize.py --threshold 0.45   # loosen matching (more permissive)
python recognize.py --threshold 0.35   # tighten matching (stricter)
python recognize.py --skip 1           # detect every frame (slower but smoother)
python recognize.py --skip 3           # detect every 3rd frame (faster on slow CPUs)
```

### Manage the database
```bash
python manage_db.py --list             # see all registered people + sample counts
python manage_db.py --delete "Alice"   # remove a person
python manage_db.py --test             # snapshot test: see raw distances vs DB
python manage_db.py --clear            # wipe everything
```

---

## Tuning Tips

### Recognition is wrong or flipping
- Register more samples: `--samples 40`
- Try varied angles, lighting, and expressions during registration
- Tighten threshold: `--threshold 0.35`

### Too many "Unknown" results
- Loosen threshold: `--threshold 0.45`
- Make sure you registered with good lighting similar to recognition conditions

### FPS is too low on CPU
- Use `--skip 2` or `--skip 3` to run detection on alternate frames
- The tracker maintains smooth boxes on skipped frames

### Checking raw distances
```bash
python manage_db.py --test
```
This shows you the actual cosine distances so you can tune the threshold precisely.

---

## Cosine Distance Reference

| Distance | Meaning |
|---|---|
| 0.0 – 0.25 | Very confident same person |
| 0.25 – 0.40 | Likely same person (default threshold: 0.40) |
| 0.40 – 0.60 | Uncertain |
| 0.60 + | Different person |
=======
# Face-recognition-using-deep-learning-method-with-RetinaFace-ArcFace-Buffalo_L
>>>>>>> c3eb66262c8fb455428e8f473aa4d87b45f78eff

"""
manage_db.py
------------
Utility to inspect and manage the face database.

Usage:
    python manage_db.py --list                     # show all registered people
    python manage_db.py --delete "Alice"           # remove a person
    python manage_db.py --test                     # test recognition from webcam snapshot
    python manage_db.py --clear                    # wipe entire database
"""

import argparse
import cv2
import numpy as np

from face_engine import (
    load_engine,
    load_db,
    save_db,
    get_embedding,
    get_all_faces,
    identify,
    cosine_distance,
)


def cmd_list(db):
    if not db:
        print("Database is empty.")
        return
    print(f"\n{'Name':<25} {'Samples':>8}")
    print("-" * 35)
    for name, embs in sorted(db.items()):
        print(f"{name:<25} {len(embs):>8}")
    print(f"\nTotal: {len(db)} person(s), "
          f"{sum(len(v) for v in db.values())} embeddings")


def cmd_delete(db, name):
    if name not in db:
        print(f"'{name}' not found in database.")
        return
    n = len(db[name])
    del db[name]
    save_db(db)
    print(f"Deleted '{name}' ({n} sample(s)).")


def cmd_clear(db):
    confirm = input("This will delete ALL entries. Type YES to confirm: ")
    if confirm.strip() == "YES":
        db.clear()
        save_db(db)
        print("Database cleared.")
    else:
        print("Cancelled.")


def cmd_test(db):
    """Capture one frame from webcam and show top-3 matches for each detected face."""
    print("\n[Test] Press SPACE to capture, Q to quit.")
    app = load_engine("buffalo_l")
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.putText(frame, "Press SPACE to test | Q to quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2)
        cv2.imshow("Test DB", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            snapshot = frame.copy()
            break
        if key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return

    cap.release()
    cv2.destroyAllWindows()

    faces = get_all_faces(app, snapshot)
    if not faces:
        print("[Test] No faces detected in snapshot.")
        return

    print(f"\n[Test] Detected {len(faces)} face(s):\n")
    for i, (emb, bbox) in enumerate(faces):
        print(f"  Face #{i+1}  bbox={bbox.tolist()}")
        if not db:
            print("    DB empty — nothing to compare.")
            continue
        # compute distances to all people
        scores = []
        for name, embeddings in db.items():
            dists = [cosine_distance(emb, e) for e in embeddings]
            scores.append((name, min(dists), np.mean(dists)))
        scores.sort(key=lambda x: x[1])
        print(f"  {'Name':<20} {'Min dist':>10}  {'Mean dist':>10}")
        print(f"  {'-'*44}")
        for name, min_d, mean_d in scores[:5]:
            flag = " ← MATCH" if min_d < 0.40 else ""
            print(f"  {name:<20} {min_d:>10.4f}  {mean_d:>10.4f}{flag}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Face DB manager.")
    parser.add_argument("--list",   action="store_true",  help="List all registered people")
    parser.add_argument("--delete", metavar="NAME",       help="Delete a person by name")
    parser.add_argument("--test",   action="store_true",  help="Snapshot test from webcam")
    parser.add_argument("--clear",  action="store_true",  help="Wipe entire database")
    args = parser.parse_args()

    db = load_db()

    if args.list:
        cmd_list(db)
    elif args.delete:
        cmd_delete(db, args.delete)
    elif args.test:
        cmd_test(db)
    elif args.clear:
        cmd_clear(db)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

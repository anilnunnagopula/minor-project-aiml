# =============================================================================
# recognize.py
# PURPOSE: Open the webcam, recognise faces in real time by comparing them
#          against saved encodings, and mark attendance via db.py.
#
# HOW IT WORKS:
#   1. Load face encodings from encodings/encodings.pkl.
#   2. Open the webcam and read frames in a loop.
#   3. For every frame, detect faces and compute encodings.
#   4. Compare each detected face with all known encodings using Euclidean
#      distance (face_recognition.compare_faces).
#   5. Known face  → mark attendance (name, date, time) via db.py.
#   6. Unknown face → log snapshot image to unknown_faces/ via db.py.
#   7. Prevent duplicate entries – each person is marked once per session.
# =============================================================================

import face_recognition   # Face encoding and comparison
import cv2                # Webcam and image processing
import pickle             # To load saved encodings
import os                 # File/path operations
import numpy as np        # For per-person distance computation
import pandas as pd       # For reading and displaying attendance records
from datetime import datetime

from db import mark_attendance, save_unknown_face   # Our database helper

# ─── Configuration ───────────────────────────────────────────────────────────
ENCODINGS_FILE = os.path.join("encodings", "encodings.pkl")

# Tolerance: lower = stricter (0.40–0.45 is tight but accurate)
TOLERANCE = 0.45

# Minimum face size in the SMALL (1/4 scale) frame.
# At 1/4 scale a 640x480 feed → 160x120.
# A real face should be at least 40px tall in the small frame.
# This kills false detections from background patterns.
MIN_FACE_HEIGHT = 40   # pixels in the small frame

# Process every Nth frame to keep CPU usage low on slower machines
PROCESS_EVERY_N_FRAMES = 2
# ─────────────────────────────────────────────────────────────────────────────


def load_encodings():
    """Load face encodings from the pickle file saved by train.py."""
    if not os.path.exists(ENCODINGS_FILE):
        print(f"[ERROR] Encodings file '{ENCODINGS_FILE}' not found.")
        print("[INFO]  Run train.py first to generate encodings.")
        return None, None

    with open(ENCODINGS_FILE, "rb") as f:
        data = pickle.load(f)

    print(f"[INFO] Loaded encodings for: {list(set(data['names']))}")
    return data["encodings"], data["names"]


def run_recognition(stop_event=None):
    """
    Main recognition loop.

    Parameters
    ----------
    stop_event : threading.Event, optional
        When set (from the GUI), the loop exits cleanly.
    """

    # ── Load encodings ───────────────────────────────────────────────────────
    known_encodings, known_names = load_encodings()
    if known_encodings is None:
        return

    # ── Open webcam ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    marked_today    = set()   # Tracks who has been marked this session
    unknown_logged  = 0       # Count of unknown snapshots saved
    frame_count     = 0

    print("[INFO] Starting real-time recognition. Press 'q' to quit.")

    while True:
        # Allow the GUI thread to signal a stop
        if stop_event is not None and stop_event.is_set():
            break

        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame.")
            break

        frame_count += 1

        # ── Only process every Nth frame ─────────────────────────────────────
        if frame_count % PROCESS_EVERY_N_FRAMES != 0:
            cv2.imshow("Face Recognition Attendance – Press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        # ── Resize frame to 1/4 for faster face detection ────────────────────
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small   = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # ── Detect face locations ─────────────────────────────────────────────
        all_locations = face_recognition.face_locations(rgb_small)

        # Filter out tiny detections — real faces must meet MIN_FACE_HEIGHT.
        # (top, right, bottom, left) → height = bottom - top
        face_locations = [
            loc for loc in all_locations
            if (loc[2] - loc[0]) >= MIN_FACE_HEIGHT
        ]

        # ── Compute encodings for detected faces ──────────────────────────────
        face_encodings_list = face_recognition.face_encodings(rgb_small, face_locations)

        # ── Compare each detected face with known encodings ───────────────────
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings_list):

            face_distances = face_recognition.face_distance(known_encodings, face_encoding)

            name = "Unknown"

            if len(face_distances) > 0:
                # ── Per-person best distance ──────────────────────────────────
                # known_encodings has MULTIPLE entries per person (one per
                # training image).  Instead of just taking the global argmin,
                # find the BEST (lowest) distance for each unique person and
                # pick the person whose best distance is below TOLERANCE.
                # This prevents a borderline encoding of person A from
                # accidentally winning over person B.
                unique_names = list(dict.fromkeys(known_names))   # preserve order
                best_per_person = {}
                for i, dist in enumerate(face_distances):
                    person = known_names[i]
                    if person not in best_per_person or dist < best_per_person[person]:
                        best_per_person[person] = dist

                # Find the person with the overall lowest best-distance
                best_person = min(best_per_person, key=best_per_person.get)
                best_dist   = best_per_person[best_person]

                # Only accept if clearly below tolerance
                if best_dist < TOLERANCE:
                    name = best_person

            # ── Scale bounding box back to original frame size ────────────────
            top    *= 4
            right  *= 4
            bottom *= 4
            left   *= 4

            if name != "Unknown":
                # ── Known face: mark attendance ───────────────────────────────
                mark_attendance(name, marked_today)
                color = (0, 200, 0)       # Green
            else:
                # ── Unknown face: save snapshot (flowchart requirement) ───────
                # Only save once every 30 processed frames to avoid flooding disk
                if frame_count % (PROCESS_EVERY_N_FRAMES * 30) == 0:
                    face_crop = frame[top:bottom, left:right]
                    if face_crop.size > 0:
                        save_unknown_face(face_crop)
                        unknown_logged += 1
                color = (0, 0, 220)       # Red

            # Draw bounding box
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # Name label background + text
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 4, bottom - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)

        # ── HUD overlay ───────────────────────────────────────────────────────
        cv2.putText(frame, f"Attendance: {len(marked_today)}  Unknown saved: {unknown_logged}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
        cv2.putText(frame, datetime.now().strftime("%Y-%m-%d  %H:%M:%S"),
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Face Recognition Attendance – Press Q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[INFO] Session ended.")
    print(f"  Attendance marked : {marked_today}")
    print(f"  Unknown snapshots : {unknown_logged}")

    # ── Print attendance summary using Pandas ─────────────────────────────────
    if os.path.exists("attendance.csv"):
        print("\n[SUMMARY] Today's attendance:")
        df = pd.read_csv("attendance.csv")
        # Show only today's records
        today = datetime.now().strftime("%Y-%m-%d")
        today_df = df[df["Date"] == today]
        if not today_df.empty:
            print(today_df.to_string(index=False))
        else:
            print("  No records for today.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_recognition()

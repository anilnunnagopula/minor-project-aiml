# =============================================================================
# train.py
# PURPOSE: Read all face images from dataset/, compute 128-dimensional face
#          encodings using the face_recognition library, and save them to
#          encodings/encodings.pkl so that recognize.py can load them quickly.
#
# HOW IT WORKS:
#   face_recognition uses a pre-trained deep-learning model (dlib) internally.
#   It converts each face image into a list of 128 numbers (an "encoding")
#   that uniquely represents the face.  Comparing encodings of two images
#   tells us whether they belong to the same person.
# =============================================================================

import face_recognition   # High-level face encoding library (built on dlib)
import os                 # For walking the dataset directory
import pickle             # For saving / loading Python objects to/from files
import cv2                # To load images
import numpy as np        # For dtype checks

# ─── Configuration ───────────────────────────────────────────────────────────
DATASET_DIR   = "dataset"                      # Folder containing per-person sub-folders
ENCODINGS_DIR = "encodings"                    # Where we save the output file
ENCODINGS_FILE = os.path.join(ENCODINGS_DIR, "encodings.pkl")
# ─────────────────────────────────────────────────────────────────────────────


def train_model():
    """
    Iterates over every image in dataset/<person_name>/*.jpg, generates a
    128-d face encoding for each image, and saves all encodings + labels to
    encodings/encodings.pkl.
    """

    known_encodings = []   # list of 128-d numpy arrays
    known_names     = []   # list of strings (person names)

    # Ensure the encodings folder exists
    os.makedirs(ENCODINGS_DIR, exist_ok=True)

    # Check that the dataset directory exists
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Dataset folder '{DATASET_DIR}' not found.")
        print("[INFO]  Run register.py first to capture face images.")
        return

    # Walk through each sub-folder (one per person)
    person_folders = [
        f for f in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, f))
    ]

    if not person_folders:
        print("[ERROR] No person folders found inside dataset/.")
        print("[INFO]  Run register.py first.")
        return

    print(f"[INFO] Found {len(person_folders)} person(s): {person_folders}")
    print("[INFO] Generating face encodings – this may take a minute…")

    total_images   = 0
    skipped_images = 0

    for person_name in person_folders:
        person_path = os.path.join(DATASET_DIR, person_name)
        image_files = [
            f for f in os.listdir(person_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"  Processing '{person_name}' ({len(image_files)} images)…")

        for img_file in image_files:
            img_path = os.path.join(person_path, img_file)
            total_images += 1

            # Load image with OpenCV then convert BGR → RGB
            # face_recognition expects RGB images; OpenCV loads as BGR
            bgr_image = cv2.imread(img_path)
            if bgr_image is None:
                print(f"    [WARN] Could not read {img_path}, skipping.")
                skipped_images += 1
                continue

            # Drop alpha channel if present (BGRA → BGR)
            if bgr_image.ndim == 3 and bgr_image.shape[2] == 4:
                bgr_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGRA2BGR)

            # Convert BGR → RGB (face_recognition requires RGB)
            rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

            # Ensure 8-bit unsigned int and C-contiguous memory layout.
            # numpy 2.x changed internal array layout; dlib requires a
            # standard C-contiguous uint8 array — this guarantees that.
            rgb_image = np.ascontiguousarray(rgb_image, dtype=np.uint8)

            # Locate faces in the image (returns a list of bounding boxes)
            face_locations = face_recognition.face_locations(rgb_image)

            if len(face_locations) == 0:
                # No face found in this image – skip it
                skipped_images += 1
                continue

            # Compute the encoding for the first detected face
            # face_encodings() returns a list; we take index 0
            encodings = face_recognition.face_encodings(rgb_image, face_locations)
            encoding  = encodings[0]

            known_encodings.append(encoding)
            known_names.append(person_name)

    # ── Save encodings to disk ────────────────────────────────────────────────
    data = {"encodings": known_encodings, "names": known_names}
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)

    processed = total_images - skipped_images
    print(f"\n[SUCCESS] Training complete!")
    print(f"  Total images   : {total_images}")
    print(f"  Encoded        : {processed}")
    print(f"  Skipped        : {skipped_images}")
    print(f"  Saved to       : {ENCODINGS_FILE}")
    print("[INFO] Now run recognize.py (or main.py) to start attendance.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train_model()

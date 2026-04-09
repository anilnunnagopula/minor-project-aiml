# =============================================================================
# register.py
# PURPOSE: Capture face images for a new user and save them to disk.
#
# HOW IT WORKS:
#   1. Ask the user for their name.
#   2. Open the webcam and detect a face in each frame.
#   3. Save 50 face images inside  dataset/<name>/  folder.
#   4. These images are later used by train.py to build face encodings.
# =============================================================================

import cv2          # OpenCV – for webcam access and image operations
import os           # For creating directories and file paths

# ─── Configuration ───────────────────────────────────────────────────────────
DATASET_DIR = "dataset"          # Root folder that holds per-person sub-folders
IMAGES_PER_PERSON = 50           # How many face photos to capture per person
# ─────────────────────────────────────────────────────────────────────────────


def register_user(name: str = None):
    """
    Opens the webcam, detects faces, and saves face images for a new user.

    Parameters
    ----------
    name : str, optional
        The person's name.  If None the function will ask for it interactively.
    """

    # ── 1. Get the person's name ─────────────────────────────────────────────
    if name is None:
        name = input("Enter the person's name: ").strip()

    if not name:
        print("[ERROR] Name cannot be empty.")
        return

    # ── 2. Create a folder for this person inside dataset/ ───────────────────
    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)   # exist_ok=True → no error if already exists
    print(f"[INFO] Saving images to: {person_dir}")

    # ── 3. Load OpenCV's built-in face detector ──────────────────────────────
    # Haar Cascade is a pre-trained XML model for fast face detection.
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    # ── 4. Open webcam ───────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)   # 0 = default webcam

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Please check the connection.")
        return

    count = 0   # counts saved images

    print(f"[INFO] Look at the camera. Capturing {IMAGES_PER_PERSON} images…")
    print("[INFO] Press 'q' to quit early.")

    # ── 5. Capture loop ──────────────────────────────────────────────────────
    while count < IMAGES_PER_PERSON:
        ret, frame = cap.read()   # read one frame from webcam
        if not ret:
            print("[ERROR] Failed to read frame from webcam.")
            break

        # Convert frame to grayscale – face detector works on grayscale images
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the frame
        # scaleFactor=1.3 → how much image size is reduced at each scale
        # minNeighbors=5  → how many neighbor rectangles each candidate must have
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            count += 1

            # Crop just the face region from the original (colour) frame
            face_img = frame[y:y + h, x:x + w]

            # Save the cropped face as a .jpg file
            img_path = os.path.join(person_dir, f"{count}.jpg")
            cv2.imwrite(img_path, face_img)

            # Draw a green rectangle around the detected face on screen
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Show progress counter on the frame
            cv2.putText(
                frame,
                f"Captured: {count}/{IMAGES_PER_PERSON}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        # Display the frame in a window
        cv2.imshow("Register User – Press Q to quit", frame)

        # Break if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ── 6. Cleanup ───────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()

    if count >= IMAGES_PER_PERSON:
        print(f"[SUCCESS] Registered '{name}' with {count} images.")
        print("[INFO] Now run train.py to update the face encodings.")
    else:
        print(f"[INFO] Captured {count} images before stopping.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    register_user()

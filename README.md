
# minor-project-aiml
=======
# Real-Time Face Recognition Attendance System

A final year BTech project that uses a webcam to automatically recognize faces
and mark attendance — no deep learning training required.

---

## Folder Structure

```
Minor Project AIML/
│
├── main.py            ← GUI launcher (run this)
├── register.py        ← Capture face images for a new user
├── train.py           ← Encode all faces and save to disk
├── recognize.py       ← Live webcam recognition + attendance marking
├── requirements.txt   ← Python dependencies
│
├── dataset/           ← Auto-created; one sub-folder per person
│   ├── Alice/
│   │   ├── 1.jpg
│   │   ├── 2.jpg
│   │   └── …
│   └── Bob/
│       └── …
│
├── encodings/
│   └── encodings.pkl  ← Auto-created by train.py
│
└── attendance.csv     ← Auto-created; grows with each session
```

---

## Step-by-Step Setup

### 1. Install Python 3.8 – 3.10
Download from https://www.python.org/downloads/  
(face_recognition works best on Python ≤ 3.10)

### 2. Install CMake and Visual C++ Build Tools (Windows only)
face_recognition uses dlib, which needs a C++ compiler.

```
winget install cmake
```

Then install Visual Studio Build Tools from:
https://visualstudio.microsoft.com/visual-cpp-build-tools/
Select "Desktop development with C++" workload.

### 3. Install Python dependencies

Open a terminal in this folder and run:

```bash
pip install cmake
pip install dlib
pip install face_recognition
pip install opencv-python
pip install numpy
```

Or use the requirements file (after dlib is installed):

```bash
pip install -r requirements.txt
```

> **Tip (Windows shortcut):** If dlib compilation fails, download a pre-built
> wheel from https://github.com/z-mahmud22/Dlib_Windows_Python3.x and install
> it with `pip install dlib-19.x.x-cpXX-win_amd64.whl`.

---

## How to Run

### Option A — GUI (recommended)
```bash
python main.py
```
Use the buttons in order: Register → Train → Start Attendance.

### Option B — Command line (step by step)

```bash
# Step 1 – Register a new person (follow on-screen prompts)
python register.py

# Step 2 – Train (encode faces)
python train.py

# Step 3 – Start live attendance
python recognize.py
```

---

## How Each Module Works (Viva Notes)

### register.py
- Opens the webcam using OpenCV (`cv2.VideoCapture`).
- Uses **Haar Cascade** classifier (a classical computer vision algorithm) to
  detect faces in each frame.
- Saves **50 cropped face images** to `dataset/<name>/`.
- Why 50? More samples → more robust encoding later.

### train.py
- Iterates over every image in `dataset/`.
- Uses `face_recognition.face_encodings()` to convert each face into a
  **128-dimensional vector** (a list of 128 numbers).
- This uses a pre-trained ResNet model bundled inside the `face_recognition`
  library — no training required from our side.
- Saves all vectors + names using Python's `pickle` module.

### recognize.py
- Loads the saved encodings from `encodings.pkl`.
- Reads webcam frames, shrinks them to ¼ size for speed, detects faces, and
  computes encodings for each detected face.
- Compares detected encodings with known ones using **Euclidean distance**
  (`face_recognition.face_distance`).
- If the closest match distance < **tolerance (0.50)**, the person is identified.
- Writes `Name, Date, Time` to `attendance.csv` — each person only once per session.

### main.py
- A **Tkinter** GUI that calls the above modules.
- Recognition runs in a **background thread** so the GUI stays responsive.
- A `threading.Event` (stop_event) is used to signal the camera thread to stop.

### attendance.csv
- Plain comma-separated file: `Name, Date, Time`.
- Created automatically; you can open it in Excel.

---

## Key Concepts for Viva

| Concept | Explanation |
|---|---|
| Haar Cascade | Classical ML detector using Viola-Jones algorithm for fast face detection |
| Face Encoding | 128-number vector representing unique facial features |
| Euclidean Distance | Measure of similarity between two face encodings (lower = more similar) |
| Tolerance | Threshold (0.50) below which two faces are considered the same person |
| Pickle | Python module for serialising/deserialising Python objects |
| Threading | Allows webcam loop to run without freezing the GUI |

---

## Sample Accuracy Tips

- Capture images under **good lighting**.
- Look slightly **left, right, up, down** during registration for variety.
- Keep `TOLERANCE = 0.50`; lower it (e.g. 0.45) if you get false positives.
- Retrain (`train.py`) whenever you add new users.
6c5f476 (Initial commit after runnin in the local)

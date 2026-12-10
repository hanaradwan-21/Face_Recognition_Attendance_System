# Face Recognition Attendance System

A simple attendance system that recognizes students by their face using a webcam and records attendance in a CSV file. Built with [InsightFace](https://github.com/deepinsight/insightface) (`buffalo_l` model) and a [Streamlit](https://streamlit.io) web interface.

## Features

- Register students with photos (bad photos are rejected automatically: blurry, too small, side view, several faces)
- Live recognition from the webcam with a clear on-screen result: **ACCEPTED**, **REJECTED** or **ALREADY RECORDED**
- No duplicate records inside the cooldown period (60 seconds by default)
- Optional anti-spoofing check (blink or turn your head) against photo attacks
- Attendance log with filters and CSV download

## How it works

```mermaid
flowchart LR
    A[Student photos] --> B[Quality check]
    B --> C[Face embeddings<br/>InsightFace]
    C --> D[(face_db.pkl)]
    E[Webcam frame] --> F[Detect face +<br/>extract embedding]
    F --> G{Match with<br/>face_db?}
    D --> G
    G -- similarity above threshold --> H[ACCEPTED]
    G -- below threshold --> I[REJECTED: unknown]
    H --> J[(attendance.csv)]
```

1. **Enroll:** each student gets at least 3 good photos. The model turns every face into a vector of numbers (an *embedding*), and the average per student is saved in `face_db.pkl`.
2. **Recognize:** for each webcam frame, the face is converted to an embedding and compared with all saved ones using cosine similarity.
3. **Decide:** if the best similarity is above `SIMILARITY_THRESHOLD`, the student is accepted and written to `attendance.csv`. Otherwise the face is rejected as unknown.

## Project structure

```
├── app.py                  # Streamlit interface (run this)
├── requirements.txt
├── core/
│   ├── config.py           # settings and thresholds
│   ├── paths.py            # file and folder paths
│   ├── model_provider.py   # loads the InsightFace model once
│   ├── student_manager.py  # students.json and their photo folders
│   ├── face_quality.py     # checks enrollment photo quality
│   ├── face_engine.py      # embeddings, face database, matching
│   ├── liveness.py         # optional blink / head-turn check
│   └── attendance.py       # writes attendance.csv, prevents duplicates
├── data/                   # created automatically, not in Git
└── .insightface/           # model files, not in Git
```

## Setup (Windows, PowerShell)

**1. Get the code**

```powershell
git clone https://github.com/hanaradwan-21/Face_Recognition_Attendance_System.git
cd Face_Recognition_Attendance_System
```

**2. Create the virtual environment and install the libraries**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

On a slow connection add `--default-timeout=200 --retries 15` to the `pip install` command. If it stops halfway, run it again and it continues from the cache.

**3. Add the model**

The model is not stored in Git because it is large. Either:

- **Copy it from a teammate:** put the five `.onnx` files directly inside `.insightface\models\buffalo_l\`
  (`1k3d68.onnx`, `2d106det.onnx`, `det_10g.onnx`, `genderage.onnx`, `w600k_r50.onnx`), or
- **Let it download automatically** on the first run (about 275 MB, needs a stable connection), or
- **Download it manually:** [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) and extract it into `.insightface\models\buffalo_l\`

Make sure there is no extra `buffalo_l` folder inside `buffalo_l`.

**4. Run**

```powershell
streamlit run app.py
```

The app opens at http://localhost:8501.

## How to use

1. **Add Student:** enter an ID and a name, upload 3 or more clear front-facing photos, and press *Save student*.
2. **Manage Students:** check that the student shows *Ready for recognition = Yes*.
3. **Live Attendance:** turn on *Start camera* and look at the camera. A green *ACCEPTED* banner means you are recorded. Turn the camera off before switching tabs.
4. **Attendance Log:** filter by name or date and download the CSV.

## Settings

Edit `core/config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.45` | Lower = recognizes more easily but may accept the wrong person. Higher = stricter. |
| `ATTENDANCE_COOLDOWN_SECONDS` | `60` | Time before the same student can be recorded again |
| `MIN_ENROLLMENT_IMAGES` | `3` | Good photos needed per student |
| `DEFAULT_CAMERA_INDEX` | `0` | Which camera to use |

When a face is rejected, the banner shows its best similarity score. Use it to tune the threshold.

## Tips

- Enroll with 5 photos in different lighting and slight angles for better accuracy.
- Do not leave the camera box ticked in the *Add Student* tab while using *Live Attendance*; it keeps the webcam busy and the live picture turns black.
- Names are shown in the interface; the video only shows student IDs because OpenCV cannot draw Arabic text.

## Team notes

- `.venv/`, `.insightface/` and everything inside `data/` are ignored by Git on purpose. Student photos and attendance records are private and must never be pushed.
- Each teammate creates their own `.venv` and installs from `requirements.txt`.
- Work flow: `git pull` before you start, then `git add .`, `git commit -m "message"`, `git push`.

## Limitations

- The anti-spoofing check stops photo attacks, but a high-quality video of the person could still pass it.
- Accuracy depends on lighting and photo quality.
- Runs on CPU, so recognition speed depends on the computer.

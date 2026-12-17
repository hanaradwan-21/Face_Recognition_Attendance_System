"""Face Recognition Attendance System - Streamlit dashboard.

Run with:  streamlit run app.py
"""

import time
from datetime import date
from pathlib import Path

import cv2
import streamlit as st

from core.attendance import is_on_cooldown, mark_attendance, read_attendance
from core.config import (
    DEFAULT_CAMERA_INDEX,
    MIN_ENROLLMENT_IMAGES,
    SUPPORTED_IMAGE_EXTENSIONS,
)
from core.face_engine import (
    draw_matches,
    load_face_db,
    rebuild_face_db,
    recognize_frame,
)
from core.face_quality import assess_image_bytes
from core.liveness import LivenessChallenge
from core.paths import ATTENDANCE_FILE, ensure_directories
from core.student_manager import (
    add_student,
    delete_student,
    get_student,
    list_student_images,
    load_students,
    save_student_image,
)

# Run face recognition on every Nth frame only (the model is heavy on CPU).
# While a liveness challenge is running, every frame is processed.
PROCESS_EVERY_N_FRAMES = 3
# A student must be seen in this many processed frames before a challenge starts
STABLE_FRAMES_BEFORE_CHALLENGE = 2
# Pause after a failed liveness check before trying again (seconds)
RETRY_DELAY_SECONDS = 5
# On-screen result banner (BGR colors)
BANNER_SECONDS = 3.0
COLOR_OK = (0, 160, 0)
COLOR_BAD = (0, 0, 200)
COLOR_INFO = (0, 140, 255)
# Unknown face must be seen in this many processed frames before "REJECTED"
UNKNOWN_FRAMES_REQUIRED = 2

if "cam_shots" not in st.session_state:
    st.session_state.cam_shots = []
if "last_cam_shot_bytes" not in st.session_state:
    st.session_state.last_cam_shot_bytes = None


st.set_page_config(page_title="Face Attendance", page_icon="📷", layout="wide")
ensure_directories()

st.title("📷 Face Recognition Attendance System")

tab_add, tab_manage, tab_live, tab_log = st.tabs(
    ["➕ Add Student", "👥 Manage Students", "🎥 Live Attendance", "📋 Attendance Log"]
)


def is_valid_student_id(student_id: str) -> bool:
    """IDs are used as folder names, so allow only letters, digits, - and _."""
    return bool(student_id) and student_id.replace("-", "").replace("_", "").isalnum()


def rebuild_and_report() -> None:
    """Rebuild the face DB and show a summary in the UI."""
    with st.spinner("Building face embeddings... this can take a while."):
        face_db, skipped = rebuild_face_db()
    st.success(f"Face database updated: {len(face_db)} student(s) ready.")
    for student_id, valid_count in skipped.items():
        st.warning(
            f"Student {student_id}: only {valid_count} usable photo(s) found "
            f"(need {MIN_ENROLLMENT_IMAGES}). Add clearer front-facing photos."
        )


def save_if_good_quality(student_id: str, data: bytes, ext: str, label: str) -> bool:
    """Save a photo only if it passes the quality check. Returns True if saved."""
    result = assess_image_bytes(data)
    if result.ok:
        save_student_image(student_id, data, ext)
        return True
    st.warning(f"Rejected {label}: " + "; ".join(result.reasons))
    return False


def set_banner(banner: dict, text: str, color, seconds: float = BANNER_SECONDS) -> None:
    """Show a big result message on the video for a few seconds."""
    banner.update(text=text, color=color, until=time.time() + seconds)


def banner_active(banner: dict) -> bool:
    return time.time() < banner["until"]


def draw_banner(frame, banner: dict) -> None:
    """Draw the result banner (ACCEPTED / REJECTED / ...) at the bottom."""
    if not banner_active(banner):
        return
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 70), (w, h), banner["color"], -1)
    cv2.putText(
        frame, banner["text"], (15, h - 22),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3,
    )


def draw_instruction(frame, text: str) -> None:
    """Draw a banner with the liveness instruction at the top of the frame."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(
        frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
    )


# ---------------------------------------------------------------------------
# Tab 1: Add student
# ---------------------------------------------------------------------------
with tab_add:
    st.subheader("Add a student")
    existing_students = load_students()

    selected_preset = None
    if existing_students:
        selected_preset = st.selectbox(
            "Quick fill from existing student (optional)",
            options=["-- New student --"] + list(existing_students.keys()),
            format_func=lambda sid: (
                "-- New student --"
                if sid == "-- New student --"
                else f"{sid} - {existing_students[sid].get('name', '')}"
            ),
        )

    preset_id = (
        selected_preset
        if selected_preset and selected_preset != "-- New student --"
        else ""
    )
    preset_name = (
        existing_students[preset_id].get("name", "") if preset_id else ""
    )

    col_id, col_name = st.columns(2)
    student_id = col_id.text_input(
        "Student ID", value=preset_id, key="add_id"
    ).strip()
    student_name = col_name.text_input(
        "Student name", value=preset_name, key="add_name"
    ).strip()

    st.caption(
        f"Use at least {MIN_ENROLLMENT_IMAGES} clear, front-facing photos with "
        "good lighting and only one person in each photo. Photos that are blurry, "
        "too small, side-view or have several faces are rejected automatically."
    )
    uploaded_files = st.file_uploader(
        "Upload photos",
        type=[ext.lstrip(".") for ext in SUPPORTED_IMAGE_EXTENSIONS],
        accept_multiple_files=True,
    )
    use_browser_cam = st.checkbox(
        "Take photos with the camera (untick it before using the Live tab)"
    )

    if use_browser_cam:
        camera_photo = st.camera_input("Take a photo to add to the batch")
        if camera_photo is not None:
            shot_bytes = camera_photo.getvalue()
            if shot_bytes != st.session_state.last_cam_shot_bytes:
                st.session_state.cam_shots.append(shot_bytes)
                st.session_state.last_cam_shot_bytes = shot_bytes

        if st.session_state.cam_shots:
            st.info(
                f"Camera shots queued for saving: {len(st.session_state.cam_shots)}"
            )
            st.image(
                st.session_state.cam_shots,
                caption=[f"Shot {i + 1}" for i in range(len(st.session_state.cam_shots))],
                width=140,
            )
            btn_undo, btn_clear = st.columns(2)
            if btn_undo.button("↩️ Remove last shot"):
                st.session_state.cam_shots.pop()
                st.session_state.last_cam_shot_bytes = (
                    st.session_state.cam_shots[-1]
                    if st.session_state.cam_shots
                    else None
                )
                st.rerun()
            if btn_clear.button("🧹 Clear camera shots"):
                st.session_state.cam_shots.clear()
                st.session_state.last_cam_shot_bytes = None
                st.rerun()

    if st.button("Save student", type="primary"):
        existing = get_student(student_id) if student_id else None
        queued_shots = list(st.session_state.cam_shots)

        if not is_valid_student_id(student_id):
            st.error("Enter a valid Student ID (letters, digits, - and _ only).")
        elif not student_name and existing is None:
            st.error("Enter the student name.")
        elif not uploaded_files and not queued_shots:
            st.error("Add at least one photo.")
        else:
            if existing is None:
                add_student(student_id, student_name)

            saved = 0
            rejected = 0
            with st.spinner("Checking photo quality..."):
                for uploaded in uploaded_files or []:
                    ext = Path(uploaded.name).suffix.lower() or ".jpg"
                    if save_if_good_quality(
                        student_id, uploaded.getvalue(), ext, uploaded.name
                    ):
                        saved += 1
                    else:
                        rejected += 1
                for idx, shot_bytes in enumerate(queued_shots, start=1):
                    if save_if_good_quality(
                        student_id, shot_bytes, ".jpg", f"camera shot {idx}"
                    ):
                        saved += 1
                    else:
                        rejected += 1

            st.session_state.cam_shots.clear()
            st.session_state.last_cam_shot_bytes = None

            total = len(list_student_images(student_id))

            if saved == 0 and total == 0 and existing is None:
                delete_student(student_id)  # roll back the empty record
                st.error("No photo passed the quality check. Student was not added.")
            else:
                st.success(
                    f"Saved {saved} photo(s), rejected {rejected}. "
                    f"Student now has {total} photo(s)."
                )
                if total >= MIN_ENROLLMENT_IMAGES:
                    rebuild_and_report()
                else:
                    st.warning(
                        f"Need at least {MIN_ENROLLMENT_IMAGES} good photos before "
                        f"the student can be recognized (currently {total})."
                    )

# ---------------------------------------------------------------------------
# Tab 2: Manage students
# ---------------------------------------------------------------------------
with tab_manage:
    st.subheader("Registered students")
    students = load_students()
    face_db = load_face_db()

    if not students:
        st.info("No students yet. Add one from the 'Add Student' tab.")
    else:
        rows = [
            {
                "ID": sid,
                "Name": record.get("name", ""),
                "Photos": len(list_student_images(sid)),
                "Ready for recognition": "Yes" if sid in face_db else "No",
            }
            for sid, record in students.items()
        ]
        st.dataframe(rows)

        st.divider()
        if st.button("🔄 Rebuild all embeddings"):
            rebuild_and_report()

        st.divider()
        st.markdown("**Delete a student**")
        to_delete = st.selectbox(
            "Choose student",
            options=list(students.keys()),
            format_func=lambda sid: f"{sid} - {students[sid].get('name', '')}",
        )
        confirm = st.checkbox("I understand this deletes the student and their photos")
        if st.button("🗑️ Delete student", disabled=not confirm):
            delete_student(to_delete)
            rebuild_face_db()
            st.success(f"Deleted {to_delete}.")
            st.rerun()

# ---------------------------------------------------------------------------
# Tab 3: Live attendance (with liveness check)
# ---------------------------------------------------------------------------
with tab_live:
    st.subheader("Live attendance")
    live_face_db = load_face_db()

    if not live_face_db:
        st.warning(
            "No face embeddings yet. Add a student with enough photos first "
            "(or press 'Rebuild all embeddings' in the Manage tab)."
        )
    else:
        use_challenge = st.checkbox(
            "Anti-spoofing check (blink or turn your head) - slower",
            value=False,
        )
        st.caption(
            "Turn the switch off to stop the camera before using other tabs. "
            "Names are shown below the video (OpenCV cannot draw Arabic text)."
        )
        run_camera = st.toggle("Start camera", key="live_run")
        frame_slot = st.empty()
        status_slot = st.empty()
        metrics_slot = st.empty()

        if run_camera:
            cap = cv2.VideoCapture(DEFAULT_CAMERA_INDEX, cv2.CAP_DSHOW)
            if not cap.isOpened():
                st.error(
                    "Could not open the camera. Close other apps using it "
                    "(Zoom, Teams, the Add Student camera)."
                )
            else:
                try:
                    for _ in range(10):  # let auto-exposure settle
                        cap.read()
                    black_frames = 0
                    matches = []
                    frame_count = 0
                    seen: dict[str, int] = {}
                    unknown_streak = 0
                    challenge = None
                    retry_after = 0.0
                    banner = {"text": "", "color": COLOR_INFO, "until": 0.0}

                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            st.error("Could not read a frame from the camera.")
                            break

                        if frame.mean() < 5:
                            black_frames += 1
                            if black_frames == 30:
                                status_slot.warning(
                                    "The camera image is black. Close apps using "
                                    "the camera and untick the camera box in the "
                                    "Add Student tab."
                                )
                        else:
                            black_frames = 0

                        if challenge is not None:
                            # Anti-spoofing challenge running: process every frame
                            matches = recognize_frame(frame, live_face_db)
                            if matches:
                                st.session_state["last_similarity"] = max(
                                    m.similarity for m in matches
                                )
                            target = next(
                                (
                                    m for m in matches
                                    if m.student_id == challenge.student_id
                                ),
                                None,
                            )
                            state = challenge.update(target)

                            if state == LivenessChallenge.PASSED and target:
                                if mark_attendance(
                                    target.student_id, target.name, target.similarity
                                ):
                                    status_slot.success(
                                        f"✅ Attendance recorded: {target.name} "
                                        f"({target.student_id})"
                                    )
                                    set_banner(
                                        banner,
                                        f"ACCEPTED - ID {target.student_id}",
                                        COLOR_OK,
                                    )
                                challenge = None
                                seen = {}
                            elif state != LivenessChallenge.RUNNING:
                                status_slot.error(
                                    "❌ Check failed - attendance NOT recorded."
                                )
                                set_banner(
                                    banner, "REJECTED - CHECK FAILED", COLOR_BAD
                                )
                                challenge = None
                                seen = {}
                                retry_after = time.time() + RETRY_DELAY_SECONDS

                        elif frame_count % PROCESS_EVERY_N_FRAMES == 0:
                            matches = recognize_frame(frame, live_face_db)
                            if matches:
                                st.session_state["last_similarity"] = max(
                                    m.similarity for m in matches
                                )
                            known = {m.student_id: m for m in matches if m.is_known}
                            seen = {sid: seen.get(sid, 0) + 1 for sid in known}

                            # --- unknown person -> rejected ---
                            unknown_faces = [m for m in matches if not m.is_known]
                            unknown_streak = unknown_streak + 1 if unknown_faces else 0
                            if unknown_streak >= UNKNOWN_FRAMES_REQUIRED:
                                best = max(m.similarity for m in unknown_faces)
                                set_banner(
                                    banner,
                                    f"REJECTED - UNKNOWN PERSON ({best:.2f})",
                                    COLOR_BAD,
                                    1.5,
                                )

                            # --- known faces: accepted / already recorded ---
                            if time.time() >= retry_after:
                                for sid, match in known.items():
                                    if is_on_cooldown(sid):
                                        if not banner_active(banner):
                                            set_banner(
                                                banner,
                                                f"ALREADY RECORDED - ID {sid}",
                                                COLOR_INFO,
                                                1.5,
                                            )
                                        continue
                                    if not use_challenge:
                                        if mark_attendance(
                                            sid, match.name, match.similarity
                                        ):
                                            status_slot.success(
                                                f"✅ Attendance recorded: "
                                                f"{match.name} ({sid})"
                                            )
                                            set_banner(
                                                banner, f"ACCEPTED - ID {sid}", COLOR_OK
                                            )
                                    elif seen[sid] >= STABLE_FRAMES_BEFORE_CHALLENGE:
                                        challenge = LivenessChallenge(sid)
                                        break

                        frame_count += 1

                        draw_matches(frame, matches)
                        if challenge is not None:
                            draw_instruction(
                                frame,
                                f"{challenge.instruction} "
                                f"({challenge.seconds_left:.0f}s)",
                            )
                        draw_banner(frame, banner)
                        frame_slot.image(frame, channels="BGR")
                finally:
                    cap.release()

        last_sim = st.session_state.get("last_similarity")
        thresh = globals().get("SIMILARITY_THRESHOLD", globals().get("THRESHOLD"))
        if last_sim is not None:
            with metrics_slot.container():
                if thresh is not None:
                    margin = float(last_sim) - float(thresh)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Last similarity", f"{float(last_sim):.3f}")
                    c2.metric("Threshold", f"{float(thresh):.3f}")
                    c3.metric("Margin", f"{margin:+.3f}")
                    if 0 <= margin < 0.05:
                        st.warning(
                            "Borderline match: similarity is close to the threshold."
                        )
                else:
                    st.metric("Last similarity", f"{float(last_sim):.3f}")

# ---------------------------------------------------------------------------
# Tab 4: Attendance log
# ---------------------------------------------------------------------------
with tab_log:
    from datetime import time as dt_time

    st.subheader("Attendance log")
    col_filter, col_date = st.columns(2)
    name_filter = col_filter.text_input("Filter by name")
    use_date = col_date.checkbox("Filter by date")

    date_filter = None
    if use_date:
        picked = col_date.date_input("Date", value=date.today())
        date_filter = picked.strftime("%Y-%m-%d")

    st.markdown("**Session punctuality settings (optional)**")
    t_col1, t_col2, t_col3 = st.columns(3)
    start_time = t_col1.time_input("Session start time", value=dt_time(9, 0))
    grace_mins = t_col2.number_input(
        "Grace period (minutes)", min_value=0, max_value=120, value=10, step=5
    )
    status_filter = t_col3.selectbox(
        "Status filter", options=["All", "On-time", "Late"]
    )

    records = read_attendance(name_filter=name_filter or None, date=date_filter)
    registered_count = len(load_students())

    cutoff_minutes = start_time.hour * 60 + start_time.minute + int(grace_mins)
    enriched_records = []
    for r in records:
        row = dict(r)
        raw_time = str(row.get("time", "")).strip()
        status_label = "—"
        try:
            parts = raw_time.split(":")
            rec_mins = int(parts[0]) * 60 + int(parts[1])
            status_label = "On-time" if rec_mins <= cutoff_minutes else "Late"
        except (ValueError, IndexError):
            pass
        row["status"] = status_label
        if status_filter == "All" or row["status"] == status_label:
            enriched_records.append(row)

    unique_ids = {
        str(r.get("student_id", "")).strip()
        for r in enriched_records
        if str(r.get("student_id", "")).strip()
    }
    similarities = []
    for r in enriched_records:
        try:
            similarities.append(float(r.get("similarity")))
        except (TypeError, ValueError):
            pass

    avg_sim_text = (
        f"{sum(similarities) / len(similarities):.3f}"
        if similarities
        else "—"
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Records", len(enriched_records))
    k2.metric("Unique students", f"{len(unique_ids)} / {registered_count}")
    k3.metric("Avg. similarity", avg_sim_text)

    st.dataframe(enriched_records)

    if ATTENDANCE_FILE.exists():
        st.download_button(
            "⬇️ Download CSV",
            data=ATTENDANCE_FILE.read_bytes(),
            file_name="attendance.csv",
            mime="text/csv",
        )

        st.divider()
        st.markdown("**Clear attendance log**")
        confirm_clear = st.checkbox(
            "I understand this permanently clears the attendance log",
            key="confirm_clear_log",
        )
        if st.button("🗑️ Clear log", disabled=not confirm_clear):
            ATTENDANCE_FILE.unlink(missing_ok=True)
            st.success("Attendance log cleared.")
            st.rerun()
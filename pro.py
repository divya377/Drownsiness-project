import streamlit as st
import cv2                                                                 ##runcode: python -m streamlit run pro.py
import numpy as np
import pyttsx3
import mediapipe as mp
from datetime import datetime, timedelta

# Streamlit page setup
st.set_page_config(page_title="Drowsiness Detection System", layout="wide")

# Text-to-speech engine
engine = pyttsx3.init()

# Mediapipe face mesh setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
drawing_spec = mp.solutions.drawing_utils.DrawingSpec(thickness=1, circle_radius=1)

# Eye landmarks for EAR calculation (based on Mediapipe's 468 landmarks)
LEFT_EYE_INDEXES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDEXES = [362, 385, 387, 263, 373, 380]

# EAR calculation
def eye_aspect_ratio(eye):
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

# Initialize camera
def initialize_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
        if not cap.isOpened():
            st.error("Camera not accessible.")
            return None
    return cap



cam = initialize_camera()
if cam is None:
    st.stop()

# Streamlit placeholders
st.title("Drowsiness Detection System")
image_placeholder = st.empty()
alert_placeholder = st.empty()
time_placeholder = st.empty()
date_placeholder = st.empty()
elapsed_time_placeholder = st.empty()

# Session state
if 'running' not in st.session_state:
    st.session_state.running = True

if st.button("Stop"):
    st.session_state.running = False

# Constants and variables
ear_thresh = 0.3
ear_frames = 80
count = 0
drowsiness_detected = False
total_frames = 0
drowsy_frames = 0
sitting_time = 0
break_threshold = 900
no_face_counter = 0
no_face_threshold = 180
start_time = datetime.now()

# Main loop
while st.session_state.running:
    ret, frame = cam.read()
    if not ret:
        st.error("Failed to capture frame from camera.")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        no_face_counter = 0
        sitting_time += 1

        if sitting_time >= break_threshold:
            engine.say("You've been studying for a while. It's time to take a break!")
            engine.runAndWait()
            sitting_time = 0

        for face_landmarks in results.multi_face_landmarks:
            ih, iw, _ = frame.shape

            def get_eye_coords(indexes):
                return np.array([[int(face_landmarks.landmark[i].x * iw),
                                  int(face_landmarks.landmark[i].y * ih)] for i in indexes], dtype='float')

            left_eye = get_eye_coords(LEFT_EYE_INDEXES)
            right_eye = get_eye_coords(RIGHT_EYE_INDEXES)

            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0

            if ear < ear_thresh:
                count += 1
                if count >= ear_frames and not drowsiness_detected:
                    cv2.putText(frame, "DROWSINESS DETECTED", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    engine.say("Please awake. Don't sleep.")
                    engine.runAndWait()
                    drowsy_frames += 1
                    drowsiness_detected = True
            else:
                count = 0
                drowsiness_detected = False
    else:
        no_face_counter += 1
        if no_face_counter >= no_face_threshold:
            engine.say("ARE YOU THERE? I can't find you.")
            engine.runAndWait()
            no_face_counter = 0

    # UI updates
    elapsed_time_str = str(timedelta(seconds=(datetime.now() - start_time).seconds))
    image_placeholder.image(frame, channels="BGR", width=640)
    alert_placeholder.text("DROWSINESS DETECTED" if drowsiness_detected else "All Good!")

    current_time_str = datetime.now().strftime("%H:%M:%S")
    current_date_str = datetime.now().strftime("%Y-%m-%d")
    time_placeholder.markdown(f"**Current Time:** {current_time_str}")
    date_placeholder.markdown(f"**Current Date:** {current_date_str}")
    elapsed_time_placeholder.markdown(f"**Elapsed Time:** {elapsed_time_str}")

# Clean up
cam.release()
cv2.destroyAllWindows()

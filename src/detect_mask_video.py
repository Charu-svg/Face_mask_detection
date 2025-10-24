import cv2
import numpy as np
from keras.models import load_model
from playsound import playsound
import threading
import os

# ---------------- PATHS ----------------
MODEL_PATH = "../models/mask_detector.h5"
CASCADE_PATH = "../haarcascades/haarcascade_frontalface_default.xml"
ALERT_SOUND = "../alert.wav"  # Make sure alert.wav is in project root

# ---------------- LOAD MODEL ----------------
model = load_model(MODEL_PATH)

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise IOError(f"Cannot load cascade file at {CASCADE_PATH}")

# ---------------- LABELS ----------------
labels_dict = {0: "Mask", 1: "No Mask"}
color_dict = {0: (0, 255, 0), 1: (0, 0, 255)}  # Green = Mask, Red = No Mask

# ---------------- WEBCAM ----------------
cap = cv2.VideoCapture(0)  # 0 = default webcam

# Play alert in a separate thread to avoid freezing
def play_alert():
    if os.path.exists(ALERT_SOUND):
        playsound(ALERT_SOUND, block=False)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Extract face
        face_img = frame[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (128, 128))
        face_img = face_img / 255.0
        face_img = np.expand_dims(face_img, axis=0)

        # Predict mask / no mask
        pred = model.predict(face_img, verbose=0)
        label = 0 if pred < 0.5 else 1

        # Draw rectangle and label
        cv2.rectangle(frame, (x, y), (x+w, y+h), color_dict[label], 2)
        cv2.putText(frame, labels_dict[label], (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_dict[label], 2)

        # Alert for No Mask
        if label == 1:
            print("ALERT: No mask detected!")
            threading.Thread(target=play_alert).start()  # Play alert asynchronously
            ALERT_SOUND = "../alert.mp3.wav"  # point to the WAV file
        


    # Display the frame
    cv2.imshow("Face Mask Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

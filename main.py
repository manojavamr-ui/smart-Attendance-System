import cv2
import os
import pandas as pd
from datetime import datetime
from deepface import DeepFace
import time

# -------------------------------
# Setup
# -------------------------------
ATTENDANCE_FILE = "attendance.csv"
IMAGE_DB = "images"

# Create attendance file if not exists
if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w") as f:
        f.write("Name,Date,Time\n")

# -------------------------------
# Function: Mark Attendance
# -------------------------------
def mark_attendance(name):
    df = pd.read_csv(ATTENDANCE_FILE)

    today = datetime.now().strftime("%Y-%m-%d")  # ✅ FIXED format

    # Check duplicate
    if ((df["Name"] == name) & (df["Date"] == today)).any():
        return "Already Marked"

    now = datetime.now()

    new_row = pd.DataFrame([[name,
                             now.strftime("%Y-%m-%d"),
                             now.strftime("%H:%M:%S")]],
                           columns=["Name", "Date", "Time"])

    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(ATTENDANCE_FILE, index=False, encoding='utf-8')  # ✅ FIXED

    return "Marked"

# -------------------------------
# Start Webcam (FIXED)
# -------------------------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
time.sleep(2)

print("Starting AI Attendance System... Press 'q' to exit.")

# -------------------------------
# Main Loop
# -------------------------------
while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to access camera")
        break

    try:
        # Face Recognition
        results = DeepFace.find(
            img_path=frame,
            db_path=IMAGE_DB,
            model_name="Facenet",          # ✅ improved model
            distance_metric="cosine",
            enforce_detection=False,
            silent=True
        )

        if len(results) > 0 and len(results[0]) > 0:
            distance = results[0].iloc[0]['distance']

            # ✅ THRESHOLD FIX (important)
            if distance < 0.4:
                identity_path = results[0].iloc[0]['identity']
                name = os.path.basename(identity_path).split('.')[0]

                status = mark_attendance(name)

                text = f"{name} ({round(distance,2)}) - {status}"
                color = (0, 255, 0)
            else:
                text = "Unknown"
                color = (0, 0, 255)
        else:
            text = "Unknown"
            color = (0, 0, 255)

        # Display text
        cv2.putText(frame, text, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2)

    except Exception as e:
        print("Error:", e)

    # Show camera
    cv2.imshow("AI Attendance System", frame)

    # Exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# Cleanup
# -------------------------------
cap.release()
cv2.destroyAllWindows()
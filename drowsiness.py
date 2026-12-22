"""Driver drowsiness alarm. Press q to quit."""
import math
import os
import statistics
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = "face_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/latest/face_landmarker.task")
LEFT = [33, 160, 158, 133, 153, 144]
RIGHT = [362, 385, 387, 263, 373, 380]
CALIBRATION_SECONDS = 5   # keep your eyes open and look at the camera
EAR_FACTOR = 0.75         # eye is closed below 75% of your normal opening
MOUTH = [13, 14, 78, 308]  # upper lip, lower lip, two mouth corners
YAWN_LIMIT = 0.5          # mouth opening ratio that counts as a yawn
YAWN_SECONDS = 1.5
CLOSED_SECONDS = 1.5  # how long before the alarm


def eye_ratio(points):
    """Eye Aspect Ratio: eye height divided by eye width."""
    p1, p2, p3, p4, p5, p6 = points
    return (math.dist(p2, p6) + math.dist(p3, p5)) / (2 * math.dist(p1, p4))


def mouth_ratio(points):
    """Mouth height divided by mouth width."""
    top, bottom, left, right = points
    return math.dist(top, bottom) / math.dist(left, right)


class Monitor:
    """Calibrates to your eyes, then counts alarms and yawns."""

    def __init__(self):
        self.samples = []
        self.first_sample = None
        self.ear_limit = None
        self.closed_since = None
        self.yawn_since = None
        self.alarming = False
        self.yawn_counted = False
        self.alarms = 0
        self.yawns = 0

    def face_lost(self):
        self.closed_since = self.yawn_since = None
        self.alarming = self.yawn_counted = False

    def update(self, ear, mar, now):
        """Return True while the alarm should sound."""
        if self.ear_limit is None:
            if self.first_sample is None:
                self.first_sample = now
            self.samples.append(ear)
            if now - self.first_sample >= CALIBRATION_SECONDS:
                self.ear_limit = statistics.median(self.samples) * EAR_FACTOR
            return False

        if ear < self.ear_limit:
            if self.closed_since is None:
                self.closed_since = now
            if now - self.closed_since >= CLOSED_SECONDS:
                if not self.alarming:
                    self.alarms += 1
                self.alarming = True
        else:
            self.closed_since = None
            self.alarming = False

        if mar > YAWN_LIMIT:
            if self.yawn_since is None:
                self.yawn_since = now
            if now - self.yawn_since >= YAWN_SECONDS and not self.yawn_counted:
                self.yawns += 1
                self.yawn_counted = True
        else:
            self.yawn_since = None
            self.yawn_counted = False

        return self.alarming


def beep():
    if sys.platform == "win32":
        import winsound
        winsound.Beep(2000, 300)
    else:
        print("\a", end="", flush=True)


def main():
    if not os.path.exists(MODEL):
        print("Downloading face model...")
        urllib.request.urlretrieve(URL, MODEL)

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        sys.exit("Camera not found")

    monitor = Monitor()
    start = time.monotonic()
    with vision.FaceLandmarker.create_from_options(options) as detector:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.monotonic()
            result = detector.detect_for_video(image, int((now - start) * 1000))

            def write(text, y, color=(0, 255, 0)):
                cv2.putText(frame, text, (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            if result.face_landmarks:
                face = result.face_landmarks[0]

                def points(ids):
                    return [(face[i].x * w, face[i].y * h) for i in ids]

                ear = (eye_ratio(points(LEFT)) + eye_ratio(points(RIGHT))) / 2
                alarm = monitor.update(ear, mouth_ratio(points(MOUTH)), now)

                if monitor.ear_limit is None:
                    write("Calibrating: keep your eyes open", 40, (0, 255, 255))
                else:
                    write(f"EAR: {ear:.2f}  limit: {monitor.ear_limit:.2f}", 40)
                    write(f"Alarms: {monitor.alarms}  Yawns: {monitor.yawns}", 80)
                if alarm:
                    write("WAKE UP!", 130, (0, 0, 255))
                    beep()
            else:
                monitor.face_lost()
                write("No face", 40, (0, 0, 255))

            cv2.imshow("Drowsiness Alarm", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

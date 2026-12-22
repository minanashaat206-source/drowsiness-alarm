# Driver Drowsiness Alarm

A learning project that watches the webcam, sounds an alarm when the eyes stay
closed, and counts yawns.

## How it works
- A pretrained MediaPipe Face Landmarker finds points on the face.
- Eye Aspect Ratio (eye height / width) detects closed eyes.
- The first 5 seconds calibrate the limit to your own eyes.
- Mouth opening ratio detects yawns.

## Run
    pip install mediapipe opencv-python
    python drowsiness.py

Press `q` to quit.

## Limitations
An educational prototype, not a real safety system. Accuracy can drop in low
light, with glasses, or when the head is turned.

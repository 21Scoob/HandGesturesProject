import mediapipe as mp 
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import os
import numpy as np

import cv2

# Initializam desenatorul (pentru a avea o vizualizare mai buna)
mp_drawing = mp.solutions.drawing_utils
mp_hands_styles = mp.solutions.hands_connections

# Variabile globale pentru desenare
detection_result = None


def process_result(result: vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    # Stocam rezultatul in variabila globala
    detection_result = result

    # AICI (mai tarziu) vei adauga logica de volum/like/dislike!
    # Punctele sunt in result.hand_landmarks

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

cam = cv2.VideoCapture(0)

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='/Users/21scoob/Desktop/Code/HandGesturesProject/hand_landmarker.task'),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=process_result)

with HandLandmarker.create_from_options(options) as landmarker:
    frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

    while True:
        ret, frame = cam.read()

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        landmarker.process(mp_image, int(time.time() * 1000))

        if detection_result and detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands_styles.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)

                )

        cv2.imshow('Camera', frame)

    
        if cv2.waitKey(1) == ord('q'):
            break


    cam.release()
    cv2.destroyAllWindows()
    
    


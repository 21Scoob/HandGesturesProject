import mediapipe as mp
import cv2
import math
import numpy as np
import os


mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

capture = cv2.VideoCapture(0)

min_hand_dist = 30
max_hand_dist = 2000

vol_percent = 0

with mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.5) as hands:
    while capture.isOpened():
        ret, frame = capture.read()
        frame = cv2.flip(frame, 1)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detected_image = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
      
        h, w, c = frame.shape
  
        if detected_image.multi_hand_landmarks:
            for hand_lms in detected_image.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_lms,
                                          mp_hands.HAND_CONNECTIONS,
                                        landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                                            color=(255, 0, 255), thickness=4, circle_radius=2),
                                        connection_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(
                                            color=(20, 180, 90), thickness=2, circle_radius=2)
                                        )
              
            lm_list = []
          
            for id, lm in enumerate(hand_lms.landmark):
              
                cx, cy = int(lm.x*w), int(lm.y*h)
              
                lm_list.append([id, cx, cy])
            
            if len(lm_list):
                
                x1, y1 = lm_list[4][1], lm_list[4][2] #coordonates for the tip of the thumb
                x2, y2 = lm_list[8][1], lm_list[8][2] #coordonates for the tip of the pointy finger
                
                
                cv2.circle(image, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
                cv2.circle(image, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
                cv2.line(image, (x1,y1), (x2,y2), (100,255,40), 8)
                
                length= math.hypot(x2 - x1, y2 - y1)
                
                vol_percent = np.interp(length, [min_hand_dist, max_hand_dist], [0, 100])
                
                vol_percent = int(vol_percent)
                
                try:
                    os.system(f"osascript -e 'set volume {vol_percent}'")
                except Exception as e:
                    print("Error {e}")    
                         
                
            
  
        cv2.imshow('Webcam', image)
  
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

capture.release()
cv2.destroyAllWindows()

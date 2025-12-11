import mediapipe as mp
import cv2

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

capture = cv2.VideoCapture(0)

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
                
                x_thumb_tip, y_thumb_tip = lm_list[4][1], lm_list[4][2]
                x_pointy_tip, y_pointy_tip = lm_list[8][1], lm_list[8][2]
                x_pointyknuck_tip, y_pointyknuck_tip = lm_list[5][1], lm_list[5][2]
                x_pinkyknuck_tip, y_pinkyknuck_tip = lm_list[17][1], lm_list[17][2]
                
            if y_pointy_tip - y_pointyknuck_tip >= 30 and y_pointyknuck_tip - y_thumb_tip > 150:
                
                cv2.putText(image, "LIKE!", (200,200), cv2.FONT_HERSHEY_SIMPLEX, 5, (255, 60, 60), 4)
                
            if y_thumb_tip - y_pointyknuck_tip > 100 and y_pointyknuck_tip - y_pinkyknuck_tip > 100:
            
                cv2.putText(image, "DISLIKE!", (1200,200), cv2.FONT_HERSHEY_SIMPLEX, 5, (255, 100, 20), 4)
            
  
        cv2.imshow('Webcam', image)
  
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

capture.release()
cv2.destroyAllWindows()

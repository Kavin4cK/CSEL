import face_recognition
import cv2
import numpy as np
import time
import eye_game
import RPi.GPIO as GPIO

GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)
BUZZER = 23
GPIO.setup(BUZZER, GPIO.OUT)

previous = "Unknown"
count = 0
drowsiness_detected = False
alert_start_time = 0
ALERT_DURATION = 3  # Show alert for 3 seconds

video_capture = cv2.VideoCapture(0)
file = 'image_data/image.jpg'

# Load a sample picture and learn how to recognize it.
img_image = face_recognition.load_image_file("img.jpg")
img_face_encoding = face_recognition.face_encodings(img_image)[0]

# Create arrays of known face encodings and their names
known_face_encodings = [img_face_encoding]
known_face_names = ["Ashish"]

# Initialize some variables
face_locations = []
face_encodings = []
face_names = []
process_this_frame = True

# Set up display for TFT 3.5" (480x320 resolution)
cv2.namedWindow('Video', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Video', 480, 320)

while True:
    ret, frame = video_capture.read()
    
    # Resize frame for TFT display (480x320)
    display_frame = cv2.resize(frame, (480, 320))
    
    # Resize frame for face recognition processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = small_frame[:, :, ::-1]
    
    # Only process every other frame of video to save time
    if process_this_frame:
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
        cv2.imwrite(file, small_frame)
        face_names = []
        
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
                direction = eye_game.get_eyeball_direction(file)
                print(f"Eye Direction: {direction}")
                
                if previous != direction:
                    previous = direction
                    count = 0  # Reset count when direction changes
                else:
                    count += 1
                    print(f"Same direction count: {count}")
                    
                    if count >= 10:
                        drowsiness_detected = True
                        alert_start_time = time.time()
                        count = 0  # Reset to avoid continuous triggering
                        
                        # Brief buzzer beep
                        GPIO.output(BUZZER, GPIO.HIGH)
                        time.sleep(0.2)
                        GPIO.output(BUZZER, GPIO.LOW)
                        
                        print("⚠️ DROWSINESS DETECTED!")
                        
            face_names.append(name)
    
    process_this_frame = not process_this_frame
    
    # Display the results on TFT-sized frame
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Scale to display frame size (480x320)
        scale_x = 480 / frame.shape[1]
        scale_y = 320 / frame.shape[0]
        
        top = int(top * 4 * scale_y)
        right = int(right * 4 * scale_x)
        bottom = int(bottom * 4 * scale_y)
        left = int(left * 4 * scale_x)
        
        # Draw a box around the face
        cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)
        
        # Draw a label with name
        cv2.rectangle(display_frame, (left, bottom - 30), (right, bottom), (0, 255, 0), cv2.FILLED)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(display_frame, name, (left + 6, bottom - 8), font, 0.7, (0, 0, 0), 2)
    
    # Show drowsiness alert notification
    if drowsiness_detected:
        current_time = time.time()
        if current_time - alert_start_time < ALERT_DURATION:
            # Semi-transparent overlay
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (40, 90), (440, 230), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
            
            # Border for alert box
            cv2.rectangle(display_frame, (40, 90), (440, 230), (255, 255, 255), 3)
            
            # Alert icon (warning triangle)
            pts = np.array([[240, 110], [210, 160], [270, 160]], np.int32)
            cv2.fillPoly(display_frame, [pts], (255, 255, 0))
            cv2.putText(display_frame, "!", (233, 152), 
                       cv2.FONT_HERSHEY_BOLD, 1.2, (0, 0, 0), 3)
            
            # Alert text
            cv2.putText(display_frame, "DROWSINESS", (120, 195), 
                       cv2.FONT_HERSHEY_BOLD, 1.2, (255, 255, 255), 3)
            cv2.putText(display_frame, "DETECTED!", (135, 222), 
                       cv2.FONT_HERSHEY_BOLD, 1.2, (255, 255, 255), 3)
        else:
            drowsiness_detected = False
    
    # Show status bar at top
    cv2.rectangle(display_frame, (0, 0), (480, 30), (50, 50, 50), -1)
    status_text = f"Driver Monitor: {known_face_names[0] if face_names and face_names[0] != 'Unknown' else 'Waiting...'}"
    cv2.putText(display_frame, status_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Show timestamp
    timestamp = time.strftime("%H:%M:%S")
    cv2.putText(display_frame, timestamp, (390, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Display the resulting image
    cv2.imshow('Video', display_frame)
    
    # Hit 'q' on the keyboard to quit!
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release handle to the webcam
video_capture.release()
cv2.destroyAllWindows()
GPIO.cleanup()
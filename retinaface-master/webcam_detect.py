import cv2
from retinaface import RetinaFace

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect faces
    faces = RetinaFace.detect_faces(frame)

    if isinstance(faces, dict):  # If faces detected
        for _, face in faces.items():
            facial_area = face["facial_area"]
            landmarks = face["landmarks"]

            # Draw bounding box
            x1, y1, x2, y2 = facial_area
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw landmarks
            for (lx, ly) in landmarks.values():
                cv2.circle(frame, (int(lx), int(ly)), 2, (0, 0, 255), -1)

    # Show the frame
    cv2.imshow("RetinaFace Webcam Detection", frame)

    # Exit on pressing 'q', 'ESC', or closing the window
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # 27 is ESC key
        break

    # If window is closed manually, stop loop
    if cv2.getWindowProperty("RetinaFace Webcam Detection", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()

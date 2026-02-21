import cv2
import mediapipe as mp
import pyautogui
import winsound
import time

x1 = 0
y1 = 0
x2 = 0
y2 = 0

smile_taken = False
smile_frames = 0

face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
camera = cv2.VideoCapture(0)

while True:
    ret, image = camera.read()
    if not ret:
        break

    image = cv2.flip(image, 1)
    fh, fw, _ = image.shape
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    output = face_mesh.process(rgb_image)
    landmark_points = output.multi_face_landmarks

    if landmark_points:
        landmarks = landmark_points[0].landmark

        for id, landmark in enumerate(landmarks):
            x = int(landmark.x * fw)
            y = int(landmark.y * fh)

            # Upper lip
            if id == 43:
                x1 = x
                y1 = y
                cv2.circle(image, (x, y), 4, (0, 0, 255), -1)

            # Lower lip
            if id == 287:
                x2 = x
                y2 = y
                cv2.circle(image, (x, y), 4, (0, 0, 255), -1)

        # Distance between lips
        distance = int(((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)

        # Show distance on screen
        cv2.putText(
            image,
            f"Smile Distance: {distance}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        print(distance)

        # Smile detection logic
        if distance > 80:
            smile_frames += 1
        else:
            smile_frames = 0
            smile_taken = False

        # Take selfie only once per smile
        if smile_frames >= 5 and not smile_taken:
            filename = f"smile_{int(time.time())}.jpg"
            cv2.imwrite(filename, image)
            winsound.PlaySound("sound.wav", winsound.SND_FILENAME)
            smile_taken = True
            smile_frames = 0

    cv2.imshow("Auto Selfie for Smiling Faces", image)

    if cv2.waitKey(10) == 27:
        break

camera.release()
cv2.destroyAllWindows()

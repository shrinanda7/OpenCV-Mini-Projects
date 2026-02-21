import cv2
face_cascade=cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
webcam=cv2.VideoCapture(0) # 0 is the default camera
while True:
    _,img=webcam.read()
    # cv2.imshow("Face Detection",img)
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray,1.1,6) # Detect faces in the image
    for (x,y,w,h) in faces:
        cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2) #` Draw rectangle around the faces
    cv2.imshow("Face Detection",img)
    key=cv2.waitKey(10)
    if key==27: # Esc key to stop
        break
webcam.release()
cv2.destroyAllWindows()

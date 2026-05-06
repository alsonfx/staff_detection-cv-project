# -*- coding: utf-8 -*-
"""
Created on Mon Nov 21 23:42:41 2022

@author: aalva
"""
import cv2

video = cv2.VideoCapture("2_minute_security_video.mp4")

# Object Detection from a stable camera
object_detector = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=40)


while True:
    _, frame = video.read()
    
    # Extract the front Desk Region
    # Frame shape = 1080 x 960
    front_desk = frame[220:600, 320:500]
    
    # Ojbection Detection
    mask = object_detector.apply(front_desk)
    _, mask = cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    for obj in contours:
        area = cv2.contourArea(obj)
        if area > 100:
            cv2.drawContours(front_desk, [obj], -1, (0,255,0), 2)
            x, y, w, h = cv2.boundingRect(obj)
            cv2.rectangle(front_desk, (x, y), (x+w, y+h), (0,255,0), 3)
    
    cv2.imshow("Frame", frame)
    cv2.imshow("Mask", mask)
    cv2.imshow("ROI", front_desk)
    
    
    if cv2.waitKey(30) & 0xFDF == ord('q'):
        break
    
video.release()
cv2.destroyAllWindows()




cap=cv2.VideoCapture("2_minute_security_video.mp4")
#count=0



b = model.names[0] = "person"

size=416

count=0
counter=0


color=(0,0,255)

cy1=250
offset=6
while True:
    _, frame=cap.read()
    
    front_desk = frame[220:600, 320:500]

    count += 1
    if count % 4 != 0:
        continue
    
    results = model(frame, size)
    a = results.pandas().xyxy[0]
    for index, row in a.iterrows():
        xmin = int(row.xmin)
        ymin = int(row.ymin)
        xmax = int(row.xmax)
        ymax = int(row.ymax)
        d = (row["class"])
        if d == 0:
            cv2.rectangle(frame,(xmin,ymin), (xmax, ymax), (0,0,255),2)
            rectx1,recty1 = ((xmin-xmax)/2, (ymin-ymax)/2)
            rectcenter = int(rectx1), int(recty1)
            print(rectcenter)
    
    
    cv2.imshow("Frame", frame)
    if cv2.waitKey(1)&0xFF==ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
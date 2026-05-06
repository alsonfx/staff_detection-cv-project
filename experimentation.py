# -*- coding: utf-8 -*-
"""
Created on Mon Nov 7 17:26:28 2022

@author: aalva
"""
import os
import cv2
import numpy as np
import helper_functions as hf

# Program Variables
count = 0
font = cv2.FONT_HERSHEY_SIMPLEX
fontScale = 2
color = (255, 0, 0)
thickness = 3

media_in = "media/"
media_out = "media/out/"

# Use pre-existing model for detecting human objects in a video.
# model = hf.build_yolo_model()

# Determine if we are running the code on live CCTV or existing video.
live = False

if live:
    video=cv2.VideoCapture(0,cv2.CAP_DSHOW)
    frameTime = 1
else:
    video = cv2.VideoCapture(f"{media_in}2mindec51.mp4")
    frameTime = 100

# Get video info and define output codec
width  = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = video.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*"XVID")
output = cv2.VideoWriter(f"{media_out}2minnov17_tracker.avi", fourcc, fps, (width, height))

# Initialize the multi tracker to track multiple objects
trackers = cv2.legacy.MultiTracker.create()

ok, frame = video.read()
cv2.imshow("frame", frame)

k=3
for i in range(k):
    cv2.imshow("frame", frame)
    bbi = cv2.selectROI("frame", frame)
    trackers.add(hf.get_tracker(7)(), frame, bbi)


while True:
    ok, frame = video.read()
    if not ok:
        break
    
    success, boxes = trackers.update(frame)
    for box in boxes:
        x, y, w, h = [int(a) for a in box]
        cv2.rectangle(frame,(x,y),(x+w, y+h), (255,0,0),2)
        
    cv2.imshow("frame", frame)
    output.write(frame)
    
    # Exit code
    if cv2.waitKey(100) & 0xFF==ord("q"):
        break

video.release()
output.release()
cv2.destroyAllWindows()

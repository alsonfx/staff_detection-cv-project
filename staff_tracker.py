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

input_files = sorted([vid for vid in os.listdir(media_in) if vid[-3:] in ['mp4']])
output_files = sorted([f"{media_out}{video_file[:-4]}_op.avi" for video_file in input_files])

# Use pre-existing model for detecting human objects in a video.
model = hf.build_yolo_model()

# Determine if we are running the code on live CCTV or existing video.
live = False

for i in range(len(input_files)):
    if live:
        video=cv2.VideoCapture(0,cv2.CAP_DSHOW)
        frameTime = 1
    else:
        video = cv2.VideoCapture(f"{media_in}/{input_files[i]}")
        frameTime = 100
    
    # Get video info and define output codec
    width  = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    output = cv2.VideoWriter(output_files[i], fourcc, fps, (width, height))
    
    # Initialize the multi tracker to track multiple objects
    trackers = cv2.legacy.MultiTracker.create()

    
     
    while True:
        ok, frame = video.read()
        count += 1
        if not ok:
            break
        
        # We are only concerned with detecting objects behind the front desk
        # and extract that area from the main frame.
        front_desk = frame[220:600, 320:500]
        
        # Update all the tracked objects and count the staff members behind
        # the front desk.
        tracked, boxes = trackers.update(frame)
        staff_count = 0
        print(f"Active trackers: {len(boxes)}")
        for box in boxes:
            x1, y1, x2, y2 = hf.bbox_center(box)
            cv2.rectangle(front_desk, (x1, y1), (x2, y2), (0,0,255), 2)
            if type(boxes) != tuple:
                if hf.at_front_desk(hf.bbox_center(box, False)):
                    staff_count += 1
        cv2.putText(frame, f"Total Staff behind Desk: {staff_count}",
                    (50, 50), font, fontScale, color, thickness)

    
    
        # Use the Yolov5 model to detect "persons" in the frame.
        persons = []
        (cids, cfs, bboxes) = hf.extract_data(model(front_desk))
        for (cid, cf, bbox) in zip(cids, cfs, bboxes):
            # Detect humans and add them to our detections for tracking
            if cid == 0 and cf >= .45:
                persons.append(bbox)
        
        # Determine if the people detected are already being tracked
        if type(boxes) == tuple and len(persons) > 0:
            for person in persons:
                # We can add an if statment to only add a tracker if the
                # person is wearing the staff uniform colors.
                img = hf.make_image(person, front_desk)
                if hf.wearing_uniform(img):
                    trackers.add(hf.get_tracker(7)(), front_desk, person)
        elif len(persons) > 0:
            overlap = np.full((len(persons), len(boxes)), True)
            for i in range(len(persons)):
                for j in range(len(boxes)):
                    overlap[i][j] = hf.boxes_overlap(persons[i], boxes[j])
                if not np.any(overlap):
                    # We can add an if statment to only add a tracker if the
                    # person is wearing the staff uniform colors.
                    img = hf.make_image(persons[i], front_desk)
                    if hf.wearing_uniform(img):
                        trackers.add(hf.get_tracker(7)(), front_desk, persons[i])
        
        # Display the frame and save to video file
        cv2.imshow("Frame", frame)
        output.write(frame)
        
        # Exit code
        if cv2.waitKey(frameTime) & 0xFF==ord("q"):
            break
    
    video.release()
    output.release()
    cv2.destroyAllWindows()

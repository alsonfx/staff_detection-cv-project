# -*- coding: utf-8 -*-
"""
Created on Mon Nov 7 17:50:02 2022

@author: aalva
"""
import cv2
#import time
import torch
import numpy as np

tracker_types = {1: cv2.legacy.TrackerBoosting_create,
                 2: cv2.legacy.TrackerMIL_create,
                 3: cv2.legacy.TrackerKCF_create,
                 4: cv2.legacy.TrackerTLD_create,
                 5: cv2.legacy.TrackerMedianFlow_create,
                 6: cv2.legacy.TrackerCSRT_create,
                 7: cv2.legacy.TrackerMOSSE_create}

# Variables to detect shirt color of staff employee
hl, hh, sl, sh, vl, vh = 89, 105, 110, 240, 110, 240
lowerBound=np.array([hl, sl, vl])
upperBound=np.array([hh, sh, vh])


def build_yolo_model():
    model = torch.hub.load("ultralytics/yolov5", "yolov5x", pretrained=True)
    return model

def extract_data(model_data):
    frame_data = model_data.pandas().xyxy[0]
    boxes = []
    confs = []
    class_ids = []
    for _, data in frame_data.iterrows():
        boxes.append([int(x) for x in [data.xmin, data.ymin, data.xmax, data.ymax]])
        confs.append(data.confidence)
        class_ids.append(data.name)
    return class_ids, confs, boxes

def extract_data2(model_data):
    frame_data = model_data.pandas().xyxy[0]
    boxes = []
    confs = []
    class_ids = []
    names = []
    for _, data in frame_data.iterrows():
        boxes.append([int(x) for x in [data.xmin, data.ymin, data.xmax, data.ymax]])
        confs.append(data.confidence)
        class_ids.append(data.name)
        names.append(data[6])
    return class_ids, confs, boxes, names

# Function that returns 
def bbox_center(box, bbox_only=True):
    if bbox_only:
        return [int(a) for a in box]
    x1, y1, x2, y2 = [int(a) for a in box]
    return (int((x1+x2)/2), int((y1+y2)/2))
    
def at_front_desk(center):
    c1, c2 = center
    print(c1, c2)
    return 0 <= c1 <= 180 and 0 <= c2 <= 380

def overlap_sd(box1, box2):
    xmin1, ymin1, xmax1, ymax1 = box1
    xmin2, ymin2, xmax2, ymax2 = box2
    overlap_x = xmax1 >= xmin2 >= xmin1 or xmax1 >= xmax2 >= xmin1
    overlap_y = ymax1 >= ymin2 >= ymin1 or ymax1 >= ymax2 >= ymin1
    return overlap_x and overlap_y

def boxes_overlap(box1, box2):
    return overlap_sd(box1, box2) or overlap_sd(box2, box1)

def get_tracker(tracker_id=7):
    return tracker_types.get(tracker_id)


def make_image(box, frame):
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]
    

# Convert frame to mask that only detects the color the staff uniform. If
# the area that consists of the color of uniform is greater than 200 pixels
# then we assume the person is wearing a staff uniform.
def wearing_uniform(emp):
    empHSV=cv2.cvtColor(emp,cv2.COLOR_BGR2HSV)
    colorMask=cv2.inRange(empHSV,lowerBound,upperBound)
    uniform_colors, _ = cv2.findContours(colorMask, 
                                       cv2.RETR_TREE, 
                                       cv2.CHAIN_APPROX_SIMPLE)
    for uniform_color in uniform_colors:
        area = cv2.contourArea(uniform_color)
        if area > 7:
            return True
    return False
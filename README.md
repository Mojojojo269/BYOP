# Smart Exam Cheating Detection System using Computer Vision

## Overview
This project is a computer vision based exam monitoring system that detects suspicious student behavior in real time using a webcam.

## Problem
In online and lab exams, continuous manual monitoring of students is difficult. Suspicious behavior such as looking away, looking down, no face in frame, or multiple people in the frame may indicate cheating.

## Solution
This system uses OpenCV and MediaPipe to:
- detect the face
- track facial landmarks
- estimate head direction
- identify suspicious behavior
- generate alerts
- log incidents
- save screenshots during cheating alerts

## Features
- Real-time webcam monitoring
- Face landmark detection
- Head direction estimation
- Suspicious activity detection
- Multiple face warning
- Incident logging
- Screenshot capture on cheating alert

## Tech Stack
- Python
- OpenCV
- MediaPipe
- NumPy
- Pandas

## Project Structure
smart-cheating-detection/
│
├── src/
│   ├── main.py
│   ├── face_tracker.py
│   ├── head_pose.py
│   ├── decision_logic.py
│   └── logger.py
│
├── logs/
├── screenshots/
├── requirements.txt
└── README.md

## Installation
```bash
pip install -r requirements.txt
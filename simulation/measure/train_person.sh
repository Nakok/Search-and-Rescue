#!/bin/bash
set -e
cd ~/v7_detector
export OMP_NUM_THREADS=12 MKL_ENABLE_INSTRUCTIONS=SSE4_2 MKL_CBWR=COMPATIBLE
~/PPO_DEPLOY/.venv/bin/python prep_visdrone.py ~/v7_detector/visdrone ~/v7_detector/yolo > prep.log 2>&1
~/PPO_DEPLOY/.venv/bin/yolo detect train model=~/v7_detector/yolov9t.pt data=~/v7_detector/yolo/data.yaml imgsz=960 epochs=15 batch=8 device=cpu workers=6 project=~/v7_detector/runs name=person_yolov9t exist_ok=True plots=False > train.log 2>&1
echo DONE >> train.log

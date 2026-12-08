"""First training run: YOLOv8n on the custom block dataset.

This is the script used for the initial (offline) training phase.
The resulting model worked outside Unity but could not be imported by
Unity Barracuda 3.0.0 (see the README, section "Why the model had to change").

Usage:
    pip install ultralytics
    python train_yolov8.py

Expects a YOLO-format dataset described by data.yaml (see data.yaml.example).
The dataset itself is not included in this repository.
"""
from ultralytics import YOLO

# Load the model (built from the YOLOv8n architecture definition)
model = YOLO("yolov8n.yaml")

# Train with the parameters used in the project.
# 350 images / batch 16 x 50 epochs ~= 1,094 optimisation steps.
model.train(
    data="data.yaml",
    epochs=50,
    batch=16,
    imgsz=416,
    lr0=0.01,
    project="my_training",
    name="block_model",
)

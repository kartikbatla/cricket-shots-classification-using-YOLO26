# Cricket Shot Classifier Workflow

This document outlines the end-to-end process of training a new YOLO26 image classification model to detect different cricket shots (drive, leg-glance/flick, pullshot, and sweep) from raw images.

## 1. Directory Structure Setup
The original data resides in `data/` with each subfolder representing a cricket shot class.
YOLO26 image classification requires the dataset to be structured into `train`, `val`, and `test` directories.
We use the `split-folders` library to split the `data/` folder into `dataset/train`, `dataset/val`, and `dataset/test` with a ratio of 70% training, 20% validation, and 10% testing.
- **Script:** `scripts/01_prepare_data.py`

## 2. Model Training
We use the new YOLO26 model for Image Classification.
The model is trained on the `dataset/` directory. YOLO automatically infers the 4 classes (`drive`, `legglance-flick`, `pullshot`, `sweep`) from the folder structure.
During training, the model learns the hierarchical features of different cricket shots based on the batsman's pose, bat angle, and context.
- **Script:** `scripts/02_train_yolo.py`

## 3. Testing and Evaluation
After the model finishes training, the best weights are automatically saved in `cricket_classifier_runs/shot_classification/weights/best.pt`.
We evaluate the model's accuracy on the unseen `test` dataset split that we created in step 1.
- **Script:** `scripts/03_test_model.py`

## Setup Instructions

Before running the python scripts, please install the necessary dependencies in your environment:
```powershell
pip install ultralytics split-folders
```

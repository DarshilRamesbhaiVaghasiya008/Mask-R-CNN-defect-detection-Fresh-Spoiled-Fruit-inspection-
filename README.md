# Mask-R-CNN-defect-detection-Fresh-Spoiled-Fruit-inspection-
# Mask R-CNN Defect Detection — Fresh/Spoiled Fruit & Vegetable Inspection

Automated quality inspection system combining low-cost hardware with 
deep learning and Explainable AI.

## Results
- **mAP@0.5 = 0.81** on 12-class defect detection dataset
- 679 labeled images in COCO format (6 product types × fresh/spoiled)
- Semi-supervised extension: Faster R-CNN student trained on 3,847 
  unlabeled images via pseudo-labeling

## System Overview
- Hardware: Arduino Uno, load cell (HX711), RC servo, USB webcam
- Multi-angle RGB image capture with automated weight measurement
- Instance segmentation with bounding boxes, masks, and class labels
- Explainable AI: SHAP values + Saliency Maps (Sobel gradients)

## Models
| Model | Strategy | mAP@0.5 |
|-------|----------|---------|
| Mask R-CNN (ResNet-50 + FPN) | Supervised | 0.81 |
| Faster R-CNN | Semi-supervised (pseudo-labels) | ~0.73 |

## Tech Stack
Python · PyTorch · Mask R-CNN · Faster R-CNN · YOLO · SSD · 
OpenCV · SHAP · NumPy · Matplotlib · Arduino

## Classes
12 classes: Fresh/Spoiled × Apple, Banana, Capsicum, Orange, 
Potato, Bitter Gourd

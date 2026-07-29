# Mask R-CNN Defect Detection — Fresh/Spoiled Fruit & Vegetable Inspection

Automated quality inspection system combining low-cost hardware with 
deep learning and Explainable AI (SHAP + Saliency Maps).

## Results
| Model | Strategy | mAP@0.5 |
|-------|----------|---------|
| Mask R-CNN (ResNet-50 + FPN) | Supervised baseline | **0.81** |
| Faster R-CNN | Semi-supervised (pseudo-labels) | ~0.73 |

- 12 object classes: Fresh/Spoiled × Apple, Banana, Capsicum, Orange, Potato, Bitter Gourd
- 679 labeled images (COCO format) + 3,847 unlabeled images for pseudo-labeling

## Hardware Setup
- Arduino Uno — controls servo, reads weight via load cell (HX711)
- RC servo motor — rotates platform to fixed angles for multi-view capture
- USB webcam — captures RGB images at each angle
- PC — runs detection pipeline and XAI

## File Structure
```
├── dataset/
│ ├── train/ # Training images + annotations
│ ├── valid/ # Validation images + annotations
│ ├── test/ # Test images + annotations
│ ├── README.dataset.txt
│ └── README.roboflow.txt
├── only_for_refrence_extra_practice/
│ ├── pasudeo_learning.ipynb # Semi-supervised pseudo-label experiments
│ └── student_teacher.ipynb # Student-teacher distillation experiments
├── pc_app/data/ # PC application data
├── pipeline/
│ ├── detector.py # Mask R-CNN inference
│ ├── train_detector.py # Training script
│ ├── saliency_explainer.py # Saliency map XAI
│ ├── shap_explainer.py # SHAP value XAI
│ └── init.py
├── main.py # Entry point — full inspection workflow
├── train_log_data_extraction.ipynb # Training log analysis
├── accuracy_curve.png # Training accuracy curve
├── loss_curve.png # Training loss curve
├── train_log.txt # Full training log
└── Report.pdf # Full project report

```
## Explainable AI
- **Saliency Maps** — edge-based (Sobel gradients), lightweight, real-time
- **SHAP** — instance-level detection contribution analysis

## Pretrained Weights
Model weights (.pth) not included due to file size.
Available on request — retrain using `pipeline/train_detector.py`.

## Tech Stack
Python · PyTorch · Mask R-CNN · Faster R-CNN · YOLO · SSD · OpenCV · SHAP · NumPy · Matplotlib · Arduino

# Training and evaluation script for Mask R-CNN on a custom COCO-style dataset.
#
# Main components:
#   - Data loading for train/validation using torchvision.datasets.CocoDetection.
#   - Training loop for Mask R-CNN with ResNet-50 FPN backbone.
#   - Conversion of COCO annotations to the target format expected by Mask R-CNN.
#   - Evaluation metrics:
#       * COCO-style mAP for bounding boxes and masks (using pycocotools).
#       * Binary confusion matrix for a "spoiled vs clean" decision task.
#   - Learning rate scheduling, early stopping, and checkpointing.

from pycocotools.cocoeval import COCOeval
import pycocotools.mask as mask_utils
from pycocotools import mask as maskUtils

from torchvision.datasets import CocoDetection
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.ops import box_convert
import torchvision
import torch

import albumentations as A
from albumentations.pytorch import ToTensorV2
import json
import numpy as np

# (grad cam for heat map and MobileNet for model)
# The comment above likely refers to alternative architectures or XAI methods
# that are not part of this particular training script.

# ----------------------------------------------------------------------
# Paths to COCO-style dataset (images + annotations).
# You need the following structure:
#   train_img_folder/
#       <image files>
#       annotations.json
#   val_img_folder/
#       <image files>
#       annotations.json
# ----------------------------------------------------------------------
train_img_folder = '../dataset/train'
train_ann_file   = '../dataset/train/annotations.json'

val_img_folder   = '../dataset/valid'
val_ann_file     = '../dataset/valid/annotations.json'

# ----------------------------------------------------------------------
# Torchvision transforms (applied after image loading).
# Note: These are simple augmentations (blur) and tensor conversion.
# For stronger geometric/photometric augmentation, Albumentations is
# usually preferred; see `train_transform` below.
# ----------------------------------------------------------------------
transform = transforms.Compose([
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
    transforms.ToTensor(),
])

# Albumentations augmentation pipeline (currently not plugged into the
# CocoDetection dataset, but can be used if you implement a custom
# dataset class that returns cv2 images + bboxes).
train_transform = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.CoarseDropout(
            max_holes=4,
            max_height=64,
            max_width=64,
            min_holes=1,
            fill_value=0,
            p=0.5,
        ),  # Cutout-like regularisation
        ToTensorV2(),
    ],
    bbox_params=A.BboxParams(format='coco', label_fields=['category_ids']),
)

# ----------------------------------------------------------------------
# COCO-style datasets and data loaders.
# CocoDetection returns:
#   - image: PIL image or tensor (after `transform`)
#   - target: list[annotation_dict], one dict per object instance.
# ----------------------------------------------------------------------
train_dataset = CocoDetection(train_img_folder, train_ann_file, transform=transform)
val_dataset   = CocoDetection(val_img_folder,   val_ann_file,   transform=transform)

# Custom collate function keeps images and targets as lists, which is
# what torchvision detection models expect: List[Tensor], List[Dict].
train_loader = DataLoader(
    train_dataset,
    batch_size=6,
    shuffle=True,
    collate_fn=lambda x: tuple(zip(*x)),
)
val_loader = DataLoader(
    val_dataset,
    batch_size=6,
    shuffle=False,
    collate_fn=lambda x: tuple(zip(*x)),
)

# ----------------------------------------------------------------------
# Model, optimizer, scheduler setup.
# ----------------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load Mask R-CNN with ResNet-50 FPN backbone.
# num_classes = #COCO categories + 1 for background (class 0).
# Here, the categories are taken from the training COCO object.
model = torchvision.models.detection.maskrcnn_resnet50_fpn(
    num_classes=len(train_dataset.coco.cats) + 1
)
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.3, patience=2
)

# ----------------------------------------------------------------------
# Binary classification metrics (spoiled vs clean).
# ----------------------------------------------------------------------
def evaluate_binary_confusion(
    model,
    data_loader,
    device,
    spoil_class_id=1,
    score_thresh=0.5,
):
    """
    Compute accuracy, sensitivity, and specificity for a binary task:
    spoiled (positive) vs clean (negative).

    The detection model can output multiple instances per image, but
    for this analysis each image is compressed into a single binary
    label:
        - Ground truth (GT): 1 if at least one annotation has
          category_id == spoil_class_id, else 0.
        - Prediction: 1 if the model predicts at least one detection
          with label == spoil_class_id and score >= score_thresh.

    Parameters
    ----------
    model :
        Trained Mask R-CNN model.
    data_loader :
        DataLoader over the validation or test set (CocoDetection).
    device :
        torch.device ('cuda' or 'cpu').
    spoil_class_id : int
        COCO category_id that corresponds to a "spoiled" item.
        All other categories are treated as "clean".
    score_thresh : float
        Confidence threshold for deciding if a spoiled object is present.

    Returns
    -------
    accuracy : float
    sensitivity : float
        True positive rate: TP / (TP + FN).
    specificity : float
        True negative rate: TN / (TN + FP).
    """
    model.eval()
    tp = tn = fp = fn = 0

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)

            # Loop over images in the batch.
            for out, anns in zip(outputs, targets):
                # Build GT label per image: is there any spoiled object?
                gt_spoiled = any(
                    ann["category_id"] == spoil_class_id for ann in anns
                )
                gt_label = 1 if gt_spoiled else 0

                # Build prediction per image:
                # Does the model predict any spoiled object above threshold?
                boxes = out["boxes"]
                scores = out["scores"]
                labels = out["labels"]

                spoiled_pred = False
                for lab, sc in zip(labels, scores):
                    if lab.item() == spoil_class_id and sc.item() >= score_thresh:
                        spoiled_pred = True
                        break
                pred_label = 1 if spoiled_pred else 0

                # Update confusion matrix counters.
                if gt_label == 1 and pred_label == 1:
                    tp += 1
                elif gt_label == 0 and pred_label == 0:
                    tn += 1
                elif gt_label == 0 and pred_label == 1:
                    fp += 1
                elif gt_label == 1 and pred_label == 0:
                    fn += 1

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    print(f"Validation confusion matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"Overall accuracy: {accuracy*100:.1f}%")
    print(f"Sensitivity (catch spoiled): {sensitivity*100:.1f}%")
    print(f"Specificity (accept clean): {specificity*100:.1f}%")

    return accuracy, sensitivity, specificity


# ----------------------------------------------------------------------
# COCO-style instance segmentation evaluation (single IoU type).
# ----------------------------------------------------------------------
def evaluate_coco_map(model, data_loader, device):
    """
    Compute standard COCO instance segmentation metrics (mAP) using pycocotools.

    This function:
        - runs inference on the entire dataset,
        - converts each prediction to COCO's expected JSON format
          (bbox + segmentation as RLE),
        - feeds the results into COCOeval for IoU type 'segm',
        - returns mAP@[0.5:0.95] and mAP@0.5.

    Parameters
    ----------
    model :
        Trained Mask R-CNN model.
    data_loader :
        DataLoader built from a CocoDetection dataset.
    device :
        torch.device.

    Returns
    -------
    map_5095 : float
        Mean AP over IoU thresholds 0.5:0.05:0.95.
    map_50 : float
        AP at IoU = 0.5.
    """
    model.eval()
    coco_gt = data_loader.dataset.coco
    # ids list is aligned with the dataset index, not DataLoader batch indices.
    coco_ids = data_loader.dataset.ids
    coco_results = []
    img_ids = []

    with torch.no_grad():
        for i, (images, targets) in enumerate(data_loader):
            images = [img.to(device) for img in images]
            outputs = model(images)

            for out_idx, (out, tgt) in enumerate(zip(outputs, targets)):
                # Compute the global dataset index from the batch index.
                global_idx = i * data_loader.batch_size + out_idx
                image_id = int(coco_ids[global_idx])
                img_ids.append(image_id)

                boxes = out["boxes"].cpu().numpy()
                scores = out["scores"].cpu().numpy()
                labels = out["labels"].cpu().numpy()
                masks  = out["masks"].cpu().numpy()  # [N,1,H,W]

                for box, score, label, mask in zip(boxes, scores, labels, masks):
                    # Convert soft mask to binary + RLE encoding.
                    mask = (mask[0] > 0.5).astype(np.uint8)
                    rle = mask_utils.encode(np.asfortranarray(mask))
                    # pycocotools stores RLE counts as bytes; JSON needs str.
                    rle["counts"] = rle["counts"].decode("utf-8")

                    coco_results.append(
                        {
                            "image_id": image_id,
                            "category_id": int(label),
                            "bbox": [
                                float(box[0]),
                                float(box[1]),
                                float(box[2] - box[0]),
                                float(box[3] - box[1]),
                            ],
                            "score": float(score),
                            "segmentation": rle,
                        }
                    )

    if len(coco_results) == 0:
        print("No detections to evaluate.")
        return None

    coco_dt = coco_gt.loadRes(coco_results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="segm")
    coco_eval.params.imgIds = img_ids  # restrict evaluation to seen images
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    map_5095 = coco_eval.stats[0]
    map_50   = coco_eval.stats[1]
    return map_5095, map_50


# ----------------------------------------------------------------------
# COCO-style evaluation for both bbox and mask IoU types.
# ----------------------------------------------------------------------
def evaluate_coco_masks(model, data_loader, device):
    """
    Evaluate both bounding box and segmentation performance using COCO metrics.

    This function:
        - runs inference on the full dataset,
        - converts predictions into COCO-style result dictionaries,
        - runs COCOeval twice:
            * once with iouType='bbox'
            * once with iouType='segm'
        - returns mAP@[0.5:0.95] and mAP@0.5 for both cases.

    Parameters
    ----------
    model :
        Trained Mask R-CNN model.
    data_loader :
        DataLoader built from a CocoDetection dataset.
    device :
        torch.device.

    Returns
    -------
    (box_map, box_map5) : tuple[float, float]
        Bounding-box mAP@[0.5:0.95] and mAP@0.5.
    (mask_map, mask_map5) : tuple[float, float]
        Mask mAP@[0.5:0.95] and mAP@0.5.
    """
    model.eval()
    coco_gt = data_loader.dataset.coco
    results = []

    with torch.no_grad():
        for images, targets in data_loader:
            images = [img.to(device) for img in images]
            outputs = model(images)

            # targets: list[list[ann_dict]] from CocoDetection.
            for out, anns in zip(outputs, targets):
                if len(anns) == 0:
                    continue

                # All annotations in this list share the same image_id.
                image_id = anns[0]["image_id"]

                boxes  = out["boxes"].cpu()
                scores = out["scores"].cpu().tolist()
                labels = out["labels"].cpu().tolist()
                masks  = out["masks"].cpu().numpy()  # [N,1,H,W]

                # Convert bounding boxes from [x1,y1,x2,y2] to [x,y,w,h].
                boxes_xywh = box_convert(
                    boxes, in_fmt="xyxy", out_fmt="xywh"
                ).tolist()

                for box, score, label, mask in zip(
                    boxes_xywh, scores, labels, masks
                ):
                    rle = maskUtils.encode(
                        np.asfortranarray(mask[0] > 0.5)
                    )
                    rle["counts"] = rle["counts"].decode("ascii")

                    results.append(
                        {
                            "image_id": int(image_id),
                            "category_id": int(label),
                            "bbox": box,
                            "score": float(score),
                            "segmentation": rle,
                        }
                    )

    if len(results) == 0:
        print("No detections for evaluation.")
        return (0.0, 0.0), (0.0, 0.0)

    coco_dt = coco_gt.loadRes(results)

    # Bounding-box evaluation.
    coco_eval_bbox = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval_bbox.evaluate()
    coco_eval_bbox.accumulate()
    coco_eval_bbox.summarize()
    box_map  = coco_eval_bbox.stats[0]  # mAP@[0.5:0.95]
    box_map5 = coco_eval_bbox.stats[1]  # mAP@0.5

    # Mask (segmentation) evaluation.
    coco_eval_segm = COCOeval(coco_gt, coco_dt, iouType="segm")
    coco_eval_segm.evaluate()
    coco_eval_segm.accumulate()
    coco_eval_segm.summarize()
    mask_map  = coco_eval_segm.stats[0]
    mask_map5 = coco_eval_segm.stats[1]

    return (box_map, box_map5), (mask_map, mask_map5)


# ----------------------------------------------------------------------
# Helper functions for converting COCO annotations to Mask R-CNN targets.
# ----------------------------------------------------------------------
def ann_to_mask(segmentation, height, width):
    """
    Convert COCO segmentation field to a binary mask.

    The segmentation can be:
        - a list of polygons (each polygon: flat list of [x1,y1,...]),
        - or an RLE dictionary.

    Parameters
    ----------
    segmentation :
        COCO segmentation entry.
    height, width : int
        Spatial size of the target mask.

    Returns
    -------
    mask : np.ndarray[H, W]
        Binary mask with 1s inside the object and 0s elsewhere.
    """
    if isinstance(segmentation, list):
        # Polygon format: encode and merge into a single RLE.
        rles = maskUtils.frPyObjects(segmentation, height, width)
        rle = maskUtils.merge(rles)
    else:
        # Already RLE.
        rle = segmentation
    mask = maskUtils.decode(rle)
    return mask  # shape [height, width]


def convert_to_mrcnn_target(ann_list, height, width):
    """
    Convert a list of COCO annotations to the target dict expected
    by torchvision's Mask R-CNN.

    Input (per image):
        ann_list: list of COCO annotation dictionaries, each with:
            - 'bbox' (x, y, w, h),
            - 'category_id',
            - 'segmentation' (polygon or RLE).
        height, width: image dimensions.

    Output:
        dict with:
            - boxes  : Tensor [N,4] in xyxy format.
            - labels : Tensor [N] with class indices.
            - masks  : Tensor [N,H,W] of binary masks.

        or None if there are no annotated objects in the image.
    """
    boxes, labels, masks = [], [], []
    for ann in ann_list:
        x, y, w, h = ann['bbox']
        boxes.append([x, y, x + w, y + h])
        labels.append(ann['category_id'])
        masks.append(
            torch.as_tensor(
                ann_to_mask(ann["segmentation"], height, width),
                dtype=torch.uint8,
            )
        )

    if len(boxes) == 0:
        # No objects in this image.
        return None

    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "masks": torch.stack(masks),  # [N, H, W]
    }


# ----------------------------------------------------------------------
# Training loop with validation, mAP evaluation, LR scheduling,
# early stopping, and best-model checkpointing.
# ----------------------------------------------------------------------
loss_dict_json = {}            # Stores per-batch loss components for analysis.
num_epochs = 100
best_val_loss = float('inf')
patience = 10                  # Early stopping patience in epochs.
epochs_no_improve = 0
train_loss_history = []        # Track epoch-averaged train losses.
val_loss_history   = []        # Track epoch-averaged validation losses.

# ---------------------------- TRAINING LOOP ----------------------------
for epoch in range(num_epochs):
    print(f"Epoch {epoch}")
    loss_dict_json[epoch] = {}

    # ===================== TRAIN =====================
    model.train()
    train_loss_sum = 0.0
    for batch_idx, (images, targets) in enumerate(train_loader):
        batch_targets = []
        new_images = []
        # Convert COCO-style targets per image to Mask R-CNN format.
        for t, img in zip(targets, images):
            h, w = img.shape[-2:]
            tgt = convert_to_mrcnn_target(t, h, w)
            if tgt is None:
                # Skip images without any annotations.
                continue
            batch_targets.append(tgt)
            new_images.append(img)

        if len(batch_targets) == 0:
            # Entire batch had empty targets.
            continue

        images = [img.to(device) for img in new_images]
        batch_targets = [
            {k: v.to(device) for k, v in t.items()} for t in batch_targets
        ]

        # Forward pass: the detection model returns a dict of loss terms.
        loss_dict = model(images, batch_targets)

        # Save per-batch loss values (CPU floats) for later inspection.
        loss_dict_json[epoch][batch_idx] = {
            k: float(v.detach().cpu()) for k, v in loss_dict.items()
        }
        with open("training_stats_.json", "w") as f:
            json.dump(loss_dict_json, f, indent=2)

        # Total loss is sum of all components (classification, bbox, mask, etc.).
        losses = sum(loss for loss in loss_dict.values())
        train_loss_sum += float(losses.detach().cpu())
        print(
            f"batch {batch_idx} / losses {losses} / "
            f"train_loss_sum {train_loss_sum}"
        )

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

    # ===================== VALIDATION =====================
    # Note: using model.train() here is unusual for validation; in most
    # setups you would use model.eval(). Here the code keeps .train()
    # but wraps the loop in torch.no_grad(), so gradients are still
    # disabled but batch-norm/dropout, if present, behave as in training.
    model.train()
    val_loss_sum = 0.0
    with torch.no_grad():
        for images, targets in val_loader:
            batch_targets = []
            new_images = []
            for t, img in zip(targets, images):
                h, w = img.shape[-2:]
                tgt = convert_to_mrcnn_target(t, h, w)
                if tgt is None:
                    continue
                batch_targets.append(tgt)
                new_images.append(img)

            if len(batch_targets) == 0:
                continue

            images = [img.to(device) for img in new_images]
            batch_targets = [
                {k: v.to(device) for k, v in t.items()} for t in batch_targets
            ]

            loss_dict_val = model(images, batch_targets)
            val_losses = sum(loss for loss in loss_dict_val.values())
            val_loss_sum += float(val_losses.detach().cpu())
            print(f" / val_loss_sum {val_loss_sum} / val_losses {val_losses}")

    # ===================== COCO mAP EVALUATION =====================
    map_5095, map_50 = evaluate_coco_map(model, val_loader, device)
    print(
        f"Epoch {epoch} | mAP@[0.5:0.95]: {map_5095:.3f} | "
        f"mAP@0.5: {map_50:.3f}"
    )

    (box_map, box_map5), (mask_map, mask_map5) = evaluate_coco_masks(
        model, val_loader, device
    )
    print(
        f"Epoch {epoch}: "
        f"bbox mAP@[0.5:0.95]={box_map:.3f}, mAP@0.5={box_map5:.3f} | "
        f"mask mAP@[0.5:0.95]={mask_map:.3f}, mAP@0.5={mask_map5:.3f}"
    )

    # ===================== BOOKKEEPING =====================
    train_loss_avg = train_loss_sum / len(train_loader)
    val_loss_avg   = val_loss_sum   / len(val_loader)
    train_loss_history.append(train_loss_avg)
    val_loss_history.append(val_loss_avg)
    print(
        f"Epoch {epoch} | Train loss: {train_loss_avg:.3f} | "
        f"Val loss: {val_loss_avg:.3f}"
    )

    # Evaluate binary spoiled/clean performance for additional insight.
    evaluate_binary_confusion(
        model,
        val_loader,
        device,
        spoil_class_id=1,
        score_thresh=0.5,
    )

    # Learning-rate scheduler step uses validation loss as the signal.
    scheduler.step(val_loss_avg)

    # ===================== EARLY STOPPING & CHECKPOINT =====================
    if val_loss_avg < best_val_loss:
        best_val_loss = val_loss_avg
        epochs_no_improve = 0
        torch.save(model.state_dict(), "maskrcnn_best_1.pth")
        print("Best model updated.")
    else:
        epochs_no_improve += 1
        print(f"  No improvement for {epochs_no_improve} epoch(s).")

    if epochs_no_improve >= patience:
        print(f"Early stopping triggered at epoch {epoch}.")
        break

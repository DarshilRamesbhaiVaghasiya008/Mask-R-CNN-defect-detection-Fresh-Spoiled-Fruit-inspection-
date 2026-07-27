# detector.py
#
# This module wraps the trained Mask R‑CNN model and provides
# convenience functions to:
#  - load the detector with the correct number of classes,
#  - run inference on PIL or OpenCV (cv2) images,
#  - apply a confidence threshold and return cleaned results.

import torch
import torchvision
import cv2
from PIL import Image

# Select computation device once. If a CUDA‑capable GPU is available,
# it will be used; otherwise, inference falls back to CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# List of all semantic categories used in the dataset.
# "id" must match the category_id in the COCO annotations.
# id=0 is a generic "Fruits-Vegetables" superclass (not used by the model),
# ids 1–12 correspond to the specific fresh/spoiled classes.
CATEGORIES = [
    {"id": 0,  "name": "Fruits-Vegetables"},
    {"id": 1,  "name": "Fresh Apple"},
    {"id": 2,  "name": "Fresh Banana"},
    {"id": 3,  "name": "Fresh Capsicum"},
    {"id": 4,  "name": "Fresh Orange"},
    {"id": 5,  "name": "Fresh Potato"},
    {"id": 6,  "name": "Fresh Bittergourd"},
    {"id": 7,  "name": "Spoiled Apple"},
    {"id": 8,  "name": "Spoiled Banana"},
    {"id": 9,  "name": "Spoiled Bittergourd"},
    {"id": 10, "name": "Spoiled Capsicum"},
    {"id": 11, "name": "Spoiled Orange"},
    {"id": 12, "name": "Spoiled Potato"},
]

# Helper dictionary that maps numeric class id -> human‑readable name.
# This is used when drawing labels or printing explanations.
CLASS_ID_TO_NAME = {c["id"]: c["name"] for c in CATEGORIES}


def load_detector(weights_path: str = "config/maskrcnn_best_1.pth"):
    """
    Load the Mask R‑CNN detector with project‑specific weights.

    Parameters
    ----------
    weights_path : str
        Path to the .pth file containing the trained model parameters.

    Notes
    -----
    - The model is created with `num_classes = len(CATEGORIES) + 1`
      because torchvision's detection models reserve one class id
      for the "background" (no object).
    - The function returns the model in eval mode on the selected device.
    """
    num_classes = len(CATEGORIES) + 1  # +1 for background class
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        num_classes=num_classes
    )
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def run_detector_on_pil(model, img_pil: Image.Image):
    """
    Run the detector on a PIL image.

    Steps
    -----
    1. Convert PIL image to PyTorch tensor in [0,1].
    2. Run Mask R‑CNN in eval mode on a batch of size 1.
    3. Post‑process the raw output (apply score threshold etc.).

    Returns
    -------
    dict
        Dictionary with keys 'boxes', 'labels', 'scores'.
        - boxes  : numpy array of shape [N,4] in xyxy format.
        - labels : list of integer class ids.
        - scores : list of confidence scores in [0,1].
    """
    img_tensor = torchvision.transforms.ToTensor()(img_pil).to(device)
    with torch.no_grad():
        outputs = model([img_tensor])
    result = outputs[0]
    return _postprocess_result(result)


def run_detector_on_cv2(model, frame_bgr):
    """
    Run the detector on an OpenCV BGR image.

    OpenCV uses BGR channel ordering, while torchvision expects RGB.
    This function converts BGR -> RGB, wraps the frame as a PIL Image,
    and then delegates to `run_detector_on_pil`.

    Parameters
    ----------
    model :
        Loaded Mask R‑CNN model.
    frame_bgr : np.ndarray
        Image from cv2.VideoCapture (height x width x 3, BGR).

    Returns
    -------
    dict
        Same structure as `run_detector_on_pil`.
    """
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(frame_rgb)
    return run_detector_on_pil(model, img_pil)


# Global confidence threshold: detections with score below this value
# are discarded. This is tuned on the validation set.
DET_SCORE_THRESH = 0.6


def _postprocess_result(result, score_thresh: float = DET_SCORE_THRESH):
    """
    Filter and format the raw output dictionary from Mask R‑CNN.

    The original output `result` contains PyTorch tensors for:
    - 'boxes'  : [N,4] float32 (xyxy)
    - 'labels' : [N]   int64   (class ids)
    - 'scores' : [N]   float32 (confidence)

    This helper:
    - moves them to CPU,
    - converts to numpy / Python lists,
    - keeps only entries with score >= score_thresh.

    Returns
    -------
    dict
        {'boxes': np.ndarray, 'labels': list[int], 'scores': list[float]}
    """
    boxes = result["boxes"].cpu().numpy()
    labels = result["labels"].cpu().numpy().tolist()
    scores = result["scores"].cpu().numpy().tolist()

    # Indices of detections whose score passes the threshold.
    keep = [i for i, s in enumerate(scores) if s >= score_thresh]

    # If nothing passes, return empty arrays/lists with the correct types.
    boxes = boxes[keep] if keep else boxes[:0]
    labels = [labels[i] for i in keep]
    scores = [scores[i] for i in keep]

    return {"boxes": boxes, "labels": labels, "scores": scores}

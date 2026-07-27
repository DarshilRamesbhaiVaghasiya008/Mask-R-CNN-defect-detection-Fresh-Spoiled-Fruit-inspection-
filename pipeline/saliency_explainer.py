# xai/saliency_explainer.py
#
# This module provides a very lightweight "saliency" function that
# highlights visually important regions in an image.  It does NOT use
# neural‑network gradients (Grad‑CAM etc.) but simple image gradients,
# which makes it robust and fast enough for real‑time use.

import torch
import numpy as np
# from captum.attr import Saliency   # gradient‑based alternative, not used here
from torchvision import transforms
from PIL import Image
import cv2

# Use the same device convention as the rest of the project.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Basic preprocessing (currently not used by the active saliency function,
# but kept for compatibility if a gradient‑based variant is added later).
_preprocess = transforms.Compose([transforms.ToTensor()])


def _forward_score(model, x):
    """
    Helper for gradient‑based saliency (currently unused).

    Parameters
    ----------
    model :
        Detection model (Mask R‑CNN).
    x : torch.Tensor
        Input batch with shape [B, C, H, W].

    Returns
    -------
    torch.Tensor
        Scalar tensor containing the highest detection score for the
        first image in the batch. If no detections are present, returns
        a zero tensor so that gradients can still be back‑propagated.

    Notes
    -----
    This function is kept for completeness in case a future version
    switches back to autograd‑based saliency (e.g. Captum).
    """
    outputs = model(x)
    out0 = outputs[0]
    scores = out0["scores"]
    if scores.numel() == 0:
        # No detections -> return 0 while preserving gradient path.
        return scores.new_zeros(1)
    # Use the maximum score over all detections as a single scalar.
    s = scores.max().unsqueeze(0)
    return s


def saliency_explanation(model, frame_bgr: np.ndarray) -> np.ndarray:
    """
    Compute a simple edge‑based saliency map for one frame.

    This function is intentionally independent of the model weights:
    it only works on the raw input image and approximates "important"
    regions by detecting strong intensity changes (edges).  This is
    much cheaper than Grad‑CAM or SHAP and therefore suitable for
    live video.

    Parameters
    ----------
    model :
        Detector model (not used in the current implementation).
        Included in the signature so that the function can later be
        replaced by a gradient‑based version without changing callers.
    frame_bgr : np.ndarray
        Input image from OpenCV in BGR format, shape [H, W, 3].

    Returns
    -------
    mag : np.ndarray
        2D saliency map of shape [H, W] with values in [0, 1].
        Larger values indicate stronger local contrast / edges.
    """
    # Convert to grayscale since edge magnitude does not require colour.
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # Compute horizontal and vertical Sobel derivatives.
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    # Gradient magnitude provides a simple measure of edge strength.
    mag = cv2.magnitude(gx, gy)

    # Normalise to [0,1] for stable visualisation and blending.
    if mag.max() > 0:
        mag = mag / mag.max()

    return mag  # [H, W], float32

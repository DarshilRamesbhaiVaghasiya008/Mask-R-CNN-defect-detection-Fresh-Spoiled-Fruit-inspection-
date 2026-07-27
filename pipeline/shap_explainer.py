# xai/shap_explainer.py
#
# This module integrates SHAP with the Mask R‑CNN detector in order to
# obtain pixel‑wise explanations for a single image.  The idea is:
#   - wrap Mask R‑CNN as a function f(x) that returns one scalar score
#     per image (here: the highest detection score),
#   - let SHAP perturb regions of the image and observe how f(x) changes,
#   - interpret the resulting Shapley values as an importance map.

import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import shap

# Use the same device convention as the rest of the project so that the
# model stays consistently on GPU or CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Simple preprocessing: convert PIL image to a PyTorch tensor in [0,1].
_preprocess = transforms.Compose([transforms.ToTensor()])


def _preprocess_input_batch(x):
    """
    Convert a batch of numpy images to a list of tensors for Mask R‑CNN.

    Parameters
    ----------
    x : np.ndarray
        Batch of images with shape [B, H, W, C], RGB, values either in
        [0,1] (float) or [0,255] (uint8).

    Returns
    -------
    list[torch.Tensor]
        List of tensors with shape [3, H, W] in [0,1], suitable for
        passing directly to the detection model.
    """
    batch = []
    for img in x:
        # Ensure uint8 0‑255 input for PIL if necessary.
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)
        pil_img = Image.fromarray(img)
        timg = _preprocess(pil_img)  # -> tensor [3,H,W], float32 in [0,1]
        batch.append(timg)
    return batch


def make_model_fn(maskrcnn_model):
    """
    Wrap a Mask R‑CNN model into a function f(x) -> y for SHAP.

    SHAP's image explainer expects a callable:

        y = f(x)

    where:
        - x is a numpy array of shape [B, H, W, C] (batch of RGB images),
        - y is a 1‑D numpy array of length B (one scalar per image).

    In this project, the scalar is chosen as the *highest detection score*
    produced by Mask R‑CNN for each image.  This approximates the overall
    confidence that some object of interest is present.

    Parameters
    ----------
    maskrcnn_model :
        Trained Mask R‑CNN model in eval mode.

    Returns
    -------
    callable
        Function mapping numpy image batches to numpy score vectors.
    """

    def model_fn(x):
        """
        x : np.ndarray
            Input batch with shape [B, H, W, C], RGB, 0–255.

        Returns
        -------
        np.ndarray
            1‑D array of length B; each element is the top detection
            score for the corresponding image (or 0.0 if there are
            no detections).
        """
        # Convert numpy batch to list of tensors on the correct device.
        imgs = _preprocess_input_batch(x)
        imgs = [img.to(device) for img in imgs]

        with torch.no_grad():
            results = maskrcnn_model(imgs)

        outputs = []
        for result in results:
            scores = result["scores"]
            if len(scores) > 0:
                top_score = scores.max().item()
                outputs.append(top_score)
            else:
                # If nothing is detected, treat the confidence as zero.
                outputs.append(0.0)

        return np.array(outputs)

    return model_fn


def shap_explanation(maskrcnn_model,
                     frame_bgr,
                     max_evals: int = 400,
                     batch_size: int = 8):
    """
    Compute SHAP values for a single BGR frame with respect to Mask R‑CNN.

    Steps
    -----
    1. Convert the OpenCV BGR frame to RGB and build a batch of size 1.
    2. Wrap Mask R‑CNN into a SHAP‑compatible model function that returns
       one scalar per image (max detection score).
    3. Use SHAP's `Image` masker with inpainting ('inpaint_telea') to
       define how pixels are "hidden" during Shapley sampling.
    4. Run `shap.Explainer` to obtain an Explanation object.

    Parameters
    ----------
    maskrcnn_model :
        Trained Mask R‑CNN model (already moved to `device` and in eval mode).
    frame_bgr : np.ndarray
        Input image from OpenCV in BGR format, shape [H, W, 3].
    max_evals : int
        Upper bound on the number of model evaluations SHAP is allowed to
        perform. Larger values give smoother explanations but are slower.
    batch_size : int
        Batch size used internally by SHAP when evaluating multiple masks.

    Returns
    -------
    shap_values : shap.Explanation
        SHAP explanation object; can be visualised with `shap.image_plot`.
    img_arr : np.ndarray
        The RGB image array [H, W, C] that was actually explained.
        This is convenient for saving plots alongside the corresponding frame.
    """
    # Convert BGR (OpenCV) to RGB (standard for PIL/SHAP).
    frame_rgb = frame_bgr[:, :, ::-1]
    img_arr = np.array(frame_rgb, dtype=np.uint8)  # [H, W, C]

    # SHAP expects a batch even if we only explain one image.
    images = np.stack([img_arr])  # [1, H, W, C]

    # Build SHAP-compatible model function based on Mask R‑CNN.
    model_fn = make_model_fn(maskrcnn_model)

    # Define how image regions are masked during SHAP sampling.
    # "inpaint_telea" fills masked regions in a visually plausible way,
    # which often leads to more interpretable explanations.
    masker = shap.maskers.Image("inpaint_telea", img_arr.shape)

    # Create the explainer and compute SHAP values for the single image.
    explainer = shap.Explainer(model_fn, masker)
    shap_values = explainer(images, max_evals=max_evals, batch_size=batch_size)

    return shap_values, img_arr

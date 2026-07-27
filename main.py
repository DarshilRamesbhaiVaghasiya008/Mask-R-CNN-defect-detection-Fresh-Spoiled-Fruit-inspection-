import os
import time
from datetime import datetime
from collections import Counter

import matplotlib.pyplot as plt
import cv2
import numpy as np
import serial  # communication with Arduino over USB serial
import shap

from pipeline.detector import (
    load_detector,        # loads the trained Mask R‑CNN model
    run_detector_on_cv2,  # runs inference on a single OpenCV frame
    CLASS_ID_TO_NAME,     # mapping from numeric class id -> human‑readable name
    DET_SCORE_THRESH,     # global detection score threshold
)
from pipeline.saliency_explainer import saliency_explanation
from pipeline.shap_explainer import shap_explanation


# -------------------------------------------------------------------
# Configuration parameters (can be tuned without changing main code)
# -------------------------------------------------------------------

# Root directories where each inspection session will be stored.
# Every time run_session() is called, a new subfolder with a timestamp
# will be created inside IMAGES_ROOT and VIDEOS_ROOT.
IMAGES_ROOT = "pc_app/data/images"
VIDEOS_ROOT = "pc_app/data/videos"

# Frames per second for the saved video file of the whole session.
TARGET_FPS = 20

# Number of distinct camera views (angles) that will be captured
# for each inspected item as the platform rotates.
SESSION_VIEWS = 5

# After sending a "rotate" command to the Arduino, the code waits
# this many seconds before capturing the next image to allow the
# platform and the item to settle (avoid motion blur).
CAPTURE_DELAY_AFTER_ROTATE = 3.0  # seconds

# Minimum measured weight required to treat the platform as "occupied".
# This avoids capturing empty-platform frames or noise from the sensor.
WEIGHT_THRESHOLD = 5.0  # grams

# If an object is removed during a session (weight drops below threshold),
# the system will wait up to this many seconds for the object to return
# before aborting the session.
WEIGHT_LOSS_TIMEOUT = 180.0  # seconds


# -------------------------------------------------------------------
# Utility functions (filesystem, camera, video, serial)
# -------------------------------------------------------------------

def ensure_dir(path: str) -> None:
    """
    Create a directory if it does not already exist.

    This is used to make sure that image/video output folders exist
    before files are written into them.
    """
    os.makedirs(path, exist_ok=True)


def open_camera(camera_index: int = 0,
                width: int = 1280,
                height: int = 720) -> cv2.VideoCapture:
    """
    Open a webcam and configure its resolution.

    Parameters
    ----------
    camera_index : int
        Index of the camera device (0 = default webcam).
    width, height : int
        Desired frame resolution.

    Returns
    -------
    cv2.VideoCapture
        An OpenCV camera object ready for reading frames.
    """
    cam = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cam.isOpened():
        raise RuntimeError(f"Failed to open camera index {camera_index}")

    cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Camera auto‑exposure and auto‑white‑balance need a short warm‑up.
    # A few dummy reads help stabilise the image before actual capture.
    for _ in range(5):
        cam.read()
        time.sleep(0.05)

    return cam


def open_video_writer(out_path: str,
                      fps: float,
                      frame_size: tuple[int, int]) -> cv2.VideoWriter:
    """
    Create an OpenCV VideoWriter that stores frames into an MP4 file.

    Parameters
    ----------
    out_path : str
        Path of the output video file.
    fps : float
        Desired frame rate.
    frame_size : (width, height)
        Spatial resolution of the video.

    Returns
    -------
    cv2.VideoWriter
        Object that can be used with .write(frame).
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(out_path, fourcc, fps, frame_size)


# ------------------------- Arduino helpers -------------------------

def open_arduino(port: str = "COM15",
                 baud: int = 9600,
                 timeout: float = 1.0) -> serial.Serial:
    """
    Open a serial connection to the Arduino board.

    Parameters
    ----------
    port : str
        Serial port name (depends on OS, e.g. 'COM15' on Windows).
    baud : int
        Baud rate; must match the setting in the Arduino sketch.
    timeout : float
        Read timeout for serial.readline() in seconds.

    Returns
    -------
    serial.Serial
        Open serial connection to the board.
    """
    ser = serial.Serial(port=port, baudrate=baud, timeout=timeout)
    # After a new serial connection is opened, Arduino boards usually reset.
    # Wait a short time to allow the board to boot.
    time.sleep(2.0)
    return ser


# Global mutable container used to store the last valid weight reading.
# A list is used instead of a simple float so inner functions can modify
# last_weight[0] without declaring it as 'global'.
last_weight = [0.0]


def parse_weight(line: str) -> float | None:
    """
    Extract the weight value (in grams) from a textual line printed by Arduino.

    Example input:
        '13:41:20.686 -> Temp (C): 23.7 | Humidity (%): 20.0 | Weight (g): 15.99 | current_angle (g): 0'

    Returns
    -------
    float or None
        Parsed weight if found, otherwise None.
    """
    if "Weight (g):" not in line:
        return None
    try:
        part = line.split("Weight (g):", 1)[1]
        val_str = part.split("|", 1)[0].strip()
        return float(val_str)
    except ValueError:
        # If parsing fails, simply ignore this line.
        return None


def read_weight_from_serial(ser: serial.Serial) -> float | None:
    """
    Read a single line from the Arduino serial connection and, if it
    contains a weight value, update 'last_weight[0]'.

    Returns the parsed weight (float) or None if no valid value is present.
    """
    try:
        line = ser.readline().decode(errors="ignore").strip()
        if line:
            print(f"[arduino] Read line: {line}")
        w = parse_weight(line)
        if w is not None:
            last_weight[0] = w
            print(f"[arduino] Parsed weight: {last_weight[0]:.2f} g")
        return w
    except Exception as e:
        # Robustness against random serial errors
        print(f"[arduino] Error reading line: {e}")
        return None


def send_rotate_command(ser: serial.Serial) -> None:
    """
    Send a 'rotate' command to the Arduino.

    On the microcontroller side, this command should trigger the servo
    to rotate the platform to the next predefined angle.
    """
    ser.write(b"rotate\n")


# -------------------------------------------------------------------
# XAI visual and textual explanations
# -------------------------------------------------------------------

def explain_visual(model, frame_bgr: np.ndarray, det_output: dict) -> np.ndarray:
    """
    Construct a visual explanation image that combines:

    1. The original camera frame.
    2. Bounding boxes + class labels + scores from Mask R‑CNN.
    3. A saliency heatmap (edge‑based) that highlights regions with
       strong visual changes.

    Parameters
    ----------
    model :
        Trained detection model (Mask R‑CNN).
    frame_bgr : np.ndarray
        Original frame from OpenCV in BGR format.
    det_output : dict
        Output of run_detector_on_cv2, containing 'boxes', 'labels', 'scores'.

    Returns
    -------
    np.ndarray
        BGR image with overlay used for saving to disk.
    """
    vis = frame_bgr.copy()

    # Draw bounding boxes and labels on the copy.
    for box, label, score in zip(det_output["boxes"],
                                 det_output["labels"],
                                 det_output["scores"]):
        x1, y1, x2, y2 = box.astype(int)
        cls_name = CLASS_ID_TO_NAME.get(label, str(label))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        text = f"{cls_name} {score:.2f}"
        cv2.putText(
            vis,
            text,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )

    # Compute saliency heatmap in [0,1] and convert to colour for overlay.
    heatmap = saliency_explanation(model, frame_bgr)  # [H,W], float32
    heatmap_color = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8),
        cv2.COLORMAP_JET,
    )
    # applyColorMap returns BGR; convert to RGB to mix consistently.
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend original + heatmap: alpha controls strength of explanation.
    alpha = 0.5
    vis = cv2.addWeighted(vis, 1 - alpha, heatmap_color, alpha, 0)
    return vis


def explain_text(item_predictions: list[dict]) -> str:
    """
    Build a human‑readable textual explanation summarising all views.

    The function:
    - Takes the highest scoring detection from each view.
    - Performs majority vote over labels.
    - Computes average confidence for the winning label.
    - Returns a short descriptive sentence.
    """
    top_per_view: list[tuple[int, float]] = []

    for vp in item_predictions:
        labels = vp["labels"]
        scores = vp["scores"]
        if not labels:
            # View with no detections is ignored.
            continue
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        top_per_view.append((labels[best_idx], scores[best_idx]))

    if not top_per_view:
        return "No confident detections across the views; the decision is uncertain."

    # Count how often each label appears as the top detection.
    labels_only = [l for l, _ in top_per_view]
    counts = Counter(labels_only)
    final_label, count = counts.most_common(1)[0]

    # Average confidence only over views that support the final label.
    avg_score = sum(
        s for l, s in top_per_view if l == final_label
    ) / count
    cls_name = CLASS_ID_TO_NAME.get(final_label, str(final_label))

    views_total = len(item_predictions)

    return (
        f"The item is classified as {cls_name} based on {count} out of "
        f"{views_total} views, with an average confidence of {avg_score:.2f}."
    )


# -------------------------------------------------------------------
# Multi‑view aggregation (numerical only, no text)
# -------------------------------------------------------------------

def aggregate_item_prediction(view_predictions: list[dict]) -> int | None:
    """
    Turn a list of per‑view detections into a single item‑level label.

    Strategy:
    - For each view, take the label of the detection with highest score.
    - Perform majority vote over these labels.
    - Return the winning label id, or None if all views were empty.
    """
    top_labels: list[int] = []
    for vp in view_predictions:
        labels = vp.get("labels", [])
        scores = vp.get("scores", [])
        if not labels:
            continue
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        top_labels.append(labels[best_idx])

    if not top_labels:
        return None

    counts = Counter(top_labels)
    final_label, _ = counts.most_common(1)[0]
    return final_label


def wait_for_weight_again(ser: serial.Serial,
                          timeout: float = WEIGHT_LOSS_TIMEOUT) -> bool:
    """
    When the object is removed during capture (weight < threshold),
    call this function to wait for it to return.

    The loop:
    - Repeatedly reads weight from Arduino.
    - Stops early if weight exceeds threshold again.
    - Aborts if timeout is exceeded or user presses 'q'.

    Returns
    -------
    bool
        True if weight recovered, False if timeout / user abort.
    """
    start = time.time()
    while time.time() - start < timeout:
        read_weight_from_serial(ser)  # updates global last_weight[0]
        if last_weight[0] >= WEIGHT_THRESHOLD:
            print(f"\n[arduino] Weight recovered: {last_weight[0]:.2f} g")
            return True
        print(
            f"[arduino] Waiting for weight to return "
            f"({int(time.time()-start)}s), current={last_weight[0]:.2f} g",
            end="\r",
        )
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[ui] Quit requested while waiting for weight.")
            return False
        time.sleep(1.0)

    print("\n[arduino] Weight did not return within timeout.")
    return False


# -------------------------------------------------------------------
# Main inspection pipeline for a single item
# -------------------------------------------------------------------

def run_session(
    camera_index: int = 0,
    arduino_port: str = "COM15",
    session_views: int = SESSION_VIEWS,
    window_name: str = "Live Preview",
    det_score_thresh: float | None = None,
):
    """
    Run a complete inspection session for a single item.

    High‑level steps:
    1. Wait until the load cell indicates that an object is on the platform.
    2. For each view:
       - Ensure the object is still present (weight above threshold).
       - Capture an RGB frame from the camera.
       - Run Mask R‑CNN detection and save predictions.
       - Compute a saliency‑based visual explanation.
       - Record the view into a session‑specific folder and video file.
    3. After all views:
       - Combine all view‑wise predictions into a final label.
       - Generate a textual explanation.
       - Compute a SHAP explanation for the most confident view.
    4. Return final label and explanation text.
    """
    ensure_dir(IMAGES_ROOT)
    ensure_dir(VIDEOS_ROOT)

    # Create a unique subfolder based on timestamp so that each session
    # is fully separated (useful for later offline analysis).
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(IMAGES_ROOT, f"session_{session_id}")
    ensure_dir(session_dir)
    print(f"[session] Starting session: {session_dir}")

    # Open camera and grab one frame to infer resolution.
    cam = open_camera(camera_index)
    ok, frame = cam.read()
    if not ok or frame is None:
        cam.release()
        raise RuntimeError("Camera returned no frames")

    h, w = frame.shape[:2]
    video_path = os.path.join(VIDEOS_ROOT, f"session_{session_id}.mp4")
    vw = open_video_writer(video_path, fps=TARGET_FPS, frame_size=(w, h))
    print(f"[video] Recording to: {video_path}")

    # Open Arduino serial connection and load the detection model.
    ser = open_arduino(arduino_port)
    model = load_detector()
    # Optionally override global detection score threshold.
    if det_score_thresh is not None:
        DET_SCORE_THRESH = det_score_thresh

    # Storage for per‑view predictions.
    item_view_predictions: list[dict] = []
    captured_views = 0

    # The SHAP explanation will be computed for the "best" view, which
    # is defined as the frame with the highest single detection score.
    best_frame_bgr: np.ndarray | None = None
    best_score = -1.0

    try:
        # ---------------- 1) Wait for object to be placed ----------------
        print("[arduino] Waiting for weight > threshold...")
        while True:
            read_weight_from_serial(ser)  # updates last_weight[0]
            if last_weight[0] >= WEIGHT_THRESHOLD:
                print(
                    f"\n[item] Object detected on platform, "
                    f"weight={last_weight[0]:.2f} g."
                )
                # Allow small settling time and discard a few frames so that
                # the first captured image is stable and sharp.
                time.sleep(0.2)
                for _ in range(3):
                    cam.read()
                break

            print(
                f"[arduino] Waiting... current weight="
                f"{last_weight[0]:.2f} g",
                end="\r",
            )
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[ui] Quit requested while waiting.")
                return
            time.sleep(0.2)

        # ---------------- 2) Capture N views while rotating ---------------
        while captured_views < session_views:
            # Before each capture, verify that the object is still present.
            read_weight_from_serial(ser)
            if last_weight[0] < WEIGHT_THRESHOLD:
                print(
                    f"\n[arduino] Weight dropped to {last_weight[0]:.2f} g. "
                    f"Pausing capture."
                )
                ok = wait_for_weight_again(ser)
                if not ok:
                    print("[session] Aborting due to missing object.")
                    break

                # After the object returns, again flush some frames.
                time.sleep(CAPTURE_DELAY_AFTER_ROTATE)
                for _ in range(3):
                    cam.read()

            # Wait for the platform to finish the rotation.
            time.sleep(CAPTURE_DELAY_AFTER_ROTATE)

            # Capture one RGB frame from the webcam.
            ok, frame = cam.read()
            if not ok or frame is None:
                print("[camera] Failed to read frame.")
                break

            # Show live preview and write current frame into the video file.
            cv2.imshow(window_name, frame)
            vw.write(frame)

            # Construct a unique filename for the still image.
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            img_name = f"view_{captured_views:02d}_{ts}.jpg"
            img_path = os.path.join(session_dir, img_name)

            # Save the raw image to disk.
            if cv2.imwrite(img_path, frame):
                print(
                    f"[capture] Saved view {captured_views+1}/"
                    f"{session_views}: {img_path}"
                )

                # Run the detector on this frame and store predictions.
                det_output = run_detector_on_cv2(model, frame)
                item_view_predictions.append(det_output)

                # Track which frame gives the highest single detection score.
                if det_output["scores"]:
                    top_score = max(det_output["scores"])
                    if top_score > best_score:
                        best_score = top_score
                        best_frame_bgr = frame.copy()

                # Generate and save an explanatory overlay (boxes + saliency).
                vis_expl = explain_visual(model, frame, det_output)
                expl_path = os.path.join(
                    session_dir,
                    f"view_{captured_views:02d}_expl.jpg",
                )
                cv2.imwrite(expl_path, vis_expl)

                captured_views += 1
            else:
                print("[capture] Failed to save image")

            if captured_views >= session_views:
                break

            # Ask Arduino to rotate to the next view.
            send_rotate_command(ser)
            print("[arduino] Sent rotate command")
            time.sleep(CAPTURE_DELAY_AFTER_ROTATE)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[ui] Quit requested")
                break

    finally:
        # Always release hardware resources, even if an error occurs.
        cam.release()
        vw.release()
        ser.close()
        cv2.destroyAllWindows()

    # ---------------- 3) Aggregation and XAI summaries -------------------

    # Turn per‑view detections into a single item‑level class label.
    final_label = aggregate_item_prediction(item_view_predictions)
    label_name = CLASS_ID_TO_NAME.get(final_label, str(final_label))

    # Generate a natural language explanation based on multi‑view evidence.
    text_expl = explain_text(item_view_predictions)

    print(f"[result] Session: {session_dir}")
    print(f"[result] Final item label: {label_name}")
    print(f"[result] Explanation: {text_expl}")

    # Save a small text file summarising the decision for this item.
    result_txt = os.path.join(session_dir, "result.txt")
    with open(result_txt, "w", encoding="utf-8") as f:
        f.write(f"final_label_id: {final_label}\n")
        f.write(f"final_label_name: {label_name}\n")
        f.write(f"explanation: {text_expl}\n")

    # ---------------- 4) SHAP explanation for the best view --------------

    if best_frame_bgr is not None:
        print("[xai] Computing SHAP explanation for best view...")

        # shap_explanation wraps the Mask R‑CNN into a function that returns
        # the top detection score, then runs SHAP on an image to estimate
        # how masking different regions changes that score. [file:1680]
        shap_values, img_arr = shap_explanation(
            model,
            best_frame_bgr,
            max_evals=400,
            batch_size=8,
        )

        # Save raw SHAP values as a .npy file so they can be re‑used later
        # without recomputing the explanation (which is expensive).
        np.save(
            os.path.join(session_dir, "best_view_shap.npy"),
            shap_values.values,
        )

        # Optional interactive display (when running locally with GUI).
        shap.image_plot(shap_values)

        # Save a high‑resolution PNG figure suitable for reports and slides.
        plt.figure(figsize=(10, 4))
        shap.image_plot(shap_values, show=False)
        shap_png_path = os.path.join(session_dir, "best_view_shap.png")
        plt.savefig(
            shap_png_path,
            bbox_inches="tight",
            pad_inches=0.1,
            dpi=300,
        )
        plt.close()
        print(f"[xai] SHAP image saved to {shap_png_path}")
    else:
        print("[xai] No best frame available for SHAP.")

    return label_name, text_expl


# -------------------------------------------------------------------
# Entry point (script is started directly from Python)
# -------------------------------------------------------------------

if __name__ == "__main__":
    # The camera index and Arduino port are machine‑dependent.
    # For a different laptop or USB port, these parameters may need
    # to be adjusted.
    run_session(camera_index=1, arduino_port="COM15")

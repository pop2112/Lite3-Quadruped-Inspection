"""Multi-color traffic cone detection module (YOLOv5 + OpenCV HSV hue refinement).

Detects colored marker cones (`T_yellow`, `T_red`, `T_blue`, `T_orange`), prioritizing
the largest target in view and applying an HSV dominant-hue secondary check to resolve
red vs. orange ambiguity under variable arena lighting.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from configs.settings import (
    CAM_CONE_NUM_INDEX,
    DETECTION_INTERVAL,
    VOTING_MIN_CONSENSUS,
    VOTING_WINDOW_SIZE,
    WEIGHT_CONE,
)
from src.vision.model_loader import load_yolov5_model

TARGET_CLASSES = ["T_yellow", "T_red", "T_blue", "T_orange"]

# RGB visualization colors (since display_frame inside detect_cone uses RGB)
CONE_COLORS_RGB = {
    "T_orange": (255, 165, 0),
    "T_red": (255, 0, 0),
    "T_blue": (0, 0, 255),
    "T_yellow": (255, 255, 0),
}


def get_dominant_hue(roi_bgr: np.ndarray) -> int:
    """Compute the peak Hue value `[0, 179]` of a BGR image patch in OpenCV HSV space."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0], None, [180], [0, 180])
    return int(np.argmax(hist))


def detect_cone(
    frame: np.ndarray,
    detection_interval: int = DETECTION_INTERVAL,
    frame_count: int = 0,
    last_max_target_class: Optional[str] = None,
    last_max_target_coords: Optional[Tuple[int, int, int, int]] = None,
    last_max_target_conf: Optional[float] = None,
    readings: Optional[List[str]] = None,
    weights_path: Union[str, Path] = WEIGHT_CONE,
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Detect the primary traffic cone color with 5-frame caching and 12-choose-8 voting."""
    if readings is None:
        readings = []

    if frame is not None and len(frame.shape) == 3:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        frame_rgb = frame.copy() if frame is not None else None

    result: Dict[str, Any] = {
        "max_target_class": None,
        "max_target_coords": None,
        "max_target_conf": None,
        "display_frame": frame_rgb.copy() if frame_rgb is not None else None,
        "frame_count": frame_count + 1,
        "readings": readings.copy(),
        "status": None,
    }

    if (frame_count + 1) % detection_interval == 0 and frame_rgb is not None:
        yolo_model = model or load_yolov5_model(weights_path)
        detections = yolo_model(frame_rgb).pandas().xyxy[0]

        max_area = 0.0
        max_target_class: Optional[str] = None
        max_target_coords: Optional[Tuple[int, int, int, int]] = None
        max_target_conf = 0.0

        for _, row in detections.iterrows():
            if row["confidence"] > 0.5 and row["name"] in TARGET_CLASSES:
                area = float((row["xmax"] - row["xmin"]) * (row["ymax"] - row["ymin"]))
                if area > max_area:
                    max_area = area
                    max_target_class = str(row["name"])
                    max_target_coords = (
                        int(row["xmin"]),
                        int(row["ymin"]),
                        int(row["xmax"]),
                        int(row["ymax"]),
                    )
                    max_target_conf = float(row["confidence"])

        # OpenCV HSV secondary check to separate orange cones misclassified as red
        if max_target_class == "T_red" and max_target_coords is not None:
            x1, y1, x2, y2 = max_target_coords
            roi = frame[y1:y2, x1:x2]
            if roi.size > 0:
                dominant_hue = get_dominant_hue(roi)
                if 0 <= dominant_hue <= 40:
                    max_target_class = "T_orange"

        result["max_target_class"] = max_target_class
        result["max_target_coords"] = max_target_coords
        result["max_target_conf"] = max_target_conf
    else:
        result["max_target_class"] = last_max_target_class
        result["max_target_coords"] = last_max_target_coords
        result["max_target_conf"] = last_max_target_conf

    if result["max_target_class"]:
        result["readings"].append(result["max_target_class"])
        if len(result["readings"]) > VOTING_WINDOW_SIZE:
            result["readings"].pop(0)

        if len(result["readings"]) >= VOTING_WINDOW_SIZE:
            most_common_cls, count = Counter(result["readings"]).most_common(1)[0]
            if count >= VOTING_MIN_CONSENSUS:
                result["status"] = most_common_cls
                result["readings"] = []

    if result["max_target_coords"] and result["display_frame"] is not None:
        x1, y1, x2, y2 = result["max_target_coords"]
        color = CONE_COLORS_RGB.get(result["max_target_class"], (0, 255, 0))
        cv2.rectangle(result["display_frame"], (x1, y1), (x2, y2), color, 2)
        conf_val = result["max_target_conf"] or 0.0
        label = f"{result['max_target_class']}: {conf_val:.2f}"
        cv2.putText(
            result["display_frame"], label, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
        )

    return result


# Backward-compatible alias matching original `dec_T_big.py`
detect_T_big = detect_cone


if __name__ == "__main__":
    state: Dict[str, Any] = {
        "last_max_target_class": None,
        "last_max_target_coords": None,
        "last_max_target_conf": None,
        "readings": [],
        "frame_count": 0,
    }

    cap = cv2.VideoCapture(CAM_CONE_NUM_INDEX)
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            res = detect_cone(frame, **state)
            state.update(
                {
                    "frame_count": res["frame_count"],
                    "last_max_target_class": res["max_target_class"],
                    "last_max_target_coords": res["max_target_coords"],
                    "last_max_target_conf": res["max_target_conf"],
                    "readings": res["readings"],
                }
            )
            if res["status"]:
                print(f"稳定读数: {res['status']}")
            if res["display_frame"] is not None:
                display_bgr = cv2.cvtColor(res["display_frame"], cv2.COLOR_RGB2BGR)
                cv2.imshow("Cone Detection", display_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

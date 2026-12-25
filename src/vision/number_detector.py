"""Inspection station digit (1–6) recognition module based on YOLOv5."""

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
    WEIGHT_FULL,
)
from src.vision.model_loader import load_yolov5_model

TARGET_CLASSES = ["1", "2", "3", "4", "5", "6"]


def detect_number(
    frame: np.ndarray,
    detection_interval: int = DETECTION_INTERVAL,
    frame_count: int = 0,
    last_max_target_class: Optional[str] = None,
    last_max_target_coords: Optional[Tuple[int, int, int, int]] = None,
    last_max_target_conf: Optional[float] = None,
    readings: Optional[List[str]] = None,
    weights_path: Union[str, Path] = WEIGHT_FULL,
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Detect station number label (`1`–`6`) prioritizing largest bounding-box area."""
    if readings is None:
        readings = []

    result: Dict[str, Any] = {
        "max_target_class": None,
        "max_target_coords": None,
        "max_target_conf": None,
        "display_frame": frame.copy(),
        "frame_count": frame_count + 1,
        "readings": readings.copy(),
        "status": None,
    }

    if (frame_count + 1) % detection_interval == 0:
        yolo_model = model or load_yolov5_model(weights_path)
        detections = yolo_model(frame).pandas().xyxy[0]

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
            most_common_num, count = Counter(result["readings"]).most_common(1)[0]
            if count >= VOTING_MIN_CONSENSUS:
                result["status"] = most_common_num
                result["readings"] = []

    if result["max_target_coords"]:
        x1, y1, x2, y2 = result["max_target_coords"]
        cv2.rectangle(result["display_frame"], (x1, y1), (x2, y2), (0, 255, 0), 2)
        conf_val = result["max_target_conf"] or 0.0
        label = f"{result['max_target_class']}: {conf_val:.2f}"
        cv2.putText(
            result["display_frame"], label, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )

    return result


# Backward-compatible alias matching original `dec_number_big.py`
detect_number_big = detect_number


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
            res = detect_number(frame, **state)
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
            cv2.imshow("Number Detection", res["display_frame"])
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

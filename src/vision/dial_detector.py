"""Industrial pressure/status gauge reading module (YOLOv5 + OpenCV Hough Circle).

Implements hierarchical gauge perception:
1. YOLOv5 detects the gauge dial (`watch`), rotation reference star (`start`), and needle (`pointer`).
2. OpenCV Hough Circle Transform locates the dial geometric center `(cx, cy)` and radius `r` inside the ROI.
3. Relative pointer angle is calibrated against the reference star (`start`) to achieve rotation invariance,
   normalized to `[0°, 360°)`, mapped over the `0°–270°` effective scale, and filtered via a
   12-choose-8 sliding window majority vote.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from configs.settings import (
    CAM_DEFAULT_FPS,
    CAM_DEFAULT_HEIGHT,
    CAM_DEFAULT_WIDTH,
    CAM_DIAL_INDEX,
    DETECTION_INTERVAL,
    DIAL_ANGLE_OFFSET,
    DIAL_HIGH_THRESHOLD,
    DIAL_LOW_THRESHOLD,
    DIAL_MAX_SWEEP_DEG,
    DIAL_ZERO_SNAP_DEG,
    VOTING_MIN_CONSENSUS,
    VOTING_WINDOW_SIZE,
    WEIGHT_FULL,
)
from src.vision.model_loader import load_yolov5_model

TARGET_CLASSES = ["watch", "start", "pointer"]


def calculate_dial_reading(
    roi: np.ndarray,
    base_point: Optional[Tuple[int, int]] = None,
    pointer_center: Optional[Tuple[int, int]] = None,
    angle_offset: float = DIAL_ANGLE_OFFSET,
    check_bounds: bool = True,
) -> Tuple[Optional[float], np.ndarray]:
    """Compute normalized gauge value in `[0.0, 1.0]` from a cropped dial ROI.

    Args:
        roi: BGR image slice of the detected gauge (`watch`).
        base_point: `(sx, sy)` center of the reference star (`start`) in ROI coordinates.
        pointer_center: `(px, py)` center of the needle (`pointer`) in ROI coordinates.
        angle_offset: Mechanical zero-scale angular offset relative to `start` (degrees).
        check_bounds: Validate that pointer and star coordinates lie within valid circle tolerance.

    Returns:
        `(normalized_value, annotated_roi)` where `normalized_value` is `None` if circle/pointer is invalid.
    """
    if roi is None or roi.size == 0:
        return None, roi

    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred_roi = cv2.GaussianBlur(gray_roi, (5, 5), 0)

    circles = cv2.HoughCircles(
        blurred_roi,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=100,
        param1=100,
        param2=30,
        minRadius=50,
    )

    if circles is None:
        return None, roi

    cx, cy, r = np.uint16(np.around(circles[0][0]))
    cx_f, cy_f, r_f = float(cx), float(cy), float(r)
    cv2.circle(roi, (int(cx), int(cy)), int(r), (255, 0, 0), 2)

    if not pointer_center:
        return None, roi

    px, py = pointer_center
    if check_bounds:
        if px < 0 or py < 0 or px >= roi.shape[1] or py >= roi.shape[0]:
            return None, roi
        distance_to_center = np.sqrt((px - cx_f) ** 2 + (py - cy_f) ** 2)
        if distance_to_center > r_f * 1.2:  # 20% radial tolerance
            return None, roi

    cv2.circle(roi, (int(px), int(py)), 5, (0, 255, 255), -1)
    pointer_angle = np.arctan2(py - cy_f, px - cx_f) * 180.0 / np.pi

    base_angle = 0.0
    if base_point is not None:
        sx, sy = base_point
        if not check_bounds or (0 <= sx < roi.shape[1] and 0 <= sy < roi.shape[0]):
            base_angle = np.arctan2(sy - cy_f, sx - cx_f) * 180.0 / np.pi

    # Calibrated relative angle normalized to [0, 360)
    relative_angle = pointer_angle - base_angle - angle_offset
    normalized_angle = (relative_angle + 180.0) % 360.0 - 180.0
    if normalized_angle < 0:
        normalized_angle += 360.0

    # Handle wrap-around jitter near 0° and clamp to 0°–270° gauge sweep
    if normalized_angle > DIAL_ZERO_SNAP_DEG:
        angle_for_calc = 0.0
    else:
        angle_for_calc = min(normalized_angle, DIAL_MAX_SWEEP_DEG)

    value = angle_for_calc / DIAL_MAX_SWEEP_DEG
    return float(np.clip(value, 0.0, 1.0)), roi


# Backward-compatible alias
pop_watch = calculate_dial_reading


def classify_dial_value(stable_value: float) -> Optional[str]:
    """Map a stabilized normalized reading in `[0.0, 1.0]` to competition status text."""
    if 0.0 <= stable_value < DIAL_LOW_THRESHOLD:
        return "异常:偏低"
    if DIAL_LOW_THRESHOLD <= stable_value < DIAL_HIGH_THRESHOLD:
        return "正常"
    if DIAL_HIGH_THRESHOLD <= stable_value <= 1.0:
        return "异常:偏高"
    return None


def detect_dial(
    frame: np.ndarray,
    detection_interval: int = DETECTION_INTERVAL,
    frame_count: int = 0,
    last_watch_coords: Optional[Tuple[int, int, int, int]] = None,
    last_start_coords: Optional[Tuple[int, int, int, int]] = None,
    last_pointer_coords: Optional[Tuple[int, int, int, int]] = None,
    last_watch_confidence: Optional[float] = None,
    last_start_confidence: Optional[float] = None,
    last_pointer_confidence: Optional[float] = None,
    readings: Optional[List[float]] = None,
    weights_path: Union[str, Path] = WEIGHT_FULL,
    model: Optional[Any] = None,
) -> Dict[str, Any]:
    """Process one video frame for gauge detection, angle reading, and temporal voting."""
    if readings is None:
        readings = []

    result: Dict[str, Any] = {
        "watch_coords": None,
        "start_coords": None,
        "pointer_coords": None,
        "value": None,
        "display_frame": frame.copy(),
        "frame_count": frame_count + 1,
        "readings": readings.copy(),
        "status": None,
        "watch_confidence": None,
        "start_confidence": None,
        "pointer_confidence": None,
    }

    is_detection_frame = (frame_count + 1) % detection_interval == 0
    if is_detection_frame:
        yolo_model = model or load_yolov5_model(
            weights_path, conf=0.6, iou=0.5, agnostic=True
        )
        detections = yolo_model(frame).pandas().xyxy[0]

        watch_df = detections[(detections["name"] == "watch") & (detections["confidence"] > 0.5)]
        start_df = detections[(detections["name"] == "start") & (detections["confidence"] > 0.5)]
        pointer_df = detections[(detections["name"] == "pointer") & (detections["confidence"] > 0.5)]

        # Select largest-area gauge (`watch`) to reject distant background gauges
        watch_coords = None
        watch_confidence = None
        if not watch_df.empty:
            max_area = 0.0
            best_watch = None
            for _, row in watch_df.iterrows():
                area = float((row["xmax"] - row["xmin"]) * (row["ymax"] - row["ymin"]))
                if area > max_area:
                    max_area = area
                    best_watch = row
            if best_watch is not None:
                watch_coords = (
                    int(best_watch["xmin"]),
                    int(best_watch["ymin"]),
                    int(best_watch["xmax"]),
                    int(best_watch["ymax"]),
                )
                watch_confidence = float(best_watch["confidence"])

        # Select highest-confidence reference star (`start`)
        start_coords = None
        start_confidence = None
        if not start_df.empty:
            best_start = start_df.sort_values("confidence", ascending=False).iloc[0]
            start_coords = (
                int(best_start["xmin"]),
                int(best_start["ymin"]),
                int(best_start["xmax"]),
                int(best_start["ymax"]),
            )
            start_confidence = float(best_start["confidence"])

        # Select highest-confidence needle (`pointer`)
        pointer_coords = None
        pointer_confidence = None
        if not pointer_df.empty:
            best_pointer = pointer_df.sort_values("confidence", ascending=False).iloc[0]
            pointer_coords = (
                int(best_pointer["xmin"]),
                int(best_pointer["ymin"]),
                int(best_pointer["xmax"]),
                int(best_pointer["ymax"]),
            )
            pointer_confidence = float(best_pointer["confidence"])

        result["watch_coords"] = watch_coords
        result["start_coords"] = start_coords
        result["pointer_coords"] = pointer_coords
        result["watch_confidence"] = watch_confidence
        result["start_confidence"] = start_confidence
        result["pointer_confidence"] = pointer_confidence
    else:
        watch_coords = last_watch_coords
        start_coords = last_start_coords
        pointer_coords = last_pointer_coords
        watch_confidence = last_watch_confidence
        start_confidence = last_start_confidence
        pointer_confidence = last_pointer_confidence
        result["watch_coords"] = watch_coords
        result["start_coords"] = start_coords
        result["pointer_coords"] = pointer_coords
        result["watch_confidence"] = watch_confidence
        result["start_confidence"] = start_confidence
        result["pointer_confidence"] = pointer_confidence

    show_value: Optional[float] = None
    pointer_center_in_roi: Optional[Tuple[int, int]] = None

    if watch_coords:
        x1, y1, x2, y2 = watch_coords
        roi = frame[y1:y2, x1:x2].copy()

        base_point_in_roi = None
        if start_coords:
            start_cx = (start_coords[0] + start_coords[2]) // 2
            start_cy = (start_coords[1] + start_coords[3]) // 2
            base_point_in_roi = (
                max(x1, min(x2, start_cx)) - x1,
                max(y1, min(y2, start_cy)) - y1,
            )

        if pointer_coords:
            ptr_cx = (pointer_coords[0] + pointer_coords[2]) // 2
            ptr_cy = (pointer_coords[1] + pointer_coords[3]) // 2
            ptr_cx_clamped = max(x1, min(x2, ptr_cx))
            ptr_cy_clamped = max(y1, min(y2, ptr_cy))
            pointer_center_in_roi = (ptr_cx_clamped - x1, ptr_cy_clamped - y1)

            cv2.circle(result["display_frame"], (int(ptr_cx), int(ptr_cy)), 5, (0, 255, 0), -1)
            cv2.circle(
                result["display_frame"],
                (int(ptr_cx_clamped), int(ptr_cy_clamped)),
                5,
                (0, 0, 255),
                -1,
            )

        value, processed_roi = calculate_dial_reading(roi, base_point_in_roi, pointer_center_in_roi)
        result["display_frame"][y1:y2, x1:x2] = processed_roi

        if value is not None:
            show_value = round(value, 2)
            rounded_value = round(value, 1)
            result["value"] = rounded_value
            result["readings"].append(rounded_value)

            if len(result["readings"]) > VOTING_WINDOW_SIZE:
                result["readings"].pop(0)

            if len(result["readings"]) >= VOTING_WINDOW_SIZE:
                most_common_val, count = Counter(result["readings"]).most_common(1)[0]
                if count >= VOTING_MIN_CONSENSUS:
                    result["status"] = classify_dial_value(most_common_val)
                    result["readings"] = []

    # HUD Annotations
    if watch_coords:
        x1, y1, x2, y2 = watch_coords
        cv2.rectangle(result["display_frame"], (x1, y1), (x2, y2), (0, 255, 0), 2)
        tag = "Watch" if is_detection_frame else "Watch (cached)"
        label = f"{tag}: {watch_confidence:.2f}" if watch_confidence is not None else tag
        cv2.putText(
            result["display_frame"], label, (x1, y1 - 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )
        if show_value is not None:
            cv2.putText(
                result["display_frame"], f"Value: {show_value}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
            )
        cv2.circle(result["display_frame"], ((x1 + x2) // 2, (y1 + y2) // 2), 5, (0, 0, 255), -1)

    if pointer_coords:
        x5, y5, x6, y6 = pointer_coords
        cv2.rectangle(result["display_frame"], (x5, y5), (x6, y6), (255, 255, 0), 2)
        tag = "Pointer" if is_detection_frame else "Pointer (cached)"
        label = f"{tag}: {pointer_confidence:.2f}" if pointer_confidence is not None else tag
        cv2.putText(
            result["display_frame"], label, (x5, y5 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2,
        )
        if watch_coords and pointer_center_in_roi:
            px_abs = pointer_center_in_roi[0] + watch_coords[0]
            py_abs = pointer_center_in_roi[1] + watch_coords[1]
            cv2.circle(result["display_frame"], (int(px_abs), int(py_abs)), 5, (0, 255, 255), -1)

    if start_coords:
        x3, y3, x4, y4 = start_coords
        cv2.rectangle(result["display_frame"], (x3, y3), (x4, y4), (0, 0, 255), 2)
        tag = "Start" if is_detection_frame else "Start (cached)"
        label = f"{tag}: {start_confidence:.2f}" if start_confidence is not None else tag
        cv2.putText(
            result["display_frame"], label, (x3, y3 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
        )
        start_cx, start_cy = (x3 + x4) // 2, (y3 + y4) // 2
        cv2.circle(result["display_frame"], (start_cx, start_cy), 5, (255, 0, 0), -1)
        if watch_coords:
            watch_cx = (watch_coords[0] + watch_coords[2]) // 2
            watch_cy = (watch_coords[1] + watch_coords[3]) // 2
            cv2.line(
                result["display_frame"],
                (watch_cx, watch_cy),
                (start_cx, start_cy),
                (255, 0, 0),
                2,
            )

    return result


# Backward-compatible alias matching original filename `dec_dail.py`
detect_dail = detect_dial


if __name__ == "__main__":
    state: Dict[str, Any] = {
        "last_watch_coords": None,
        "last_start_coords": None,
        "last_pointer_coords": None,
        "last_watch_confidence": None,
        "last_start_confidence": None,
        "last_pointer_confidence": None,
        "readings": [],
        "frame_count": 0,
    }

    cap = cv2.VideoCapture(CAM_DIAL_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_DEFAULT_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_DEFAULT_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAM_DEFAULT_FPS)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            res = detect_dial(frame, **state)
            state.update(
                {
                    "frame_count": res["frame_count"],
                    "last_watch_coords": res["watch_coords"],
                    "last_start_coords": res["start_coords"],
                    "last_pointer_coords": res["pointer_coords"],
                    "last_watch_confidence": res["watch_confidence"],
                    "last_start_confidence": res["start_confidence"],
                    "last_pointer_confidence": res["pointer_confidence"],
                    "readings": res["readings"],
                }
            )
            if res["status"]:
                print(res["status"])
            cv2.imshow("Dial Detection", res["display_frame"])
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

"""Standalone single-camera gauge recognition demo (Preliminary Round baseline).

Refactored from `702dec_YOLO_full.py`. Uses the 3-class gauge checkpoint (`best71_3.pt`)
by default to detect `watch`, `start`, and `pointer`, compute calibrated pointer angle,
and print stabilized gauge status (`正常` / `异常:偏低` / `异常:偏高`).
"""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import (
    CAM_DEFAULT_FPS,
    CAM_DEFAULT_HEIGHT,
    CAM_DEFAULT_WIDTH,
    CAM_DIAL_INDEX,
    DETECTION_INTERVAL,
    WEIGHT_PRELIM_DIAL,
)
from src.vision.dial_detector import detect_dial
from src.vision.model_loader import load_yolov5_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone Industrial Gauge Status Detector (YOLOv5 + OpenCV Hough Circle)"
    )
    parser.add_argument("--cam", type=int, default=CAM_DIAL_INDEX, help="Camera device index")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(WEIGHT_PRELIM_DIAL),
        help="Path to YOLOv5 checkpoint (.pt)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=DETECTION_INTERVAL,
        help="Run YOLOv5 inference every N frames",
    )
    args = parser.parse_args()

    model = load_yolov5_model(args.weights, conf=0.5, iou=0.45, agnostic=False)
    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_DEFAULT_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_DEFAULT_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAM_DEFAULT_FPS)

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

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            res = detect_dial(
                frame,
                detection_interval=args.interval,
                model=model,
                **state,
            )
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

            cv2.imshow("Gauge Detection", res["display_frame"])
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

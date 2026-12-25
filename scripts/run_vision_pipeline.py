"""Interactive dual-camera 3-stage visual inspection demo (`Cone` -> `Number` -> `Dial`).

Refactored from `popdec.py`. Displays live detection bounding boxes, active task stage,
and stabilized results in an OpenCV window. Press `q` to quit.
"""

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import CAM_CONE_NUM_INDEX, CAM_DIAL_INDEX, DETECTION_INTERVAL
from src.vision.pipeline import run_inspection_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 3-stage sequential visual inspection pipeline (Cone -> Number -> Dial)"
    )
    parser.add_argument("--cam-dial", type=int, default=CAM_DIAL_INDEX, help="Dial camera index")
    parser.add_argument(
        "--cam-cone", type=int, default=CAM_CONE_NUM_INDEX, help="Cone/number camera index"
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=DETECTION_INTERVAL,
        help="Run YOLOv5 inference every N frames",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Exit and print result dictionary after completing one full cycle",
    )
    args = parser.parse_args()

    res = run_inspection_pipeline(
        return_result=args.once,
        cam_dial_idx=args.cam_dial,
        cam_cone_num_idx=args.cam_cone,
        detection_interval=args.interval,
    )
    if args.once:
        print("Returned result:", res)


if __name__ == "__main__":
    main()

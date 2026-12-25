"""Centralized configuration for the DeepRobotics Lite3 Quadruped Inspection System.

All hardware parameters, model weight paths, camera indices, and cloud credentials
can be overridden via environment variables (or a local `.env` file).
"""

import os
from pathlib import Path

# Optional python-dotenv support if installed
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"

# Local YOLOv5 repository directory (recommended for offline Jetson Nano / NX deployment).
# If unset and `./yolov5` does not exist, model loader falls back to `ultralytics/yolov5` via torch.hub.
_default_local_yolo = PROJECT_ROOT / "yolov5"
YOLOV5_DIR = os.getenv(
    "YOLOV5_DIR",
    str(_default_local_yolo) if _default_local_yolo.exists() else "",
)

# YOLOv5 model weights
# - best71_3.pt : 3 classes  ['start', 'watch', 'pointer'] (Preliminary round gauge model)
# - best_fn.pt  : 11 classes ['start', 'watch', 'pointer', 'T_*', 'ball_*'] (Cone & ball model)
# - best_num.pt : 17 classes ['start', 'watch', 'pointer', '1'..'6', 'T_*', 'ball_*'] (Full model)
WEIGHT_PRELIM_DIAL = Path(os.getenv("WEIGHT_PRELIM_DIAL", WEIGHTS_DIR / "best71_3.pt"))
WEIGHT_CONE = Path(os.getenv("WEIGHT_CONE", WEIGHTS_DIR / "best_fn.pt"))
WEIGHT_FULL = Path(os.getenv("WEIGHT_FULL", WEIGHTS_DIR / "best_num.pt"))

# Camera device indices on robot host
CAM_DIAL_INDEX = int(os.getenv("CAM_DIAL_INDEX", "2"))
CAM_CONE_NUM_INDEX = int(os.getenv("CAM_CONE_NUM_INDEX", "3"))
CAM_DEFAULT_WIDTH = int(os.getenv("CAM_DEFAULT_WIDTH", "640"))
CAM_DEFAULT_HEIGHT = int(os.getenv("CAM_DEFAULT_HEIGHT", "480"))
CAM_DEFAULT_FPS = int(os.getenv("CAM_DEFAULT_FPS", "30"))

# Temporal optimization & majority-voting filter ("5-frame inference + 12-choose-8 consensus")
DETECTION_INTERVAL = int(os.getenv("DETECTION_INTERVAL", "5"))
VOTING_WINDOW_SIZE = int(os.getenv("VOTING_WINDOW_SIZE", "12"))
VOTING_MIN_CONSENSUS = int(os.getenv("VOTING_MIN_CONSENSUS", "8"))

# Gauge reading calibration parameters
DIAL_ANGLE_OFFSET = float(os.getenv("DIAL_ANGLE_OFFSET", "50.0"))
DIAL_MAX_SWEEP_DEG = 270.0
DIAL_ZERO_SNAP_DEG = 340.0
DIAL_LOW_THRESHOLD = 0.3
DIAL_HIGH_THRESHOLD = 0.7

# Cone color Chinese labels for voice broadcast
CONE_TYPE_LABELS = {
    "T_red": "红色区域",
    "T_yellow": "黄色区域",
    "T_blue": "蓝色区域",
    "T_orange": "橙色区域",
}

# DeepRobotics Lite3 (绝影 Lite3) motion host UDP endpoint
LITE3_UDP_IP = os.getenv("LITE3_UDP_IP", "192.168.1.120")
LITE3_UDP_PORT = int(os.getenv("LITE3_UDP_PORT", "43893"))
LITE3_CMD_INTERVAL_SEC = 0.05  # >= 20 Hz command streaming rate required by Lite3 SDK

# Tencent Cloud TTS credentials (read strictly from environment variables)
TENCENTCLOUD_SECRET_ID = os.getenv("TENCENTCLOUD_SECRET_ID", "")
TENCENTCLOUD_SECRET_KEY = os.getenv("TENCENTCLOUD_SECRET_KEY", "")
TENCENTCLOUD_REGION = os.getenv("TENCENTCLOUD_REGION", "ap-guangzhou")
TTS_VOICE_TYPE = int(os.getenv("TTS_VOICE_TYPE", "101001"))
TTS_SAMPLE_RATE = 16000

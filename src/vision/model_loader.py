"""YOLOv5 model loading helper with instance caching and offline local-repo support."""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import warnings

import torch

from configs.settings import YOLOV5_DIR

warnings.filterwarnings("ignore", category=FutureWarning)

_MODEL_CACHE: Dict[Tuple[str, float, float, bool], torch.nn.Module] = {}


def load_yolov5_model(
    weights_path: Union[str, Path],
    yolov5_dir: Optional[str] = None,
    conf: float = 0.5,
    iou: float = 0.45,
    agnostic: bool = False,
) -> torch.nn.Module:
    """Load and cache a custom YOLOv5 model checkpoint.

    If `yolov5_dir` (or `YOLOV5_DIR` in settings/env) points to a local YOLOv5 repository,
    `source='local'` is used for offline robot deployment (e.g., Jetson Nano / NX).
    Otherwise, it falls back to `ultralytics/yolov5` via GitHub `torch.hub`.
    """
    resolved_weights = Path(weights_path).resolve()
    if not resolved_weights.exists():
        raise FileNotFoundError(f"YOLOv5 weight file not found: {resolved_weights}")

    cache_key = (str(resolved_weights), conf, iou, agnostic)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    repo_dir = yolov5_dir if yolov5_dir is not None else YOLOV5_DIR
    if repo_dir and Path(repo_dir).exists():
        model = torch.hub.load(
            str(repo_dir),
            "custom",
            path=str(resolved_weights),
            source="local",
        )
    else:
        model = torch.hub.load(
            "ultralytics/yolov5",
            "custom",
            path=str(resolved_weights),
        )

    model.conf = conf
    model.iou = iou
    model.agnostic = agnostic

    _MODEL_CACHE[cache_key] = model
    return model

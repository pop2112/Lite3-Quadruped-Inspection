"""Three-stage sequential dual-camera inspection state machine (`T` -> `number` -> `dial`).

Coordinates two cameras mounted on the quadruped robot:
- Cone & Digit camera (`cam_cone_num_idx`): identifies zone cone color (`T_*`), then box digit (`1`–`6`).
- Dial camera (`cam_dial_idx`): reads the gauge pointer value and outputs final status.
"""

import time
from typing import Any, Dict, Optional

import cv2

from configs.settings import CAM_CONE_NUM_INDEX, CAM_DIAL_INDEX, DETECTION_INTERVAL
from src.vision.cone_detector import detect_cone
from src.vision.dial_detector import detect_dial
from src.vision.number_detector import detect_number


def _new_target_state() -> Dict[str, Any]:
    return {
        "last_max_target_class": None,
        "last_max_target_coords": None,
        "last_max_target_conf": None,
        "readings": [],
        "frame_count": 0,
    }


def _new_dial_state() -> Dict[str, Any]:
    return {
        "last_watch_coords": None,
        "last_start_coords": None,
        "last_pointer_coords": None,
        "last_watch_confidence": None,
        "last_start_confidence": None,
        "last_pointer_confidence": None,
        "readings": [],
        "frame_count": 0,
    }


def run_inspection_pipeline(
    return_result: bool = False,
    cam_dial_idx: int = CAM_DIAL_INDEX,
    cam_cone_num_idx: int = CAM_CONE_NUM_INDEX,
    detection_interval: int = DETECTION_INTERVAL,
    timeout_sec: Optional[float] = None,
) -> Optional[Dict[str, str]]:
    """Run the 3-stage inspection pipeline (`T` -> `number` -> `dial`).

    Args:
        return_result: If `True`, runs headlessly and returns upon completing one full inspection cycle.
                       If `False`, opens a live OpenCV HUD window and loops continuously.
        cam_dial_idx: VideoCapture device index for the gauge camera.
        cam_cone_num_idx: VideoCapture device index for the cone/digit camera.
        detection_interval: Run YOLOv5 inference every N frames.
        timeout_sec: Optional safety timeout (seconds) when `return_result=True`.

    Returns:
        `{'T_type': ..., 'number': ..., 'status': ...}` when `return_result=True` and stabilized,
        otherwise `None`.
    """
    cone_state = _new_target_state()
    number_state = _new_target_state()
    dial_state = _new_dial_state()

    if return_result:
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    current_task = "T"
    detected_cone: Optional[str] = None
    detected_number: Optional[str] = None
    dial_result: Optional[Dict[str, Any]] = None

    cap_dial = cv2.VideoCapture(cam_dial_idx)
    cap_cone_num = (
        cap_dial
        if cam_cone_num_idx == cam_dial_idx
        else cv2.VideoCapture(cam_cone_num_idx)
    )

    pipeline_start = time.time()
    stage_start_time = pipeline_start

    try:
        while True:
            if timeout_sec is not None and (time.time() - pipeline_start) > timeout_sec:
                print(f"[VisionPipeline] 已超时 ({timeout_sec:.1f}s)，退出当前检测点")
                return None

            if current_task == "dial":
                ret, frame = cap_dial.read()
                if not ret:
                    print("[VisionPipeline] 无法获取表盘摄像头视频帧")
                    time.sleep(0.1)
                    continue
            else:
                ret, frame = cap_cone_num.read()
                if not ret:
                    print("[VisionPipeline] 无法获取圆锥桶/数字摄像头视频帧")
                    time.sleep(0.1)
                    continue

            display_frame = frame.copy()
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            cv2.putText(
                display_frame, timestamp, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

            if current_task == "T":
                cone_res = detect_cone(
                    frame,
                    detection_interval=detection_interval,
                    **cone_state,
                )
                cone_state.update(
                    {
                        "frame_count": cone_res["frame_count"],
                        "last_max_target_class": cone_res["max_target_class"],
                        "last_max_target_coords": cone_res["max_target_coords"],
                        "last_max_target_conf": cone_res["max_target_conf"],
                        "readings": cone_res["readings"],
                    }
                )
                if cone_res["max_target_coords"]:
                    x1, y1, x2, y2 = cone_res["max_target_coords"]
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    conf_val = cone_res["max_target_conf"] or 0.0
                    label = f"{cone_res['max_target_class']}: {conf_val:.2f}"
                    cv2.putText(
                        display_frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                    )
                if cone_res["status"]:
                    detected_cone = cone_res["status"]
                    print(f"[VisionPipeline] 检测到稳定圆锥桶: {detected_cone}")
                    current_task = "number"
                    number_state = _new_target_state()
                    stage_start_time = time.time()

            elif current_task == "number":
                num_res = detect_number(
                    frame,
                    detection_interval=detection_interval,
                    **number_state,
                )
                number_state.update(
                    {
                        "frame_count": num_res["frame_count"],
                        "last_max_target_class": num_res["max_target_class"],
                        "last_max_target_coords": num_res["max_target_coords"],
                        "last_max_target_conf": num_res["max_target_conf"],
                        "readings": num_res["readings"],
                    }
                )
                if num_res["max_target_coords"]:
                    x1, y1, x2, y2 = num_res["max_target_coords"]
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    conf_val = num_res["max_target_conf"] or 0.0
                    label = f"{num_res['max_target_class']}: {conf_val:.2f}"
                    cv2.putText(
                        display_frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                    )
                if num_res["status"]:
                    detected_number = num_res["status"]
                    print(f"[VisionPipeline] 检测到稳定数字编号: {detected_number}")
                    current_task = "dial"
                    dial_state = _new_dial_state()
                    stage_start_time = time.time()

            elif current_task == "dial":
                dial_result = detect_dial(
                    frame,
                    detection_interval=detection_interval,
                    **dial_state,
                )
                dial_state.update(
                    {
                        "frame_count": dial_result["frame_count"],
                        "last_watch_coords": dial_result["watch_coords"],
                        "last_start_coords": dial_result["start_coords"],
                        "last_pointer_coords": dial_result["pointer_coords"],
                        "last_watch_confidence": dial_result.get("watch_confidence"),
                        "last_start_confidence": dial_result.get("start_confidence"),
                        "last_pointer_confidence": dial_result.get("pointer_confidence"),
                        "readings": dial_result["readings"],
                    }
                )
                display_frame = dial_result["display_frame"]

                if dial_result["status"]:
                    print(
                        f"[VisionPipeline] 最终结果: 区域={detected_cone}, "
                        f"编号={detected_number}, 表盘状态={dial_result['status']}"
                    )
                    if return_result:
                        break

                    # Interactive loop mode: reset state machine for next station
                    current_task = "T"
                    detected_cone = None
                    detected_number = None
                    cone_state = _new_target_state()
                    number_state = _new_target_state()
                    dial_state = _new_dial_state()
                    stage_start_time = time.time()

            # Draw pipeline status HUD
            task_name = "T" if current_task == "T" else ("number" if current_task == "number" else "watch")
            cv2.putText(
                display_frame, f"now task: {task_name}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
            )
            if detected_cone:
                cv2.putText(
                    display_frame, f"T: {detected_cone}", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )
            if detected_number:
                cv2.putText(
                    display_frame, f"number: {detected_number}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )
            cam_label = f"cmr: {'1 (dial)' if current_task == 'dial' else '2 (T/num)'}"
            cv2.putText(
                display_frame, cam_label, (10, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )
            elapsed = time.time() - stage_start_time
            cv2.putText(
                display_frame, f"time: {elapsed:.2f}s", (10, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
            )

            if not return_result:
                cv2.imshow("POPDEC", display_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif current_task == "dial" and dial_result is not None and dial_result.get("status"):
                break
    finally:
        cap_dial.release()
        if cap_cone_num is not cap_dial:
            cap_cone_num.release()
        if not return_result:
            cv2.destroyAllWindows()
            print("[VisionPipeline] 程序已结束")

    if return_result and dial_result is not None and dial_result.get("status"):
        return {
            "T_type": detected_cone or "",
            "number": detected_number or "",
            "status": str(dial_result["status"]),
        }
    return None

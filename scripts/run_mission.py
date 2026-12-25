"""Full autonomous competition mission script (Stage 1 Inspection + Stage 2 Rescue).

Refactored from `move_86.py`. Drives the DeepRobotics Lite3 quadruped across 6 inspection
waypoints, invokes the 3-stage vision pipeline (`Cone` -> `Digit` -> `Dial`), broadcasts
results via Tencent Cloud TTS, performs double-nod (abnormal) or double-head-shake (normal)
gestures, and dispatches Stage 2 rescue actions for recorded abnormal zones.
"""

import argparse
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.settings import (
    CAM_CONE_NUM_INDEX,
    CAM_DIAL_INDEX,
    CONE_TYPE_LABELS,
    LITE3_UDP_IP,
    LITE3_UDP_PORT,
)
from src.control.lite3_controller import Lite3Controller
from src.utils.tts_voice import speak_async
from src.vision.pipeline import run_inspection_pipeline


def inspect_station_and_react(
    robot: Lite3Controller,
    abnormal_records: List[Dict[str, str]],
    cam_dial_idx: int,
    cam_cone_num_idx: int,
) -> Optional[Dict[str, str]]:
    """Execute visual inspection at the current station, broadcast TTS, and trigger robot gesture."""
    result = run_inspection_pipeline(
        return_result=True,
        cam_dial_idx=cam_dial_idx,
        cam_cone_num_idx=cam_cone_num_idx,
    )
    if not result:
        return None

    zone_cn = CONE_TYPE_LABELS.get(result["T_type"], result["T_type"])
    broadcast_text = f"{zone_cn}{result['number']}号仪表盘{result['status']}"
    print(f"[Mission] 播报: {broadcast_text}")
    speak_async(broadcast_text)

    if result["status"] != "正常":
        # Abnormal reading (high/low): nod twice and record zone for Stage 2 rescue
        for _ in range(2):
            robot.nod(1.0)
            print("[Mission] Gesture: nod")
        abnormal_records.append(result)
    else:
        # Normal reading: shake head twice
        for _ in range(2):
            robot.shake_head(1.0)
            print("[Mission] Gesture: shake_head")

    return result


def run_mission(
    ip: str = LITE3_UDP_IP,
    port: int = LITE3_UDP_PORT,
    cam_dial_idx: int = CAM_DIAL_INDEX,
    cam_cone_num_idx: int = CAM_CONE_NUM_INDEX,
    enable_auto_mode: bool = False,
    dry_run: bool = False,
) -> None:
    """Execute Stage 1 (6-waypoint gauge inspection) and Stage 2 (abnormal zone response)."""
    robot = Lite3Controller(ip=ip, port=port, dry_run=dry_run)
    abnormal_dial_records: List[Dict[str, str]] = []

    def pause(sec: float = 1.0) -> None:
        if not dry_run:
            time.sleep(sec)

    try:
        print("=== 第一关：自主工业巡检开始 ===")
        if enable_auto_mode:
            robot.autonomous_mode()
            print("[Mission] autonomous_mode")
            pause(1.0)

        robot.stand_up()
        print("[Mission] stand_up")
        pause(1.0)

        # Station 1
        robot.forward(5.0)
        print("[Mission] forward 5s -> Station 1")
        pause(1.0)
        if not dry_run:
            inspect_station_and_react(robot, abnormal_dial_records, cam_dial_idx, cam_cone_num_idx)

        # Station 2
        robot.move_left(5.0)
        print("[Mission] move_left 5s")
        pause(1.0)
        robot.forward(5.0)
        print("[Mission] forward 5s -> Station 2")
        pause(1.0)
        if not dry_run:
            inspect_station_and_react(robot, abnormal_dial_records, cam_dial_idx, cam_cone_num_idx)

        # Station 3
        robot.move_left(5.0)
        print("[Mission] move_left 5s")
        pause(1.0)
        robot.forward(5.0)
        print("[Mission] forward 5s -> Station 3")
        pause(1.0)
        if not dry_run:
            inspect_station_and_react(robot, abnormal_dial_records, cam_dial_idx, cam_cone_num_idx)

        # Transition across arena to opposite inspection row (Station 4)
        robot.move_left(5.0)
        print("[Mission] move_left 5s")
        pause(1.0)
        robot.forward(7.0)
        print("[Mission] forward 7s")
        pause(1.0)
        robot.turn_right(10.0)
        print("[Mission] turn_right 10s")
        pause(1.0)
        robot.move_left(5.0)
        print("[Mission] move_left 5s -> Station 4")
        pause(1.0)
        if not dry_run:
            inspect_station_and_react(robot, abnormal_dial_records, cam_dial_idx, cam_cone_num_idx)

        # Station 5
        robot.move_left(5.0)
        print("[Mission] move_left 5s")
        pause(1.0)
        robot.forward(5.0)
        print("[Mission] forward 5s -> Station 5")
        pause(1.0)
        if not dry_run:
            inspect_station_and_react(robot, abnormal_dial_records, cam_dial_idx, cam_cone_num_idx)

        # Station 6
        robot.move_left(5.0)
        print("[Mission] move_left 5s")
        pause(1.0)
        robot.forward(5.0)
        print("[Mission] forward 5s -> Station 6")
        pause(1.0)
        if not dry_run:
            inspect_station_and_react(robot, abnormal_dial_records, cam_dial_idx, cam_cone_num_idx)

        # Navigate to Stage 2 Rescue Zone
        robot.turn_right(10.0)
        print("[Mission] turn_right 10s")
        pause(1.0)
        robot.forward(15.0)
        print("[Mission] forward 15s")
        pause(1.0)
        robot.move_left(15.0)
        print("[Mission] move_left 15s")
        pause(1.0)

        print("=== 第一关完成 ===")

        # Stage 2: Dispatch rescue actions according to abnormal cone colors recorded in Stage 1
        print("=== 第二关：异常区域救援任务开始 ===")
        for idx, record in enumerate(abnormal_dial_records, 1):
            t_type = record["T_type"]
            zone_cn = CONE_TYPE_LABELS.get(t_type, t_type)
            print(
                f"[Rescue] 异常记录 {idx}/{len(abnormal_dial_records)}: "
                f"{zone_cn} ({record['number']}号表盘 - {record['status']})"
            )
            # Extend zone-specific ball-pushing trajectory here for arena calibration
            pause(2.0)

        print("=== 第二关完成 ===")
    finally:
        robot.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DeepRobotics Lite3 Autonomous Inspection & Rescue Mission Runner"
    )
    parser.add_argument("--ip", default=LITE3_UDP_IP, help="Lite3 motion host IP address")
    parser.add_argument("--port", type=int, default=LITE3_UDP_PORT, help="Lite3 UDP port")
    parser.add_argument("--cam-dial", type=int, default=CAM_DIAL_INDEX, help="Dial camera index")
    parser.add_argument(
        "--cam-cone", type=int, default=CAM_CONE_NUM_INDEX, help="Cone/number camera index"
    )
    parser.add_argument(
        "--auto-mode", action="store_true", help="Send autonomous mode command at startup"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate locomotion sequence without sending UDP packets or opening cameras",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_mission(
        ip=args.ip,
        port=args.port,
        cam_dial_idx=args.cam_dial,
        cam_cone_num_idx=args.cam_cone,
        enable_auto_mode=args.auto_mode,
        dry_run=args.dry_run,
    )

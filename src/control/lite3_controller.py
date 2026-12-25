"""UDP motion & posture controller for DeepRobotics Lite3 (绝影 Lite3) quadruped robot.

Communicates with the Lite3 motion host via 12-byte little-endian UDP datagrams
(`struct.pack("<3i", code, value, cmd_type)`) streamed at >= 20 Hz.
"""

import socket
import struct
import time

from configs.settings import LITE3_CMD_INTERVAL_SEC, LITE3_UDP_IP, LITE3_UDP_PORT

# DeepRobotics Lite3 UDP Instruction Codes
CMD_STAND_TOGGLE = 0x21010202
CMD_LOW_SPEED_GAIT = 0x21010300
CMD_GENERAL_GAIT = 0x21010401
CMD_MANUAL_MODE = 0x21010C02
CMD_AUTONOMOUS_MODE = 0x21010C03
CMD_INPLACE_MODE = 0x21010D05
CMD_LOCOMOTION_MODE = 0x21010D06

CMD_AXIS_FORWARD_PITCH = 0x21010130
CMD_AXIS_LATERAL = 0x21010131
CMD_AXIS_YAW = 0x21010135


class Lite3Controller:
    """UDP command client for DeepRobotics Lite3 locomotion and body posture actions."""

    def __init__(
        self,
        ip: str = LITE3_UDP_IP,
        port: int = LITE3_UDP_PORT,
        dry_run: bool = False,
    ) -> None:
        self.send_addr = (ip, port)
        self.dry_run = dry_run
        self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def close(self) -> None:
        """Close underlying UDP socket."""
        self.udp_socket.close()

    def send_data(self, code: int, value: int = 0, cmd_type: int = 0) -> None:
        """Pack and transmit a single 12-byte `<3i` command packet."""
        if self.dry_run:
            return
        packet = struct.pack("<3i", code, value, cmd_type)
        self.udp_socket.sendto(packet, self.send_addr)

    def _stream_command(self, code: int, value: int, duration: float) -> None:
        """Continuously stream an axis command at >= 20 Hz for `duration` seconds."""
        if self.dry_run:
            print(f"[DryRun] stream code=0x{code:08X}, value={value}, duration={duration}s")
            return
        start_time = time.time()
        while time.time() - start_time < duration:
            self.send_data(code, value, 0)
            time.sleep(LITE3_CMD_INTERVAL_SEC)

    # --- Mode & Gait Transitions ---

    def stand_up(self) -> None:
        """Stand up and enter locomotion mode."""
        self.send_data(CMD_STAND_TOGGLE, 0, 0)
        self.send_data(CMD_LOCOMOTION_MODE, 0, 0)
        if not self.dry_run:
            time.sleep(2.0)

    def general_gait(self) -> None:
        self.send_data(CMD_GENERAL_GAIT, 0, 0)
        if not self.dry_run:
            time.sleep(1.0)

    def low_speed_gait(self) -> None:
        self.send_data(CMD_LOW_SPEED_GAIT, 0, 0)
        if not self.dry_run:
            time.sleep(1.0)

    def locomotion_mode(self) -> None:
        self.send_data(CMD_LOCOMOTION_MODE, 0, 0)
        if not self.dry_run:
            time.sleep(1.0)

    def inplace_mode(self) -> None:
        self.send_data(CMD_INPLACE_MODE, 0, 0)
        if not self.dry_run:
            time.sleep(1.0)

    def autonomous_mode(self) -> None:
        self.send_data(CMD_AUTONOMOUS_MODE, 0, 0)
        if not self.dry_run:
            time.sleep(1.0)

    def manual_mode(self) -> None:
        self.send_data(CMD_MANUAL_MODE, 0, 0)
        if not self.dry_run:
            time.sleep(1.0)

    # --- Planar Locomotion ---

    def forward(self, duration: float, velocity: int = 13000) -> None:
        self._stream_command(CMD_AXIS_FORWARD_PITCH, velocity, duration)

    def move_left(self, duration: float, velocity: int = -20000) -> None:
        self._stream_command(CMD_AXIS_LATERAL, velocity, duration)

    def move_right(self, duration: float, velocity: int = 20000) -> None:
        self._stream_command(CMD_AXIS_LATERAL, velocity, duration)

    def turn_left(self, duration: float, yaw_rate: int = -20000) -> None:
        self._stream_command(CMD_AXIS_YAW, yaw_rate, duration)

    def turn_right(self, duration: float, yaw_rate: int = 20000) -> None:
        self._stream_command(CMD_AXIS_YAW, yaw_rate, duration)

    # --- Inspection Feedback Gestures ---

    def nod(self, duration: float = 1.0, amplitude: int = 18000) -> None:
        """Nod gesture (triggered twice when an abnormal gauge reading is detected)."""
        self._stream_command(CMD_AXIS_FORWARD_PITCH, amplitude, duration)

    def shake_head(self, duration: float = 1.0, amplitude: int = 30000) -> None:
        """Head-shake gesture (triggered twice when a normal gauge reading is detected)."""
        self._stream_command(CMD_AXIS_YAW, amplitude, duration)

    # Backward-compatible method aliases from original competition code
    general_butai = general_gait
    low_speed_butai = low_speed_gait
    yidong_mode = locomotion_mode
    yuandi_mode = inplace_mode
    zizhu_mode = autonomous_mode
    shoudong_mode = manual_mode
    yaotou = shake_head


# Backward-compatible class alias
ControlRobot = Lite3Controller

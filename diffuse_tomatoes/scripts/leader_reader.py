import math
from scservo_sdk.packet_handler import PacketHandler
from scservo_sdk.port_handler import PortHandler
from scservo_sdk.group_sync_read import GroupSyncRead
from scservo_sdk.scservo_def import COMM_SUCCESS

class MotorOffsetAndScaling:
    def __init__(self, offset_deg, scaling_factor):
        self.offset_rad = math.radians(offset_deg)
        self.scaling_factor = scaling_factor

OFFSETS = {
    1: MotorOffsetAndScaling(0, -1),
    2: MotorOffsetAndScaling(90, 1),
    3: MotorOffsetAndScaling(-90, 1),
    4: MotorOffsetAndScaling(-10, 1),
    5: MotorOffsetAndScaling(-3, 1),
    6: MotorOffsetAndScaling(-13, -1),
    7: MotorOffsetAndScaling(-13, -1),
}

def find_serial_port():
    import subprocess
    cmd = """for sysdevpath in $(find /sys/bus/usb/devices/usb*/ -name dev); do (
        syspath="${sysdevpath%/dev}"; devname="$(udevadm info -q name -p $syspath)";
        [[ "$devname" == "bus/"* ]] && exit;
        eval "$(udevadm info -q property --export -p $syspath)";
        [[ -z "$ID_SERIAL" ]] && exit;
        echo "/dev/$devname#+#+#$ID_SERIAL";
    ) done"""
    output = subprocess.check_output(cmd, shell=True, executable="bash").decode("utf-8")
    for line in output.strip().split("\n"):
        if "USB" in line and "Serial" in line:
            return line.split("#+#+#")[0]
    return None

class LeaderArmInterface:
    def __init__(self):
        self.port = find_serial_port()
        if self.port is None:
            raise RuntimeError("Could not find STS3215 serial port!")

        self.baud_rate = 1_000_000
        self.ids = list(OFFSETS.keys())

        self.port_handler = PortHandler(self.port)
        self.packet_handler = PacketHandler(2.0)
        self.group_reader = GroupSyncRead(self.port_handler, self.packet_handler, 56, 2)

        if not self.port_handler.openPort():
            raise RuntimeError("Failed to open port")
        if not self.port_handler.setBaudRate(self.baud_rate):
            raise RuntimeError("Failed to set baudrate")

        for servo_id in self.ids:
            if not self.group_reader.addParam(servo_id):
                raise RuntimeError(f"Failed to add servo ID {servo_id} to group read")

    def get_joint_angles(self):
        if self.group_reader.txRxPacket() != COMM_SUCCESS:
            raise RuntimeError("Communication failed")

        joint_angles = []
        for servo_id in self.ids:
            if not self.group_reader.isAvailable(servo_id, 56, 2):
                raise RuntimeError(f"Servo {servo_id} not available")

            raw = self.group_reader.getData(servo_id, 56, 2)
            raw = int.from_bytes(raw.to_bytes(2, "big"), byteorder="little", signed=False)
            raw %= 4096
            angle_rad = 2 * math.pi * raw / 4096
            offset = OFFSETS[servo_id]
            angle_rad = offset.offset_rad + angle_rad * offset.scaling_factor
            angle_rad = angle_rad % (2 * math.pi) - math.pi
            
            # Discretize gripper position into binary states
            if servo_id == 7:
                angle_rad = -2 if angle_rad < -0.25 else 0.05

            joint_angles.append(angle_rad)

        return joint_angles

    def close(self):
        self.port_handler.closePort()

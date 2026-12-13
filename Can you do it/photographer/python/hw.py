"""Hardware wrappers: the rest of the code never calls Bridge directly.

Also holds the LED matrix font and faces (8 rows x 13 columns, brightness 0-7).
"""
import threading
import time

import numpy as np
from arduino.app_utils import Bridge, Frame

ROWS, COLS = 8, 13
_led_lock = threading.Lock()


# ---------------------------------------------------------------- motor / IMU
def motor(speed):
    """Turret motor, -100..100. Must be resent at least every 0.4 s (sketch watchdog)."""
    Bridge.call("set_motor", int(max(-100, min(100, round(speed)))))


def stop():
    Bridge.call("stop_motor")
    Bridge.call("stop_arm")


def arm(speed):
    """Arm (flag) motor, -100..100. Must be resent at least every 0.4 s."""
    Bridge.call("set_arm", int(max(-100, min(100, round(speed)))))


def distance():
    """HC-SR04 in cm, median of 3 readings; None if no echo."""
    vals = []
    for _ in range(3):
        d = float(Bridge.call("get_distance"))
        if d > 0:
            vals.append(d)
        time.sleep(0.03)
    return sorted(vals)[len(vals) // 2] if vals else None


def distance_once():
    """One quick HC-SR04 reading in cm, or None (for the live sensor panel)."""
    d = float(Bridge.call("get_distance"))
    return d if d > 0 else None


def beep(freq=1000, ms=100, speaker=1):
    """Play a tone (returns at once). speaker: 1 = D10, 2 = D11."""
    Bridge.call("beep2" if speaker == 2 else "beep", int(freq), int(ms))


def yaw():
    return float(Bridge.call("get_yaw"))


def reset_yaw():
    Bridge.call("reset_yaw")


def calibrate(timeout=5.0):
    """Re-measure the gyro bias (turret must be still ~2 s). Returns True when done."""
    Bridge.call("calibrate_gyro")
    time.sleep(0.2)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if imu_ok():
            return True
        time.sleep(0.1)
    return False


def imu_ok():
    return bool(Bridge.call("imu_ok"))


def tilt():
    return float(Bridge.call("get_tilt"))


# ---------------------------------------------------------------- sensors
def light():
    return int(Bridge.call("get_light"))


def button():
    return bool(Bridge.call("get_button"))


def presses():
    """Button presses since the last call."""
    return int(Bridge.call("button_presses"))


# ---------------------------------------------------------------- LED matrix
FONT = {
    "A": ["010", "101", "111", "101", "101"], "B": ["110", "101", "110", "101", "110"],
    "C": ["011", "100", "100", "100", "011"], "D": ["110", "101", "101", "101", "110"],
    "E": ["111", "100", "110", "100", "111"], "F": ["111", "100", "110", "100", "100"],
    "G": ["011", "100", "101", "101", "011"], "H": ["101", "101", "111", "101", "101"],
    "I": ["111", "010", "010", "010", "111"], "J": ["001", "001", "001", "101", "010"],
    "K": ["101", "101", "110", "101", "101"], "L": ["100", "100", "100", "100", "111"],
    "M": ["101", "111", "111", "101", "101"], "N": ["110", "101", "101", "101", "101"],
    "O": ["010", "101", "101", "101", "010"], "P": ["110", "101", "110", "100", "100"],
    "Q": ["010", "101", "101", "110", "011"], "R": ["110", "101", "110", "101", "101"],
    "S": ["011", "100", "010", "001", "110"], "T": ["111", "010", "010", "010", "010"],
    "U": ["101", "101", "101", "101", "111"], "V": ["101", "101", "101", "101", "010"],
    "W": ["101", "101", "111", "111", "101"], "X": ["101", "101", "010", "101", "101"],
    "Y": ["101", "101", "010", "010", "010"], "Z": ["111", "001", "010", "100", "111"],
    "0": ["111", "101", "101", "101", "111"], "1": ["010", "110", "010", "010", "111"],
    "2": ["111", "001", "111", "100", "111"], "3": ["111", "001", "111", "001", "111"],
    "4": ["101", "101", "111", "001", "001"], "5": ["111", "100", "111", "001", "111"],
    "6": ["111", "100", "111", "101", "111"], "7": ["111", "001", "001", "001", "001"],
    "8": ["111", "101", "111", "101", "111"], "9": ["111", "101", "111", "001", "111"],
    " ": ["000", "000", "000", "000", "000"], ".": ["000", "000", "000", "000", "010"],
    "!": ["010", "010", "010", "000", "010"], "?": ["110", "001", "010", "000", "010"],
    "-": ["000", "000", "111", "000", "000"], ":": ["000", "010", "000", "010", "000"],
    ",": ["000", "000", "000", "010", "100"], "'": ["010", "010", "000", "000", "000"],
}

FACES = {
    # Mouth only, no eyes: the HC-SR04 above the matrix is the robot's eyes.
    "happy": [
        "0000000000000",
        "1000000000001",
        "1100000000011",
        "0110000000110",
        "0011100011100",
        "0000111110000",
        "0000000000000",
        "0000000000000"],
    "thinking": [
        "0000000000000",
        "0000000000000",
        "0000000000000",
        "0000000000000",
        "0011111111100",
        "0000000000000",
        "0000000000000",
        "0000000000000"],
    "sad": [
        "0000000000000",
        "0000000000000",
        "0000111110000",
        "0011100011100",
        "0110000000110",
        "1100000000011",
        "1000000000001",
        "0000000000000"],
    "sleepy": [
        "0000000000000",
        "0000000000000",
        "0000000000000",
        "0000011100000",
        "0000100010000",
        "0000011100000",
        "0000000000000",
        "0000000000000"],
    "camera": [
        "0001110000000",
        "1111111111111",
        "1000011100001",
        "1000100010001",
        "1000100010001",
        "1000011100001",
        "1111111111111",
        "0000000000000"],
    "searching": [
        "0000000000000",
        "0111000000000",
        "1000100000000",
        "1000100000000",
        "1000100000000",
        "0111100000000",
        "0000011000000",
        "0000001100000"],
    "done": [
        "0000000000000",
        "0000000000010",
        "0000000000100",
        "0000000001000",
        "0100000010000",
        "0010000100000",
        "0001001000000",
        "0000110000000"],
    "blank": ["0" * COLS] * ROWS,
}
FACES["smile"] = FACES["happy"]


def _draw(arr):
    arr = np.asarray(arr, dtype=np.uint8)
    with _led_lock:
        Bridge.call("draw", Frame(arr).to_board_bytes())


def _text_bitmap(text):
    rows = [""] * 5
    for ch in text.upper():
        pat = FONT.get(ch, FONT["?"])
        for i in range(5):
            rows[i] += pat[i] + "0"
    width = max(len(rows[0]) - 1, 0)  # no gap after the last letter
    bm = np.zeros((ROWS, max(width, 1)), dtype=np.uint8)
    for i, row in enumerate(rows):
        for x, bit in enumerate(row[:width]):
            if bit == "1":
                bm[1 + i, x] = 7
    return bm


def led_text(text, scroll_delay=0.09, loops=1):
    """Show text. Up to 3 characters fit and stay on; longer text scrolls `loops` times
    and then the first characters stay on."""
    text = str(text)[:60]
    bm = _text_bitmap(text)
    w = bm.shape[1]
    if w <= COLS:
        frame = np.zeros((ROWS, COLS), dtype=np.uint8)
        x0 = (COLS - w) // 2
        frame[:, x0:x0 + w] = bm
        _draw(frame)
        return
    padded = np.zeros((ROWS, COLS + w + COLS), dtype=np.uint8)
    padded[:, COLS:COLS + w] = bm
    for _ in range(loops):
        for off in range(padded.shape[1] - COLS + 1):
            _draw(padded[:, off:off + COLS])
            time.sleep(scroll_delay)
    _draw(padded[:, COLS:COLS + COLS])  # leave the start of the text showing


def led_face(name):
    rows = FACES.get(name, FACES["happy"])
    _draw([[7 if c == "1" else 0 for c in r] for r in rows])

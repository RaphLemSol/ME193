import time

from arduino.app_utils import *

# Docker gives print() a pipe, which holds output in a buffer; send each line right away
import functools
print = functools.partial(print, flush=True)

# Two-speaker test: speaker A on D10, speaker B on D11 (each through 150 ohm to GND).
# Run from the laptop with:  python test_sound.py   (or Ctrl+Shift+B in this app)

# C major scale, Hz
SCALE = [262, 294, 330, 349, 392, 440, 494, 523]
NAMES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]


def both(freq, ms):
    Bridge.call("play_tone", int(freq), int(ms))
    time.sleep(ms / 1000)


def two(freq_a, freq_b, ms):
    Bridge.call("play_two", int(freq_a), int(freq_b), int(ms))
    time.sleep(ms / 1000)


def loop():
    print("1) Both speakers, same note: scale up")
    for f, n in zip(SCALE, NAMES):
        print(f"   {n}  {f} Hz")
        both(f, 250)
        time.sleep(0.05)
    time.sleep(0.5)

    print("2) Ping-pong: A (D10) then B (D11)")
    for _ in range(4):
        two(880, 0, 150)
        time.sleep(0.1)
        two(0, 660, 150)
        time.sleep(0.1)
    time.sleep(0.5)

    print("3) Harmony: A plays the scale, B plays a third above")
    for i in range(len(SCALE) - 2):
        two(SCALE[i], SCALE[i + 2], 300)
        time.sleep(0.05)
    time.sleep(0.5)

    print("4) Chord: C (A) + G (B), held 1 s")
    two(262, 392, 1000)

    Bridge.call("stop_tone")
    print("Pausing 3 s, then repeating.")
    time.sleep(3)


print("Two-speaker test running: A = D10, B = D11")
App.run(user_loop=loop)

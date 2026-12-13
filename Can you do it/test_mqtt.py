"""MQTT tests from your laptop (test steps 5, 7, 8, 9). The robot app must be running.

    python "Can you do it/test_mqtt.py"            # steps 5 + 8 + each skill that doesn't move
    python "Can you do it/test_mqtt.py" move       # also the skills that move the turret/arm
    python "Can you do it/test_mqtt.py" demo       # also the full demo (someone must walk up and smile)

For each command it prints the reply and how long it took. Needs paho-mqtt.
"""
import sys
import threading
import time

import paho.mqtt.client as mqtt

NAME = "Raphael"                                  # change if your topic name changes
BROKER, PORT = "test.mosquitto.org", 8080
CMD_TOPIC, REPLY_TOPIC = f"ME193/q/{NAME}/cmd", NAME

replies = []
got = threading.Event()


def on_message(c, u, msg):
    replies.append((time.time(), msg.payload.decode(errors="replace")))
    got.set()


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
client.on_connect = lambda c, u, f, r, p: c.subscribe(REPLY_TOPIC)
client.on_message = on_message
client.connect(BROKER, PORT)
client.loop_start()
time.sleep(2)

results = []


def send(cmd, expect=None, timeout=60, status_after=None):
    """Send cmd; wait for the final reply (not 'Queued'/'Plan'); optionally send /status
    `status_after` seconds in, to check it answers while the command is running."""
    replies.clear()
    t0 = time.time()
    client.publish(CMD_TOPIC, cmd)
    print(f"\n> {cmd}")
    status_ok = None
    if status_after is not None:
        time.sleep(status_after)
        n = len(replies)
        client.publish(CMD_TOPIC, "/status")
        t1 = time.time()
        while time.time() - t1 < 3 and not any(r.startswith(("running", "idle")) for _, r in replies[n:]):
            time.sleep(0.05)
        st = [r for _, r in replies[n:] if r.startswith(("running", "idle"))]
        status_ok = bool(st) and st[0].startswith("running")
        print(f"  /status while busy -> {st[0] if st else 'NO REPLY'}")
    final = None
    while time.time() - t0 < timeout:
        done = [(t, r) for t, r in replies if not r.startswith(("Queued", "running", "idle"))]
        if done:
            final = done[-1]
            break
        time.sleep(0.05)
    if final is None:
        print(f"  NO REPLY in {timeout} s")
        results.append((cmd, False, None))
        return
    secs = final[0] - t0
    ok = expect is None or expect.lower() in final[1].lower()
    ok = ok and not final[1].startswith("Error") and status_ok is not False
    print(f"  [{secs:5.1f} s] {final[1]}   {'PASS' if ok else 'FAIL'}")
    results.append((cmd, ok, secs))


# ---- step 5: MQTT basics
replies.clear()
client.publish(CMD_TOPIC, "/status")
time.sleep(2)
st = [r for _, r in replies]
print(f"> /status\n  {st[0] if st else 'NO REPLY'}")
results.append(("/status", bool(st), None))

# ---- step 8: the required command (also warms up the LLM)
send("write Hi on the LED matrix and then tell me it is done", expect="done", timeout=90)

# ---- step 7: each skill on its own (no movement)
send("show a happy face on the LED")
send("beep at 440 hertz")
send("how bright is it?", expect="light")
send("how far away is the closest thing?", expect="distance")
send("check the framing", expect="")
send("what is your yaw?", expect="yaw")

if "move" in sys.argv or "demo" in sys.argv:
    send("wave twice", status_after=1.0)
    send("turn to 45 degrees and tell me your yaw", expect="yaw", status_after=1.5)
    send("turn to 0 degrees and tell me your yaw", expect="yaw")
    send("take a photo", expect="photo", timeout=60)
    send("find someone and tell me how many people you see", expect="saw", timeout=120)

if "demo" in sys.argv:
    print("\n*** Full demo: walk up to the robot (within 1 m), then smile ***")
    send("when someone walks up, wave at them, wait for a smile, take their photo, "
         "and tell me how far away they were", expect="photo", timeout=150, status_after=5)

print("\n================ SUMMARY ================")
for cmd, ok, secs in results:
    print(f"  {'PASS' if ok else 'FAIL'}  {'' if secs is None else f'{secs:5.1f} s'}  {cmd}")
client.loop_stop()

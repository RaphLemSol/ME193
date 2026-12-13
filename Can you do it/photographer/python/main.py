"""Robot Photographer: MQTT commands -> LLM plan -> skills -> reply.

  ME193/q/Raphael/cmd   send a sentence, or /status, or /stop
  Raphael               the robot replies here

The MQTT callback never runs skills (so /status always answers at once); commands go
into a queue and a worker thread runs them. Every command, plan, result and timing is
appended to logs/commands.jsonl (benchmark data for the writeup).
"""
import json
import queue
import threading
import time
from pathlib import Path

import os

import paho.mqtt.client as mqtt
from arduino.app_utils import App

import hw
import llm
import skills
import vision
import web

NAME = "Raphael"
BOARD_IP = os.environ.get("HOST_IP", "?")       # shown in /status, so you can always find the board
BROKER, PORT = "test.mosquitto.org", 8080          # MQTT over WebSockets
CMD_TOPIC = f"ME193/q/{NAME}/cmd"
REPLY_TOPIC = NAME

LOG = Path(__file__).resolve().parent.parent / "logs" / "commands.jsonl"
PAUSE_FLAG = Path(__file__).resolve().parent.parent / ".testing"   # written by tests/test_parts.py


def testing():
    """True while the hardware tests run (flag touched in the last 10 min)."""
    try:
        return time.time() - PAUSE_FLAG.stat().st_mtime < 600
    except FileNotFoundError:
        return False
commands = queue.Queue()
SHUTTER = "__button_photo__"


# ------------------------------------------------------------------ MQTT
def publish(text):
    print(f"-> {REPLY_TOPIC}: {text}")
    web.add("robot", text)                       # also shown on the control page
    client.publish(REPLY_TOPIC, str(text))


def on_connect(c, userdata, flags, reason_code, properties):
    c.subscribe(CMD_TOPIC)
    print(f"MQTT connected ({reason_code}); listening on {CMD_TOPIC}, replying on {REPLY_TOPIC}")


def on_message(c, userdata, msg):
    text = msg.payload.decode(errors="replace").strip()
    if not text:
        return
    print(f"<- {text}")
    web.add("mqtt", text)
    handle(text)


def handle(text):
    """One command from MQTT or the control page. Never runs skills here, so it's instant."""
    low = text.lower()
    if low in ("/status", "status"):
        publish(skills.status_text() + f" | queued: {commands.qsize()} | board ip: {BOARD_IP}")
    elif testing():
        publish("Hardware tests are running; command ignored. (Call done() in the test prompt.)")
    elif low in ("/stop", "stop"):
        skills.ABORT.set()
        hw.stop()
        publish("Stopping.")
    else:
        commands.put(text)
        if skills.STATUS["state"] == "running":
            publish(f"Queued (position {commands.qsize()}): {text}")


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
client.on_connect = on_connect
client.on_message = on_message
client.on_disconnect = lambda c, u, f, rc, p: print(f"MQTT disconnected ({rc}); reconnecting...")
client.reconnect_delay_set(min_delay=1, max_delay=10)
skills.set_publisher(publish)


# ------------------------------------------------------------------ worker
def log(entry):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(entry) + "\n")


# Sound at the end of every command. Small speakers are loudest around 2-3 kHz.
DONE_SOUND = True
DONE_NOTES = [(2500, 120)]                             # (Hz, ms): one quick "done" beep
ERROR_NOTES = []                                       # no sound on errors


def finish_sound(ok=True):
    if not DONE_SOUND:
        return
    try:
        for freq, ms in (DONE_NOTES if ok else ERROR_NOTES):
            hw.beep(freq, ms)
            time.sleep(ms / 1000 + 0.04)               # tone() doesn't wait, so wait here
    except Exception as e:
        print(f"finish sound failed: {e}")


def run_command(text):
    skills.ABORT.clear()
    skills.set_status(state="running", command=text, step="planning")
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "command": text}
    t0 = time.time()

    if text == SHUTTER:
        steps, info = [{"skill": "snap", "args": {}}], {"source": "button"}
    else:
        hw.led_face("thinking")
        steps, info = llm.plan(text)
        if info["source"] == "fallback":
            print(f"LLM not used ({info['error']}); keyword planner instead")
        elif info["fixes"]:
            print(f"plan repaired: {', '.join(info['fixes'])}")
    entry.update(plan=steps, plan_info=info)
    print("plan:", " -> ".join(f"{s['skill']}({s['args']})" for s in steps))

    results, error = [], None
    for i, step in enumerate(steps, 1):
        skills.set_status(step=f"{i}/{len(steps)} {step['skill']}")
        try:
            out = skills.SKILLS[step["skill"]](**step["args"])
            if isinstance(out, dict):
                out = ", ".join(f"{k}: {v}" for k, v in out.items())
            if out and step["skill"] in ("report", "snap", "scan", "check_framing", "wait_for_person", "wait_smile", "melody"):
                results.append(str(out))
        except skills.Aborted:
            error = "stopped by /stop or the button"
            break
        except Exception as e:                                 # one bad skill must not crash the app
            error = f"{step['skill']} failed: {e.__class__.__name__}: {e}"
            print(error)
            break
    hw.stop()
    finish_sound(ok=error is None)

    if error:
        hw.led_face("sad")
        publish(f"Error: {error}" + (f" | so far: {'; '.join(results)}" if results else ""))
    elif results:
        publish("Done. " + "; ".join(results))
    elif not any(s["skill"] == "reply" for s in steps):
        publish("I am done.")
    entry.update(results=results, error=error, seconds=round(time.time() - t0, 2))
    log(entry)
    skills.set_status(state="idle", step="-")


def worker():
    while True:
        text = commands.get()
        try:
            run_command(text)
        except Exception as e:
            print(f"worker error: {e}")
            skills.set_status(state="idle", step="-")


# ------------------------------------------------------------------ startup
def setup():
    hw.stop()
    hw.led_face("thinking")
    print("Calibrating gyro: keep the turret still and pointed forward...")
    ok = hw.calibrate()
    hw.reset_yaw()
    print(f"IMU {'ok' if ok else 'NOT answering (check MPU6050 wiring)'}, tilt {hw.tilt():.0f} deg")
    print(f"camera {'ok' if vision.open_camera() else 'NOT found'}")
    vision.close()          # opened on demand; closes itself after 5 s unused
    web.start(handle)       # control page + live camera: http://<board ip>:7000
    up, models = llm.llm_available()
    print(f"LLM {llm.MODEL} at {llm.URL}: {'ready' if up else 'not available -> keyword planner'} ({models})")
    if up:
        threading.Thread(target=llm.warmup, daemon=True).start()   # load the model in the background
    # Short keepalive: if the board switches Wi-Fi, a dead connection is noticed in ~20 s
    # (not ~90 s) and paho reconnects by itself.
    client.connect_async(BROKER, PORT, keepalive=15)
    client.loop_start()
    threading.Thread(target=worker, daemon=True).start()
    hw.presses()
    skills.set_status(state="idle")
    hw.led_face("happy")


started = False


def loop():
    """Idle: a button press takes a photo (manual shutter). While a command runs,
    a press stops it, except during wait_smile, where it's the shutter."""
    global started
    if not started:
        started = True
        setup()
    if testing():
        time.sleep(0.3)
        return
    if skills.STATUS["state"] == "idle":
        if hw.presses() > 0:
            commands.put(SHUTTER)
    elif not any(k in skills.STATUS["step"] for k in ("wait_smile", "snap")):
        if hw.presses() > 0:
            skills.ABORT.set()
            hw.stop()
    time.sleep(0.1)


App.run(user_loop=loop)

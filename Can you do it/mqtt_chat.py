"""Talk to the robot photographer over MQTT from your laptop.

    python "Can you do it/mqtt_chat.py"

Type a command and press Enter; every reply the robot sends on its topic is printed.
Try:  /status
      write Hi on the LED matrix and then tell me it is done
      /stop
Ctrl+C to quit. Needs paho-mqtt (pip install paho-mqtt).
"""
import time

import paho.mqtt.client as mqtt

NAME = "Raphael"
BROKER, PORT = "test.mosquitto.org", 8080           # same as the robot (WebSockets)
CMD_TOPIC = f"ME193/q/{NAME}/cmd"
REPLY_TOPIC = NAME
t0 = time.time()


def on_connect(c, userdata, flags, reason_code, properties):
    c.subscribe(REPLY_TOPIC)
    print(f"connected; sending to {CMD_TOPIC}, listening on {REPLY_TOPIC}\n")


def on_message(c, userdata, msg):
    print(f"\n  [{time.time() - t0:6.1f}s] ROBOT: {msg.payload.decode(errors='replace')}\n> ", end="", flush=True)


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets")
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT)
client.loop_start()
time.sleep(1.5)

try:
    while True:
        cmd = input("> ").strip()
        if cmd:
            client.publish(CMD_TOPIC, cmd)
            print(f"  [{time.time() - t0:6.1f}s] sent")
except (KeyboardInterrupt, EOFError):
    print("\nbye")

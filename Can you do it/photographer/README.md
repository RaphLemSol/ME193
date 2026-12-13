# Robot Photographer

A webcam on a TT-motor turret, run by an Arduino UNO Q. Send it a plain-English mission over MQTT; a small LLM on the board turns it into a plan of skills, the turret finds people, waits for a smile, takes the photo and reports back.

> "Find someone, wait until they smile, take their photo, and tell me how many people you saw."

```
MQTT command → main.py → llm.py (JSON plan) → skills.py runs each step
                                                ├── hw.py     → Bridge → sketch.ino (motor, MPU6050, LED, light, button)
                                                └── vision.py → webcam (faces, smiles, photos)
```

## MQTT

| Topic | Direction | |
|---|---|---|
| `ME193/q/Raphael/cmd` | to robot | a sentence, `/status`, or `/stop` |
| `Raphael` | from robot | results, `I am done.`, or `Error: ...` |

Broker: `test.mosquitto.org`, WebSockets port 8080.

## Files

| File | Job |
|---|---|
| `sketch/sketch.ino` | MCU: turret motor (with 0.4 s watchdog), gyro yaw, tilt, light, debounced button, LED matrix |
| `python/hw.py` | Python wrappers around `Bridge.call`, LED font and faces |
| `python/vision.py` | Webcam, Haar face + smile detection, photos saved to `photos/` |
| `python/skills.py` | `led_text`, `led_face`, `turn_to`, `scan`, `track_face`, `wait_smile`, `snap`, `report` (yaw, distance, light, people, photo), `reply`, `wave`, `beep`, `wait_for_person`, `check_framing`, `wait`, `stop` |
| `python/llm.py` | Sentence → JSON plan with Ollama; keyword planner as fallback |
| `python/main.py` | MQTT, `/status`, command queue, worker thread, log in `logs/commands.jsonl` |
| `python/web.py` | Control page at `http://<board ip>:7000`: live camera, command box, quick buttons, STOP, replies, latest photos |
| `tests/test_parts.py` | One test per part, run on the board (`test_hardware.py` from the laptop) |
| `../test_mqtt.py` | Laptop: sends each skill over MQTT, prints replies and timings |

## Run

From the `ME193` folder:

```
python tools/deploy.py photographer
python tools/deploy.py --python
>>> exec(open("/app/tests/test_parts.py").read())
>>> test_all()
```

Keep the turret still and pointed forward for 2 s when the app starts (gyro calibration; that direction is yaw 0).

## Wiring

| Part | Connection |
|---|---|
| Cytron Maker Drive | M1A → D3, M1B → D5 (arm), M2A → D6, M2B → D9 (turret), GND → GND, VB+ → UNO Q 5V, VB– → GND |
| HC-SR04 | VCC → 5V, Trig → D7, Echo → 1 kΩ → D8, 2 kΩ from D8 to GND |
| Speaker | D10 → 270 Ω → speaker → GND |
| MPU6050 | VCC → 3.3V, GND, SDA, SCL; flat on the turntable (chip down: `MPU_UPSIDE_DOWN = true`) |
| Photoresistor | leg 1 → 3.3V, leg 2 → A0, 10 kΩ from A0 to GND |
| Button | D2 ↔ GND |
| Webcam | USB hub → UNO Q USB-C |
| Power | 12 V battery → VIN / GND, or USB-C |

## Testing, in order

| Step | Command (from `ME193`) |
|---|---|
| 1 Each part | `python "Can you do it/test_hardware.py" quick`, then `led`, `light_button`, `imu`, `motor`, `arm`, `distance`, `speaker` |
| 2 Turret + speed → yaw + | `python "Can you do it/test_hardware.py" motor_sign` |
| 3 Motor smooth while beeping | `python "Can you do it/test_hardware.py" tone_pwm` |
| 4 Webcam faces | `python "Can you do it/test_hardware.py" camera` |
| 5, 7, 8 MQTT + skills | `python "Can you do it/test_mqtt.py"` (add `move`, then `demo`) |
| 6 LLM plans + timings | `python "Can you do it/test_hardware.py" llm` |

## Things you may change by hand

| What | Where |
|---|---|
| Your name / MQTT topics | `NAME` in `python/main.py`, `mqtt_chat.py`, `test_mqtt.py` |
| Pins | top of `sketch/sketch.ino` (and the wiring table above) |
| Turret turns the wrong way | `MOTOR_REVERSED` in `sketch.ino`, or swap the M2 motor wires |
| MPU6050 chip up or down | `MPU_UPSIDE_DOWN` in `sketch.ino` |
| LLM model | `MODEL` in `python/llm.py` (after `~/ollama/bin/ollama pull <model>` on the board) |
| Board address for deploying | `HOSTS` in `tools/board_secrets.py`; `/status` shows the current one |

## Tuning (top of `skills.py`)

`MIN_PWM` (lowest % that moves the turret), `ARM_SPEED`, `FRAME_NEAR_CM` / `FRAME_FAR_CM`, `TURN_KP`, `CAM_KP`, `TURN_TOL`, `CENTER_TOL`, `LIMIT_DEG` (cable limit, ±150°), `DARK` (light threshold), and `HFOV_DEG` in `vision.py` (webcam field of view).

## Limitations

- MPU6050 has no magnetometer, so yaw drifts slowly; it's re-zeroed at startup.
- Haar cascades miss faces that are turned or poorly lit, and the smile detector gives false positives.
- TT motors are fast and imprecise; a dead zone and minimum PWM keep the turret from wiggling.
- The LLM and the vision run one after the other (plan first, then act) to fit the UNO Q's compute.

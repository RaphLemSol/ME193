# Robot Photographer — Final Project Plan

Demo: "Find someone, wait until they smile, take their photo, and tell me how many people you saw."
Commands on `ME193/q/Raphael/cmd`, replies on `Raphael`. App: `photographer/` (`python tools/deploy.py photographer`). Wiring: `wiring.html`.

## Done
- [x] Sketch: turret motor + watchdog, gyro yaw, tilt, light, button presses, LED matrix
- [x] hw.py, vision.py, skills.py, llm.py (with keyword fallback), main.py (MQTT, /status, /stop, queue, log)
- [x] Deployed; MQTT tested on the board: /status, "write Hi on the LED matrix and then tell me it is done", light, yaw

## Tonight (in order)
- [ ] Lay the MPU6050 flat on the turret, chip up (currently ~73° tilt)
- [x] Photoresistor wiring fixed (~480 in room light)
- [ ] Plug the webcam into a USB hub on the UNO Q; `test_camera()`
- [x] Ollama 0.40.21 in ~/ollama (starts on boot via crontab), qwen2.5:0.5b, all 5 demo plans correct
- [ ] Build the turret (laser-cut base, centre pin, motor drives the top plate)
- [ ] `test_motor()` → set MOTOR_REVERSED and MIN_PWM; `test_turn()` → tune TURN_KP
- [ ] Full demo commands over MQTT, easiest to hardest:
  1. `/status`
  2. write Hi on the LED matrix and then tell me it is done
  3. turn to 90 degrees and tell me your yaw
  4. how bright is it?
  5. find someone and tell me how many people you see
  6. find someone, wait until they smile, take their photo, and tell me how many people you saw
- [ ] Record a backup video once 1–5 work

## Minimum demo
MQTT + LLM + LED text + turret turns to an angle + detects a face and reports "I saw 1 person".

## After the demo
- [ ] **Tue:** stop-motion video; benchmark 2–3 LLMs (qwen2.5:0.5b, qwen2.5:1.5b, gemma3:1b, llama3.2:1b) on the same 20 commands: time, RAM, valid/correct plans (from `logs/commands.jsonl`)
- [ ] **Wed:** own smile CNN (~100 labelled face crops, PyTorch + augmentation), compare with the Haar baseline (confusion matrix, GradCAM if time); transformer video
- [ ] **Thu:** Notion writeup, GitHub README, turret CAD, final check

"""One small test per part.

Easiest, from the ME193 folder on your laptop:
    python "Can you do it/test_hardware.py"            # quick check, then a >>> prompt
    python "Can you do it/test_hardware.py" all        # every test in a row

Or by hand, inside the running app:
    python tools/deploy.py --python
    >>> exec(open("/app/tests/test_parts.py").read())
    >>> test_quick()       # automatic: reads every part once, nothing moves
    >>> test_led()         # LED matrix text + faces
    >>> test_motor()       # turret motor both ways + watchdog
    >>> test_imu()         # yaw follows the turret, steady when still
    >>> test_light_button()
    >>> test_camera()      # faces + smiles, live
    >>> test_turn()        # P controller: turn_to(+60, -60, 0)
    >>> test_llm()         # plans for the demo sentences (LLM or keyword fallback)
    >>> test_all()

While tests run, the main app pauses (no MQTT commands, no button photos), so the
two don't fight over the motor and the button. It resumes 10 min after the last
test, or right away when you call done().
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/app/python")
PAUSE_FLAG = Path("/app/.testing")   # main.py pauses while this file is fresh
import hw       # noqa: E402
import llm      # noqa: E402
import skills   # noqa: E402
import vision   # noqa: E402


def _ask(q):
    if not sys.stdin or not sys.stdin.isatty():
        print(f"  ? {q} (check by eye)")
        return None
    while True:
        a = input(f"  ? {q} [y/n] ").strip().lower()
        if a in ("y", "n"):
            return a == "y"


def _pause():
    PAUSE_FLAG.touch()


def done():
    """Resume the main app now."""
    PAUSE_FLAG.unlink(missing_ok=True)
    hw.led_face("happy")
    print("main app resumed")


def _res(name, ok, detail=""):
    _pause()
    print(f"[{ {True: 'PASS', False: 'FAIL', None: 'CHECK'}[ok] }] {name} {detail}".rstrip())
    return ok


def _summary(name, rs):
    bad = sum(r is False for r in rs)
    print(f"--- {name}: {sum(r is True for r in rs)} pass, {bad} fail ---")
    return bad == 0


def _spin(speed, seconds):
    t0 = time.time()
    while time.time() - t0 < seconds:
        hw.motor(speed)
        time.sleep(0.05)
    hw.stop()


def test_led():
    _pause()
    print("\n=== LED MATRIX ===")
    hw.led_text("Hi")
    r = [_res("text 'Hi'", _ask("Do you see 'HI' on the matrix?"))]
    hw.led_text("Hello Raphael")
    r.append(_res("scrolling text", _ask("Did 'HELLO RAPHAEL' scroll by?")))
    for f in ("happy", "thinking", "camera", "sad"):
        hw.led_face(f)
        time.sleep(1)
    r.append(_res("faces", _ask("Did you see happy, thinking, camera, sad faces?")))
    return _summary("led", r)


def test_motor(speed=40, seconds=1.0):
    _pause()
    print("\n=== TURRET MOTOR ===  (hold the turret cable clear)")
    r = []
    for label, s in (("positive speed", speed), ("negative speed", -speed)):
        print(f"Next: {label} ({s}) for {seconds} s")
        time.sleep(1.5)
        _spin(s, seconds)
        r.append(_res(label, _ask(f"Did the turret turn ({label})?")))
    print("Positive speed must turn COUNTER-clockwise seen from above (same as + yaw).")
    r.append(_res("direction", _ask("Did POSITIVE speed turn it counter-clockwise?")))
    print("If not: set MOTOR_REVERSED = true in sketch.ino and deploy again.")
    for s in (15, 20, 25, 30, 35):
        _spin(s, 0.6)
        print(f"  tried {s}%")
    print(f"  -> set MIN_PWM in skills.py to the lowest % that moved it (now {skills.MIN_PWM}).")
    print("Watchdog: one motor command, should stop by itself in ~0.4 s")
    hw.motor(35)
    time.sleep(1.2)
    r.append(_res("watchdog", _ask("Did it stop on its own?")))
    hw.stop()
    return _summary("motor", r)


def test_imu():
    _pause()
    print("\n=== MPU6050 ===  keep the turret still")
    ok = hw.calibrate()
    r = [_res("imu_ok", ok, "" if ok else "-> check 3.3V, GND, SDA, SCL")]
    if not ok:
        return _summary("imu", r)
    t = hw.tilt()
    r.append(_res("mounted flat", t < 10, f"tilt {t:.0f} deg (want < 10; lay the MPU6050 flat, chip up)"))
    hw.reset_yaw()
    time.sleep(5)
    d = hw.yaw()
    r.append(_res("steady when still", abs(d) < 2, f"drift {d:+.2f} deg in 5 s"))
    hw.reset_yaw()
    print("Turn the turret by hand ~90 deg COUNTER-clockwise (from above), 8 s:")
    peak = 0
    t0 = time.time()
    while time.time() - t0 < 8:
        y = hw.yaw()
        peak = max(peak, abs(y))
        print(f"  yaw {y:7.1f}", flush=True)
        time.sleep(0.5)
    y = hw.yaw()
    r.append(_res("follows rotation", peak > 45, f"max {peak:.0f} deg"))
    r.append(_res("counter-clockwise = +", y > 0, f"final {y:+.0f} (negative -> MPU upside down)"))
    print("Turn it back to forward now; yaw is re-zeroed at the end.")
    time.sleep(4)
    hw.reset_yaw()
    return _summary("imu", r)


def test_light_button(seconds=12):
    _pause()
    print(f"\n=== LIGHT + BUTTON === {seconds} s: press the button, cover the light sensor, then shine a light")
    hw.presses()
    lo, hi, n = 2000, -1, 0
    t0 = time.time()
    while time.time() - t0 < seconds:
        lux, b = hw.light(), hw.button()
        n += hw.presses()
        lo, hi = min(lo, lux), max(hi, lux)
        print(f"  light {lux:4d} {'#' * (lux * 30 // 1023):30s} button {'DOWN' if b else 'up'}  presses {n}", flush=True)
        time.sleep(0.2)
    r = [_res("button", n > 0, f"{n} presses" + ("" if n else " -> D2 and GND legs (use diagonal legs)")),
         _res("light responds", hi - lo > 100, f"range {lo}-{hi}" + ("" if hi - lo > 100 else
              " -> leg 1 on 3.3V, leg 2 + 10k on A0, other end of 10k on GND"))]
    print(f"  'too dark' threshold is DARK = {skills.DARK} in skills.py; set it between your covered and room readings.")
    return _summary("light+button", r)


def test_camera(seconds=15):
    _pause()
    print(f"\n=== CAMERA === {seconds} s: stand in front of the webcam, move left/right, smile")
    if not vision.open_camera():
        return _summary("camera", [_res("camera", False, "no /dev/video frame -> webcam plugged into the hub?")])
    got_face = got_smile = False
    t0, frames = time.time(), 0
    while time.time() - t0 < seconds:
        frame, faces = vision.look()
        frames += 1
        if faces:
            f = faces[0]
            got_face = True
            got_smile = got_smile or f["smiling"]
            print(f"  {len(faces)} face(s) | cx {f['cx']:+.2f} | {f['angle']:+.0f} deg | size {f['size']} | "
                  f"{'SMILING' if f['smiling'] else 'not smiling'}", flush=True)
        else:
            print("  no face", flush=True)
    fps = frames / (time.time() - t0)
    name = vision.save_photo(*vision.look())
    r = [_res("face detected", got_face), _res("smile detected", got_smile),
         _res("speed", fps > 3, f"{fps:.1f} frames/s"),
         _res("photo saved", True, f"/app/photos/{name}")]
    print("  Left of the image should give + angle (turret turns counter-clockwise toward it).")
    return _summary("camera", r)


def test_turn():
    _pause()
    print("\n=== TURN_TO (P controller) ===  turret clear to move ±60 deg")
    r = []
    for a in (60, -60, 0):
        t0 = time.time()
        y = skills.turn_to(a)
        r.append(_res(f"turn_to({a})", abs(y - a) <= 8, f"ended at {y:+.0f} in {time.time() - t0:.1f} s"))
    print("  Overshoots/wiggles: lower TURN_KP or raise TURN_TOL. Stops short: raise MIN_PWM.")
    return _summary("turn", r)


def test_llm():
    _pause()
    print("\n=== LLM PLANS ===")
    up, models = llm.llm_available()
    print(f"  {llm.MODEL} at {llm.URL}: {'ready' if up else 'NOT available'} {models}")
    sentences = [
        "write Hi on the LED matrix and then tell me it is done",
        "turn to 90 degrees and tell me your yaw",
        "how bright is it?",
        "find someone and tell me how many people you see",
        "find someone, wait until they smile, take their photo, and tell me how many people you saw",
        "wave twice",
        "how far away is the closest thing?",
        "when someone walks up, wave at them, wait for a smile, take their photo, and tell me how far away they were",
    ]
    for s in sentences:
        steps, info = llm.plan(s)
        fx = f" fixes: {info['fixes']}" if info.get("fixes") else ""
        print(f"\n  \"{s}\"\n   [{info['source']}, {info.get('seconds', 0)} s{fx}] " +
              " -> ".join(f"{x['skill']}({x['args']})" for x in steps))
    return up


def test_arm(speed=50):
    _pause()
    print("\n=== ARM MOTOR === waves 3 times")
    for _ in range(3):
        for s in (speed, -speed):
            t0 = time.time()
            while time.time() - t0 < 0.35:
                hw.arm(s)
                time.sleep(0.05)
    hw.stop()
    return _summary("arm", [_res("arm waves", _ask("Did the arm wave back and forth 3 times?"))])


def test_distance():
    _pause()
    print("\n=== HC-SR04 ===")
    raw = Bridge_call("get_distance")
    if raw == -2:
        return _summary("distance", [_res("echo wiring", False, "Echo stuck high -> check the 1k/2k divider on D8")])
    r = []
    for target in (20, 50):
        print(f"Hold a hand or book {target} cm in front of the sensor (4 s)...")
        time.sleep(4)
        d = hw.distance()
        ok = d is not None and abs(d - target) <= max(4, 0.2 * target)
        r.append(_res(f"{target} cm", ok, f"read {d:.1f} cm" if d else "no echo -> VCC 5V, Trig D7, Echo divider to D8"))
    return _summary("distance", r)


def test_speaker():
    _pause()
    print("\n=== SPEAKER === three rising beeps")
    for f in (660, 880, 1320):
        hw.beep(f, 200)
        time.sleep(0.3)
    return _summary("speaker", [_res("beeps", _ask("Did you hear three rising beeps?"))])


def test_speaker2():
    _pause()
    print("\n=== SPEAKER 2 (D11) === three rising beeps")
    for f in (660, 880, 1320):
        hw.beep(f, 200, speaker=2)
        time.sleep(0.3)
    return _summary("speaker 2", [_res("beeps", _ask("Did you hear three rising beeps from speaker 2?"))])


def test_button(seconds=15):
    """Countdown 3-2-1 on the LED, then press the button while the LED shows BTN."""
    _pause()
    print(f"\n=== BUTTON === countdown, then {seconds} s of pressing")
    for c in "321":
        hw.led_text(c); hw.beep(880, 100); time.sleep(1)
    hw.led_text("BTN"); hw.beep(1500, 200); hw.presses()
    n, downs = 0, 0
    t0 = time.time()
    while time.time() - t0 < seconds:
        b = hw.button(); p = hw.presses(); n += p; downs += b
        if p:
            hw.beep(2500, 60, speaker=2)              # click on each press
        print(f"  {time.time() - t0:4.1f} s  button {'DOWN' if b else 'up  '}  presses {n}", flush=True)
        time.sleep(0.1)
    hw.led_face("happy" if n else "sad")
    PAUSE_FLAG.unlink(missing_ok=True)
    return _summary("button", [_res("button", n > 0, f"{n} presses" + ("" if n else
                    " -> one leg to D2, the diagonal leg to GND"))])


def test_electronics():
    """Every part except the webcam and the motors, about 50 s, no keyboard needed.
    The LED matrix shows what to do: BTN = press the button, DARK = cover the light
    sensor, HAND = move a hand in front of the HC-SR04."""
    _pause()
    hw.stop()
    r = []
    print("\n=== ELECTRONICS (no webcam, no motors) ===")

    print("\n-- LED matrix: 'HI', then 4 faces")
    hw.led_text("Hi"); time.sleep(2)
    for f in ("happy", "thinking", "camera", "sad"):
        hw.led_face(f); time.sleep(0.8)
    r.append(_res("LED matrix", None, "should have shown HI and 4 faces"))

    print("\n-- Speakers: D10 three beeps, then D11 three beeps, then both together")
    hw.led_text("1"); time.sleep(0.5)
    for f in (660, 880, 1320):
        hw.beep(f, 250, speaker=1); time.sleep(0.4)
    time.sleep(0.6)
    hw.led_text("2"); time.sleep(0.5)
    for f in (660, 880, 1320):
        hw.beep(f, 250, speaker=2); time.sleep(0.4)
    time.sleep(0.6)
    hw.led_text("12"); time.sleep(0.3)
    hw.beep(880, 800, speaker=1); hw.beep(1320, 800, speaker=2); time.sleep(1.0)
    r.append(_res("speaker 1 (D10)", None, "3 beeps while the LED showed 1"))
    r.append(_res("speaker 2 (D11)", None, "3 beeps while the LED showed 2"))
    r.append(_res("both at once", None, "two tones together while the LED showed 12 (if only one played, tone() can't do two pins at once)"))

    print("\n-- Button: 8 s, press it a few times (LED shows BTN)")
    hw.led_text("BTN"); hw.beep(1500, 80); hw.presses()
    n, stuck = 0, True
    t0 = time.time()
    while time.time() - t0 < 8:
        b = hw.button(); n += hw.presses(); stuck = stuck and b
        print(f"  button {'DOWN' if b else 'up  '}  presses {n}", flush=True)
        time.sleep(0.25)
    r.append(_res("button", n > 0 and not stuck, f"{n} presses" + ("" if n else " -> D2 and GND (diagonal legs)")))

    print("\n-- Light: 8 s, cover the sensor, then shine a light on it (LED shows DARK)")
    hw.led_text("DARK"); hw.beep(1500, 80)
    lo, hi = 2000, -1
    t0 = time.time()
    while time.time() - t0 < 8:
        lux = hw.light(); lo, hi = min(lo, lux), max(hi, lux)
        print(f"  light {lux:4d} {'#' * (lux * 30 // 1023)}", flush=True)
        time.sleep(0.25)
    r.append(_res("light sensor responds", hi - lo > 100, f"range {lo}-{hi}" + ("" if hi - lo > 100 else
                  " -> leg 1 on 3.3V, leg 2 + 10k on A0, other end of 10k on GND")))

    print("\n-- HC-SR04: 8 s, move a hand from close (~10 cm) to far (~60 cm) (LED shows HAND)")
    hw.led_text("HAND"); hw.beep(1500, 80)
    raw = Bridge_call("get_distance")
    if raw == -2:
        r.append(_res("HC-SR04", False, "Echo stuck high -> check the 1k/2k divider on D8"))
    else:
        ds = []
        t0 = time.time()
        while time.time() - t0 < 8:
            d = hw.distance()
            if d:
                ds.append(d)
            print(f"  distance {f'{d:6.1f} cm' if d else '  no echo'}", flush=True)
            time.sleep(0.25)
        ok = len(ds) > 5 and max(ds) - min(ds) > 15
        r.append(_res("HC-SR04", ok, f"{len(ds)} readings, {min(ds):.0f}-{max(ds):.0f} cm" if ds else
                      "no echo -> VCC 5V, Trig D7, Echo divider to D8"))

    print("\n-- MPU6050: keep it still for 3 s")
    hw.led_face("thinking")
    ok = hw.imu_ok()
    r.append(_res("MPU6050 answers", ok, "" if ok else "-> 3.3V, GND, SDA, SCL"))
    if ok:
        t = hw.tilt()
        r.append(_res("MPU6050 flat", t < 10, f"tilt {t:.0f} deg"))
        y1 = hw.yaw(); time.sleep(3); y2 = hw.yaw()
        r.append(_res("yaw steady", abs(y2 - y1) < 1.5, f"{y2 - y1:+.2f} deg in 3 s"))

    hw.led_face("happy"); hw.beep(2500, 120)
    PAUSE_FLAG.unlink(missing_ok=True)               # resume the main app
    return _summary("electronics", r)


def _yaw_change(speed, seconds=0.8, tone_hz=0):
    """Run the turret at `speed` (optionally with a tone playing); return how far yaw moved."""
    y0 = hw.yaw()
    if tone_hz:
        hw.beep(tone_hz, int(seconds * 1000) + 300)
    _spin(speed, seconds)
    time.sleep(0.4)
    return hw.yaw() - y0


def test_motor_sign(speed=45):
    """Step 2: positive turret speed must make yaw INCREASE, or turn_to spins forever."""
    _pause()
    print("\n=== TURRET DIRECTION vs YAW ===  (MPU6050 must be on the turntable)")
    hw.calibrate()
    dp = _yaw_change(speed)
    dn = _yaw_change(-speed)
    print(f"  speed {speed:+d}: yaw changed {dp:+.1f} deg | speed {-speed:+d}: yaw changed {dn:+.1f} deg")
    if abs(dp) < 5 and abs(dn) < 5:
        return _summary("motor sign", [_res("turret turns the MPU6050", False,
            "yaw barely moved -> turret not turning (raise speed/MIN_PWM, check M2 wires) "
            "or the MPU6050 isn't on the turntable")])
    ok = dp > 0 and dn < 0
    if not ok:
        print("  -> positive speed turns yaw the WRONG way. Fix ONE of these:\n"
              "     a) swap the two turret motor wires on the Cytron M2 terminals, or\n"
              "     b) set MOTOR_REVERSED = true in sketch.ino and deploy again.")
    return _summary("motor sign", [_res("positive speed -> yaw increases", ok, f"{dp:+.1f} / {dn:+.1f} deg")])


def test_tone_pwm(speed=45):
    """Step 3: the turret must run the same with and without a tone playing on D10."""
    _pause()
    print("\n=== MOTOR + TONE (shared timer check) ===")
    quiet = _yaw_change(speed)
    _yaw_change(-speed)                              # come back
    loud = _yaw_change(speed, tone_hz=880)
    _yaw_change(-speed)
    print(f"  turret moved {quiet:+.1f} deg without a tone, {loud:+.1f} deg with a tone")
    r = []
    if abs(quiet) < 5:
        r.append(_res("measurable", None, "turret didn't move the MPU6050; judge by eye/ear"))
        r.append(_res("smooth with tone", _ask("Did the turret run the same with the beep playing?")))
    else:
        same = abs(loud) > 0.6 * abs(quiet)
        r.append(_res("motor unaffected by tone", same, "" if same else
                      "-> tone() is upsetting the PWM timer: move the speaker to another pin"))
    print("  arm motor with a tone:")
    hw.beep(660, 1200)
    t0 = time.time()
    while time.time() - t0 < 1.0:
        hw.arm(50)
        time.sleep(0.05)
    hw.stop()
    r.append(_res("arm runs while beeping", _ask("Did the arm move while the beep played?")))
    return _summary("tone+pwm", r)


def Bridge_call(name, *a):
    from arduino.app_utils import Bridge
    return Bridge.call(name, *a)


def test_quick():
    """Automatic check, nothing moves: reads every part once."""
    _pause()
    print("\n=== QUICK CHECK (nothing moves) ===")
    r = []
    ok = hw.imu_ok()
    r.append(_res("MPU6050 answers", ok, "" if ok else "-> 3.3V, GND, SDA, SCL"))
    if ok:
        t = hw.tilt()
        r.append(_res("MPU6050 flat", t < 10, f"tilt {t:.0f} deg"))
        y1 = hw.yaw(); time.sleep(2); y2 = hw.yaw()
        r.append(_res("yaw steady", abs(y2 - y1) < 1, f"{y2 - y1:+.2f} deg in 2 s"))
    lux = hw.light()
    r.append(_res("light sensor", 30 < lux < 1000, f"{lux}/1023" + ("" if 30 < lux < 1000 else
                  " -> stuck near 0 or 1023: check the 10k divider on A0")))
    d = hw.distance()
    r.append(_res("HC-SR04", d is not None, f"{d:.1f} cm" if d else "no echo (nothing in front, or wiring)"))
    b = hw.button()
    r.append(_res("button not stuck", not b, "reads DOWN without a press -> D2 wired to GND?" if b else "up"))
    hw.led_face("happy")
    r.append(_res("LED matrix", None, "should show a happy face now"))
    cam = vision.open_camera()
    r.append(_res("webcam", cam, "" if cam else "-> plug it into a USB hub on the UNO Q"))
    if cam:
        frame, faces = vision.look()
        r.append(_res("camera frame", frame is not None, f"{len(faces)} face(s) in view"))
    up, models = llm.llm_available()
    r.append(_res("LLM (Ollama)", up, f"{llm.MODEL}" if up else "not installed/running -> keyword planner is used"))
    print("Next: test_led(), test_light_button(), test_imu(), test_motor(), test_turn(), test_camera(), test_llm()")
    return _summary("quick", r)


def test_all():
    out = {}
    for name, fn in (("quick", test_quick), ("led", test_led), ("light+button", test_light_button), ("imu", test_imu),
                     ("motor", test_motor), ("arm", test_arm), ("distance", test_distance),
                     ("speaker", test_speaker), ("motor_sign", test_motor_sign),
                     ("tone_pwm", test_tone_pwm), ("turn", test_turn), ("camera", test_camera), ("llm", test_llm)):
        try:
            out[name] = fn()
        except Exception as e:
            print(f"{name} crashed: {e}")
            out[name] = False
        hw.stop()
    print("\n======== SUMMARY ========")
    for k, v in out.items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")
    print("Call done() to resume the main app.")
    return out


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "quick"
    fn = globals().get(f"test_{name}")
    if fn is None:
        print(f"unknown test {name!r}")
    else:
        fn()
    print("\nYou're at a Python prompt. Run more tests, e.g. test_motor(), then done() and exit().")

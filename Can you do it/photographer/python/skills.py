"""The robot's skills. Each one updates STATUS, does one job, and returns a result.

Angles: yaw from the MPU6050, 0 = where the turret pointed at startup ("forward"),
+ = counter-clockwise seen from above. The turret is limited to +-LIMIT_DEG so the
webcam cable doesn't wind up.
"""
import math
import threading
import time

import hw
import melody as melody_lib
import vision

# ---- tuning (adjust on the real turret) ----
MIN_PWM = 85        # top-heavy head: doesn't move below ~60 %, even both ways from ~85-90 %
MAX_PWM = 100       # 90-100 % turns it ~45 deg/s
LIMIT_DEG = 90      # head range: -90 (one side) .. +90 (other side) = 180 deg
TURN_KP = 1.0       # turn_to: PWM per degree of error
TURN_TOL = 4        # deg: close enough
CAM_KP = 0.9        # track_face: PWM per degree the face is off-centre
CENTER_TOL = 5      # deg: face counts as centred
SCAN_STEP = 30      # deg between scan stops
SCAN_RANGE = 90     # scan from -SCAN_RANGE to +SCAN_RANGE
SAME_PERSON_DEG = 15  # faces closer than this (in turret angle) during a scan = same person
DARK = 150          # light() below this = too dark for a photo
HEAD_POWER = 100    # scan: head motor power (%), it's top heavy
HEAD_RIGHT_S = 1.0  # scan: centre -> right push
HEAD_LEFT_S = 6.5   # scan: right -> left, a long steady drive (the left side is stiff)
SCAN_LOOK_S = 2.5   # scan: how long to stay and look at each spot (stops early once it sees a face twice)
HEAD_CENTER_S = 0.2 # scan: left -> centre (the right direction moves easily, so short)
HEAD_SETTLE_S = 0.4 # scan: wait after a move before looking (less blur)
ARM_SPEED = 60      # wave: arm motor power (%)
WAVE_HALF_S = 0.35  # wave: seconds from the L to one side
WAVE_LEFT_X = 2.0   # wave: the arm moves slower going left, so left swings get this many times longer
WAVE_PAUSE_S = 0.15 # wave: motor off this long before each change of direction
FRAME_NEAR_CM = 40  # check_framing: closer than this -> "step back"
FRAME_FAR_CM = 200  # check_framing: farther than this -> "come closer"

STATUS = {"state": "starting", "step": "-", "command": "-", "people_seen": 0,
          "last_photo": None, "last_yaw": 0.0, "last_distance": None}
_status_lock = threading.Lock()
ABORT = threading.Event()        # set by "/stop" over MQTT or the button (outside a shutter wait)
_publish = print                 # main.py replaces this with an MQTT publish


class Aborted(Exception):
    pass


def set_publisher(fn):
    global _publish
    _publish = fn


def set_status(**kw):
    with _status_lock:
        STATUS.update(kw)


def status_text():
    with _status_lock:
        s = dict(STATUS)
    dist = "-" if s["last_distance"] is None else f"{s['last_distance']:.0f} cm"
    return (f"{s['state']} | step: {s['step']} | command: {s['command']} | "
            f"people seen: {s['people_seen']} | yaw: {s['last_yaw']:.0f} deg | "
            f"distance: {dist} | last photo: {s['last_photo'] or '-'}")


def _check_abort():
    if ABORT.is_set():
        hw.stop()
        raise Aborted("stopped")


def _yaw():
    y = hw.yaw()
    set_status(last_yaw=y)
    return y


def _drive(err_deg, kp, tol):
    """One control step toward an error (deg, + = turn counter-clockwise).
    Dead zone inside tol, minimum PWM so the motor actually moves, and the cable limit."""
    if abs(err_deg) < tol:
        hw.stop()
        return True
    u = kp * err_deg
    y = _yaw()
    if (y >= LIMIT_DEG and u > 0) or (y <= -LIMIT_DEG and u < 0):
        hw.stop()                # would twist the cable further
        return True
    hw.motor(math.copysign(max(MIN_PWM, min(MAX_PWM, abs(u))), u))
    return False


# =================================================================== skills
def led_text(text="Hi"):
    set_status(step=f"led_text({text!r})")
    hw.led_text(text)
    return f"showed {text!r}"


def led_face(name="happy"):
    set_status(step=f"led_face({name})")
    hw.led_face(name)
    return f"face {name}"


def turn_to(angle=0, timeout=6.0):
    """P controller on yaw. Returns the final yaw."""
    target = max(-LIMIT_DEG, min(LIMIT_DEG, float(angle)))
    set_status(step=f"turn_to({target:.0f})")
    t0 = time.time()
    try:
        while time.time() - t0 < timeout:
            _check_abort()
            if _drive(target - _yaw(), TURN_KP, TURN_TOL):
                break
            time.sleep(0.02)
    finally:
        hw.stop()
    time.sleep(0.2)
    return round(_yaw(), 1)


def _head(power, seconds):
    """Drive the head for a set time (resent every 50 ms for the sketch watchdog)."""
    t_end = time.time() + seconds
    try:
        while time.time() < t_end:
            _check_abort()
            hw.motor(power)
            time.sleep(0.05)
    finally:
        hw.stop()
    time.sleep(HEAD_SETTLE_S)


def _look_here(where):
    """Look a few times from the current head position; return the biggest face size and count."""
    set_status(step=f"scan: looking {where}")
    best, count, hits = 0, 0, 0
    t_end = time.time() + SCAN_LOOK_S
    while time.time() < t_end:
        _check_abort()
        frame, faces = vision.look()
        count = max(count, len(faces))
        if faces:
            best = max(best, faces[0]["size"])
            hits += 1
            if hits >= 2:                        # seen twice: a real face, move on
                break
        time.sleep(0.1)
    return best, count


def scan():
    """Time-based sweep (the gyro isn't reliable while the motor runs):
    look at the centre, push right, look, drive left, look, then turn to where the
    biggest face was. The head must start at the centre."""
    set_status(step="scan")
    hw.led_face("searching")
    seen = {}
    seen["centre"] = _look_here("centre")
    _head(HEAD_POWER, HEAD_RIGHT_S)                  # centre -> right
    seen["right"] = _look_here("right")
    _head(-HEAD_POWER, HEAD_LEFT_S)                  # right -> left (needs a long steady drive)
    seen["left"] = _look_here("left")
    # Views overlap, so the same person can show up twice: count the most seen at once.
    people = max(c for _, c in seen.values())
    set_status(people_seen=people, step="scan done")
    found = {k: v for k, v in seen.items() if v[1] > 0}
    if found:
        where = max(found, key=lambda k: found[k][0])
    else:
        where = "centre"
    if where in ("centre", "right"):
        _head(HEAD_POWER, HEAD_CENTER_S)             # left -> centre
    if where == "right":
        _head(HEAD_POWER, HEAD_RIGHT_S)              # centre -> right
    hw.led_face("happy" if people else "sad")
    return {"people": people, "facing": where,
            "seen": {k: v[1] for k, v in seen.items()}}


def track_face(seconds=3):
    """Visual servoing: turn so the biggest face is centred. Returns True if centred on a face."""
    set_status(step=f"track_face({seconds}s)")
    t_end = time.time() + float(seconds)
    centred, last_seen = False, time.time()
    try:
        while time.time() < t_end:
            _check_abort()
            frame, faces = vision.look()
            if faces:
                last_seen = time.time()
                centred = _drive(faces[0]["angle"], CAM_KP, CENTER_TOL)
            else:
                hw.stop()
                centred = False
                if time.time() - last_seen > 1.5:
                    set_status(step="track_face: lost the face")
    finally:
        hw.stop()
    return centred


def wait_smile(timeout=15):
    """Keep tracking until the face smiles (2 of the last 3 frames) or the button is pressed
    (manual shutter). Returns 'smile', 'button' or 'timeout'."""
    set_status(step=f"wait_smile({timeout}s)")
    hw.led_face("camera")
    hw.presses()                                 # forget old presses
    recent = []
    t_end = time.time() + float(timeout)
    try:
        while time.time() < t_end:
            if ABORT.is_set():
                raise Aborted("stopped")
            if hw.presses() > 0:
                return "shutter button pressed"
            frame, faces = vision.look()
            if faces:
                _drive(faces[0]["angle"], CAM_KP, CENTER_TOL)
                recent = (recent + [faces[0]["smiling"]])[-3:]
                if sum(recent) >= 2:
                    hw.stop()
                    hw.beep(1320, 120)                   # happy chirp
                    return "smile detected"
            else:
                hw.stop()
                recent = []
    finally:
        hw.stop()
    return "no smile before the timeout"


def snap():
    """3-2-1 countdown on the LED, take the photo, smiley. Warns if it's too dark."""
    set_status(step="snap")
    hw.stop()
    lux = hw.light()
    for n in ("3", "2", "1"):
        _check_abort()
        hw.led_text(n)
        hw.beep(880, 120)
        time.sleep(0.6)
    hw.beep(1800, 60)                            # shutter "click"
    frame, faces = vision.look()
    if frame is None:
        hw.led_face("sad")
        raise RuntimeError("no camera frame")
    name = vision.save_photo(frame, faces)
    set_status(last_photo=name)
    hw.led_face("happy")
    d = _distance()
    msg = (f"photo taken from {d:.0f} cm, light {lux}/1023: {name}" if d
           else f"photo taken, light {lux}/1023: {name}")
    if lux < DARK:
        msg += " (warning: too dark)"
    return msg


def report(what="yaw"):
    what = str(what).lower()
    set_status(step=f"report({what})")
    if what in ("yaw", "angle", "heading"):
        return f"yaw = {_yaw():.0f} deg"
    if what in ("light", "brightness"):
        lux = hw.light()
        return f"light = {lux}/1023" + (" (too dark)" if lux < DARK else "")
    if what in ("distance", "far", "range"):
        d = _distance()
        return f"distance = {d:.0f} cm" if d else "distance: nothing in range"
    if what in ("people", "count", "persons"):
        return f"I saw {STATUS['people_seen']} " + ("person" if STATUS["people_seen"] == 1 else "people")
    if what in ("photo", "picture"):
        return f"last photo: {STATUS['last_photo'] or 'none yet'}"
    return status_text()


def _distance():
    d = hw.distance()
    if d is not None:
        set_status(last_distance=d)
    return d


def beep(freq=1000, ms=150):
    freq, ms = int(max(100, min(5000, float(freq)))), int(max(20, min(2000, float(ms))))
    set_status(step=f"beep({freq} Hz, {ms} ms)")
    hw.beep(freq, ms)
    time.sleep(ms / 1000)
    return None


def wave(times=3):
    """Wave `times` times, centred on the arm's rest position (the L), with a chirp.
    One wave = L -> right -> back through L -> left -> back to L. The swing from the L
    to one side takes WAVE_HALF_S; crossing from one side to the other takes twice that."""
    times = int(max(1, min(10, float(times))))
    set_status(step=f"wave({times})")
    hw.beep(1200, 80)
    # (direction, length in half swings): + = right, - = left
    swings = [(1, 1)]
    for i in range(times):
        swings.append((-1, 2))
        if i < times - 1:
            swings.append((1, 2))
    swings.append((1, 1))
    try:
        for direction, halves in swings:
            hw.stop()                            # let the arm settle before reversing
            time.sleep(WAVE_PAUSE_S)
            t_end = time.time() + WAVE_HALF_S * halves * (WAVE_LEFT_X if direction < 0 else 1)
            while time.time() < t_end:
                _check_abort()
                hw.arm(direction * ARM_SPEED)    # resent every 50 ms (sketch watchdog)
                time.sleep(0.05)
    finally:
        hw.stop()
    return None


def wait_for_person(max_cm=100, timeout=30):
    """Wait until something is closer than max_cm in front of the HC-SR04."""
    max_cm, timeout = float(max_cm), float(timeout)
    set_status(step=f"wait_for_person(< {max_cm:.0f} cm)")
    hw.led_face("searching")
    t_end = time.time() + timeout
    while time.time() < t_end:
        _check_abort()
        d = _distance()
        if d is not None and d <= max_cm:
            hw.beep(1500, 100)
            hw.led_face("happy")
            return f"person at {d:.0f} cm"
        time.sleep(0.2)
    hw.led_face("sad")
    raise RuntimeError(f"nobody came within {max_cm:.0f} cm in {timeout:.0f} s")


def check_framing():
    """Too close -> 'step back', too far -> 'come closer' (LED + beep)."""
    set_status(step="check_framing")
    d = _distance()
    if d is None:
        return "framing: no distance reading"
    if d < FRAME_NEAR_CM:
        hw.beep(400, 200)
        hw.led_text("BACK")
        return f"too close ({d:.0f} cm): step back"
    if d > FRAME_FAR_CM:
        hw.beep(400, 200)
        hw.led_text("CLOSER")
        return f"too far ({d:.0f} cm): come closer"
    hw.led_face("camera")
    return f"framing ok ({d:.0f} cm)"


MELODY_BPM = 120    # default tempo (beats per minute)


def melody(song="", notes="", tempo=MELODY_BPM):
    """Play a melody. song: a built-in tune (twinkle, ode, mary, birthday, jingle, scale,
    robot). notes: your own, e.g. "C4 E4 G4 C5:2". Neither (or song "new"/"random"):
    make one up. Returns what was played (made-up tunes include their notes)."""
    tempo = max(40.0, min(240.0, float(tempo or MELODY_BPM)))
    key = melody_lib.find_song(song) if song else ""
    if notes and melody_lib.parse(notes):
        title, seq, made = "your melody", str(notes), False
    elif key:
        title, seq = melody_lib.SONGS[key]
        made = False
    else:
        title, seq, made = "a melody I made up", melody_lib.compose(), True
    set_status(step=f"melody: {title}")
    hw.led_text("MUS")
    beat_s = 60.0 / tempo
    try:
        for hz, beats in melody_lib.parse(seq):
            _check_abort()
            ms = int(beats * beat_s * 1000)
            if hz:
                hw.beep(int(hz), int(ms * 0.9))                  # small gap between notes
                hw.beep(int(hz / 2), int(ms * 0.9), speaker=2)   # octave below on speaker 2
            time.sleep(ms / 1000)
    finally:
        hw.beep(0, 0)
        hw.beep(0, 0, speaker=2)
    hw.led_face("happy")
    return f"played {title}" + (f": {seq}" if made else "")


def reply(message="I am done"):
    set_status(step="reply")
    _publish(str(message))
    return None                                  # already sent


def wait(seconds=1):
    set_status(step=f"wait({seconds})")
    t_end = time.time() + min(float(seconds), 30)
    while time.time() < t_end:
        _check_abort()
        time.sleep(0.05)
    return None


def stop():
    set_status(step="stop")
    hw.stop()
    return "stopped"


SKILLS = {
    "led_text": led_text, "led_face": led_face, "turn_to": turn_to, "scan": scan,
    "track_face": track_face, "wait_smile": wait_smile, "snap": snap, "report": report,
    "reply": reply, "wait": wait, "stop": stop,
    "wave": wave, "beep": beep, "wait_for_person": wait_for_person, "check_framing": check_framing,
    "melody": melody,
}

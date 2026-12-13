"""Sentence -> JSON plan of skills.

Uses a small LLM served by Ollama on the UNO Q's Linux side (outside the app container,
reached at HOST_IP:11434). If Ollama isn't reachable or the reply isn't a valid plan
after one retry, a simple keyword planner takes over, so the demo still works.
Every call returns info (model, seconds, retries, source) for the model comparison.
"""
import json
import os
import re
import time

import requests

MODEL = os.environ.get("LLM_MODEL", "qwen2.5:0.5b")
TIMEOUT = 90


def _gateway():
    """The container's default gateway = the board itself, whatever Wi-Fi it's on."""
    try:
        with open("/proc/net/route") as f:
            for line in f.readlines()[1:]:
                p = line.split()
                if p[1] == "00000000":
                    return ".".join(str(int(p[2][i:i + 2], 16)) for i in (6, 4, 2, 0))
    except Exception:
        pass
    return None


def _find_host():
    """HOST_IP is fixed when the app starts, so it goes stale if the board changes Wi-Fi.
    Try it first, then the gateway, and keep whichever answers."""
    candidates = [os.environ.get("OLLAMA_HOST_IP"), os.environ.get("HOST_IP"), _gateway(), "127.0.0.1"]
    for h in [c for c in candidates if c]:
        try:
            requests.get(f"http://{h}:11434/api/version", timeout=2)
            return h
        except Exception:
            continue
    return candidates[1] or "127.0.0.1"


HOST = _find_host()
URL = f"http://{HOST}:11434/api/chat"

SYSTEM = """You control a robot photographer: a webcam on a turret that turns left and right.
Turn the user's command into a plan. Reply ONLY with JSON:
{"plan": [{"skill": NAME, "args": {...}}, ...]}
Skills (use only these):
- led_text(text): show short text on the LED matrix
- led_face(name): name is happy, sad, thinking, camera, sleepy or done
- turn_to(angle): turn the turret to an angle in degrees, -150 to 150 (0 = forward, + = left)
- scan(): turn around looking for people and count them
- track_face(seconds): keep the closest face in the centre
- wait_smile(timeout): wait until the person smiles, in seconds
- snap(): count down 3-2-1 and take a photo
- report(what): what is yaw, distance, light, people or photo
- wave(times): wave the arm
- beep(freq, ms): play a beep
- wait_for_person(max_cm, timeout): wait until someone is closer than max_cm
- check_framing(): tell the person to step back or come closer
- reply(message): send a message to the user
- wait(seconds)
- stop()
Use report when the user asks for information. End with reply only if the user asks to be told something that is not a report.
Examples:
"write Hi on the LED matrix and then tell me it is done" ->
{"plan":[{"skill":"led_text","args":{"text":"Hi"}},{"skill":"reply","args":{"message":"I am done"}}]}
"turn to 90 degrees and tell me your yaw" ->
{"plan":[{"skill":"turn_to","args":{"angle":90}},{"skill":"report","args":{"what":"yaw"}}]}
"how bright is it?" ->
{"plan":[{"skill":"report","args":{"what":"light"}}]}
"show Hello on the display, then say you are finished" ->
{"plan":[{"skill":"led_text","args":{"text":"Hello"}},{"skill":"reply","args":{"message":"I am finished"}}]}
"look around and tell me how many people are here" ->
{"plan":[{"skill":"scan","args":{}},{"skill":"report","args":{"what":"people"}}]}
"when a person comes close, wave twice, take a picture once they smile and say how far they were" ->
{"plan":[{"skill":"wait_for_person","args":{"max_cm":100,"timeout":60}},{"skill":"wave","args":{"times":2}},{"skill":"track_face","args":{"seconds":3}},{"skill":"check_framing","args":{}},{"skill":"wait_smile","args":{"timeout":20}},{"skill":"snap","args":{}},{"skill":"report","args":{"what":"distance"}}]}
"find someone, wait until they smile, take their photo and tell me how many people you saw" ->
{"plan":[{"skill":"scan","args":{}},{"skill":"track_face","args":{"seconds":3}},{"skill":"wait_smile","args":{"timeout":15}},{"skill":"snap","args":{}},{"skill":"report","args":{"what":"people"}}]}"""

ARGS = {  # allowed args and their types
    "led_text": {"text": str}, "led_face": {"name": str}, "turn_to": {"angle": float},
    "scan": {}, "track_face": {"seconds": float}, "wait_smile": {"timeout": float},
    "snap": {}, "report": {"what": str}, "reply": {"message": str},
    "wait": {"seconds": float}, "stop": {},
    "wave": {"times": float}, "beep": {"freq": float, "ms": float},
    "wait_for_person": {"max_cm": float, "timeout": float}, "check_framing": {},
}


def validate(plan):
    """Keep only known skills with usable args; clamp numbers. Raises ValueError if empty."""
    if isinstance(plan, dict):
        plan = plan.get("plan", [plan])
    if not isinstance(plan, list):
        raise ValueError("plan is not a list")
    out = []
    for step in plan:
        if not isinstance(step, dict):
            continue
        name = str(step.get("skill", "")).strip()
        if name not in ARGS:
            continue
        raw = step.get("args") or {}
        if not isinstance(raw, dict):
            raw = {}
        args = {}
        for k, typ in ARGS[name].items():
            if k in raw:
                try:
                    args[k] = typ(raw[k])
                except (TypeError, ValueError):
                    pass
        if "angle" in args:
            args["angle"] = max(-150.0, min(150.0, args["angle"]))
        for k in ("seconds", "timeout"):
            if k in args:
                args[k] = max(0.0, min(60.0, args[k]))
        if "max_cm" in args:
            args["max_cm"] = max(10.0, min(400.0, args["max_cm"]))
        if "times" in args:
            args["times"] = max(1.0, min(10.0, args["times"]))
        out.append({"skill": name, "args": args})
    if not out:
        raise ValueError("no usable steps")
    return out


def ask_llm(command):
    r = requests.post(URL, json={
        "model": MODEL, "format": "json", "stream": False,
        "options": {"temperature": 0},
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": command}]}, timeout=TIMEOUT)
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def llm_available():
    try:
        r = requests.get(f"http://{HOST}:11434/api/tags", timeout=3)
        names = [m["name"] for m in r.json().get("models", [])]
        return MODEL in names or any(n.startswith(MODEL) for n in names), names
    except Exception as e:
        return False, str(e)


PHOTO_WORDS = ("smile", "photo", "picture", "pic", "snap", "track", "follow", "centre", "center")


def repair(command, steps):
    """Fix the mistakes small models make most often. Returns (steps, list of fixes).
    The fixes are logged: how often each model needs them is data for the comparison."""
    c = command.lower()
    fixes = []
    wanted = fallback_plan(command)
    # 1. The sentence clearly asks for LED text, a wave or waiting for a person, but the
    #    plan left it out -> add it where the keyword planner would have put it.
    have = {s["skill"] for s in steps}
    for i, w in enumerate(wanted):
        if w["skill"] in ("led_text", "wave", "wait_for_person") and w["skill"] not in have:
            steps = steps[:i] + [w] + steps[i:]
            have.add(w["skill"])
            fixes.append(f"added {w['skill']}")
    # 2. Smile / photo / tracking steps the sentence never asked for -> drop them.
    if not any(w in c for w in PHOTO_WORDS):
        kept = [s for s in steps if s["skill"] not in ("track_face", "wait_smile", "snap")]
        if len(kept) != len(steps):
            fixes.append("removed photo steps")
            steps = kept
    # 3. scan / wait_for_person only when the sentence asks for them (small models
    #    add them to any question about people or distance).
    wanted_skills = {w["skill"] for w in wanted}
    for sk in ("scan", "wait_for_person"):
        if sk not in wanted_skills and any(s["skill"] == sk for s in steps):
            steps = [s for s in steps if s["skill"] != sk]
            fixes.append(f"removed {sk}")
    # 4. Waiting for a smile needs the face centred first.
    names = [s["skill"] for s in steps]
    if "wait_smile" in names and "track_face" not in names:
        i = names.index("wait_smile")
        steps = steps[:i] + [{"skill": "track_face", "args": {"seconds": 3.0}}] + steps[i:]
        fixes.append("added track_face")
    return (steps or wanted), fixes


def warmup():
    """Load the model into RAM so the first real command isn't slow."""
    try:
        requests.post(URL, json={"model": MODEL, "stream": False, "messages": [
            {"role": "user", "content": "hi"}], "options": {"num_predict": 1}}, timeout=TIMEOUT)
        return True
    except Exception:
        return False


def plan(command):
    """Returns (steps, info)."""
    info = {"model": MODEL, "source": "llm", "retries": 0, "seconds": 0.0, "error": None, "fixes": []}
    t0 = time.time()
    for attempt in range(2):
        try:
            raw = validate(ask_llm(command))
            info["raw_plan"] = raw
            steps, info["fixes"] = repair(command, raw)
            info["seconds"] = round(time.time() - t0, 2)
            return steps, info
        except requests.exceptions.ConnectionError as e:
            info["error"] = f"LLM unreachable: {e.__class__.__name__}"
            global HOST, URL
            new = _find_host()               # the board may have changed Wi-Fi
            if attempt == 0 and new != HOST:
                HOST, URL = new, f"http://{new}:11434/api/chat"
                continue
            break
        except Exception as e:
            info["error"] = f"{e.__class__.__name__}: {e}"
            info["retries"] = attempt + 1
    info["source"] = "fallback"
    info["seconds"] = round(time.time() - t0, 2)
    return fallback_plan(command), info


# ------------------------------------------------------------------ fallback
def fallback_plan(command):
    """Keyword planner: finds each known request in the sentence and keeps their order."""
    c = command.lower()
    found = []  # (position in sentence, step)

    m = re.search(r"\b(?:write|show|display|type|put|say)\s+['\"]?(.+?)['\"]?\s+on\s+(?:the\s+|your\s+)?(?:led|matrix|display|screen)", c)
    if m:
        orig = command[m.start(1):m.end(1)]
        found.append((m.start(), {"skill": "led_text", "args": {"text": orig.strip(" '\"")}}))
    m = re.search(r"\b(walks? up|comes? (?:close|near|up)|approach|someone (?:comes|arrives)|person (?:comes|arrives))", c)
    if m:
        found.append((m.start(), {"skill": "wait_for_person", "args": {"max_cm": 100.0, "timeout": 60.0}}))
    m = re.search(r"\bwave", c)
    if m:
        n = re.search(r"wave\w*\s+(?:at \w+\s+)?(\d+|once|twice|three)", c)
        times = {"once": 1, "twice": 2, "three": 3}.get(n.group(1)) if n else None
        if n and times is None:
            times = int(n.group(1))
        found.append((m.start(), {"skill": "wave", "args": {"times": float(times or 3)}}))
    m = re.search(r"\bbeep", c)
    if m:
        hz = re.search(r"(\d+)\s*(?:hz|hertz)", c)
        found.append((m.start(), {"skill": "beep", "args": {"freq": float(hz.group(1)) if hz else 1000.0, "ms": 300.0}}))
    m = re.search(r"\b(framing|frame|step back|come closer)", c)
    if m:
        found.append((m.start(), {"skill": "check_framing", "args": {}}))
    m = re.search(r"\bturn\s+(?:to\s+)?(-?\d+)", c)
    if m:
        found.append((m.start(), {"skill": "turn_to", "args": {"angle": float(m.group(1))}}))
    m = re.search(r"\b(find|look for|search|scan|how many)", c)
    if m:
        found.append((m.start(), {"skill": "scan", "args": {}}))
    m = re.search(r"\bsmile", c)
    if m:
        found.append((m.start(), {"skill": "track_face", "args": {"seconds": 3}}))
        found.append((m.start() + 0.5, {"skill": "wait_smile", "args": {"timeout": 15}}))
    m = re.search(r"\b(photo|picture|snap|pic)\b", c)
    if m:
        found.append((m.start(), {"skill": "snap", "args": {}}))
    for word, what in (("how far", "distance"), ("distance", "distance"), ("yaw", "yaw"), ("angle", "yaw"), ("heading", "yaw"),
                       ("bright", "light"), ("light level", "light"), ("dark", "light"),
                       ("how many", "people"), ("people", "people")):
        i = c.find(word)
        if i >= 0 and not any(s["skill"] == "report" and s["args"]["what"] == what for _, s in found):
            found.append((i + 1000, {"skill": "report", "args": {"what": what}}))  # reports go last
    m = re.search(r"\b(?:tell me|say)\b[^.,;]*?\b(done|finished)", c)
    if m:
        found.append((m.start() + 2000, {"skill": "reply", "args": {"message": "I am done"}}))
    if re.search(r"\bstop\b", c) and not found:
        found.append((0, {"skill": "stop", "args": {}}))
    if not found:
        return [{"skill": "reply", "args": {"message": f"Sorry, I don't know how to: {command}"}}]
    found.sort(key=lambda t: t[0])
    return [s for _, s in found]

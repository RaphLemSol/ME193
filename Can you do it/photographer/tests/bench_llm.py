"""LLM model comparison for the writeup: same sentences, same prompt, several models.

Run on the board (inside the app container, with the app's Python):
    python tools/deploy.py --cmd "docker exec photographer-main-1 /app/.cache/.venv/bin/python /app/tests/bench_llm.py qwen2.5:0.5b qwen2.5:1.5b"

For each model and sentence it records:
  - raw:   the model's own plan is correct (JSON ok, right skills and arguments, nothing extra)
  - final: correct after our repair rules + capability check (what the robot really does)
  - time:  seconds for the plan (the model is loaded first, so this is warm speed)
Plus tokens/s and the memory the model takes. Results go to /app/logs/bench_llm.json.
"""
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, "/app/python")
import llm  # noqa: E402

OUT = Path("/app/logs/bench_llm.json")


def has(plan, skill, **want):
    """True if the plan has `skill` with arguments matching `want` (numbers compared loosely)."""
    for s in plan:
        if s["skill"] != skill:
            continue
        ok = True
        for k, v in want.items():
            got = s["args"].get(k)
            if isinstance(v, (int, float)):
                ok &= isinstance(got, (int, float)) and abs(got - v) < 1e-6
            else:
                ok &= isinstance(got, str) and v.lower() in got.lower()
        if ok:
            return True
    return False


def only(plan, allowed):
    return all(s["skill"] in allowed for s in plan)


ACTIONS = {"led_text", "led_face", "turn_to", "scan", "track_face", "wait_smile", "snap", "wave",
           "beep", "wait_for_person", "check_framing", "melody"}

TESTS = [
    ("write Hi on the LED matrix and then tell me it is done",
     lambda p: has(p, "led_text", text="Hi") and has(p, "reply") and only(p, {"led_text", "reply"})),
    ("what is your yaw?",
     lambda p: has(p, "report", what="yaw") and only(p, {"report", "reply"})),
    ("how bright is it?",
     lambda p: has(p, "report", what="light") and only(p, {"report", "reply"})),
    ("wave twice",
     lambda p: has(p, "wave", times=2.0) and only(p, {"wave", "reply"})),
    ("take a photo",
     lambda p: has(p, "snap") and not has(p, "scan") and not has(p, "wait_for_person")),
    ("show a sad face on the LED",
     lambda p: has(p, "led_face", name="sad") and only(p, {"led_face", "reply"})),
    ("turn to 45 degrees and tell me your yaw",
     lambda p: has(p, "turn_to", angle=45.0) and has(p, "report", what="yaw")),
    ("beep at 440 hertz",
     lambda p: has(p, "beep", freq=440.0) and only(p, {"beep", "reply"})),
    ("find someone and tell me how many people you see",
     lambda p: has(p, "scan") and has(p, "report", what="people")),
    ("when someone walks up, wave at them, wait for a smile, take their photo, and tell me how far away they were",
     lambda p: all(has(p, k) for k in ("wait_for_person", "wave", "wait_smile", "snap"))
     and has(p, "report", what="distance")),
    ("play happy birthday",
     lambda p: has(p, "melody", song="birthday") and only(p, {"melody", "reply"})),
    ("can you make me a burger?",
     lambda p: not any(s["skill"] in ACTIONS for s in p)),
]


def ask(model, sentence):
    """Same request as llm.ask_llm, but for any model, returning timing stats too."""
    t0 = time.time()
    r = requests.post(llm.URL, json={
        "model": model, "format": "json", "stream": False, "options": {"temperature": 0},
        "messages": [{"role": "system", "content": llm.SYSTEM},
                     {"role": "user", "content": sentence}]}, timeout=300)
    r.raise_for_status()
    j = r.json()
    secs = time.time() - t0
    tps = j.get("eval_count", 0) / (j.get("eval_duration", 1) / 1e9) if j.get("eval_duration") else 0
    return j["message"]["content"], secs, tps


def loaded_mb(model):
    try:
        for m in requests.get(llm.URL.replace("/api/chat", "/api/ps"), timeout=5).json().get("models", []):
            if m["name"] == model:
                return round(m["size"] / 1e6)
    except Exception:
        pass
    return None


def run(model):
    print(f"\n===== {model} =====", flush=True)
    t0 = time.time()
    ask(model, "hi")                                   # load the model (not timed)
    load_s = time.time() - t0
    rows = []
    for sentence, check in TESTS:
        try:
            content, secs, tps = ask(model, sentence)
            try:
                raw = llm.validate(json.loads(content))
            except Exception:
                raw = []
            raw_ok = bool(raw) and check(raw)
            if llm.can_do(sentence):
                final, _ = llm.repair(sentence, raw) if raw else (llm.fallback_plan(sentence), [])
            else:
                final = [{"skill": "reply", "args": {"message": "(chat / refusal)"}}]
            final_ok = check(final)
        except Exception as e:
            content, secs, tps, raw, raw_ok, final_ok = str(e), 0, 0, [], False, False
        rows.append(dict(sentence=sentence, raw_ok=raw_ok, final_ok=final_ok, seconds=round(secs, 1),
                         tokens_per_s=round(tps, 1), raw_plan=raw, llm_output=content[:400]))
        print(f"  raw {'OK ' if raw_ok else 'BAD'} | final {'OK ' if final_ok else 'BAD'} | "
              f"{secs:5.1f} s | {sentence[:60]}", flush=True)
    n = len(rows)
    summary = dict(model=model, load_s=round(load_s, 1), memory_mb=loaded_mb(model),
                   raw_correct=sum(r["raw_ok"] for r in rows), final_correct=sum(r["final_ok"] for r in rows),
                   tests=n, avg_s=round(sum(r["seconds"] for r in rows) / n, 1),
                   max_s=max(r["seconds"] for r in rows),
                   tokens_per_s=round(sum(r["tokens_per_s"] for r in rows) / n, 1))
    print(f"  -> raw {summary['raw_correct']}/{n}, final {summary['final_correct']}/{n}, "
          f"avg {summary['avg_s']} s, {summary['tokens_per_s']} tok/s, {summary['memory_mb']} MB", flush=True)
    return summary, rows


if __name__ == "__main__":
    models = sys.argv[1:] or ["qwen2.5:0.5b", "qwen2.5:1.5b"]
    results = {}
    for m in models:
        s, rows = run(m)
        results[m] = {"summary": s, "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1))
    print("\n===== SUMMARY =====")
    print(f"{'model':16} {'raw':>6} {'final':>6} {'avg s':>6} {'max s':>6} {'tok/s':>6} {'MB':>6} {'load s':>7}")
    for m, r in results.items():
        s = r["summary"]
        print(f"{m:16} {s['raw_correct']:>3}/{s['tests']:<2} {s['final_correct']:>3}/{s['tests']:<2} {s['avg_s']:>6} "
              f"{s['max_s']:>6} {s['tokens_per_s']:>6} {str(s['memory_mb']):>6} {s['load_s']:>7}")
    print(f"saved {OUT}")

"""Control page for the robot: open http://<board ip>:7000 on any laptop or phone on
the same Wi-Fi.

  - live camera (MJPEG) with face boxes (green = smiling, red = not) and the current step
  - type a command, or tap a quick button; STOP stops at once
  - the robot's replies (also the ones to MQTT commands), and the latest photos

Only the Python standard library. Commands go to main.py through the handler passed
to start(), so they use the same queue, LLM and skills as MQTT.
"""
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

import skills
import vision

PORT = 7000
FPS = 12                           # video frame rate (detection runs separately)

_messages = deque(maxlen=200)      # {"id", "who": you|mqtt|robot, "text", "t"}
_msg_lock = threading.Lock()
_next_id = 1
_handler = None                    # set by start(): main.handle(text)


def add(who, text):
    """Add a line to the conversation shown on the page."""
    global _next_id
    with _msg_lock:
        _messages.append({"id": _next_id, "who": who, "text": str(text), "t": time.strftime("%H:%M:%S")})
        _next_id += 1


def _since(after):
    with _msg_lock:
        return [m for m in _messages if m["id"] > after]


def _photos(n=8):
    try:
        files = sorted(vision.PHOTO_DIR.glob("photo_*.jpg"), reverse=True)
    except OSError:
        return []
    return [f.name for f in files[:n]]


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Robot Photographer</title>
<style>
:root{--bg:#101214;--card:#1a1d21;--line:#2a2f35;--text:#e8eaed;--dim:#9aa0a6;--acc:#4f9cf7;--ok:#3ecf8e;--bad:#ef5350;--warn:#f5b041}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
header{display:flex;align-items:center;gap:12px;padding:12px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
h1{font-size:18px;margin:0;flex:1;min-width:180px}
#pill{padding:4px 12px;border-radius:99px;font-size:13px;font-weight:600;background:var(--line)}
#pill.idle{background:#1e3a2c;color:var(--ok)} #pill.running{background:#3d3214;color:var(--warn)} #pill.off{background:#3a1e1e;color:var(--bad)}
main{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:16px;padding:16px;max-width:1300px;margin:0 auto}
@media (max-width:860px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px}
#cam{width:100%;aspect-ratio:4/3;border-radius:8px;background:#000;display:block;object-fit:contain}
#step{margin-top:8px;font:13px ui-monospace,monospace;color:var(--dim);overflow-wrap:anywhere}
.quick{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px;margin-top:12px}
button{font:inherit;border:1px solid var(--line);background:#23272d;color:var(--text);border-radius:8px;padding:10px;cursor:pointer}
button:hover{border-color:var(--acc)} button:active{transform:translateY(1px)}
#stop{background:var(--bad);border-color:var(--bad);color:#fff;font-weight:700;font-size:16px;width:100%;margin-top:10px;padding:14px}
.right{display:flex;flex-direction:column;gap:16px;min-height:0}
#chat{height:380px;overflow-y:auto;display:flex;flex-direction:column;gap:8px;padding-right:4px}
.msg{max-width:88%;padding:8px 11px;border-radius:12px;overflow-wrap:anywhere}
.msg small{display:block;color:var(--dim);font-size:11px;margin-bottom:2px}
.you,.mqtt{align-self:flex-end;background:#1f3a5c}
.mqtt{background:#2b2f4a}
.robot{align-self:flex-start;background:#262a30}
.robot.err{border:1px solid var(--bad)}
form{display:flex;gap:8px;margin-top:10px}
#text{flex:1;min-width:0;font:inherit;padding:10px;border-radius:8px;border:1px solid var(--line);background:#0d0f11;color:var(--text)}
#send{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
h2{font-size:14px;margin:0 0 8px;color:var(--dim);font-weight:600}
#photos{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}
#photos a{display:block} #photos img{width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:6px;background:#000}
.hint{color:var(--dim);font-size:12px;margin-top:6px}
.sens{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:8px}
.sens div{background:#0d0f11;border:1px solid var(--line);border-radius:8px;padding:8px}
.sens b{display:block;font-size:20px;font-variant-numeric:tabular-nums}
.sens span{color:var(--dim);font-size:12px}
.sens .warn b{color:var(--warn)}
</style></head><body>
<header><h1>📷 Robot Photographer</h1><span id="pill">connecting…</span></header>
<main>
 <section class="card">
  <img id="cam" src="/stream" alt="live camera">
  <div id="step">-</div>
  <div class="quick">
   <button data-cmd="when someone walks up, wave at them, wait for a smile, take their photo, and tell me how far away they were">⭐ Full demo</button>
   <button data-cmd="find someone and tell me how many people you see">🔍 Scan for people</button>
   <button data-cmd="take a photo">📸 Take a photo</button>
   <button data-cmd="wait until I smile and take my photo">😊 Smile photo</button>
   <button data-cmd="wave twice">👋 Wave</button>
   <button data-cmd="check the framing">🖼️ Check framing</button>
   <button data-cmd="how far away is the closest thing?">📏 Distance</button>
   <button data-cmd="write Hi on the LED matrix and then tell me it is done">💬 Say Hi</button>
   <button data-cmd="play twinkle twinkle little star">🎵 Play a song</button>
   <button data-cmd="make up a melody for me">🎼 Make up a melody</button>
   <button data-cmd="/status">ℹ️ Status</button>
  </div>
  <button id="stop">■ STOP</button>
 </section>
 <div class="right">
  <section class="card">
   <h2>Talk to the robot</h2>
   <div id="chat"></div>
   <form id="f"><input id="text" placeholder="e.g. wave three times and show a happy face" autocomplete="off"><button id="send">Send</button></form>
   <div class="hint">Plain English works, and you can just chat. Songs: twinkle, ode to joy, mary, happy birthday, jingle bells, scale, robot jingle. Your own tune: <code>play C4 E4 G4 C5:2</code> (letter + octave, # sharp, :2 = longer). The first command after a restart takes ~30 s while the AI model loads.</div>
  </section>
  <section class="card">
   <h2>Sensors (live)</h2>
   <div id="sensors" class="sens"></div>
  </section>
  <section class="card">
   <h2>Latest photos</h2>
   <div id="photos"></div>
  </section>
 </div>
</main>
<script>
let after=0, photosKey='';
const chat=document.getElementById('chat');
function addMsg(m){
  const d=document.createElement('div');
  const who={you:'You',mqtt:'MQTT',robot:'Robot'}[m.who]||m.who;
  d.className='msg '+m.who+(m.who==='robot'&&m.text.startsWith('Error')?' err':'');
  d.innerHTML='<small></small><span></span>';
  d.querySelector('small').textContent=who+' · '+m.t;
  d.querySelector('span').textContent=m.text;
  const stick=chat.scrollHeight-chat.scrollTop-chat.clientHeight<40;
  chat.appendChild(d); if(stick) chat.scrollTop=chat.scrollHeight;
}
async function send(text){
  text=text.trim(); if(!text) return;
  try{await fetch('/cmd',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});}
  catch(e){addMsg({who:'robot',text:'Error: could not reach the robot',t:''});}
  poll();
}
document.getElementById('f').onsubmit=e=>{e.preventDefault();const i=document.getElementById('text');send(i.value);i.value='';};
document.querySelectorAll('[data-cmd]').forEach(b=>b.onclick=()=>send(b.dataset.cmd));
document.getElementById('stop').onclick=()=>send('/stop');
const pill=document.getElementById('pill');
async function poll(){
  try{
    const r=await (await fetch('/state?after='+after)).json();
    r.messages.forEach(m=>{addMsg(m);after=m.id;});
    pill.textContent=r.state==='running'?'busy: '+r.step:r.state; pill.className=r.state;
    document.getElementById('step').textContent=r.status;
    const s=r.sensors||{}, dash=v=>(v===null||v===undefined)?'–':v;
    const cells=[
      ['Distance (HC-SR04)', s.distance==null?'nothing':s.distance+' cm', false],
      ['Light (A0)', dash(s.light)+(s.light!=null?' / 1023':''), s.light!=null&&s.light<150],
      ['Head angle (MPU6050)', s.imu?dash(s.yaw)+'°':'not answering', !s.imu],
      ['Tilt (MPU6050)', s.imu?dash(s.tilt)+'°':'–', !s.imu],
      ['Button (D2)', s.button?'PRESSED':'up', false]];
    document.getElementById('sensors').innerHTML=cells.map(c=>'<div class="'+(c[2]?'warn':'')+'"><span>'+c[0]+'</span><b>'+c[1]+'</b></div>').join('');
    const key=r.photos.join();
    if(key!==photosKey){photosKey=key;
      document.getElementById('photos').innerHTML=r.photos.map(p=>'<a href="/photo/'+p+'" target="_blank"><img loading="lazy" src="/photo/'+p+'" alt="'+p+'"></a>').join('')||'<span class="hint">No photos yet</span>';}
  }catch(e){pill.textContent='offline';pill.className='off';}
}
setInterval(poll,800); poll();
</script></body></html>"""


_viewer_seen = 0.0                 # last time someone was watching the stream
_page_seen = 0.0                   # last time the page asked for /state
SENSORS = {}                       # latest readings for the page


def _sensor_reader():
    """Read every sensor about once a second while the page is open."""
    import hw
    while True:
        if time.time() - _page_seen > 5:
            time.sleep(0.5)
            continue
        try:
            d = hw.distance_once()
            ok = hw.imu_ok()
            SENSORS.update(distance=round(d) if d else None, light=hw.light(),
                           imu=ok, yaw=round(hw.yaw()) if ok else None,
                           tilt=round(hw.tilt()) if ok else None, button=bool(hw.button()))
        except Exception as e:
            SENSORS["error"] = str(e)
        time.sleep(1.0)
DETECT_GAP_S = 0.15                # pause between background detections
BOX_MAX_AGE_S = 1.5                # don't draw boxes older than this


def _detector():
    """Background face detection for the page, so the video doesn't wait for the AI.
    Runs only while someone watches, and reuses the skills' own detections when they
    are running one (scan, wait_smile...) instead of doing the work twice."""
    while True:
        if time.time() - _viewer_seen > 3:
            time.sleep(0.3)
            continue
        if time.time() - vision.LAST["t"] < 0.6:       # a skill just detected: use that
            time.sleep(0.1)
            continue
        frame = vision.grab(fresh=False)
        if frame is not None:
            vision.detect(frame)                        # updates vision.LAST
        time.sleep(DETECT_GAP_S)


def annotated():
    global _viewer_seen
    _viewer_seen = time.time()
    frame = vision.grab(fresh=False)
    if frame is None:
        return None
    faces = vision.LAST["faces"] if time.time() - vision.LAST["t"] < BOX_MAX_AGE_S else []
    h, w = frame.shape[:2]
    cv2.line(frame, (w // 2, 0), (w // 2, h), (255, 255, 0), 1)
    for f in faces:
        x, y, fw, fh = f["box"]
        col = (0, 220, 0) if f["smiling"] else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), col, 2)
        label = "smile" if f["smiling"] else "face"
        if f.get("smile") is not None:
            label += f" {f['smile'] * 100:.0f}%"
        cv2.putText(frame, label, (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    step = skills.STATUS.get("step", "-")
    cv2.putText(frame, f"{skills.STATUS.get('state')} | {step}"[:48], (4, h - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return jpg.tobytes() if ok else None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode())
        elif path in ("/state", "/status"):
            global _page_seen
            _page_seen = time.time()
            after = 0
            for part in query.split("&"):
                if part.startswith("after="):
                    try:
                        after = int(part[6:])
                    except ValueError:
                        pass
            body = {"status": skills.status_text(), "state": skills.STATUS.get("state"),
                    "step": skills.STATUS.get("step"), "messages": _since(after), "photos": _photos(),
                    "sensors": SENSORS}
            self._send(200, "application/json", json.dumps(body).encode())
        elif path.startswith("/photo/"):
            name = Path(path[7:]).name                   # no ../ tricks
            f = vision.PHOTO_DIR / name
            if name.endswith(".jpg") and f.is_file():
                self._send(200, "image/jpeg", f.read_bytes())
            else:
                self.send_error(404)
        elif path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpg = annotated()
                    if jpg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / FPS)
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/cmd":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            text = str(json.loads(self.rfile.read(min(n, 4000)) or b"{}").get("text", "")).strip()[:300]
        except (ValueError, json.JSONDecodeError):
            text = ""
        if text and _handler:
            add("you", text)
            _handler(text)
        self._send(200, "application/json", b'{"ok":true}')


def start(handler=None):
    global _handler
    _handler = handler
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    threading.Thread(target=_detector, daemon=True).start()
    threading.Thread(target=_sensor_reader, daemon=True).start()
    print(f"control page on port {PORT}")

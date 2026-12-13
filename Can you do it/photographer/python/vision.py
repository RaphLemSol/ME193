"""Camera, face detection (YuNet), smile detection (FER+ expression model), and photos.

Haar cascades are fast on the UNO Q and need no training. They are also the
baseline to compare your own smile CNN against later.
"""
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

W, H = 320, 240          # everything works on 320x240 frames
HFOV_DEG = 60.0          # webcam horizontal field of view (check your camera; 55-70 is typical)
PHOTO_DIR = Path(__file__).resolve().parent.parent / "photos"   # /app/photos on the board

face_cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
smile_cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))   # evens out dark/bright patches

# YuNet: small neural-network face detector (OpenCV model zoo), run with onnxruntime
# because the board's OpenCV has no dnn module. Much better than the Haar cascade with
# poor lighting, turned heads and small (far) faces. Falls back to Haar if onnxruntime
# or the model file is missing.
YUNET_MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
FACE_SCORE = 0.6         # YuNet confidence needed to count as a face (lower = finds more, more mistakes)
NMS_IOU = 0.3            # overlapping boxes above this overlap are the same face
_STRIDES = (8, 16, 32)


class _YuNet:
    def __init__(self, path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2                     # leave CPU for the LLM and the rest
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input = inp.name
        shape = inp.shape                                 # [1, 3, H, W]; H/W may be symbolic
        self.fixed = (shape[3], shape[2]) if all(isinstance(v, int) for v in shape[2:]) else None
        self.outputs = [o.name for o in self.sess.get_outputs()]

    def detect(self, frame):
        """List of (x, y, w, h, score, landmarks) in frame pixels. landmarks: 5 (x, y)
        points: right eye, left eye, nose tip, right mouth corner, left mouth corner."""
        fh, fw = frame.shape[:2]
        if self.fixed:                                    # model wants one exact size:
            iw, ih = self.fixed                           # scale evenly, pad the rest (no squashing)
            k = min(iw / fw, ih / fh)
            img = cv2.resize(frame, (int(fw * k), int(fh * k)))
            img = cv2.copyMakeBorder(img, 0, ih - img.shape[0], 0, iw - img.shape[1],
                                     cv2.BORDER_CONSTANT, value=0)
            sx = sy = 1 / k
        else:                                             # pad to a multiple of 32
            iw, ih = (fw + 31) // 32 * 32, (fh + 31) // 32 * 32
            img = cv2.copyMakeBorder(frame, 0, ih - fh, 0, iw - fw, cv2.BORDER_CONSTANT, value=0)
            sx = sy = 1.0
        blob = img.astype(np.float32).transpose(2, 0, 1)[None]   # BGR, 0-255, NCHW
        out = dict(zip(self.outputs, self.sess.run(None, {self.input: blob})))
        boxes, scores, marks = [], [], []
        for s in _STRIDES:
            cols, rows = iw // s, ih // s
            cls = np.clip(out[f"cls_{s}"].reshape(-1), 0, 1)
            obj = np.clip(out[f"obj_{s}"].reshape(-1), 0, 1)
            bb = out[f"bbox_{s}"].reshape(-1, 4)
            kp = out[f"kps_{s}"].reshape(-1, 10)
            score = np.sqrt(cls * obj)
            keep = np.where(score >= FACE_SCORE)[0]
            if not len(keep):
                continue
            r, c = keep // cols, keep % cols
            cx = (c + bb[keep, 0]) * s
            cy = (r + bb[keep, 1]) * s
            w = np.exp(bb[keep, 2]) * s
            h = np.exp(bb[keep, 3]) * s
            boxes.append(np.stack([cx - w / 2, cy - h / 2, w, h], 1))
            scores.append(score[keep])
            pts = kp[keep].reshape(-1, 5, 2)
            marks.append(np.stack([(c[:, None] + pts[:, :, 0]) * s, (r[:, None] + pts[:, :, 1]) * s], 2))
        if not boxes:
            return []
        boxes, scores, marks = np.concatenate(boxes), np.concatenate(scores), np.concatenate(marks)
        faces = []
        for i in _nms(boxes, scores, NMS_IOU):
            x, y, w, h = boxes[i]
            faces.append((int(x * sx), int(y * sy), int(w * sx), int(h * sy), float(scores[i]),
                          [(float(px * sx), float(py * sy)) for px, py in marks[i]]))
        return faces


def _nms(boxes, scores, iou_max):
    """Plain non-maximum suppression (OpenCV's version is in the missing dnn module)."""
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    area = boxes[:, 2] * boxes[:, 3]
    order, keep = scores.argsort()[::-1], []
    while len(order):
        i = order[0]
        keep.append(i)
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-6)
        order = order[1:][iou < iou_max]
    return keep


try:
    _yunet = _YuNet(YUNET_MODEL)
    print(f"vision: YuNet face detector (onnxruntime), input {_yunet.fixed or 'any size'}")
except Exception as e:                                  # no onnxruntime / model file
    _yunet = None
    print(f"vision: YuNet not available ({e.__class__.__name__}: {e}); using Haar cascade")


# ---- smile ----
# FER+ (ONNX model zoo): a CNN trained on ~35k faces for 8 expressions. We use its
# "happiness" probability as the smile score. Backups if it can't load: mouth shape from
# YuNet's landmarks, then the Haar smile cascade.
FERPLUS_MODEL = Path(__file__).resolve().parent / "models" / "emotion-ferplus-8.onnx"
FER_LABELS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
SMILE_PROB = 0.85        # FER+ happiness above this = smiling (big smile ~94%, slight closed-mouth ~81%)
MOUTH_RATIO = 1.0        # backup: mouth width / eye distance above this = smiling


class _FerPlus:
    def __init__(self, path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def happiness(self, gray, box):
        """Smile probability 0..1 for one face (gray = whole frame, grayscale)."""
        x, y, w, h = box
        m = int(0.1 * max(w, h))                         # FER+ faces include a little margin
        x0, y0 = max(0, x - m), max(0, y - m)
        crop = gray[y0:y + h + m, x0:x + w + m]
        if crop.size == 0:
            return 0.0
        img = cv2.resize(crop, (64, 64)).astype(np.float32)[None, None]   # 1x1x64x64, 0-255
        logits = self.sess.run(None, {self.input: img})[0].reshape(-1)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return float(p[1])                               # index 1 = happiness


try:
    _fer = _FerPlus(FERPLUS_MODEL)
    print("vision: FER+ expression model for smiles")
except Exception as e:
    _fer = None
    print(f"vision: FER+ not available ({e.__class__.__name__}: {e}); smiles from mouth shape / Haar")


def _mouth_ratio(marks):
    """Mouth-corner distance / eye distance from YuNet landmarks (wider = smiling)."""
    (rex, rey), (lex, ley), _, (rmx, rmy), (lmx, lmy) = marks
    eyes = np.hypot(lex - rex, ley - rey)
    return float(np.hypot(lmx - rmx, lmy - rmy) / eyes) if eyes > 1 else 0.0

LAST = {"t": 0.0, "faces": []}   # newest detect() result (the control page draws these)

_cam = None
_cam_lock = threading.Lock()
_detect_lock = threading.Lock()
_last_use = 0.0
IDLE_CLOSE_S = 5.0       # release the camera after this long unused (so tests can open it)


def _idle_closer():
    while True:
        time.sleep(1)
        if _cam is not None and time.time() - _last_use > IDLE_CLOSE_S:
            close()


threading.Thread(target=_idle_closer, daemon=True).start()


def open_camera():
    """Open the first USB camera that gives a frame. Returns True if one is open."""
    global _cam
    if _cam is not None:
        return True
    # V4L2 on the board (GStreamer ignores size requests); DirectShow on Windows.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_V4L2
    for i in range(10):
        cap = cv2.VideoCapture(i, backend)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = cap.read()
        if ok and frame is not None:
            _cam = cap
            print(f"camera: opened /dev/video{i}")
            return True
        cap.release()
    print("camera: none found")
    return False


def close():
    """Release the camera so another program (e.g. the tests) can open it."""
    global _cam
    with _cam_lock:
        if _cam is not None:
            _cam.release()
            _cam = None


def grab(fresh=True):
    """One 320x240 BGR frame, or None. fresh=True drops a buffered frame first, so the
    picture is from *now* (important right after the turret moves)."""
    global _last_use
    with _cam_lock:
        _last_use = time.time()
        if not open_camera():
            return None
        if fresh:
            _cam.grab()
        ok, frame = _cam.read()
    if not ok or frame is None:
        return None
    return cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)


def detect(frame):
    """Faces in a frame, biggest first. Each face: dict(cx, angle, size, smiling, smile, box).
    smile is the smile score 0..1 (FER+ happiness; None when only the Haar backup ran).
    cx is -0.5 (left edge) .. +0.5 (right edge); angle is how far (deg) the face is
    from the image centre, + = to the left (counter-clockwise, same sign as yaw)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = _clahe.apply(gray)          # local contrast: helps with backlight and shadows
    faces = []
    with _detect_lock:                 # the camera view and the skills both detect
        if _yunet is not None:
            found = [(f[0], f[1], f[2], f[3], f[5]) for f in _yunet.detect(frame)]
        else:
            found = [(x, y, w, h, None) for (x, y, w, h) in
                     face_cc.detectMultiScale(gray, 1.1, 4, minSize=(28, 28))]
    for (x, y, w, h, marks) in found:
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)
        if w < 8 or h < 8:
            continue
        smile = None
        if _fer is not None:
            with _detect_lock:
                smile = _fer.happiness(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (x, y, w, h))
            smiling = smile >= SMILE_PROB
        elif marks is not None:
            smiling = _mouth_ratio(marks) >= MOUTH_RATIO
        else:
            roi = gray[y + h // 2: y + h, x: x + w]      # lower half of the face
            with _detect_lock:
                smiling = len(smile_cc.detectMultiScale(roi, 1.5, 15,
                              minSize=(max(8, w // 4), max(4, h // 8)))) > 0
        cx = (x + w / 2) / W - 0.5
        faces.append(dict(cx=cx, angle=-cx * HFOV_DEG, size=int(w), smiling=smiling, smile=smile,
                          box=(int(x), int(y), int(w), int(h))))
    faces.sort(key=lambda f: -f["size"])
    LAST["faces"], LAST["t"] = faces, time.time()
    return faces


def look():
    """(frame, faces) from a fresh frame; (None, []) if there's no camera."""
    frame = grab()
    if frame is None:
        return None, []
    return frame, detect(frame)


def save_photo(frame, faces=None):
    """Save the photo (and a copy with boxes drawn, for debugging). Returns the file name."""
    if frame is None:
        raise RuntimeError("no camera frame to save")
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    name = f"photo_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(str(PHOTO_DIR / name), frame)
    if faces:
        boxed = frame.copy()
        for f in faces:
            x, y, w, h = f["box"]
            cv2.rectangle(boxed, (x, y), (x + w, y + h), (0, 255, 0) if f["smiling"] else (0, 0, 255), 2)
        cv2.imwrite(str(PHOTO_DIR / ("boxed_" + name)), boxed)
    return name

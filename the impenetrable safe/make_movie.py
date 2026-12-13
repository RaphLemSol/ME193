"""
The stop-action movie: how FingerNet counts fingers, about 3 minutes, silent
(record the voice-over on top).

    python make_movie.py

Every picture in it is real: a photo from data/, pushed through the trained
net (numpy_net.py, the UNO Q's version), so the filters, maps, scores and
losses are what the safe actually computes. It's drawn like stop motion:
paper cut-outs on a table, 8 frames a second, everything wobbling a little
from frame to frame.

Saves movie/fingernet_movie.mp4 and VOICEOVER.md (what to say, with times).
"""

import json
import math
from functools import lru_cache

import cv2
import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import safe_config as cfg
import vision
from finger_net import augment
from numpy_net import NumpyFingerNet, conv2d

W, H, FPS = 1280, 720, 8
OUT = cfg.HERE / "movie"

INK = (45, 40, 60)
RED = (200, 45, 45)
GREEN = (30, 140, 60)
BLUE = (40, 90, 200)
PAPER = (250, 248, 240)
YELLOW, PINK, SKY, MINT = (255, 234, 125), (255, 192, 212), (175, 220, 255), (195, 240, 175)

# --- the data: one photo of 3 fingers through the real net --------------------------

net = NumpyFingerNet(cfg.NPZ_PATH)
EXAMPLES = {0: "0/raphael_1112221839_073", 1: "1/raphael_1112222103_068", 2: "2/raphael_1112222208_075",
            3: "3/raphael_1112222306_001", 4: "4/raphael_1112064446_032", 5: "5/raphael_1112222442_116"}
EX = {c: cv2.imread(str(cfg.DATA_DIR / f"{p}.png")) for c, p in EXAMPLES.items()}
MISS = cv2.imread(str(cfg.DATA_DIR / "3/raphael_1112054551_486.png"))     # a 3 the net calls a 2

CROP = EX[3]
X = vision.to_input(CROP)
L = dict(net.layers(X))
PRE1 = conv2d(X, net.w["conv1.weight"], net.w["conv1.bias"])           # conv1 before ReLU
RELU1, POOL1 = L["conv1 + ReLU"], L["conv1 pooled"]
POOL2, POOL3 = L["conv2 pooled"], L["conv3 pooled"]
PROBS = L["probabilities"]
LOGITS = net.w["fc.weight"] @ POOL3.reshape(-1) + net.w["fc.bias"]
MISS_PROBS = net.predict(vision.to_input(MISS))
N_WEIGHTS = sum(v.size for v in net.w.values())
F = int(np.argmax([RELU1[k].std() for k in range(16)]))                 # the filter we follow
SMALL = cv2.resize(CROP, (64, 64), interpolation=cv2.INTER_AREA)

REPORT = json.loads((cfg.MODEL_DIR / "report.json").read_text())
HIST = REPORT["history"]
HIST = json.loads(HIST.replace("'", '"')) if isinstance(HIST, str) else HIST


def best_window(img, size, step):
    """Top-left of the size x size window of img with the most going on."""
    best, rc = -1, (0, 0)
    for r in range(0, img.shape[0] - size + 1, step):
        for c in range(0, img.shape[1] - size + 1, step):
            v = img[r:r + size, c:c + size].std()
            if v > best:
                best, rc = v, (r, c)
    return rc


PIX_RC = best_window(cv2.cvtColor(SMALL, cv2.COLOR_BGR2GRAY).astype(float), 8, 2)
POOL_RC = best_window(RELU1[F], 8, 2)

# --- drawing -------------------------------------------------------------------------


@lru_cache(None)
def font(size, bold=False):
    for name in (("segoeprb.ttf" if bold else "segoepr.ttf"), "comic.ttf"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def table():
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    n = cv2.resize(rng.random((H // 6, W // 60)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    v = 0.5 + 0.5 * np.sin((y + 30 * np.sin(x / 230) + 60 * n) / 6.0)
    img = np.array([200, 162, 118]) * (0.86 + 0.14 * v[..., None]) + rng.normal(0, 3, (H, W, 1))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")


BG = table()


def bordered(rgb, pad=8):
    """A numpy RGB picture as a paper cut-out with a white border."""
    img = Image.fromarray(np.ascontiguousarray(rgb.astype(np.uint8)))
    card = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad), PAPER + (255,))
    card.paste(img, (pad, pad))
    return card


CARDS = {}


def card(key, make):
    if key not in CARDS:
        CARDS[key] = make()
    return CARDS[key]


def photo(bgr, size, key, nearest=False):
    return card(("photo", key, size), lambda: bordered(cv2.cvtColor(cv2.resize(
        bgr, (size, size), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)))


def colorize(a, cmap, vmin, vmax):
    a = np.clip((a - vmin) / (vmax - vmin + 1e-9), 0, 1)
    return colormaps[cmap](a)[..., :3] * 255


def heat(a, size, key, cmap="viridis", vmin=None, vmax=None, pad=6):
    def make():
        lo = a.min() if vmin is None else vmin
        hi = a.max() if vmax is None else vmax
        rgb = colorize(a, cmap, lo, hi)
        return bordered(cv2.resize(rgb, (size, size), interpolation=cv2.INTER_NEAREST), pad)
    return card(("heat", key, size, cmap), make)


def note(text, size=26, color=YELLOW, bold=False, pad=16):
    def make():
        f = font(size, bold)
        box = ImageDraw.Draw(Image.new("RGB", (1, 1))).multiline_textbbox((0, 0), text, font=f, align="center")
        w, h = int(box[2] - box[0] + 2 * pad), int(box[3] - box[1] + 2 * pad)
        im = Image.new("RGBA", (w, h), color + (255,))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, w, 7], fill=tuple(int(c * 0.9) for c in color))       # the sticky strip
        d.multiline_text((w / 2, h / 2 + 2), text, font=f, fill=INK, anchor="mm", align="center")
        return im
    return card(("note", text, size, color, bold), make)


class Frame:
    """One frame: things placed on the table, each nudged a little (stop motion)."""

    def __init__(self, index):
        self.rng = np.random.default_rng(index)
        self.im = BG.copy()
        self.d = ImageDraw.Draw(self.im)

    def j(self, a=1.5):
        return float(self.rng.uniform(-a, a))

    def put(self, im, cx, cy, angle=0.0):
        ang = round(angle + self.j(0.6), 1)
        key = ("rot", id(im), ang)
        if key not in CARDS:
            rot = im.rotate(ang, expand=True, resample=Image.BICUBIC)
            m = Image.new("L", (rot.width + 24, rot.height + 24), 0)
            m.paste(rot.getchannel("A").point(lambda a: a * 0.35), (12, 12))
            CARDS[key] = (rot, m.filter(ImageFilter.GaussianBlur(5)))
        rot, shadow = CARDS[key]
        x, y = int(cx - rot.width / 2 + self.j()), int(cy - rot.height / 2 + self.j())
        self.im.paste((0, 0, 0), (x - 7, y - 6, x - 7 + shadow.width, y - 6 + shadow.height), shadow)
        self.im.paste(rot, (x, y), rot)

    def write(self, text, cx, cy, size=26, color=INK, bold=False, anchor="mm"):
        self.d.multiline_text((cx + self.j(1), cy + self.j(1)), text, font=font(size, bold), fill=color,
                              anchor=anchor, align="center")

    def line(self, p, q, color=INK, width=3):
        self.d.line([(p[0] + self.j(1), p[1] + self.j(1)), (q[0] + self.j(1), q[1] + self.j(1))],
                    fill=color, width=width)

    def arrow(self, p, q, color=INK, width=4, head=14):
        self.line(p, q, color, width)
        a = math.atan2(q[1] - p[1], q[0] - p[0])
        for s in (-0.5, 0.5):
            self.line(q, (q[0] - head * math.cos(a + s), q[1] - head * math.sin(a + s)), color, width)

    def rect(self, box, outline=None, fill=None, width=3):
        self.d.rectangle([int(v) for v in box], outline=outline, fill=fill, width=width)

    def bgr(self):
        rgb = np.asarray(self.im.convert("RGB")).astype(np.float32) * (1 + self.j(0.015))   # light flicker
        return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def step(t, start, every, n):
    """How many of n things are showing, one more every `every` frames from `start`."""
    return 0 if t < start else min(n, (t - start) // every + 1)


def slide(t, start, end, a, b, steps=5):
    """Move from a to b in a few jumps, like a cut-out pushed between frames."""
    k = min(1.0, max(0.0, (t - start) / max(1, end - start)))
    k = round(k * steps) / steps
    if isinstance(a, tuple):
        return tuple(u + (v - u) * k for u, v in zip(a, b))
    return a + (b - a) * k


def padlock(f, cx, cy, open_):
    lift = 34 if open_ else 0
    f.d.arc([cx - 36, cy - 80 - lift, cx + 36, cy - 8 - lift], 180, 360, fill=INK, width=12)
    f.line((cx - 36, cy - 44 - lift), (cx - 36, cy), INK, 12)
    f.line((cx + 36, cy - 44 - lift), (cx + 36, cy - (lift + 10 if open_ else 0)), INK, 12)
    f.d.rounded_rectangle([cx - 55, cy - 10, cx + 55, cy + 80], 10, fill=(225, 175, 45), outline=INK, width=4)
    f.d.ellipse([cx - 9, cy + 18, cx + 9, cy + 36], fill=INK)
    f.line((cx, cy + 30), (cx, cy + 56), INK, 7)


# --- the scenes ----------------------------------------------------------------------

def s_title(f, t):
    f.put(note("How my safe counts fingers", 44, YELLOW, True), 640, slide(t, 0, 12, -80, 110, 4), -2)
    if t >= 14:
        f.put(note("FingerNet: a neural net I built from scratch", 24, SKY), 640, 205, 1.5)
    f.put(photo(CROP, 330, "ex3"), slide(t, 18, 40, 1550, 560, 6), 455, 3)
    if t >= 48:
        f.put(note("how many\nfingers?", 32, PINK), 880, 430, -5)
    if t >= 58:
        f.write("3 ?", 1030, 560, 64, RED, True)


def s_pixels(f, t):
    size, (r0, c0) = 340, PIX_RC
    f.put(photo(SMALL, size, "small", nearest=True), 230, 400)
    s = size / 64
    x0, y0 = 230 - size / 2, 400 - size / 2
    box = (x0 + c0 * s, y0 + r0 * s, x0 + (c0 + 8) * s, y0 + (r0 + 8) * s)
    f.rect(box, RED, width=3)
    cell, gx, gy = 46, 470, 175
    f.put(card("pixpaper", lambda: bordered(np.full((8 * cell, 8 * cell, 3), 250), 10)), gx + 4 * cell, gy + 4 * cell)
    f.line((box[2], box[1]), (gx, gy), RED, 2)
    f.line((box[2], box[3]), (gx, gy + 8 * cell), RED, 2)
    rows = step(t, 10, 4, 8)
    for r in range(8):
        for c in range(8):
            b, g, rr = (int(v) for v in SMALL[r0 + r, c0 + c])
            cb = (gx + c * cell, gy + r * cell, gx + (c + 1) * cell, gy + (r + 1) * cell)
            if r < rows:
                f.rect(cb, (120, 120, 120), (rr, g, b), 1)
                f.d.text(((cb[0] + cb[2]) / 2, (cb[1] + cb[3]) / 2), str(rr), font=font(15, True),
                         fill=(255, 255, 255) if rr + g + b < 330 else INK, anchor="mm")
            else:
                f.rect(cb, (190, 190, 190), None, 1)
    if t >= 10:
        f.write("red value of each pixel", gx + 4 * cell, gy - 30, 22)
    for k, (start, text, color) in enumerate([(48, "64 × 64\npixels", YELLOW), (60, "× 3 colors\n(red, green, blue)", SKY),
                                              (72, "= 12,288\nnumbers", PINK)]):
        if t >= start:
            f.put(note(text, 28, color, k == 2), 1080, 190 + 160 * k, (-3, 2, -1)[k])


def s_rgb(f, t):
    tints = [(255, 70, 70), (70, 220, 90), (80, 130, 255)]
    f.put(photo(CROP, 200, "ex3"), 640, 150)
    for k in range(3):
        def make(k=k):
            g = (X[k] - X[k].min()) / (X[k].max() - X[k].min())
            rgb = g[..., None] * np.array(tints[k])
            return bordered(cv2.resize(rgb, (240, 240), interpolation=cv2.INTER_NEAREST))
        c = card(("chan", k), make)
        cx, cy = slide(t, 6 + 6 * k, 22 + 6 * k, (640, 150), (300 + 340 * k, 450), 4)
        if t >= 6 + 6 * k:
            f.put(c, cx, cy, (-3, 1, 3)[k])
        if t >= 36:
            f.write(["red", "green", "blue"][k], 300 + 340 * k, 600, 30, [(170, 20, 20), (20, 110, 40), (30, 60, 170)][k], True)
    if t >= 46:
        f.put(note("shift the numbers so the average is 0\n→ a darker room matters less", 22, MINT), 640, 668, 1)


def s_conv(f, t):
    f.put(note("slide a filter over every spot:\nmultiply each weight × pixel, add them up → 1 number", 24, YELLOW), 640, 70, -1)
    size, s = 384, 6
    f.put(photo(SMALL, size, "small384", nearest=True), 230, 420)
    filt = net.w["conv1.weight"][F].transpose(1, 2, 0)
    fc = card(("filtcol", F), lambda: bordered(cv2.resize(255 * (filt - filt.min()) / np.ptp(filt), (140, 140),
                                                        interpolation=cv2.INTER_NEAREST)))
    f.put(fc, 640, 330, 2)
    f.write(f"filter #{F + 1}\n5 × 5 × 3 = 75 weights", 640, 450, 22)
    vmax = np.abs(PRE1[F]).max()
    f.put(heat(PRE1[F], size, ("pre", F), "RdBu_r", -vmax, vmax), 1050, 420)
    f.write("red = +    blue = −", 1050, 200, 22)
    x0, y0, ox, oy = 230 - size / 2, 420 - size / 2, 1050 - size / 2, 420 - size / 2
    p = step(t, 20, 1, 64)
    for k in range(p, 64):                                   # output not computed yet
        r, c = divmod(k, 8)
        f.rect((ox + c * 48, oy + r * 48, ox + (c + 1) * 48, oy + (r + 1) * 48), None, PAPER)
    if 0 < p < 64 or (p == 64 and t < 88):
        r, c = divmod(p - 1, 8)
        cx, cy = x0 + (c * 8 + 4) * s, y0 + (r * 8 + 4) * s
        win = (cx - 2.5 * s - 2, cy - 2.5 * s - 2, cx + 2.5 * s + 2, cy + 2.5 * s + 2)
        f.rect(win, (255, 225, 0), None, 4)
        out = (ox + c * 48, oy + r * 48, ox + (c + 1) * 48, oy + (r + 1) * 48)
        f.rect(out, (255, 225, 0), None, 4)
        f.line((win[2], win[1]), (570, 330), (110, 110, 110), 2)
        f.line((710, 330), (out[0], out[1]), (110, 110, 110), 2)
    if t >= 92:
        f.put(note('big number = "what this filter\nlooks for is here!"', 24, PINK), 1050, 665, 2)


def s_relu(f, t):
    shown, flipped = step(t, 4, 3, 16), step(t, 66, 2, 16)
    for k in range(shown):
        r, c = divmod(k, 4)
        vmax = np.abs(PRE1[k]).max()
        im = (heat(np.maximum(PRE1[k], 0), 116, ("post", k), "RdBu_r", -vmax, vmax) if k < flipped
              else heat(PRE1[k], 116, ("pre", k), "RdBu_r", -vmax, vmax))
        f.put(im, 160 + 138 * c, 160 + 136 * r, ((k * 37) % 7 - 3) * 0.8)
    if t >= 4:
        f.put(note("16 filters → 16 maps\n(each 64 × 64)", 28, YELLOW), 960, 140, -2)
    if t >= 56:
        f.put(note("ReLU:\nnegative → 0", 38, PINK, True), 900, 360, 2)
        f.put(card("relugraph", lambda: bordered(np.full((130, 170, 3), 252), 6)), 1170, 360, -2)
        f.line((1100, 395), (1240, 395), (150, 150, 150), 2)
        f.line((1170, 300), (1170, 420), (150, 150, 150), 2)
        f.line((1100, 395), (1170, 395), RED, 5)
        f.line((1170, 395), (1235, 310), RED, 5)
    if t >= 70:
        f.put(note("the blue (negative) parts disappear", 24, SKY), 960, 560, 1)


def s_pool(f, t):
    f.put(note("max pooling: keep only the biggest number in each 2 × 2 block", 26, YELLOW), 640, 70, -1)
    r0, c0 = POOL_RC
    win = RELU1[F][r0:r0 + 8, c0:c0 + 8]
    hi = win.max()
    cell, lx, ly, rx, ry = 46, 110, 150, 760, 242
    f.put(card("poolpaperL", lambda: bordered(np.full((8 * cell, 8 * cell, 3), 250), 10)), lx + 4 * cell, ly + 4 * cell)
    f.put(card("poolpaperR", lambda: bordered(np.full((4 * cell, 4 * cell, 3), 250), 10)), rx + 2 * cell, ry + 2 * cell)

    def cellbox(x, y, r, c):
        return (x + c * cell, y + r * cell, x + (c + 1) * cell, y + (r + 1) * cell)

    def fill(x, y, r, c, v):
        col = tuple(int(u) for u in colormaps["Reds"](0.08 + 0.75 * v / (hi + 1e-9))[:3] * np.array([255] * 3))
        b = cellbox(x, y, r, c)
        f.rect(b, (150, 150, 150), col, 1)
        f.d.text(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), f"{v:.1f}", font=font(14, True),
                  fill=(255, 255, 255) if v > 0.55 * hi else INK, anchor="mm")

    for r in range(8):
        for c in range(8):
            fill(lx, ly, r, c, win[r, c])
    p = step(t, 10, 5, 16)
    for k in range(16):
        r, c = divmod(k, 4)
        if k < p:
            fill(rx, ry, r, c, win[2 * r:2 * r + 2, 2 * c:2 * c + 2].max())
        else:
            f.rect(cellbox(rx, ry, r, c), (190, 190, 190), None, 1)
    if 0 < p and t < 92:
        r, c = divmod(p - 1, 4)
        f.rect((lx + 2 * c * cell - 3, ly + 2 * r * cell - 3, lx + (2 * c + 2) * cell + 3, ly + (2 * r + 2) * cell + 3),
               BLUE, None, 5)
        blk = win[2 * r:2 * r + 2, 2 * c:2 * c + 2]
        mr, mc = np.unravel_index(blk.argmax(), blk.shape)
        b = cellbox(lx, ly, 2 * r + mr, 2 * c + mc)
        f.d.ellipse([b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2], outline=BLUE, width=3)
        ob = cellbox(rx, ry, r, c)
        f.arrow(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), ((ob[0] + ob[2]) / 2, (ob[1] + ob[3]) / 2), BLUE, 3)
    f.write("8 × 8 corner of one map", lx + 4 * cell, ly + 8 * cell + 28, 22)
    f.write("4 × 4", rx + 2 * cell, ry + 4 * cell + 28, 22)
    if t >= 92:
        f.put(note("the whole map gets half as big\nbut keeps what was found", 24, PINK), 1050, 640, 2)
        f.put(heat(RELU1[F], 100, ("relu1", F)), 610, 640)
        f.arrow((675, 640), (720, 640), INK, 3)
        f.put(heat(POOL1[F], 50, ("pool1", F)), 760, 640)


def stack(f, maps, n, size, cx, cy, key, shown):
    k_show = min(n, shown)
    for k in range(k_show - 1, -1, -1):
        f.put(heat(maps[k], size, (key, k)), cx + 6 * k - 3 * n, cy - 6 * k + 3 * n)


def s_deeper(f, t):
    stacks = [(np.array([X[0], X[1], X[2]]), 3, 140, "picture\n3 × 64 × 64"),
              (POOL1, 10, 120, "16 maps\n32 × 32"),
              (POOL2, 12, 100, "32 maps\n16 × 16"),
              (POOL3, 14, 76, "64 maps\n8 × 8")]
    xs = [150, 480, 800, 1110]
    for i, (maps, n, size, label) in enumerate(stacks):
        start = 4 + 22 * i
        if t < start:
            continue
        stack(f, maps, n, size, xs[i], 360, f"stack{i}", step(t, start, 1, n))
        f.write(label, xs[i], 520, 24)
        if i:
            f.arrow((xs[i - 1] + 110, 360), (xs[i] - 120, 360), INK, 4)
            f.write("conv + ReLU\n+ pool", (xs[i - 1] + xs[i]) / 2 + 5, 290, 18)
    if t >= 96:
        f.put(note("edges → curves → finger shapes", 30, YELLOW), 640, 90, -1)
    if t >= 110:
        f.put(note("smaller pictures, but more of them", 26, PINK), 640, 640, 1)


def s_flatten(f, t):
    moved = step(t, 8, 1, 32) * 2
    for k in range(moved, 64):
        r, c = divmod(k, 8)
        f.put(heat(POOL3[k], 26, ("p3", k), pad=3), 90 + 34 * c, 200 + 34 * r)
    flat = POOL3.reshape(-1)
    strip = colorize(flat.reshape(256, 16), "viridis", flat.min(), flat.max())
    strip = cv2.resize(strip, (32, 512), interpolation=cv2.INTER_NEAREST)
    sx, sy = 560, 110
    f.put(card("strippaper", lambda: bordered(np.full((512, 32, 3), 250), 6)), sx + 16, sy + 256)
    shown = moved * 8
    if shown:
        f.put(card(("strip", shown), lambda: Image.fromarray(strip[:shown].astype(np.uint8)).convert("RGBA")),
              sx + 16, sy + shown / 2)
    f.write("4,096", sx + 16, sy - 30, 22, INK, True)
    if t >= 8:
        f.put(note("64 maps × 8 × 8\n= 4,096 numbers in a line", 24, YELLOW), 230, 95, -2)
    if t >= 44:
        for i in range(6):
            ny = 130 + 85 * i
            for k in range(10):
                f.d.line([(sx + 34, sy + 25 + 50 * k), (1010, ny)], fill=(120, 110, 100), width=1)
        for i in range(6):
            ny = 130 + 85 * i
            f.d.ellipse([1010 - 30, ny - 30, 1010 + 30, ny + 30], fill=PAPER, outline=INK, width=4)
            f.write(str(i), 1010, ny, 28, INK, True)
            if t >= 58 + 3 * i:
                f.write(f"{LOGITS[i]:+.1f}", 1100, ny, 26, RED if i == PROBS.argmax() else INK, True)
        f.put(note("6 neurons, one per answer: each is a\nweighted sum of all 4,096 numbers", 22, PINK), 960, 655, 1)


def s_softmax(f, t):
    for i in range(6):
        f.write(f"{i}:  {LOGITS[i]:+.1f}", 170, 170 + 75 * i, 28, RED if i == PROBS.argmax() else INK, True)
    f.write("scores", 170, 110, 24)
    f.arrow((300, 360), (470, 360), INK, 5)
    f.write("softmax", 385, 320, 26, INK, True)
    f.put(card("barpaper", lambda: bordered(np.full((420, 560, 3), 252), 8)), 840, 380)
    g = step(t, 6, 4, 6) / 6
    for i in range(6):
        x = 610 + 90 * i
        h = 300 * PROBS[i] * g
        col = (240, 140, 30) if i == PROBS.argmax() else (150, 150, 150)
        f.rect((x, 545 - h, x + 60, 545), INK, col, 2)
        f.write(str(i), x + 30, 570, 24, INK, True)
        if t >= 34:
            f.write(f"{PROBS[i]:.0%}", x + 30, 530 - 300 * PROBS[i], 20)
    f.write("fingers", 840, 605, 20)
    if t >= 36:
        f.put(note("probabilities that add up to 1", 26, YELLOW), 840, 100, -1)
    if t >= 48:
        f.put(note(f"→ {PROBS.argmax()} fingers!", 36, PINK, True), 1110, 250, 6)


def mini_bars(f, probs, x0, base, right):
    for i in range(6):
        x = x0 + 34 * i
        h = 150 * probs[i]
        col = (240, 140, 30) if i == probs.argmax() else (150, 150, 150)
        f.rect((x, base - h, x + 26, base), INK, col, 2)
        f.write(str(i), x + 13, base + 16, 18, GREEN if i == right else INK, True)


def s_loss(f, t):
    f.put(note("cross-entropy loss = −ln( probability it gave the right answer )", 26, YELLOW), 640, 70, -1)
    p_miss, p_hit = MISS_PROBS[3], PROBS[3]
    f.put(photo(MISS, 200, "miss"), 190, 300, -2)
    f.put(note("really: 3", 24, MINT), 190, 445, 2)
    mini_bars(f, MISS_PROBS, 330, 380, 3)
    f.write(f"net says {MISS_PROBS.argmax()}", 430, 200, 22)
    if t >= 24:
        f.write(f"−ln({p_miss:.2f}) = {-math.log(p_miss):.2f}", 330, 540, 40, RED, True)
    if t >= 32:
        f.put(note("wrong → BIG loss", 26, PINK), 330, 625, 2)
    if t >= 44:
        f.put(photo(CROP, 200, "ex3"), 790, 300, 2)
        f.put(note("really: 3", 24, MINT), 790, 445, -2)
        mini_bars(f, PROBS, 930, 380, 3)
        f.write(f"net says {PROBS.argmax()}", 1030, 200, 22)
    if t >= 62:
        f.write(f"−ln({p_hit:.2f}) = {-math.log(max(p_hit, 1e-9)):.2f}", 930, 540, 40, GREEN, True)
    if t >= 70:
        f.put(note("right and sure → tiny loss", 26, MINT), 930, 625, -2)


def s_backprop(f, t):
    names = ["picture", "conv 1", "conv 2", "conv 3", "linear", "loss"]
    xs = [115 + 210 * i for i in range(6)]
    shown = step(t, 0, 3, 6)
    for i in range(shown):
        f.put(note(names[i], 28, PINK if i == 5 else SKY, True), xs[i], 340, (i % 3 - 1) * 2)
    if t >= 18:
        for i in range(5):
            f.arrow((xs[i] + 62, 300), (xs[i + 1] - 62, 300), (130, 130, 130), 3)
        f.write("guess →", 640, 268, 20, (110, 110, 110))
    back = step(t, 26, 7, 5)
    for j in range(back):
        a, b = 5 - j, 4 - j
        f.arrow((xs[a] - 62, 385), (xs[b] + 62, 385), RED, 5)
    if t >= 26:
        f.write("← which way to fix it", 640, 418, 20, RED)
    for i in range(1, 5):
        arrive = 26 + 7 * (4 - i)
        cx, cy = xs[i], 490
        f.d.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=PAPER, outline=INK, width=3)
        a = math.radians(-60 + (25 * min(6, t - arrive) if t >= arrive else 0) * (1 if i % 2 else -1))
        f.line((cx, cy), (cx + 22 * math.sin(a), cy - 22 * math.cos(a)), RED if t >= arrive else INK, 4)
    if shown == 6:
        f.write("weights", xs[1] - 70, 540, 18)
    if t >= 22:
        f.put(note("backpropagation: the chain rule, backward\nthrough every layer", 26, YELLOW), 640, 110, -1)
    if t >= 66:
        f.put(note("w  ←  w − lr · dLoss/dw", 34, MINT, True), 360, 630, -2)
    if t >= 84:
        f.put(note(f"same as m and b in my V spreadsheet,\njust {N_WEIGHTS:,} weights", 22, PINK), 950, 630, 2)


AUGS = [augment(CROP, np.random.default_rng(10 + k)) for k in range(8)]


def s_augment(f, t):
    f.put(note("every training picture gets a new random twist, every time", 26, YELLOW), 640, 70, -1)
    f.put(photo(CROP, 250, "ex3"), 200, 380, -2)
    f.write("my photo", 200, 540, 24, INK, True)
    shown = step(t, 10, 6, 8)
    if shown:
        f.arrow((345, 380), (470, 380), INK, 5)
    for k in range(shown):
        r, c = divmod(k, 4)
        f.put(photo(AUGS[k], 150, ("aug", k)), 590 + 180 * c, 270 + 200 * r, ((k * 53) % 9 - 4) * 0.8)
    if t >= 62:
        f.put(note("turned · shifted · zoomed · flipped · re-lit", 26, PINK), 760, 650, 1)


def s_training(f, t):
    f.put(note(f"training: 40 epochs over {REPORT['pictures']:,} pictures", 28, YELLOW), 640, 70, -1)
    f.put(card("lossp", lambda: bordered(np.full((450, 640, 3), 252), 8)), 400, 390)
    x0, x1, y0, y1 = 130, 680, 570, 210
    f.line((x0, y0), (x1, y0), INK, 3)
    f.line((x0, y0), (x0, y1 - 10), INK, 3)
    f.write("epoch", (x0 + x1) / 2, 595, 20)
    f.write("loss", x0 - 40, (y0 + y1) / 2, 20)
    loss = HIST["train_loss"]
    top = max(loss)
    e = step(t, 6, 2, len(loss))
    pts = [(x0 + (x1 - x0) * i / (len(loss) - 1), y0 - (y0 - y1) * loss[i] / top) for i in range(e)]
    if len(pts) > 1:
        f.d.line(pts, fill=RED, width=5)
    if e:
        f.write(f"epoch {e}: loss {loss[e - 1]:.2f}", 560, 230, 22, RED, True)
    if t >= 88:
        f.put(card("accp", lambda: bordered(np.full((440, 440, 3), 252), 8)), 1020, 380)
        f.write("right on pictures it\nnever trained on", 1020, 205, 22, INK, True)
        for i in range(6):
            acc = REPORT["per_class"][str(i)]
            x = 845 + 60 * i
            f.rect((x, 545 - 220 * acc, x + 44, 545), INK, RED if i == 3 else (90, 160, 90), 2)
            f.write(str(i), x + 22, 568, 22, INK, True)
            f.write(f"{acc:.0%}", x + 22, 530 - 220 * acc, 16)
    if t >= 98:
        f.put(note(f"{REPORT['test_acc']:.0%} overall. 3 is the hardest: it looks like 2", 24, PINK), 900, 660, 1)


def s_finale(f, t):
    f.put(note("on the safe: hold each number for 1 second", 28, YELLOW), 640, 70, -1)
    digits = [2, 5, 1]
    for k, d in enumerate(digits):
        start = 4 + 24 * k
        if t < start:
            continue
        x = 230 + 320 * k
        f.put(photo(EX[d], 210, f"ex{d}"), x, 270, (k - 1) * 3)
        fill = min(1.0, (t - start) / 16)
        f.rect((x - 100, 400, x + 100, 418), INK, None, 2)
        f.rect((x - 98, 402, x - 98 + 196 * fill, 416), None, GREEN)
    for k in range(3):
        bx = 330 + 160 * k
        done = t >= 4 + 24 * k + 16
        f.rect((bx - 45, 470, bx + 45, 580), INK, (255, 250, 230) if done else None, 4)
        if done:
            f.write(str(digits[k]), bx, 525, 54, INK, True)
    padlock(f, 1110, 470, t >= 78)
    if t >= 80:
        f.put(note("UNLOCKED!", 40, MINT, True), 1110, 640, -3)


def s_end(f, t):
    f.put(note("The Impenetrable Safe", 50, YELLOW, True), 640, 230, -2)
    f.put(note(f"FingerNet: 3 conv layers, {N_WEIGHTS:,} weights,\nrunning on an Arduino UNO Q", 28, SKY), 640, 360, 1)
    padlock(f, 640, 560, True)


SCENES = [
    ("Title", 9, s_title,
     "My safe opens with a finger code. So a neural net I built has to look at this picture and say: three fingers."),
    ("Pixels", 12, s_pixels,
     "To a computer, a picture is just numbers. The camera picture is shrunk to 64 by 64 pixels, and each pixel "
     "has a red, green and blue value. That's 12,288 numbers."),
    ("Color layers", 9, s_rgb,
     "I split it into its red, green and blue layers and shift the numbers so the average is zero, so a darker "
     "room matters less."),
    ("Convolution", 18, s_conv,
     "The first layer is a convolution. A filter, a little 5 by 5 grid of weights, slides over every spot in the "
     "picture. At each spot it multiplies each weight by the pixel under it and adds them up. A big number means: "
     "what this filter looks for is here."),
    ("16 filters + ReLU", 14, s_relu,
     "There are 16 of these filters, so I get 16 maps. Some light up at edges, some at skin, some at the table. "
     "Then ReLU sets every negative number to zero, the same activation I used to fit the V."),
    ("Max pooling", 15, s_pool,
     "Then max pooling. In every 2 by 2 block it keeps only the biggest number. The map gets half as big, it "
     "keeps what was found, and a finger that moves one pixel doesn't change much."),
    ("Two more layers", 16, s_deeper,
     "Then it does all of that two more times, with 32 filters and then 64. Each layer looks at the one before "
     "it, so it goes from edges, to curves, to finger shapes. The pictures get smaller, but there are more of them."),
    ("Linear layer", 13, s_flatten,
     "At the end, the 64 little maps are laid out in one long line of 4,096 numbers. The linear layer has 6 "
     "neurons, one per answer, and each one is a weighted sum of all 4,096."),
    ("Softmax", 9, s_softmax,
     "Softmax turns those 6 scores into probabilities that add up to one. The biggest one is the answer: three fingers."),
    ("Loss", 12, s_loss,
     "How does it learn? The cross-entropy loss is big when the net is wrong, like this 3 it called a 2, and "
     "almost zero when it's right and sure."),
    ("Backpropagation", 14, s_backprop,
     f"Backpropagation uses the chain rule to work backward through every layer and find which way to turn each "
     f"of the {N_WEIGHTS:,} weights. Gradient descent then takes a small step, just like m and b in my V spreadsheet."),
    ("Augmentation", 11, s_augment,
     "To get more out of my pictures, every training picture is randomly turned, shifted, zoomed, flipped and "
     "re-lit, so the net learns fingers, not one exact pose."),
    ("Training", 14, s_training,
     f"I trained it for 40 epochs on {REPORT['pictures']:,} pictures, and the loss kept going down. On pictures it "
     f"never saw, it got about {REPORT['test_acc']:.0%} right. Three was the hardest; it often looks like two."),
    ("The safe", 12, s_finale,
     "On the safe, each number has to be held for one second, so one bad frame can't count. Three numbers, and "
     "if they match the code, the safe opens."),
    ("End", 5, s_end, "And that's how FingerNet works."),
]


def main():
    OUT.mkdir(exist_ok=True)
    path = OUT / "fingernet_movie.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    if not out.isOpened():
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    lines = ["# Voice-over for the stop-action movie", "",
             "Play `movie/fingernet_movie.mp4` and read each line when its scene starts.",
             "About 2.5 words a second fits; say it your own way.", "",
             "| Time | Scene | Say |", "|---|---|---|"]
    index, at = 0, 0
    for name, seconds, draw, say in SCENES:
        lines.append(f"| {at // 60}:{at % 60:02d} | {name} | {say} |")
        for t in range(seconds * FPS):
            f = Frame(index)
            draw(f, t)
            out.write(f.bgr())
            index += 1
        at += seconds
        CARDS.clear()
        print(f"{name}: done")
    out.release()
    lines.append(f"| {at // 60}:{at % 60:02d} | (end) | |")
    (cfg.HERE / "VOICEOVER.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {path} ({at} s) and VOICEOVER.md")


if __name__ == "__main__":
    main()

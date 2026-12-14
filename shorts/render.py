import math, random, subprocess, sys, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from multiprocessing import Pool

W, H, FPS = 1080, 1920, 30
OUT = sys.argv[1]
AUD = sys.argv[2]
FD = "/usr/share/fonts/opentype/inter/"
BLACK = FD + "InterDisplay-Black.otf"
BOLD = FD + "InterDisplay-Bold.otf"
MED = FD + "InterDisplay-Medium.otf"

WHITE = (242, 242, 238)
RED = (230, 40, 52)
TEAL = (110, 210, 200)
GREY = (160, 165, 170)

rng = np.random.default_rng(7)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

# ---------------- backgrounds ----------------
def to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def dark_bg():
    d = np.hypot((xx - W / 2) / W, (yy - H * 0.45) / H)
    v = 22 * np.exp(-d * 3.0) + 5
    a = np.stack([v * 0.8, v * 0.95, v * 1.05], -1)
    return to_img(a)

def eye_bg():
    cx, cy = W / 2, H * 0.46
    a, b = 470, 200
    R = (a * a + b * b) / (2 * b)
    up = np.hypot(xx - cx, yy - (cy - b + R)) < R
    dn = np.hypot(xx - cx, yy - (cy + b - R)) < R
    almond = (up & dn).astype(np.float32)
    almond = np.array(Image.fromarray((almond * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(6))) / 255.0
    # skin / surroundings
    d = np.hypot((xx - cx) / 700, (yy - cy) / 520)
    skin = np.stack([60, 42, 36], -1)[None, None, :] * np.clip(1.1 - d, 0, 1)[..., None] * 0.55
    # sclera with shading
    ed = np.clip(np.hypot((xx - cx) / a, (yy - cy) / b), 0, 1)
    scl = (150 - 110 * ed ** 2)[..., None] * np.array([0.92, 0.95, 1.0])
    # top lid shadow
    lid = np.clip((yy - (cy - b)) / (1.2 * b), 0, 1) ** 0.7
    scl = scl * (0.35 + 0.65 * lid[..., None])
    # iris
    ri = 175
    r = np.hypot(xx - cx, yy - cy)
    ang = np.arctan2(yy - cy, xx - cx)
    streak = 0.75 + 0.25 * np.sin(ang * 47) * np.sin(ang * 13 + 1.3)
    t = np.clip(r / ri, 0, 1)
    iris_col = (np.array([40, 120, 115])[None, None, :] * (1 - t[..., None]) +
                np.array([150, 110, 50])[None, None, :] * (t[..., None] ** 3)) * streak[..., None]
    iris_col *= (0.4 + 0.6 * lid[..., None])
    ring = np.clip((r - ri + 14) / 14, 0, 1)[..., None]
    iris_col = iris_col * (1 - ring * 0.85)
    iris_m = np.clip((ri - r) / 3, 0, 1)[..., None]
    pup_m = np.clip((72 - r) / 3, 0, 1)[..., None]
    eye = scl * (1 - iris_m) + iris_col * iris_m
    eye = eye * (1 - pup_m) + 4 * pup_m
    # highlight
    hl = np.exp(-(((xx - (cx - 55)) / 26) ** 2 + ((yy - (cy - 60)) / 18) ** 2))[..., None] * 255
    eye = eye + hl
    img = skin * (1 - almond[..., None]) + eye * almond[..., None]
    # side key light
    key = np.clip(1.25 - (xx / W) * 0.9, 0.3, 1.2)[..., None]
    img = img * key
    return to_img(img)

def lamp_bg():
    lx, ly = W / 2, 260
    ang = np.abs(np.arctan2(xx - lx, yy - ly + 1e-3))
    cone = np.clip((0.42 - ang) / 0.12, 0, 1) * (yy > ly)
    dist = np.hypot(xx - lx, yy - ly)
    fall = np.exp(-dist / 1700)
    noise = np.array(Image.fromarray((rng.random((H // 8, W // 8)) * 255).astype(np.uint8))
                     .resize((W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(30))) / 255.0
    smoke = 0.7 + 0.6 * noise
    v = cone * fall * smoke * 95 + 6
    img = np.stack([v * 1.05, v * 0.98, v * 0.85], -1)
    # table
    ty = 1450
    table = (yy > ty).astype(np.float32)
    edge = np.exp(-((yy - ty) / 6) ** 2) * np.clip(1 - np.abs(xx - lx) / 520, 0, 1)
    pool = np.exp(-(((xx - lx) / 380) ** 2 + ((yy - ty - 120) / 160) ** 2))
    img = img * (1 - table[..., None]) + table[..., None] * (np.stack([28, 22, 18], -1) * (0.2 + pool[..., None]))
    img += edge[..., None] * np.array([120, 105, 85])
    # lamp shade + bulb
    im = to_img(img)
    dr = ImageDraw.Draw(im)
    dr.line([(lx, 0), (lx, 190)], fill=(30, 30, 30), width=6)
    dr.polygon([(lx - 70, 190), (lx + 70, 190), (lx + 140, 265), (lx - 140, 265)], fill=(22, 24, 24))
    glow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(glow).ellipse([lx - 60, 245, lx + 60, 290], fill=255)
    glow = glow.filter(ImageFilter.GaussianBlur(18))
    im.paste((255, 235, 190), (0, 0), glow)
    return im

def split_bg():
    top = (yy < H / 2)
    v = 14 + 10 * np.exp(-np.abs(yy - H / 2) / 500)
    a = np.where(top[..., None], np.stack([v * 0.7, v * 1.1, v * 1.1], -1),
                 np.stack([v * 1.6, v * 0.5, v * 0.5], -1))
    im = to_img(a)
    ImageDraw.Draw(im).rectangle([80, H // 2 - 2, W - 80, H // 2 + 2], fill=(200, 200, 200))
    return im

def red_bg():
    d = np.hypot((xx - W / 2) / W, (yy - H / 2) / H)
    v = np.exp(-d * 2.5)
    return to_img(np.stack([70 * v + 8, 8 * v + 3, 10 * v + 4], -1))

BG = {}
def init():
    global BG, GRAIN, VIG
    BG = {"dark": dark_bg(), "eye": eye_bg(), "lamp": lamp_bg(), "split": split_bg(), "red": red_bg(),
          "black": Image.new("RGB", (W, H), (0, 0, 0))}
    r = np.random.default_rng(3)
    GRAIN = [(r.standard_normal((H // 2, W // 2)) * 9).astype(np.float32).repeat(2, 0).repeat(2, 1) for _ in range(6)]
    d = np.hypot((xx - W / 2) / (W * 0.75), (yy - H / 2) / (H * 0.75))
    VIG = np.clip(1.15 - d ** 2 * 0.9, 0.15, 1.0)[..., None].astype(np.float32)

def zoomed(img, z, ox=0, oy=0):
    if abs(z - 1) < 1e-3 and ox == 0 and oy == 0:
        return img.copy()
    z = max(z, 1.04) if (ox or oy) else z
    cw, ch = W / z, H / z
    x0 = (W - cw) / 2 + ox
    y0 = (H - ch) / 2 + oy
    return img.resize((W, H), Image.BILINEAR, box=(x0, y0, x0 + cw, y0 + ch))

def clock_layer(t):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    cx, cy, R = W / 2, H * 0.46, 430
    dr.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(200, 200, 200, 70), width=6)
    for i in range(60):
        a = i / 60 * 2 * math.pi
        l = 40 if i % 5 == 0 else 16
        w = 6 if i % 5 == 0 else 3
        dr.line([(cx + math.sin(a) * (R - 20), cy - math.cos(a) * (R - 20)),
                 (cx + math.sin(a) * (R - 20 - l), cy - math.cos(a) * (R - 20 - l))], fill=(220, 220, 220, 80), width=w)
    sec = math.floor(t) + min(1, (t % 1) / 0.08)  # snap ticks
    a = sec / 60 * 2 * math.pi
    dr.line([(cx, cy), (cx + math.sin(a) * (R - 60), cy - math.cos(a) * (R - 60))], fill=(230, 40, 52, 140), width=5)
    dr.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=(230, 40, 52, 160))
    return im

# ---------------- text ----------------
_fc, _tc = {}, {}
def font(path, size):
    k = (path, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(path, size)
    return _fc[k]

def wrap(text, f, maxw):
    lines, cur = [], ""
    for w in text.split(" "):
        tst = (cur + " " + w).strip()
        if f.getlength(tst) <= maxw or not cur:
            cur = tst
        else:
            lines.append(cur); cur = w
    lines.append(cur)
    return lines

def text_img(text, path, size, color, maxw=900, glow=None, spacing=1.08):
    k = (text, path, size, color, maxw, glow)
    if k in _tc:
        return _tc[k]
    f = font(path, size)
    lines = wrap(text, f, maxw)
    asc, desc = f.getmetrics()
    lh = int((asc + desc) * spacing)
    tw = int(max(f.getlength(l) for l in lines)) + 80
    th = lh * len(lines) + 80
    im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        x = (tw - f.getlength(l)) / 2
        dr.text((x, 40 + i * lh), l, font=f, fill=color + (255,))
    # soft shadow / glow
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    gc = glow if glow else (0, 0, 0)
    sh.paste(gc + (200 if not glow else 150,), (0, 0), im.split()[3].filter(ImageFilter.GaussianBlur(14 if not glow else 22)))
    out = Image.alpha_composite(sh, im)
    _tc[k] = out
    return out

def ease_out(x):
    x = max(0, min(1, x)); return 1 - (1 - x) ** 3

def place(frame, timg, cy, scale=1.0, alpha=1.0, dx=0, dy=0):
    if alpha <= 0.01:
        return
    im = timg
    if abs(scale - 1) > 1e-3:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BILINEAR)
    if alpha < 0.999:
        a = im.split()[3].point(lambda p: int(p * alpha))
        im = im.copy(); im.putalpha(a)
    x = int(W / 2 - im.width / 2 + dx)
    y = int(cy - im.height / 2 + dy)
    frame.alpha_composite(im, (x, y))

# Element: (text, t0, t1, cy, font, size, color, anim, glow)
S = []  # scenes: (t0, t1, bg, zoom_from, zoom_to, elements)
def E(text, t0, t1, cy, f=BLACK, size=120, color=WHITE, anim="pop", glow=None, maxw=920):
    return dict(text=text, t0=t0, t1=t1, cy=cy, f=f, size=size, color=color, anim=anim, glow=glow, maxw=maxw)

S = [
    (0.0, 1.7, "eye", 1.25, 1.12, [E("IF SOMEONE LIES TO YOU", 0.0, 1.7, 1380, size=118, anim="hard")]),
    (1.7, 3.6, "red", 1.0, 1.06, [E("DON'T ARGUE.", 1.7, 3.6, 860, size=128, maxw=1000, color=RED, anim="slam", glow=(150, 0, 0)),
                                  E("DO THIS.", 2.55, 3.6, 1040, size=128, anim="slam")]),
    (3.6, 6.6, "lamp", 1.0, 1.07, [E("FBI interrogators call it", 3.6, 6.6, 660, f=MED, size=64, color=GREY, anim="fade"),
                                   E("THE SILENCE TEST", 4.35, 6.6, 920, size=140, anim="slam", glow=(120, 90, 40))]),
    (6.6, 9.3, "dark", 1.0, 1.05, [E("When their answer feels off…", 6.6, 9.3, 700, f=BOLD, size=72, anim="type"),
                                   E("SAY NOTHING.", 7.8, 9.3, 990, size=150, color=RED, anim="slam", glow=(150, 0, 0))]),
    (9.3, 11.6, "eye", 1.0, 1.22, [E("KEEP EYE CONTACT.", 9.4, 11.6, 1400, size=120, anim="pop")]),
    (11.6, 17.0, "clock", 1.0, 1.04, [E("COUNT TO FIVE", 11.6, 17.0, 1520, f=BOLD, size=64, color=GREY, anim="fade")]
        + [E(str(i + 1), 11.6 + i, 12.6 + i, 885, size=420, color=WHITE if i < 4 else RED, anim="count",
             glow=(150, 0, 0) if i == 4 else None) for i in range(5)]),
    (17.0, 20.0, "lamp", 1.06, 1.12, [E("Silence makes a liar", 17.0, 20.0, 820, f=BOLD, size=84, anim="fade"),
                                      E("UNCOMFORTABLE.", 17.8, 20.0, 960, size=108, maxw=1000, color=RED, anim="shake", glow=(150, 0, 0))]),
    (20.0, 23.4, "dark", 1.0, 1.06, [E("Their brain thinks you didn't believe them.", 20.0, 23.4, 900, f=BOLD, size=86, anim="type", maxw=860)]),
    (23.4, 27.6, "red", 1.0, 1.08, [E("SO THEY FILL THE GAP", 23.4, 27.6, 640, size=84, maxw=1000, anim="pop"),
                                    E("MORE DETAILS.", 24.5, 27.6, 860, size=104, anim="shake"),
                                    E("MORE EXCUSES.", 25.3, 27.6, 1010, size=104, anim="shake"),
                                    E("MORE MISTAKES.", 26.1, 27.6, 1160, size=104, color=RED, anim="shake", glow=(150, 0, 0))]),
    (27.6, 32.6, "split", 1.0, 1.0, [E("TRUTH", 27.6, 32.6, 560, size=150, color=TEAL, anim="pop"),
                                     E("just waits.", 28.3, 32.6, 730, f=BOLD, size=78, anim="fade"),
                                     E("LIE", 29.6, 32.6, 1240, size=150, color=RED, anim="slam", glow=(150, 0, 0)),
                                     E("keeps explaining what you never asked.", 30.3, 32.6, 1430, f=BOLD, size=66, anim="type", maxw=860)]),
    (32.6, 35.8, "eye", 1.1, 1.45, [E("The more they talk…", 32.6, 35.8, 1300, f=BOLD, size=84, anim="fade"),
                                    E("THE MORE THEY SHOW YOU.", 33.9, 35.8, 1500, size=96, color=RED, anim="pop", glow=(150, 0, 0))]),
    (35.8, 40.2, "black", 1.0, 1.0, [E("TRY IT. ONCE.", 35.8, 40.2, 760, size=150, anim="slam"),
                                     E("You'll never trust a long answer again.", 37.2, 40.2, 1090, f=BOLD, size=72, color=GREY, anim="type", maxw=840)]),
]
DUR = 40.2
NF = int(DUR * FPS)

def render(fi):
    t = fi / FPS
    sc = next(s for s in S if s[0] <= t < s[1]) if t < S[-1][1] else S[-1]
    t0, t1, bg, z0, z1, els = sc
    p = (t - t0) / (t1 - t0)
    z = z0 + (z1 - z0) * p
    ox = oy = 0
    # impact shake on slams near their start
    for e in els:
        if e["anim"] == "slam" and 0 <= t - e["t0"] < 0.22:
            k = 1 - (t - e["t0"]) / 0.22
            r = random.Random(fi)
            ox, oy = r.uniform(-14, 14) * k, r.uniform(-14, 14) * k
    base = BG["dark" if bg == "clock" else bg]
    frame = zoomed(base, z, ox, oy).convert("RGBA")
    if bg == "lamp":
        fl = 0.82 if (int(t * 13) % 17 == 0) else 1.0
        if fl < 1:
            frame = Image.blend(frame, Image.new("RGBA", (W, H), (0, 0, 0, 255)), 1 - fl)
    if bg == "clock":
        frame.alpha_composite(clock_layer(t - t0))
    for e in els:
        lt = t - e["t0"]
        if lt < 0 or t >= e["t1"]:
            continue
        out = 1.0
        if e["t1"] - t < 0.1 and e["t1"] < t1 - 0.01:
            out = (e["t1"] - t) / 0.1
        text = e["text"]
        anim = e["anim"]
        if anim == "type":
            n = int(len(text) * min(1, lt / max(0.6, len(text) * 0.035)))
            if n <= 0:
                continue
            full = text_img(text, e["f"], e["size"], e["color"], e["maxw"], e["glow"])
            part = text_img(text[:n], e["f"], e["size"], e["color"], e["maxw"], e["glow"])
            # keep layout stable: render partial with same wrapping by padding with invisible remainder
            f = font(e["f"], e["size"])
            lines = wrap(text, f, e["maxw"])
            cnt = n; vis = []
            for l in lines:
                vis.append(l[:max(0, cnt)]); cnt -= len(l) + 1
            img = Image.new("RGBA", full.size, (0, 0, 0, 0))
            dr = ImageDraw.Draw(img)
            asc, desc = f.getmetrics(); lh = int((asc + desc) * 1.08)
            for i, (l, v) in enumerate(zip(lines, vis)):
                x = (full.width - f.getlength(l)) / 2
                dr.text((x, 40 + i * lh), v, font=f, fill=e["color"] + (255,))
            sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
            sh.paste((0, 0, 0, 200), (0, 0), img.split()[3].filter(ImageFilter.GaussianBlur(14)))
            place(frame, Image.alpha_composite(sh, img), e["cy"], 1.0, out)
            continue
        timg = text_img(text, e["f"], e["size"], e["color"], e["maxw"], e["glow"])
        dx = dy = 0
        if anim == "hard":
            s, a = 1.0 + 0.04 * (1 - ease_out(lt / 1.7)), 1.0
        elif anim == "pop":
            k = ease_out(lt / 0.25); s, a = 1.12 - 0.12 * k, k
        elif anim == "slam":
            k = ease_out(lt / 0.14); s, a = 1.6 - 0.6 * k, min(1, lt / 0.06)
        elif anim == "fade":
            k = ease_out(lt / 0.4); s, a = 1.0, k; dy = 20 * (1 - k)
        elif anim == "count":
            k = ease_out(lt / 0.18); s = 1.35 - 0.35 * k - 0.05 * lt; a = min(1, lt / 0.05) * (1 - max(0, (lt - 0.8) / 0.2))
        elif anim == "shake":
            k = ease_out(lt / 0.15); s, a = 1.25 - 0.25 * k, k
            r = random.Random(fi * 31 + hash(text) % 1000)
            dx, dy = r.uniform(-5, 5), r.uniform(-5, 5)
        place(frame, timg, e["cy"], s, a * out, dx, dy)
    arr = np.asarray(frame.convert("RGB"), dtype=np.float32)
    arr = arr * VIG + GRAIN[fi % len(GRAIN)][..., None]
    # flash on slam starts
    for e in els:
        if e["anim"] == "slam" and 0 <= t - e["t0"] < 0.07:
            arr = arr * 0.6 + 255 * 0.4 * (1 if e["color"] != RED else np.array([1, 0.3, 0.3]))
    # fade from black at very start / to black at end
    if t > DUR - 0.5:
        arr *= max(0, (DUR - t) / 0.5)
    return np.clip(arr, 0, 255).astype(np.uint8).tobytes()

# ---------------- audio ----------------
SR = 44100
def audio():
    n = int(DUR * SR) + SR
    tt = np.arange(n) / SR
    out = np.zeros(n)
    r = np.random.default_rng(1)
    def env_at(points):
        xs, ys = zip(*points); return np.interp(tt, xs, ys)
    # drone
    lfo = 0.6 + 0.4 * np.sin(2 * np.pi * 0.11 * tt)
    drone = (np.sin(2 * np.pi * 55 * tt) + 0.6 * np.sin(2 * np.pi * 82.4 * tt + 0.5) +
             0.35 * np.sin(2 * np.pi * 110.3 * tt) + 0.2 * np.sin(2 * np.pi * 164.8 * tt)) * lfo
    nz = r.standard_normal(n)
    k = np.ones(400) / 400
    rumble = np.convolve(nz, k, mode="same") * 6
    dvol = env_at([(0, 0.0), (0.05, 0.22), (11.5, 0.22), (11.7, 0.0), (16.95, 0.0), (17.0, 0.3), (35.7, 0.3), (35.8, 0.0), (36.0, 0.12), (39.8, 0.12), (DUR, 0), (n / SR, 0)])
    out += (drone * 0.5 + rumble) * dvol
    # rising tension 20-35.7
    rise = np.sin(2 * np.pi * (220 * tt + 6 * (tt - 20) ** 2 * (tt > 20)) ) * 0.04 * np.clip((tt - 20) / 15, 0, 1) * (tt < 35.7)
    out += rise
    def hit(t0, vol=1.0, f=45):
        i = int(t0 * SR); L = int(1.6 * SR)
        x = np.arange(L) / SR
        fs = f + 90 * np.exp(-x * 18)
        ph = 2 * np.pi * np.cumsum(fs) / SR
        s = np.sin(ph) * np.exp(-x * 2.6) + np.convolve(r.standard_normal(L), np.ones(30) / 30, "same") * np.exp(-x * 9) * 1.5
        out[i:i + L] += s[:len(out) - i] * vol
    def tick(t0, vol=0.5):
        i = int(t0 * SR); L = int(0.05 * SR); x = np.arange(L) / SR
        s = r.standard_normal(L) * np.exp(-x * 160) + np.sin(2 * np.pi * 2400 * x) * np.exp(-x * 120)
        out[i:i + L] += s * vol
    def beat(t0, vol=0.8):
        for dt, v in ((0, 1.0), (0.22, 0.7)):
            i = int((t0 + dt) * SR); L = int(0.3 * SR); x = np.arange(L) / SR
            s = np.sin(2 * np.pi * (48 + 30 * np.exp(-x * 30)) * x) * np.exp(-x * 14)
            out[i:i + L] += s * vol * v
    def whoosh(t0, dur=0.5, vol=0.35):
        i = int((t0 - dur) * SR); L = int(dur * SR); x = np.linspace(0, 1, L)
        s = np.convolve(r.standard_normal(L), np.ones(12) / 12, "same") * (x ** 2) * 3
        out[max(0, i):i + L] += s[-(min(L, i + L)):] * vol if i >= 0 else 0
    hit(0.0, 0.9)
    hit(1.7, 1.0); hit(2.55, 0.8)
    whoosh(3.6); hit(4.35, 1.0, 40)
    whoosh(6.6); hit(7.8, 0.9)
    whoosh(9.3, 0.4, 0.25)
    for i in range(5):
        tick(11.6 + i, 0.55 if i < 4 else 0.8)
    for i in range(10):
        tick(11.6 + i * 0.5 + 0.5, 0.18)
    hit(17.0, 1.0, 38)
    for b in np.arange(17.8, 35.6, 0.85 - 0.0):
        beat(b, 0.55 + 0.35 * (b - 17.8) / 18)
    whoosh(23.4); whoosh(27.6); hit(29.6, 0.8)
    whoosh(32.6)
    hit(35.8, 1.1, 36)
    out = np.tanh(out * 1.3) * 0.85
    out = out[:int(DUR * SR)]
    st = np.stack([out, np.roll(out, 90) * 0.97], -1)
    data = (st * 32767).astype(np.int16)
    with wave.open(AUD, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(data.tobytes())

if __name__ == "__main__":
    only = sys.argv[3] if len(sys.argv) > 3 else None
    init()
    if only == "stills":
        for tsec in [0.5, 2.8, 5.5, 8.5, 10.5, 14.3, 18.8, 22, 26.8, 31.5, 34.8, 38.5]:
            Image.frombytes("RGB", (W, H), render(int(tsec * FPS))).resize((360, 640)).save(f"{OUT}_{tsec}.png")
        sys.exit()
    audio()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-i", AUD, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", OUT],
                          stdin=subprocess.PIPE)
    with Pool(4, initializer=init) as pool:
        for i, b in enumerate(pool.imap(render, range(NF), chunksize=4)):
            ff.stdin.write(b)
            if i % 150 == 0:
                print("frame", i, "/", NF, flush=True)
    ff.stdin.close(); ff.wait()
    print("done", ff.returncode)

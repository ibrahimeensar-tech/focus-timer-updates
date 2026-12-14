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

# ---------------- script / timeline ----------------
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
VODIR = os.environ.get("VODIR", "/tmp/claude-0/s/558213600039/scratchpad/tts/clips")
RG = (150, 0, 0)

def E(text, p=None, off=0.0, cy=960, f=BLACK, size=120, color=WHITE, anim="pop", glow=None, maxw=920):
    return dict(text=text, p=p, off=off, cy=cy, f=f, size=size, color=color, anim=anim, glow=glow, maxw=maxw)

# (bg, zoom_from, zoom_to, [(phrase, gap_after)], fixed_duration_or_None, elements)
SPEC = [
    ("eye", 1.25, 1.12, [("If someone lies to you...", 0.1)], None,
     [E("IF SOMEONE LIES TO YOU", p=0, cy=1380, size=118, anim="hard")]),
    ("red", 1.0, 1.06, [("Don't argue.", 0.05), ("Just do this.", 0.25)], None,
     [E("DON'T ARGUE.", p=0, cy=860, size=128, maxw=1000, color=RED, anim="slam", glow=RG),
      E("DO THIS.", p=1, cy=1040, size=128, anim="slam")]),
    ("lamp", 1.0, 1.07, [("F.B.I. interrogators call it...", 0.1), ("the silence test.", 0.15),
                         ("And almost nobody survives it.", 0.3)], None,
     [E("FBI interrogators call it", p=0, cy=660, f=MED, size=64, color=GREY, anim="fade"),
      E("THE SILENCE TEST", p=1, cy=920, size=140, anim="slam", glow=(120, 90, 40)),
      E("almost nobody survives it.", p=2, cy=1180, f=BOLD, size=62, color=GREY, anim="fade")]),
    ("dark", 1.0, 1.05, [("When their answer feels off...", 0.1), ("say nothing.", 0.35)], None,
     [E("When their answer feels off…", p=0, cy=700, f=BOLD, size=72, anim="type"),
      E("SAY NOTHING.", p=1, cy=990, size=150, color=RED, anim="slam", glow=RG)]),
    ("eye", 1.0, 1.22, [("Keep eye contact.", 0.15), ("And count to five, in your head.", 0.3)], None,
     [E("KEEP EYE CONTACT.", p=0, cy=1400, size=120, anim="pop"),
      E("count to five, in your head.", p=1, cy=1610, f=BOLD, size=60, color=GREY, anim="fade")]),
    ("clock", 1.0, 1.04, [], 5.2,
     [E("COUNT TO FIVE", off=0.0, cy=1520, f=BOLD, size=64, color=GREY, anim="fade")] +
     [E(str(i + 1), off=0.1 + i, cy=885, size=420, color=WHITE if i < 4 else RED, anim="count",
        glow=RG if i == 4 else None) for i in range(5)]),
    ("lamp", 1.06, 1.12, [("Silence makes a liar...", 0.05), ("uncomfortable.", 0.35)], None,
     [E("Silence makes a liar", p=0, cy=820, f=BOLD, size=84, anim="fade"),
      E("UNCOMFORTABLE.", p=1, cy=960, size=108, maxw=1000, color=RED, anim="shake", glow=RG)]),
    ("dark", 1.0, 1.06, [("Their brain thinks you didn't believe them.", 0.3)], None,
     [E("Their brain thinks you didn't believe them.", p=0, cy=900, f=BOLD, size=86, anim="type", maxw=860)]),
    ("red", 1.0, 1.08, [("So they fill the gap.", 0.15), ("More details.", 0.05), ("More excuses.", 0.05),
                        ("More mistakes.", 0.4)], None,
     [E("SO THEY FILL THE GAP", p=0, cy=640, size=84, maxw=1000, anim="pop"),
      E("MORE DETAILS.", p=1, cy=860, size=104, anim="shake"),
      E("MORE EXCUSES.", p=2, cy=1010, size=104, anim="shake"),
      E("MORE MISTAKES.", p=3, cy=1160, size=104, color=RED, anim="shake", glow=RG)]),
    ("split", 1.0, 1.0, [("Someone telling the truth...", 0.05), ("just waits.", 0.3), ("A liar...", 0.05),
                         ("keeps explaining what you never asked.", 0.4)], None,
     [E("TRUTH", p=0, cy=560, size=150, color=TEAL, anim="pop"),
      E("just waits.", p=1, cy=730, f=BOLD, size=78, anim="fade"),
      E("LIE", p=2, cy=1240, size=150, color=RED, anim="slam", glow=RG),
      E("keeps explaining what you never asked.", p=3, cy=1430, f=BOLD, size=66, anim="type", maxw=860)]),
    ("eye", 1.1, 1.45, [("The more they talk...", 0.15), ("the more they show you.", 0.5)], None,
     [E("The more they talk…", p=0, cy=1300, f=BOLD, size=84, anim="fade"),
      E("THE MORE THEY SHOW YOU.", p=1, cy=1500, size=96, color=RED, anim="pop", glow=RG)]),
    ("black", 1.0, 1.0, [("Try it once...", 0.3), ("and you'll never trust a long answer again.", 1.0)], None,
     [E("TRY IT. ONCE.", p=0, cy=760, size=150, anim="slam"),
      E("You'll never trust a long answer again.", p=1, cy=1090, f=BOLD, size=72, color=GREY, anim="type", maxw=840)]),
]

def phrases():
    out = []
    for si, sc in enumerate(SPEC):
        for pi, (txt, gap) in enumerate(sc[3]):
            out.append((f"{si:02d}_{pi}", txt))
    return out

S, VO = [], []  # VO: (start_time, clip_path)
def build():
    global S, DUR, NF
    durs = json.load(open(os.path.join(VODIR, "durs.json")))
    t = 0.0
    S = []
    for si, (bg, z0, z1, ph, fixed, els) in enumerate(SPEC):
        st = t
        starts, lens = [], []
        if fixed:
            t += fixed
        for pi, (txt, gap) in enumerate(ph):
            key = f"{si:02d}_{pi}"
            starts.append(t); lens.append(durs[key])
            VO.append((t, os.path.join(VODIR, key + ".wav")))
            t += durs[key] + gap
        out = []
        for e in els:
            e = dict(e)
            e["t0"] = (starts[e["p"]] if e["p"] is not None else st) + e["off"]
            e["tdur"] = lens[e["p"]] if e["p"] is not None else 1.0
            e["t1"] = t
            out.append(e)
        S.append((st, t, bg, z0, z1, out))
    DUR = t + 0.4
    NF = int(DUR * FPS)

def render(fi):
    t = fi / FPS
    sc = next((s for s in S if s[0] <= t < s[1]), S[-1])
    t0, t1, bg, z0, z1, els = sc
    p = min(1, (t - t0) / (t1 - t0))
    z = z0 + (z1 - z0) * p
    ox = oy = 0
    for e in els:
        if e["anim"] == "slam" and 0 <= t - e["t0"] < 0.22:
            k = 1 - (t - e["t0"]) / 0.22
            r = random.Random(fi)
            ox, oy = r.uniform(-14, 14) * k, r.uniform(-14, 14) * k
    base = BG["dark" if bg == "clock" else bg]
    frame = zoomed(base, z, ox, oy).convert("RGBA")
    if bg == "lamp" and int(t * 13) % 17 == 0:
        frame = Image.blend(frame, Image.new("RGBA", (W, H), (0, 0, 0, 255)), 0.18)
    if bg == "clock":
        frame.alpha_composite(clock_layer(t - t0))
    for e in els:
        lt = t - e["t0"]
        if lt < 0:
            continue
        text, anim = e["text"], e["anim"]
        if anim == "type":
            n = int(len(text) * min(1, lt / max(0.4, e["tdur"] * 0.9)))
            if n <= 0:
                continue
            f = font(e["f"], e["size"])
            full = text_img(text, e["f"], e["size"], e["color"], e["maxw"], e["glow"])
            lines = wrap(text, f, e["maxw"])
            cnt = n; vis = []
            for l in lines:
                vis.append(l[:max(0, cnt)]); cnt -= len(l) + 1
            img = Image.new("RGBA", full.size, (0, 0, 0, 0))
            dr = ImageDraw.Draw(img)
            asc, desc = f.getmetrics(); lh = int((asc + desc) * 1.08)
            for i, (l, v) in enumerate(zip(lines, vis)):
                dr.text(((full.width - f.getlength(l)) / 2, 40 + i * lh), v, font=f, fill=e["color"] + (255,))
            sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
            sh.paste((0, 0, 0, 200), (0, 0), img.split()[3].filter(ImageFilter.GaussianBlur(14)))
            place(frame, Image.alpha_composite(sh, img), e["cy"], 1.0, 1.0)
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
            if lt > 1.0:
                continue
            k = ease_out(lt / 0.18); s = 1.35 - 0.35 * k - 0.05 * lt; a = min(1, lt / 0.05) * (1 - max(0, (lt - 0.8) / 0.2))
        elif anim == "shake":
            k = ease_out(lt / 0.15); s, a = 1.25 - 0.25 * k, k
            r = random.Random(fi * 31 + len(text))
            dx, dy = r.uniform(-5, 5), r.uniform(-5, 5)
        place(frame, timg, e["cy"], s, a, dx, dy)
    arr = np.asarray(frame.convert("RGB"), dtype=np.float32)
    arr = arr * VIG + GRAIN[fi % len(GRAIN)][..., None]
    for e in els:
        if e["anim"] == "slam" and 0 <= t - e["t0"] < 0.07:
            arr = arr * 0.6 + 255 * 0.4 * (1 if e["color"] != RED else np.array([1, 0.3, 0.3]))
    if t > DUR - 0.5:
        arr *= max(0, (DUR - t) / 0.5)
    return np.clip(arr, 0, 255).astype(np.uint8).tobytes()

# ---------------- audio ----------------
SR = 44100
def read_wav(p):
    with wave.open(p) as w:
        d = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768
        if w.getnchannels() == 2:
            d = d.reshape(-1, 2).mean(1)
    return d

def audio():
    n = int(DUR * SR)
    tt = np.arange(n) / SR
    out = np.zeros(n)
    r = np.random.default_rng(1)
    # voice track
    vo = np.zeros(n)
    for st, path in VO:
        d = read_wav(path); i = int(st * SR)
        vo[i:i + len(d)] += d[:n - i]
    vo = vo / (np.abs(vo).max() + 1e-9) * 0.95
    # ducking envelope from voice activity
    act = np.convolve(np.abs(vo), np.ones(2205) / 2205, "same") > 0.01
    act = np.convolve(act.astype(float), np.ones(8820) / 8820, "same")
    duck = 1 - 0.6 * np.clip(act * 3, 0, 1)
    sc = {s[2]: None for s in S}
    clock = next(s for s in S if s[2] == "clock")
    final = S[-1]
    lfo = 0.6 + 0.4 * np.sin(2 * np.pi * 0.11 * tt)
    drone = (np.sin(2 * np.pi * 55 * tt) + 0.6 * np.sin(2 * np.pi * 82.4 * tt + 0.5) +
             0.35 * np.sin(2 * np.pi * 110.3 * tt) + 0.2 * np.sin(2 * np.pi * 164.8 * tt)) * lfo
    rumble = np.convolve(r.standard_normal(n), np.ones(400) / 400, "same") * 6
    pts = [(0, 0.0), (0.05, 0.22), (clock[0], 0.22), (clock[0] + 0.2, 0.0), (clock[1] - 0.05, 0.0), (clock[1], 0.3),
           (final[0] - 0.05, 0.3), (final[0], 0.0), (final[0] + 0.3, 0.12), (DUR - 0.5, 0.12), (DUR, 0)]
    xs, ys = zip(*pts)
    out += (drone * 0.5 + rumble) * np.interp(tt, xs, ys) * duck
    def hit(t0, vol=1.0, f=45):
        i = int(t0 * SR); L = min(int(1.6 * SR), n - i)
        if L <= 0: return
        x = np.arange(L) / SR
        ph = 2 * np.pi * np.cumsum(f + 90 * np.exp(-x * 18)) / SR
        s = np.sin(ph) * np.exp(-x * 2.6) + np.convolve(r.standard_normal(L), np.ones(30) / 30, "same") * np.exp(-x * 9) * 1.5
        out[i:i + L] += s * vol
    def tick(t0, vol=0.5):
        i = int(t0 * SR); L = int(0.05 * SR); x = np.arange(L) / SR
        out[i:i + L] += (r.standard_normal(L) * np.exp(-x * 160) + np.sin(2 * np.pi * 2400 * x) * np.exp(-x * 120)) * vol
    def beat(t0, vol=0.8):
        for dt, v in ((0, 1.0), (0.22, 0.7)):
            i = int((t0 + dt) * SR); L = min(int(0.3 * SR), n - i)
            if L <= 0: continue
            x = np.arange(L) / SR
            out[i:i + L] += np.sin(2 * np.pi * (48 + 30 * np.exp(-x * 30)) * x) * np.exp(-x * 14) * vol * v
    def whoosh(t0, dur=0.45, vol=0.3):
        i = int((t0 - dur) * SR); L = int(dur * SR)
        if i < 0: return
        x = np.linspace(0, 1, L)
        out[i:i + L] += np.convolve(r.standard_normal(L), np.ones(12) / 12, "same") * x ** 2 * 3 * vol
    hit(0.0, 0.8)
    for k, s in enumerate(S):
        if k: whoosh(s[0])
        for e in s[5]:
            if e["anim"] == "slam":
                hit(e["t0"], 0.75, 42)
    for i in range(5):
        tick(clock[0] + 0.1 + i, 0.55 if i < 4 else 0.8)
        tick(clock[0] + 0.6 + i, 0.18)
    hit(clock[1], 0.9, 38)
    b = clock[1] + 0.8
    while b < final[0] - 0.3:
        beat(b, 0.45 + 0.3 * (b - clock[1]) / (final[0] - clock[1])); b += 0.85
    hit(final[0], 1.0, 36)
    music = np.tanh(out * 1.3) * 0.55
    mix = np.tanh((music + vo * 1.0) * 1.1) * 0.92
    st = np.stack([mix, mix], -1)
    with wave.open(AUD, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((st * 32767).astype(np.int16).tobytes())

def make_vo():
    from kokoro_onnx import Kokoro
    import soundfile as sf
    os.makedirs(VODIR, exist_ok=True)
    tdir = os.path.dirname(VODIR)
    k = Kokoro(os.path.join(tdir, "kokoro.onnx"), os.path.join(tdir, "voices.bin"))
    durs = {}
    for key, txt in phrases():
        s, sr = k.create(txt, voice="am_michael", speed=0.88, lang="en-us")
        raw = os.path.join(VODIR, key + "_raw.wav"); sf.write(raw, s, sr)
        dst = os.path.join(VODIR, key + ".wav")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", raw, "-af",
                        f"asetrate={sr}*0.93,aresample={sr},atempo={1/0.93:.4f},"
                        "silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
                        "silenceremove=start_periods=1:start_threshold=-45dB,areverse,"
                        "highpass=f=70,equalizer=f=180:t=q:w=1:g=3,acompressor=threshold=-18dB:ratio=3,"
                        "aecho=0.8:0.4:35:0.12",
                        "-ar", str(SR), "-ac", "1", dst], check=True)
        durs[key] = read_wav(dst).size / SR
        print(key, round(durs[key], 2), txt)
    json.dump(durs, open(os.path.join(VODIR, "durs.json"), "w"), indent=1)

def init_all():
    init(); build()

if __name__ == "__main__":
    mode = sys.argv[3] if len(sys.argv) > 3 else None
    if mode == "vo":
        make_vo(); sys.exit()
    init_all()
    print("duration", round(DUR, 2))
    if mode == "stills":
        for s in S:
            for e in s[5]:
                pass
        ts = [s[0] + (s[1] - s[0]) * 0.85 for s in S]
        for tsec in ts:
            Image.frombytes("RGB", (W, H), render(int(tsec * FPS))).resize((360, 640)).save(f"{OUT}_{tsec:.2f}.png")
        sys.exit()
    audio()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-i", AUD, "-c:v", "libx264", "-preset", "slow", "-crf", "26",
                           "-maxrate", "12M", "-bufsize", "24M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                           "-shortest", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
    with Pool(4, initializer=init_all) as pool:
        for i, b in enumerate(pool.imap(render, range(NF), chunksize=4)):
            ff.stdin.write(b)
            if i % 300 == 0:
                print("frame", i, "/", NF, flush=True)
    ff.stdin.close(); ff.wait()
    print("done", ff.returncode)

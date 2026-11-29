"""Bolum 11: Domino yarisi (Kodla Gorelim, video 11)
5 domino hatti, ayni mesafe (880 px), farkli aralik (merkezden merkeze, domino boyu H katindan): 0,3 / 0,5 / 0,8 / 1,05 / 1,2.
Fizik: pymunk (2B kati cisim), gercek olcege yakin (H=60 px ~ 4,8 cm -> g = 12000 px/sn^2), dt = 1/1200.
Ayni itis (ilk dominonun ustune 200 impuls), ayni surtunme (0,6). Olcut (sonuctan ONCE belirlendi):
son dominonun 45 dereceyi gectigi an. Hat son dominoya ulasmazsa "durdu". Renkler yalnizca hatti ayirir.
Eşik: bisection ile devrilebilen en genis aralik bulunur (videoda "yaklasik" olarak soylenir).
Kullanim: python domino_yarisi.py <cikti_klasoru> [frames]"""
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pymunk
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from tts import synth  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/domino"); TMP.mkdir(exist_ok=True)
W, H_PX, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 11

# ---------------- fizik ----------------
H = 60.0; T = 9.0; TRACK = 880.0; X0 = 40.0
G = 12000.0; PDT = 1 / 1200; IMPULSE = 200.0; FRIC = 0.6
TMAX = 3.5; SAMPLE = 10                     # her 10 adimda bir ornek -> 120 Hz
SPACINGS = [0.3, 0.5, 0.8, 1.05, 1.2]
NL = len(SPACINGS)
FALL_DEG = 45.0

def run(sp_h, tmax=TMAX, record=False):
    sp = pymunk.Space(); sp.gravity = (0, -G); sp.iterations = 30
    fl = pymunk.Segment(sp.static_body, (-50, 0), (TRACK + 300, 0), 2); fl.friction = FRIC; sp.add(fl)
    s = sp_h * H; n = int(TRACK // s) + 1; doms = []
    for i in range(n):
        b = pymunk.Body(1.0, pymunk.moment_for_box(1.0, (T, H))); b.position = (X0 + i * s, H / 2 + 2)
        sh = pymunk.Poly.create_box(b, (T, H)); sh.friction = FRIC; sp.add(b, sh); doms.append(b)
    doms[0].apply_impulse_at_world_point((IMPULSE, 0), (doms[0].position.x, doms[0].position.y + H / 2))
    fall = {}; rec = []; t = 0.0; k = 0; rest_t = None
    while t < tmax:
        sp.step(PDT); t += PDT; k += 1
        for i, b in enumerate(doms):
            if i not in fall and abs(b.angle) > math.radians(FALL_DEG):
                fall[i] = t
        if record and k % SAMPLE == 0:
            rec.append([(b.position.x, b.position.y, b.angle) for b in doms])
        if fall and rest_t is None and t > max(fall.values()) + 0.15:
            if all(abs(b.velocity.x) < 2 and abs(b.angular_velocity) < 0.2 for b in doms):
                rest_t = t
    return n, fall, (np.array(rec) if record else None), rest_t

LANES = []
for sp_h in SPACINGS:
    n, fall, rec, rest_t = run(sp_h, record=True)
    done = len(fall) == n
    LANES.append(dict(sp=sp_h, n=n, fall=fall, rec=rec, done=done, rest_t=rest_t,
                      finish=fall.get(n - 1) if done else None, reached=len(fall)))
    print(f"aralik {sp_h}: {n} domino, devrilen {len(fall)}, bitis {LANES[-1]['finish']}, durma {rest_t}")
K = LANES[0]["rec"].shape[0]

# beklenen yapi (anlatim buna dayanir)
fin = [L["finish"] for L in LANES]
assert all(f is not None for f in fin[:4]) and not LANES[4]["done"], "beklenen: ilk 4 hat biter, 5. durur"
assert abs(fin[0] - fin[1]) < 0.02 and abs(fin[2] - fin[0]) < 0.15 and fin[3] > fin[2] + 0.4, fin
assert LANES[4]["reached"] <= 3

# esik: devrilebilen en genis aralik (bisection)
lo, hi = 1.05, 1.2
for _ in range(9):
    mid = (lo + hi) / 2
    nn, ff, _, _ = run(mid, tmax=4.0)
    if len(ff) == nn:
        lo = mid
    else:
        hi = mid
THRESH = (lo + hi) / 2
print("esik (boy kati):", round(THRESH, 3))
assert 1.05 < THRESH < 1.2

# ---------------- gorsel ----------------
INK = (236, 240, 252)
AMBER = (251, 191, 36)
FD = "/usr/share/fonts/truetype/dejavu/"
def font(sz, bold=True):
    return ImageFont.truetype(FD + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), sz)
def center(d, y, text, f, fill, x0=0, x1=W):
    w = d.textlength(text, font=f)
    d.text(((x0 + x1) / 2 - w / 2, y), text, font=f, fill=fill)
def fmt(xv, nd=2):
    return f"{xv:.{nd}f}".replace(".", ",")
def ease(x_):
    x_ = max(0.0, min(1.0, x_)); return x_ * x_ * (3 - 2 * x_)

ONES = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
def tr_dec(x, nd=2):
    s = f"{x:.{nd}f}"; a, b = s.split(".")
    return " ".join([ONES[int(a)] if int(a) < 10 else a, "virgül"] + [ONES[int(c)] for c in b])

COLS = [(56, 189, 248), (244, 114, 182), (250, 204, 21), (74, 222, 128), (251, 146, 60)]
YB = [500 + 245 * i for i in range(NL)]               # hat taban cizgileri
SX = 50                                               # sim x -> ekran x
rng = np.random.default_rng(11)
bg = Image.new("RGBA", (W, H_PX), (14, 17, 32, 255)); bd = ImageDraw.Draw(bg)
bd.rounded_rectangle((270, 36, 810, 92), 28, fill=(30, 41, 80), outline=AMBER, width=3)
center(bd, 46, f"KODLA GÖRELİM · BÖLÜM {BOLUM}", font(31), AMBER)
for i in range(NL):
    y = YB[i]
    bd.rectangle((30, y, W - 30, y + 10), fill=(40, 46, 72))
    # bitis cizgisi (damali)
    fx = SX + X0 + TRACK
    for q in range(6):
        bd.rectangle((fx, y - 70 + q * 12, fx + 8, y - 58 + q * 12), fill=(255, 255, 255) if q % 2 == 0 else (30, 30, 40))

# ---------------- anlatim ----------------
SLOW = 4
RACE0 = 0.6
tf = [f for f in fin[:4]]
TEXTS = [
    "Beş domino hattı, aynı mesafe, farklı boşluk. Biri hiç devrilmedi. Hangisi önce biter?",
    f"Boşluk sıfır virgül üçten sıfır virgül sekize çıksa da süre aynı kaldı: {tr_dec(tf[0])}, {tr_dec(tf[1])}, {tr_dec(tf[2])} saniye.",
    f"Daha seyrekte yavaşladı: {tr_dec(tf[3])}. En seyrek hat ilk dominoda durdu. Eşik, domino boyunun {tr_dec(THRESH)} katı.",
    "Sence en geniş boşluk kaç boy? Yorumlara yaz. Yarın sabah altıda, Bölüm on iki: her domino bir buçuk kat büyük.",
]
def load_wav(p):
    out = TMP / (p.stem + "_44.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(p), "-ar", str(SR), "-ac", "1", str(out)], check=True)
    with wave.open(str(out)) as w:
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return raw.astype(np.float32) / 32768.0
clips = []
for i, tx in enumerate(TEXTS):
    wp = TMP / f"v{i}.wav"
    synth(tx, wp, "fahrettin")
    clips.append(load_wav(wp))
dur = [len(c) / SR for c in clips]

RACE_END = RACE0 + max(fin[:4]) * SLOW
starts = [0.2]
starts.append(starts[0] + dur[0] + 0.25)
starts.append(max(starts[1] + dur[1] + 0.25, RACE_END - 1.0))
V_Q = starts[2] + dur[2] + 0.35
starts.append(V_Q)
TOTAL = starts[3] + dur[3] + 1.6
NFR = int(TOTAL * FPS)
for i in range(len(TEXTS)):
    print(f"anlatim {i}: {starts[i]:.1f}-{starts[i] + dur[i]:.1f}")
print("yaris", RACE0, "-", round(RACE_END, 1), "toplam", round(TOTAL, 1), "sn")
assert TOTAL < 58

def lane_state(i, vt):
    k = int(max(0.0, (vt - RACE0) / SLOW) * 120)
    return LANES[i]["rec"][min(k, K - 1)]

def rect_poly(x, y, ang, yb):
    c, s = math.cos(ang), math.sin(ang)
    pts = []
    for dx, dy in ((-T / 2, -H / 2), (T / 2, -H / 2), (T / 2, H / 2), (-T / 2, H / 2)):
        rx, ry = x + dx * c - dy * s, y + dx * s + dy * c
        pts.append((SX + rx, yb - ry))
    return pts

def render(vt):
    img = bg.copy(); d = ImageDraw.Draw(img)
    center(d, 112, "BİRİ HİÇ DEVRİLMEDİ", font(66), INK)
    center(d, 212, "5 hat · aynı mesafe · farklı boşluk", font(44), AMBER)
    s_sim = max(0.0, (vt - RACE0) / SLOW)
    center(d, 290, f"gerçek süre: {fmt(min(s_sim, TMAX))} sn  ({SLOW}× yavaş çekim)", font(34), (190, 200, 235))
    for i in range(NL):
        L = LANES[i]; yb = YB[i]
        st = lane_state(i, vt)
        for j in range(L["n"]):
            x, y, ang = st[j]
            d.polygon(rect_poly(x, y, ang, yb), fill=COLS[i], outline=(255, 255, 255))
        d.text((50, yb - 150), f"boşluk {fmt(L['sp'], 2)} boy", font=font(32), fill=COLS[i])
        d.text((50 + 330, yb - 144), f"{L['n']} domino", font=font(26, False), fill=(170, 184, 222))
        if L["done"] and s_sim >= L["finish"]:
            t_ = f"{fmt(L['finish'])} sn"
            d.text((W - 50 - d.textlength(t_, font=font(36)), yb - 152), t_, font=font(36), fill=(255, 255, 255))
        elif (not L["done"]) and L["rest_t"] is not None and s_sim >= L["rest_t"]:
            t_ = f"{L['reached']}. dominoda DURDU"
            d.text((W - 50 - d.textlength(t_, font=font(36)), yb - 152), t_, font=font(36), fill=(255, 120, 120))
    # ozet seridi
    if vt >= starts[2] and vt < V_Q:
        a_ = ease((vt - starts[2]) / 0.3)
        ov = Image.new("RGBA", (W, H_PX), (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
        od.rounded_rectangle((50, 1560, 1030, 1690), 28, fill=(250, 204, 21, int(245 * a_)))
        img = Image.alpha_composite(img, ov); d = ImageDraw.Draw(img)
        if a_ > 0.8:
            center(d, 1572, "boşluk 0,3 → 0,8: süre hemen hemen aynı", font(36), (24, 20, 8))
            center(d, 1626, f"devrilebilen en geniş boşluk ≈ {fmt(THRESH)} boy", font(36), (24, 20, 8))
    if vt >= V_Q:
        b = ease((vt - V_Q) / 0.4)
        ov = Image.new("RGBA", (W, H_PX), (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
        od.rounded_rectangle((30, 340, 1050, 1690), 36, fill=(14, 17, 32, int(255 * b)))
        img = Image.alpha_composite(img, ov); d = ImageDraw.Draw(img)
        if b > 0.5:
            center(d, 420, "Devrilebilen en", font(76), (255, 255, 255), 30, 1050)
            center(d, 515, "geniş boşluk?", font(76), AMBER, 30, 1050)
            center(d, 650, "1,05 boy çalıştı, 1,2 boy çalışmadı", font(40), (255, 255, 255), 30, 1050)
            center(d, 725, "Tahminini yorumlara yaz", font(46), AMBER, 30, 1050)
            d.line((130, 840, 950, 840), fill=(60, 70, 110), width=3)
            center(d, 890, "YARIN SABAH 06:00", font(54), (56, 189, 248), 30, 1050)
            center(d, 975, f"BÖLÜM {BOLUM + 1}", font(86), AMBER, 30, 1050)
            center(d, 1095, "Her domino bir öncekinden", font(50), INK, 30, 1050)
            center(d, 1160, "1,5 kat büyük", font(62), INK, 30, 1050)
            center(d, 1300, f"Bölüm {BOLUM - 1}: Dünya tüneline hava koydum", font(28, False), (150, 164, 205), 30, 1050)
            center(d, 1345, "2B fizik modeli (pymunk): aynı itiş, aynı sürtünme", font(24, False), (130, 144, 185), 30, 1050)
    else:
        center(d, 1705, "2B fizik modeli: aynı itiş, aynı sürtünme. Aralık: domino merkezleri arası", font(22, False), (130, 144, 185))
    return img.convert("RGB")

# ---------------- ses (ozgun sentez) ----------------
def pluck(freq, dur_, vol, decay=14.0):
    nn = int(dur_ * SR); t = np.arange(nn) / SR
    w = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 10)
    env = np.exp(-t * decay); env[:40] *= np.linspace(0, 1, 40)
    return (w * env * vol).astype(np.float32)
def blip(freq, dur_, vol):
    nn = int(dur_ * SR); t = np.arange(nn) / SR
    w = np.sign(np.sin(2 * np.pi * freq * t)) * 0.6 + 0.4 * np.sin(2 * np.pi * freq * t)
    env = np.exp(-t * 9); env[:30] *= np.linspace(0, 1, 30)
    return (w * env * vol).astype(np.float32)
def click(freq, vol, rg):
    nn = int(0.05 * SR); t = np.arange(nn) / SR
    noise = rg.standard_normal(nn) * np.exp(-t * 150)
    tone = np.sin(2 * np.pi * freq * t) * np.exp(-t * 90)
    return ((0.6 * noise + tone) * vol).astype(np.float32)
def place(buf, t, clip):
    s0 = int(t * SR)
    if s0 < 0 or s0 >= len(buf):
        return
    e = min(len(buf), s0 + len(clip))
    buf[s0:e] += clip[:e - s0]
def mtof(m): return 440.0 * 2 ** ((m - 69) / 12)

mix_len = int((TOTAL + 0.5) * SR)
voice = np.zeros(mix_len, dtype=np.float32); spans = []
for st, c in zip(starts, clips):
    place(voice, st, c); spans.append((st, st + len(c) / SR))

sfx = np.zeros(mix_len, dtype=np.float32)
crng = np.random.default_rng(5)
BASE = [2300, 1900, 1600, 1300, 1050]
for i, L in enumerate(LANES):
    for j, tfall in L["fall"].items():
        place(sfx, RACE0 + tfall * SLOW - 0.05, click(BASE[i] * (1 + 0.04 * crng.standard_normal()), 0.10, crng))
    if L["done"]:
        place(sfx, RACE0 + L["finish"] * SLOW, pluck(mtof(72 + [0, 2, 4, 7, 9][i]), 0.9, 0.05, decay=4))
    elif L["rest_t"] is not None:
        place(sfx, RACE0 + L["rest_t"] * SLOW, blip(mtof(40), 0.5, 0.10))
place(sfx, V_Q, pluck(mtof(64), 1.2, 0.06, decay=3))

music = np.zeros(mix_len, dtype=np.float32)
beat = 60.0 / 112
prog = [0, -4, -7, -2]
t = 0.0; bar = 0
while t < TOTAL:
    root = 40 + prog[bar % 4]
    for q in range(4):
        place(music, t + q * beat, blip(mtof(root), 0.3, 0.05) if q % 2 == 0 else blip(mtof(root + 12), 0.16, 0.02))
    for q in range(8):
        place(music, t + q * beat / 2, pluck(mtof(root + 24 + [0, 3, 7, 12][q % 4]), 0.22, 0.010, decay=16))
    t += 4 * beat; bar += 1
duck = np.ones(mix_len, dtype=np.float32)
for a_, b_ in spans:
    duck[int(max(0, a_ - 0.1) * SR):int((b_ + 0.2) * SR)] = 0.35
duck = np.convolve(duck, np.ones(2205) / 2205, mode="same")
mix = voice * 1.0 + sfx * (0.7 + 0.3 * (1 - duck)) + music * duck
mix = np.tanh(mix * 1.1) * 0.95
mix[int(TOTAL * SR):] = 0
wavp = TMP / "mix.wav"
with wave.open(str(wavp), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix[:int(TOTAL * SR)] * 32767).astype(np.int16).tobytes())

# ---------------- video ----------------
if len(sys.argv) > 2 and sys.argv[2] == "frames":
    for ts in [0.1, 1.5, 3.5, RACE_END + 0.3, starts[2] + 2.0, V_Q + 1.0]:
        render(ts).save(TMP / f"f_{ts:.1f}.png")
    print("kareler kaydedildi"); sys.exit()
silent = TMP / "silent.mp4"
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H_PX}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                       "-pix_fmt", "yuv420p", str(silent)], stdin=subprocess.PIPE)
for f in range(NFR):
    ff.stdin.write(render(f / FPS).tobytes())
    if f % 150 == 0:
        print("kare", f, "/", NFR, flush=True)
ff.stdin.close(); ff.wait()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wavp), "-c:v", "copy",
                "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(OUT / "video.mp4")], check=True)
print("tamam", round(TOTAL, 1), "sn")

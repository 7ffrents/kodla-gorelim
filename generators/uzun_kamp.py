"""UZUN BOLUM 3 (yatay 1920x1080, ~50 sn, 3B, komedi, zincirleme): "Kamp gecesi, cadirda ates: duman dolmadan nasil isinirsin?"
Zincir: cadirda ates (duman doldurur, tilki kacar) -> catiya delik (yagmur girer, ates soner) -> deligi tencere kapakla kapat (duman cikamaz) -> boru + sapka = baca.
Gercek modeller (calisma aninda indirilir, depoda YOK): Fox (Khronos glTF-Sample-Assets, PixelMannen CC0 + tomkranis CC-BY), RobotExpressive (Tomas Laulhe CC0), erkek karakter man3d.Man (CC0).
Kullanim: python uzun_kamp.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]"""
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools")); sys.path.insert(0, str(HERE))
from tts import synth  # noqa: E402
import music  # noqa: E402
from engine3d import Engine, T, S, Rx, Ry, Rz, post  # noqa: E402
from man3d import Man  # noqa: E402
import glbload  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PREV = "--prev" in sys.argv
STILL = None
if "--still" in sys.argv:
    i = sys.argv.index("--still"); STILL = (float(sys.argv[i + 1]), sys.argv[i + 2])
TMP = Path("/tmp/uzun3"); TMP.mkdir(exist_ok=True)
MDL = Path("/tmp/mdl"); MDL.mkdir(exist_ok=True)
W, H, FPS, SR = 1920, 1080, 30, 44100
RW, RH = (960, 540) if PREV else (1920, 1080)
UZUN_NO = 3

# ---------------- modelleri indir ----------------
def fetch(name, url):
    p = MDL / name
    if not p.exists() or p.stat().st_size < 1000:
        subprocess.run(["curl", "-sL", "-o", str(p), url], check=True)
    return p
FOX = fetch("Fox.glb", "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Fox/glTF-Binary/Fox.glb")
ROBOT = fetch("RobotExpressive.glb", "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/RobotExpressive/RobotExpressive.glb")

# ---------------- yardimcilar ----------------
V = lambda *a: np.array(a, float)
def ease(x):
    x = max(0.0, min(1.0, x)); return x * x * (3 - 2 * x)
def lerp(a, b, k): return a + (b - a) * k
def seg(t, a, b): return max(0.0, min(1.0, (t - a) / max(1e-6, b - a)))
def pop(t, t0, dur=0.35):
    k = seg(t, t0, t0 + dur)
    if k <= 0: return 0.0
    return 1 - (1 - k) ** 3 + 0.28 * math.sin(k * math.pi) * (1 - k) * 2
def ballistic(p0, p1, k, peak):
    k = max(0.0, min(1.0, k)); p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    return V(lerp(p0[0], p1[0], k), lerp(p0[1], p1[1], k) + 4 * peak * k * (1 - k), lerp(p0[2], p1[2], k))
def fac_z(dx, dz): return Ry(math.atan2(dx, dz))        # yerel +z -> (dx,dz)  (Man, Robot)
def lerp_v(a, b, k): return np.asarray(a, float) * (1 - k) + np.asarray(b, float) * k
def path_at(pts, t):
    if t <= pts[0][0]: return np.asarray(pts[0][1], float)
    if t >= pts[-1][0]: return np.asarray(pts[-1][1], float)
    i = 0
    while i < len(pts) - 2 and t > pts[i + 1][0]: i += 1
    a, b = pts[i], pts[i + 1]; h = b[0] - a[0]; u = (t - a[0]) / h
    pa = pts[i - 1] if i > 0 else a; pb = pts[i + 2] if i + 2 < len(pts) else b
    m0 = (np.asarray(b[1], float) - np.asarray(pa[1], float)) / max(1e-3, b[0] - pa[0])
    m1 = (np.asarray(pb[1], float) - np.asarray(a[1], float)) / max(1e-3, pb[0] - a[0])
    u2, u3 = u * u, u * u * u
    return ((2 * u3 - 3 * u2 + 1) * np.asarray(a[1], float) + (u3 - 2 * u2 + u) * h * m0 +
            (-2 * u3 + 3 * u2) * np.asarray(b[1], float) + (u3 - u2) * h * m1)
_orig_project = Engine.project
def _safe_project(self, pt):
    v = self.VP @ np.array([pt[0], pt[1], pt[2], 1.0])
    if v[3] <= 0.05: return (-99999.0, -99999.0)
    return ((v[0] / v[3] + 1) * 0.5 * self.W, (1 - (v[1] / v[3] + 1) * 0.5) * self.H)
Engine.project = _safe_project

# ---------------- senaryo + TTS ----------------
SCENES = [
    ("fahrettin", "Gece kampındasın. Soğuk, çok soğuk. O zaman çadırın içinde ateş yakarsın.",
     "Gece kampındasın. *Soğuk,* çok *soğuk.* O zaman çadırın içinde _ateş_ yakarsın."),
    ("fahrettin", "Ama duman çadırı doldurur. Tilki kaçar, sen öksürürsün. O zaman robota çadırın tepesine delik açtırırsın.",
     "Ama *duman çadırı doldurur.* Tilki *kaçar,* sen *öksürürsün.* O zaman _robota_ çadırın tepesine _delik_ açtırırsın."),
    ("fahrettin", "Ama delikten yağmur girer. Ateş söner. O zaman deliğe tencere kapak yaparsın. Ama duman çıkamaz, yine çadır dolar.",
     "Ama delikten *yağmur girer.* Ateş *söner.* O zaman deliğe _tencere kapak_ yaparsın. Ama *duman çıkamaz,* yine çadır *dolar.*"),
    ("fahrettin", "O zaman tencereyi uzun bir boruyla yukarı kaldırırsın. Duman yukarı çıkar, yağmur girmez, ateş yanar.",
     "O zaman tencereyi uzun bir _boruyla_ yukarı kaldırırsın. Duman *yukarı çıkar,* yağmur *girmez,* ateş yanar."),
    ("fahrettin", "Tebrikler! Bacayı icat ettin. Tilki geri geldi, sen de ısındın. Sen olsan ne icat ederdin? Yorumlara yaz.",
     "Tebrikler! _Bacayı_ icat ettin. Tilki geri geldi, sen de *ısındın.* Sen olsan ne icat ederdin? Yorumlara yaz."),
]
def parse(s):
    toks = []; cur = ""; fl = ""; red = teal = False
    for ch in s:
        if ch == "*": red = not red; continue
        if ch == "_": teal = not teal; continue
        if ch == " ":
            if cur: toks.append((cur, fl)); cur = ""
            continue
        if not cur: fl = "r" if red else ("t" if teal else "")
        cur += ch
    if cur: toks.append((cur, fl))
    return " ".join(w for w, _ in toks), toks
def load_wav(p):
    out = TMP / (p.stem + "_44.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(p), "-ar", str(SR), "-ac", "1", str(out)], check=True)
    with wave.open(str(out)) as w:
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return raw.astype(np.float32) / 32768.0
CL = []
t_cur = 2.2
for i, (voice, say, show) in enumerate(SCENES):
    wp = TMP / f"s{i + 1}.wav"
    if not wp.exists(): synth(say, wp, voice, "dolgun")
    a = load_wav(wp)
    idx = np.where(np.abs(a) > 0.02)[0]
    lead = idx[0] / SR if len(idx) else 0.0
    tail = idx[-1] / SR if len(idx) else len(a) / SR
    clean, toks = parse(show)
    wts = [len(w) + 1.5 + (3.0 if w[-1] in ".,:!?" else 0.0) for w, _ in toks]
    tot = sum(wts); tb = []; acc = 0.0
    for wgt in wts:
        tb.append((lead + (tail - lead) * acc / tot, lead + (tail - lead) * (acc + wgt) / tot)); acc += wgt
    CL.append(dict(text=clean, toks=toks, tb=tb, audio=a, dur=len(a) / SR, start=t_cur))
    t_cur += len(a) / SR + (1.8 if i < 4 else 0.0)
S1, S2, S3, S4, S5 = [c["start"] for c in CL]
D1, D2, D3, D4, D5 = [c["dur"] for c in CL]
TOTAL = S5 + D5 + 4.2
NFR = int(TOTAL * FPS)
print("TOTAL", round(TOTAL, 1), [round(c["start"], 1) for c in CL])
# ---------------- motor + modeller ----------------
eng = Engine(RW, RH)
def loadprop(key, path, size):
    parts = glbload.load_parts(str(path)); lo, hi = glbload.bounds(parts); ext = hi - lo
    eng.add_mesh(key, parts, S(size / ext[1]) @ T(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2))
loadprop("robot", ROBOT, 1.7)
loadprop("fox", FOX, 0.95)
MAN = Man(eng, "man", height=1.9)
rng0 = np.random.default_rng(7)

# ---------------- kamp ----------------
TW, TH, TL = 2.4, 3.0, 2.1            # cadir yari genislik, yukseklik, yari uzunluk
PAN = math.atan2(TW, TH)               # panel egimi
HOLE = V(0.45, 3.0 * (1 - 0.45 / 2.4), 0.4)   # catidaki delik (sag panel)
FIRE = V(0.45, 0.0, 0.4)
MANP = V(-0.9, 0.0, 0.4)
R_TOP = V(0.0, 3.0, 0.4)               # robot: cati sirti (sirt cizgisi)
FOX_IN = V(1.45, 0.0, 1.25)
STARS = [(rng0.uniform(-60, 60), rng0.uniform(14, 45), rng0.uniform(-70, -35)) for _ in range(46)]
TREES = []
for k in range(15):
    a = k * 2 * math.pi / 15 + rng0.uniform(-0.2, 0.2); r = rng0.uniform(13, 19)
    TREES.append((r * math.cos(a), r * math.sin(a), rng0.uniform(1.1, 1.6)))
SMK = []
for _ in range(44):
    x = rng0.uniform(-1.9, 1.9); ymax = 3.0 * (1 - abs(x) / TW) - 0.35
    SMK.append((x, rng0.uniform(0.5, max(0.8, ymax)), rng0.uniform(-1.7, 1.8), rng0.uniform(0.45, 0.8), rng0.uniform(0, 6.28)))
RAIN = [(rng0.uniform(-8, 8), rng0.uniform(-6, 6), rng0.uniform(0, 1)) for _ in range(110)]

def camp(e, t):
    e.draw("rbox", T(0, -0.3, 0) @ S(60, 0.6, 60), "#2b5e3d", mat=1, spec=0.05)
    e.draw("cyl", T(0, 0.01, 0) @ S(17, 0.04, 17), "#3a7a4a", mat=1, spec=0.05, cast=False)
    e.draw("cyl", T(0, 0.03, 0.2) @ S(7.5, 0.04, 6.5), "#6b5238", mat=1, spec=0.05, cast=False)
    for (tx, tz, ts) in TREES:
        e.draw("cyl", T(tx, 1.0 * ts, tz) @ S(0.5 * ts, 2.0 * ts, 0.5 * ts), "#6b4a2e")
        for j, (rw, yy) in enumerate(((3.2, 2.3), (2.5, 3.6), (1.7, 4.8))):
            e.draw("sphere", T(tx, yy * ts, tz) @ S(rw * ts, 1.9 * ts, rw * ts), "#1f6b3f" if j % 2 else "#2a7d49")
    for (sx, sy, sz) in STARS:
        e.draw("sphere", T(sx, sy, sz) @ S(0.22), "#fffbe0", emissive=1.0, cast=False)
    e.draw("sphere", T(-16, 17, -30) @ S(3.2), "#fff6cf", emissive=1.0, cast=False)
    # cadir tabani, mat, kutuk, sirt cantasi, fener
    e.draw("rbox", T(0, 0.06, 0) @ S(2 * TW, 0.1, 2 * TL), "#c9a36b", spec=0.05, cast=False)
    e.draw("rbox", T(-1.3, 0.13, -1.0) @ S(1.5, 0.1, 0.9), "#3f6fb5", spec=0.05, cast=False)
    e.draw("rbox", T(-1.3, 0.2, -1.0) @ S(0.7, 0.14, 0.45), "#f4efe6", spec=0.05, cast=False)
    e.draw("cyl", T(MANP[0], 0.26, MANP[2]) @ Rx(math.pi / 2) @ S(0.5, 1.5, 0.5), "#7a5233")
    e.draw("cyl", T(MANP[0], 0.26, MANP[2] + 0.76) @ Rx(math.pi / 2) @ S(0.44, 0.04, 0.44), "#caa070", cast=False)
    e.draw("rbox", T(1.8, 0.4, -1.3) @ S(0.8, 0.8, 0.55), "#2f9e8f", spec=0.2)
    e.draw("rbox", T(1.8, 0.85, -1.3) @ S(0.6, 0.3, 0.45), "#23786d", spec=0.2, cast=False)
    e.draw("cyl", T(-1.8, 0.25, 1.7) @ S(0.3, 0.4, 0.3), "#444b57", spec=0.4)
    e.draw("sphere", T(-1.8, 0.62, 1.7) @ S(0.34, 0.3, 0.34), "#ffe08a", emissive=0.9, cast=False)
    # odun yigini disarida
    for j in range(4):
        e.draw("cyl", T(4.1, 0.2 + 0.34 * (j // 2), 3.6 + 0.4 * (j % 2) - 0.2 * (j // 2)) @ Rz(math.pi / 2) @ S(0.34, 1.1, 0.34), "#7a5233")
    # ates cukuru tasi
    for j in range(9):
        a = j * 2 * math.pi / 9
        e.draw("sphere", T(FIRE[0] + 0.62 * math.cos(a), 0.17, FIRE[2] + 0.62 * math.sin(a)) @ S(0.3, 0.22, 0.3), "#8a8f98", spec=0.1)
    for j in range(3):
        e.draw("cyl", T(*(FIRE + V(0, 0.22, 0))) @ Ry(j * 1.05) @ Rz(math.pi / 2 - 0.12) @ S(0.17, 0.9, 0.17), "#4a3020" if fire_i(t) < 0.05 else "#7a4a26")

# ---------------- zaman fonksiyonlari ----------------
T_FIRE = S1 + D1 * 0.62
T_FOX = S2 + 2.4
T_RWALK = S2 + D2 * 0.40
T_RJUMP = S2 + D2 * 0.72
T_HOLE = S2 + D2 + 0.25
T_RAIN = T_HOLE + 0.4
T_OUT = S3 + D3 * 0.30
T_LID = S3 + D3 * 0.60
T_RELIT = S3 + D3 * 0.73
T_CH0 = S4 + 0.5
T_CH1 = S4 + 2.0
T_FOXBACK = S5 + 0.3
SMOKE_PTS = [(0, 0), (S2 + 0.4, 0), (S2 + 3.8, 1.0), (T_HOLE, 1.0), (T_HOLE + 2.0, 0.15), (T_OUT, 0.1), (T_OUT + 0.8, 0.0), (T_RELIT, 0.0),
             (S4 + 0.3, 1.0), (T_CH1, 1.0), (T_CH1 + 2.5, 0.0), (TOTAL + 5, 0.0)]
TEMP_PTS = [(0, -6), (T_FIRE, -6), (S2, 8), (T_HOLE + 1, 10), (T_OUT, 10), (T_OUT + 2.5, -4), (T_RELIT, -4), (S4, 12), (S5, 20), (TOTAL + 5, 22)]
def smoke_lv(t): return float(np.interp(t, [p[0] for p in SMOKE_PTS], [p[1] for p in SMOKE_PTS]))
def temp_c(t): return float(np.interp(t, [p[0] for p in TEMP_PTS], [p[1] for p in TEMP_PTS]))
def fire_i(t):
    if t < T_FIRE: return 0.0
    if t < T_OUT: return pop(t, T_FIRE, 0.5)
    if t < T_RELIT: return max(0.0, 1.0 - seg(t, T_OUT, T_OUT + 0.4))
    return pop(t, T_RELIT, 0.5)
def hole_open(t): return t >= T_HOLE
def lid_k(t):                       # kapak: 0 yok, 1 deligin ustunde
    if t < T_LID: return 0.0
    return pop(t, T_LID, 0.35)
def chim_h(t):                      # baca yuksekligi
    return 2.0 * ease(seg(t, T_CH0, T_CH1))

def fire_draw(e, t):
    f = fire_i(t)
    if f <= 0.02: return
    fl = 1.0 + 0.12 * math.sin(t * 17) + 0.08 * math.sin(t * 29 + 1)
    for (dx, dz, sx, sy, c, em) in ((0.0, 0.0, 0.5, 1.6, "#ff5a1f", 0.9), (0.22, 0.1, 0.32, 1.1, "#ff7a1f", 0.9), (-0.2, -0.12, 0.3, 1.0, "#ff7a1f", 0.9),
                                    (0.0, 0.0, 0.3, 1.1, "#ffb42a", 1.0), (0.05, 0.02, 0.15, 0.7, "#fff0a0", 1.0)):
        k2 = fl * (1.0 + 0.15 * math.sin(t * 21 + dx * 9))
        e.draw("sphere", T(FIRE[0] + dx * f, 0.2 + 0.5 * sy * f * k2, FIRE[2] + dz * f) @ Rz(0.12 * math.sin(t * 13 + dz * 7)) @ S(sx * f, sy * f * k2, sx * f), c, emissive=em, cast=False)
    r = np.random.default_rng(int(t * 24) % 53)
    for j in range(5):
        p = FIRE + V(r.uniform(-0.3, 0.3), 0.9 + r.uniform(0, 1.3), r.uniform(-0.3, 0.3))
        e.draw("sphere", T(*p) @ S(0.05 * f), "#ffd24a", emissive=1.0, cast=False)

def tent_alpha(e, t):
    """seffaf cadir (en sonda cizilir)."""
    pl = math.sqrt(TW ** 2 + TH ** 2)
    for sg in (-1, 1):
        e.draw("rbox", T(sg * TW / 2, TH / 2, 0) @ Rz(sg * PAN) @ S(0.06, pl, 2 * TL), "#f2872e", alpha=0.42, depth_write=False, cast=False)
    e.draw("rbox", T(0, TH * 0.4, -TL) @ S(2 * TW * 0.72, TH * 0.8, 0.05), "#e06f1c", alpha=0.45, depth_write=False, cast=False)
    # on kapi acik: cerceve cubuklari
    for sg in (-1, 1):
        e.draw("rbox", T(sg * TW / 2, TH / 2, TL) @ Rz(sg * PAN) @ S(0.1, pl, 0.1), "#5a3d2a", cast=False)
        e.draw("rbox", T(sg * TW / 2, TH / 2, -TL) @ Rz(sg * PAN) @ S(0.1, pl, 0.1), "#5a3d2a", cast=False)
    e.draw("rbox", T(0, TH, 0) @ S(0.12, 0.12, 2 * TL + 0.2), "#5a3d2a", cast=False)

def hole_draw(e, t):
    if not hole_open(t): return
    n = V(3.0, 2.4, 0) / math.sqrt(9 + 5.76)
    k = pop(t, T_HOLE, 0.3)
    p = HOLE + n * 0.04
    e.draw("cyl", T(*p) @ Rz(-0.896) @ S(0.62 * k, 0.05, 0.62 * k), "#14151c", cast=False)

def lid_chim_draw(e, t):
    n = V(3.0, 2.4, 0) / math.sqrt(9 + 5.76)
    ch = chim_h(t)
    if ch > 0.02:
        top = HOLE + V(0, ch * 0.85, 0)
        e.draw("cyl", T(*(HOLE + V(0, ch * 0.42, 0))) @ S(0.34, ch * 0.9, 0.34), "#9aa3ad", spec=0.7)
        e.draw("cyl", T(*(top + V(0, 0.05, 0))) @ S(0.4, 0.1, 0.4), "#7e8791", spec=0.7)
        # tencere kapak sapka (baca ustunde, ayaklarla)
        for sx, sz in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            e.draw("cyl", T(top[0] + sx * 0.2, top[1] + 0.22, top[2] + sz * 0.2) @ S(0.05, 0.3, 0.05), "#5a6068", cast=False)
        e.draw("cyl", T(top[0], top[1] + 0.42, top[2]) @ S(0.85, 0.12, 0.85), "#d9dde3", spec=0.8)
        e.draw("sphere", T(top[0], top[1] + 0.55, top[2]) @ S(0.14), "#2b2f38", spec=0.5)
    elif lid_k(t) > 0.01:
        k = lid_k(t); p = HOLE + n * (0.08 + 0.0 * k)
        e.draw("cyl", T(*p) @ Rz(-0.896) @ S(0.9 * k, 0.1, 0.9 * k), "#d9dde3", spec=0.8)
        e.draw("sphere", T(*(p + n * 0.1)) @ S(0.16 * k), "#2b2f38", spec=0.5)

def smoke_alpha(e, t):
    lv = smoke_lv(t)
    n = int(lv * len(SMK))
    for j in range(n):
        x, y, z, r, ph = SMK[j]
        e.draw("sphere", T(x + 0.15 * math.sin(t * 0.9 + ph), y + 0.1 * math.sin(t * 1.3 + ph), z) @ S(r, r * 0.8, r), "#6f747c", alpha=0.5, depth_write=False, cast=False)
    # delikten / bacadan cikan duman
    leak = hole_open(t) and fire_i(t) > 0.2 and lid_k(t) < 0.5
    if chim_h(t) > 0.3 and fire_i(t) > 0.2: leak = True
    if leak:
        base = HOLE + V(0, chim_h(t) * 0.85 + 0.2, 0)
        for j in range(9):
            u = ((t * 0.55 + j / 9.0) % 1.0)
            p = base + V(0.5 * u + 0.15 * math.sin(j * 2 + t), 0.2 + 2.2 * u, 0.12 * math.sin(j * 3))
            rr = 0.22 + 0.5 * u
            e.draw("sphere", T(*p) @ S(rr), "#aab0b8", alpha=0.4 * (1 - 0.7 * u), depth_write=False, cast=False)

def rain_draw(e, t):
    if t < T_RAIN: return
    amp = min(1.0, seg(t, T_RAIN, T_RAIN + 1.0))
    for j, (x, z, ph) in enumerate(RAIN):
        y = 9.0 - ((t * 13.0 + ph * 9.0) % 9.5)
        if abs(x) < TW and abs(z) < TL and y < TH * (1 - abs(x) / TW) + 0.1: continue
        if j > amp * len(RAIN): continue
        e.draw("box", T(x, y, z) @ Rz(0.12) @ S(0.018, 0.4, 0.018), "#bfe2ff", emissive=0.7, cast=False)
    # delikten iceri giren damlalar
    if hole_open(t) and lid_k(t) < 0.3 and chim_h(t) < 0.1:
        for j in range(7):
            u = ((t * 1.7 + j / 7.0) % 1.0)
            p = lerp_v(HOLE + V(-0.1, 0, 0), FIRE + V(0, 0.8, 0), u)
            e.draw("sphere", T(*p) @ S(0.07, 0.16, 0.07), "#bfe2ff", emissive=0.7, cast=False)

def steam(e, t):
    if T_OUT < t < T_OUT + 1.6:
        k = (t - T_OUT) / 1.6
        for j in range(7):
            p = FIRE + V(0.25 * math.sin(j * 2.1 + t * 2), 0.5 + 1.6 * k * (0.5 + 0.1 * j), 0.25 * math.cos(j * 1.7))
            e.draw("sphere", T(*p) @ S(0.3 + 0.35 * k), "#d8dde4", alpha=0.5 * (1 - k), depth_write=False, cast=False)

# ---------------- fox / robot ----------------
FOX_PATH = [(T_FOX, FOX_IN), (T_FOX + 0.9, V(1.8, 0, 3.0)), (T_FOX + 2.6, V(6.5, 0, 5.4)), (T_FOX + 4.0, V(11.0, 0, 7.0))]
FOX_BACK = [(T_FOXBACK, V(11.0, 0, 7.0)), (T_FOXBACK + 1.8, V(5.0, 0, 5.0)), (T_FOXBACK + 3.0, V(1.8, 0, 3.0)), (T_FOXBACK + 3.7, FOX_IN)]
def fox_state(t):
    if t < T_FOX: return FOX_IN, V(-1, 0, -0.3), "sit"
    if t < FOX_PATH[-1][0]:
        p = path_at(FOX_PATH, t); q = path_at(FOX_PATH, t + 0.15); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(1, 0, 0)), "run"
    if t < T_FOXBACK: return V(11.0, 0, 7.0), V(1, 0, 0), "off"
    if t < FOX_BACK[-1][0]:
        p = path_at(FOX_BACK, t); q = path_at(FOX_BACK, t + 0.15); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(-1, 0, 0)), "run"
    return FOX_IN, V(-1, 0, -0.3), "sit"
def fox_draw(e, t):
    p, d, mode = fox_state(t)
    if mode == "off": return
    bob = 0.1 * abs(math.sin(t * 14)) if mode == "run" else 0.0
    e.draw_mesh("fox", T(p[0], bob, p[2]) @ fac_z(d[0], d[2]), spec=0.1)

ROB_IN = V(9.0, 0, 4.5)
ROB_STAND = V(3.7, 0, 1.6)
def robot_state(t):
    """konum, yon, mod: off | walk | jump | hammer | roof"""
    if t < T_RWALK: return ROB_IN, V(-1, 0, 0), "off"
    if t < T_RJUMP:
        k = ease(seg(t, T_RWALK, T_RJUMP)); p = lerp_v(ROB_IN, ROB_STAND, k)
        return p, V(-1, 0, -0.3), "walk"
    if t < T_RJUMP + 0.8:
        k = seg(t, T_RJUMP, T_RJUMP + 0.8); p = ballistic(ROB_STAND, R_TOP + V(0, 0.02, 0), ease(k), 1.3)
        return p, V(-1, 0, 0.1), "jump"
    return R_TOP, V(-0.2, 0, 1.0), ("hammer" if t < T_HOLE + 0.2 else "roof")
def robot_draw(e, t):
    p, d, mode = robot_state(t)
    if mode == "off": return
    M = T(*p) @ fac_z(d[0], d[2])
    bob = wob = 0.0; tilt = 0.0
    if mode == "walk": bob = 0.12 * abs(math.sin(t * 11)); wob = 0.08 * math.sin(t * 11)
    if mode == "hammer": tilt = 0.45 * abs(math.sin(t * 9)); bob = 0.05 * abs(math.sin(t * 9))
    if mode == "roof" and T_LID - 0.5 < t < T_LID + 0.6: tilt = 0.3
    if mode == "roof" and T_CH0 - 0.2 < t < T_CH1 + 0.3: tilt = -0.15 * math.sin(t * 8); bob = 0.05 * abs(math.sin(t * 10))
    if mode == "roof" and t > S5 + 0.3: wob = 0.1 * math.sin(t * 6)
    e.draw_mesh("robot", M @ T(0, bob, 0) @ Rx(tilt) @ Rz(wob), spec=0.2, tint=(1.5, 1.5, 1.5))

def hole_bits(e, t):
    if not (T_HOLE <= t < T_HOLE + 0.7): return
    r = np.random.default_rng(3); k = t - T_HOLE
    for i in range(14):
        d = r.standard_normal(3); d = d / np.linalg.norm(d); d[1] = abs(d[1]) + 0.3
        p = HOLE + V(0.2, 0.3, 0) + d * 1.7 * (0.4 + r.random()) * k - V(0, 3.0 * k * k, 0)
        e.draw("box", T(*p) @ Rx(i + t * 9) @ S(0.1, 0.1, 0.1), "#f2872e", emissive=0.4, cast=False)

# ---------------- erkek karakter ----------------
def man_draw(e, t):
    MAN.sit(0.5, hip_z=-0.05)
    cold = fire_i(t) < 0.3
    cough = (S2 + 2.0 < t < S2 + D2 * 0.7) or (T_LID + 0.5 < t < S4 + 0.6) and smoke_lv(t) > 0.5
    if cough:
        MAN.pose_arms(left=(0.25, 0.1, 0.45), right=(-0.2, 0.4, 0.4)); MAN.look(0.35 * math.sin(t * 13), 0.1)
    elif cold:
        sh = 0.04 * math.sin(t * 28)
        MAN.pose_arms(left=(-0.15 + sh, -0.3, 0.38), right=(0.15 - sh, -0.3, 0.38)); MAN.look(0.1 * math.sin(t * 22), 0.2)
    else:
        MAN.pose_arms(left=(0.25, -0.25, 0.5), right=(-0.25, -0.25, 0.5)); MAN.look(0.15 * math.sin(t * 1.3), 0.0)
    MAN.push()
    expr = -0.5 if (cold or cough) else (0.6 if t > S4 + 3.0 else 0.2)
    MAN.draw(T(*MANP) @ Ry(math.pi / 2), expr=expr, eyes=1.25 if cough else (0.8 if cold else 1.0))

def sparkles(e, t, t0, pos, n=26, dur=1.4, rad=3.0):
    if t < t0 or t > t0 + dur: return
    k = (t - t0) / dur; r = np.random.default_rng(5)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); b = r.uniform(0.3, 1.3)
        p = V(pos[0] + math.cos(a) * rad * k * b, pos[1] + 1.0 + 2.5 * k * r.uniform(0.3, 1.0) - 2.0 * k * k, pos[2] + math.sin(a) * rad * k * b)
        e.draw("sphere", T(*p) @ S(0.24 * (1 - k) + 0.04), ["#ffe066", "#7ff7ff", "#ff7bd5", "#9bf6a2"][i % 4], 1.0, cast=False)

def world(t):
    camp(eng, t); fire_draw(eng, t); fox_draw(eng, t); robot_draw(eng, t); man_draw(eng, t); hole_draw(eng, t)
    lid_chim_draw(eng, t); hole_bits(eng, t); rain_draw(eng, t)
    sparkles(eng, t, S5 + 2.2, V(0.0, 0.5, 1.0), rad=3.5)
    # seffaflar en sonda
    tent_alpha(eng, t); smoke_alpha(eng, t); steam(eng, t)

# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
WPS = [
    K(0.0, (6.5, 3.4, 9.5), (0.0, 1.2, 0.3), 50),
    K(S1 + D1 * 0.35, (-4.5, 2.8, 7.5), (0.0, 1.1, 0.3), 48),
    K(S1 + D1 * 0.70, (-1.5, 2.0, 5.8), (0.3, 0.9, 0.4), 44),
    K(S1 + D1 + 0.5, (3.5, 2.8, 6.2), (0.3, 1.0, 0.4), 48),
    K(S2 + 0.6, (4.5, 2.6, 6.0), (0.2, 1.3, 0.5), 50),
    K(S2 + 2.6, (5.8, 2.4, 5.2), (0.8, 1.2, 1.2), 48),
    K(S2 + D2 * 0.55, (7.0, 4.2, 7.5), (1.5, 1.5, 1.2), 52),
    K(S2 + D2 * 0.85, (7.5, 5.0, 8.0), (0.4, 2.4, 0.4), 52),
    K(S3 + 0.2, (-7.5, 5.2, 8.5), (0.3, 2.4, 0.4), 52),
    K(S3 + D3 * 0.35, (-3.0, 3.0, 4.6), (0.3, 1.0, 0.4), 48),
    K(S3 + D3 * 0.62, (7.5, 5.0, 7.5), (0.4, 2.4, 0.4), 50),
    K(S3 + D3 * 0.9, (-1.0, 2.2, 6.0), (0.0, 1.5, 0.3), 52),
    K(S4 + 0.2, (-8.0, 4.5, 7.5), (0.0, 2.4, 0.4), 52),
    K(S4 + 2.5, (7.0, 4.5, 9.0), (0.4, 2.6, 0.4), 52),
    K(S4 + 5.0, (-2.0, 7.0, 8.5), (0.4, 2.2, 0.4), 56),
    K(S5 + 0.2, (5.0, 2.8, 7.0), (0.5, 1.0, 1.0), 52),
    K(S5 + 2.5, (-1.5, 2.6, 6.0), (0.0, 1.0, 0.6), 50),
    K(TOTAL + 0.5, (-6.0, 4.5, 9.0), (0.4, 2.0, 0.2), 54),
]
WPS.sort(key=lambda w: w[0])
def cam_at(t):
    tt = max(WPS[0][0], min(WPS[-1][0], t))
    eye = path_at([(w[0], w[1]) for w in WPS], tt); tgt = path_at([(w[0], w[2]) for w in WPS], tt)
    fov = float(path_at([(w[0], np.array([w[3]])) for w in WPS], tt)[0])
    eye = eye + V(0.05 * math.sin(t * 1.9), 0.04 * math.sin(t * 2.7 + 1), 0.05 * math.sin(t * 1.3 + 2))
    return eye, tgt, fov
FD = "/usr/share/fonts/truetype/dejavu/"
FB = {}
def fnt(sz):
    if sz not in FB: FB[sz] = ImageFont.truetype(FD + "DejaVuSans-Bold.ttf", sz)
    return FB[sz]
INK = (240, 244, 255); AMBER = (251, 191, 36); TEAL = (45, 226, 210); RED = (255, 77, 77)
def center(d, y, text, f, fill, x0=0, x1=W, stroke=0, sfill=(0, 0, 0)):
    w = d.textlength(text, font=f)
    d.text(((x0 + x1) / 2 - w / 2, y), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=sfill)
STAGES = [
    (0.0, "SORUN: DONDURUCU SOĞUK", "çadırın içinde ateş yakarsın"),
    (S1 + D1 * 0.6, "ÇÖZÜM 1: ÇADIRDA ATEŞ", "ama duman toplanır"),
    (S2, "SORUN: ÇADIR DUMAN DOLDU", "tilki kaçtı, sen öksürüyorsun"),
    (S2 + D2 * 0.62, "ÇÖZÜM 2: ÇATIDA DELİK", "robot açıyor"),
    (S3, "SORUN: YAĞMUR GİRİYOR", "ateş söndü"),
    (S3 + D3 * 0.55, "ÇÖZÜM 3: TENCERE KAPAK", "ama duman çıkamaz"),
    (S4, "ÇÖZÜM 4: BORU + ŞAPKA", "duman yukarı, yağmur dışarı"),
    (S5, "SONUÇ: BACA", "sıcak, kuru, dumansız"),
]
def stage_of(t):
    cur = STAGES[0]
    for s in STAGES:
        if t >= s[0]: cur = s
    return cur
def hud(img, t, e):
    _, title, sub = stage_of(t)
    band = Image.new("RGBA", (W, 190), (10, 12, 26, 120)); img.paste(band, (0, 0), band)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((W / 2 - 330, 22, W / 2 + 330, 74), 26, fill=(30, 41, 80), outline=AMBER, width=3)
    center(d, 30, f"KODLA GÖRELİM · UZUN BÖLÜM {UZUN_NO}", fnt(30), AMBER)
    center(d, 86, title, fnt(54), INK, stroke=4)
    center(d, 148, sub, fnt(34), AMBER, stroke=3)
    overlays(d, t, e)
    caption(d, t)
    if t > S5 + D5 - 3.2:
        center(d, 300, "SEN OLSAN NE İCAT EDERDİN?", fnt(70), (255, 226, 90), stroke=6, sfill=(10, 12, 28))
        center(d, 392, "YARIN 12:00 · UZUN BÖLÜM 4", fnt(54), (56, 189, 248), stroke=4, sfill=(10, 12, 28))
    fade = seg(t, TOTAL - 0.7, TOTAL)
    if fade > 0:
        ov = Image.new("RGBA", (W, H), (0, 0, 0, int(255 * fade))); img.paste(ov, (0, 0), ov)
    return img
def caption(d, t):
    for c in CL:
        if c["start"] - 0.05 <= t <= c["start"] + c["dur"] + 0.4:
            rel = t - c["start"]; toks = c["toks"]; tb = c["tb"]; cur = 0
            for i, (a, b) in enumerate(tb):
                if rel >= a - 0.02: cur = i
            f = fnt(62); fbig = fnt(70); pages = []; page = []
            for i in range(len(toks)):
                trial = page + [i]; wtxt = " ".join(toks[j][0] for j in trial)
                if len(trial) > 5 or d.textlength(wtxt, font=f) > 1500: pages.append(page); page = [i]
                else: page = trial
            if page: pages.append(page)
            pg = next((p for p in pages if cur in p), pages[-1])
            ws = []; xt = 0
            for j in pg:
                fn = fbig if j == cur else f; ww = d.textlength(toks[j][0], font=fn); ws.append(ww); xt += ww
            sp = 20; x = W / 2 - (xt + sp * (len(pg) - 1)) / 2; y = 900
            for j, ww in zip(pg, ws):
                w_, fl = toks[j]
                col = (255, 84, 84) if fl == "r" else ((45, 226, 210) if fl == "t" else ((255, 226, 90) if j == cur else (255, 255, 255)))
                fn = fbig if j == cur else f
                d.text((x, y - (6 if j == cur else 0)), w_, font=fn, fill=col, stroke_width=7, stroke_fill=(10, 12, 28))
                x += ww + sp
            return
def proj(e, p):
    x, y = e.project(p); return x * W / RW, y * H / RH
def tag(d, e, p, text, t, t0, off=(0, -150), col=TEAL, size=40):
    k = pop(t, t0, 0.4)
    if k <= 0.01: return
    x, y = proj(e, p)
    if x < -5000: return
    f = fnt(size); tw = d.textlength(text, font=f)
    bx, by = x + off[0], y + off[1]
    bx = max(tw / 2 + 40, min(W - tw / 2 - 40, bx)); by = max(230, min(820, by))
    x = max(30, min(W - 30, x)); y = max(200, min(1000, y))
    d.line((x, y, bx, by), fill=col, width=5)
    d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=col, outline=(255, 255, 255), width=3)
    pw, ph = tw + 40, size + 28; s = min(1.0, k)
    d.rounded_rectangle((bx - pw / 2 * s, by - ph / 2 * s, bx + pw / 2 * s, by + ph / 2 * s), 20, fill=(10, 40, 48), outline=col, width=5)
    if s > 0.8: d.text((bx - tw / 2, by - size * 0.62), text, font=f, fill=col)
def bang(d, e, p, t, t0, off=(0, -70)):
    k = pop(t, t0, 0.3)
    if k <= 0.01: return
    x, y = proj(e, p)
    if x < -5000: return
    bx = max(60, min(W - 60, x + off[0])); by = max(240, min(820, y + off[1] + 8 * math.sin(t * 9)))
    r = 46 * min(1.1, k)
    d.ellipse((bx - r, by - r, bx + r, by + r), fill=(235, 40, 50), outline=(255, 255, 255), width=6)
    f = fnt(int(r * 1.35)); tw = d.textlength("!", font=f); d.text((bx - tw / 2, by - r * 0.85), "!", font=f, fill=(255, 255, 255))
def mowed_pct(t): return int(100 * float(np.mean(TC < t - 0.1)))
def overlays(d, t, e):
    tt = temp_c(t)
    if t > S5 + D5 - 3.4: return
    if t > 0.8: tag(d, e, V(-1.6, 1.7, 1.0), f"ÇADIR: {tt:+.0f}°C", t, 0.9, off=(-250, -100), col=(56, 189, 248) if tt < 5 else (74, 222, 128), size=40)
    if fire_i(t) > 0.3 and S1 < t < S3: tag(d, e, V(FIRE[0], 1.0, FIRE[2]), "ATEŞ", t, T_FIRE + 0.1, off=(170, 90), col=(255, 160, 60))
    if S2 - 0.5 < t < S2 + D2 + 2.0 and smoke_lv(t) > 0.05: tag(d, e, V(0.5, 2.6, -0.4), f"DUMAN: %{int(100 * smoke_lv(t))}", t, S2 + 0.5, off=(260, -50), col=RED, size=42)
    if S2 + 0.6 < t < S2 + 3.4 and smoke_lv(t) > 0.3: bang(d, e, V(MANP[0], 2.0, MANP[2]), t, S2 + 1.0)
    fp, fd, fm = fox_state(t)
    if fm != "off" and (t < T_FOX + 2.0 or t > T_FOXBACK + 2.5): tag(d, e, V(fp[0], 1.3, fp[2]), "TİLKİ", t, 1.0 if t < T_FOX else T_FOXBACK + 2.5, off=(150, -110))
    rp, rd, rm = robot_state(t)
    if rm != "off" and S2 + D2 * 0.45 < t < S5 + 3.0: tag(d, e, V(rp[0], rp[1] + 2.3, rp[2]), "ROBOT", t, S2 + D2 * 0.5, off=(-170, -90))
    if hole_open(t) and T_HOLE < t < T_LID: tag(d, e, V(HOLE[0] + 0.3, HOLE[1] + 0.2, HOLE[2]), "DELİK", t, T_HOLE + 0.2, off=(190, 40), col=RED)
    if T_RAIN + 0.3 < t < T_LID and fire_i(t) < 0.3: bang(d, e, V(FIRE[0], 1.3, FIRE[2]), t, T_OUT)
    if T_LID < t < T_CH0 + 0.5: tag(d, e, V(HOLE[0] + 0.3, HOLE[1] + 0.2, HOLE[2]), "TENCERE KAPAK", t, T_LID + 0.2, off=(230, -40))
    if T_LID + 0.6 < t < T_CH0 and smoke_lv(t) > 0.4: bang(d, e, V(MANP[0], 2.0, MANP[2]), t, T_LID + 1.0)
    if T_CH0 + 0.3 < t < S5 + 0.5: tag(d, e, V(HOLE[0], HOLE[1] + chim_h(t) * 0.7, HOLE[2]), "BORU: 2 METRE", t, T_CH0 + 0.4, off=(220, -40), col=(74, 222, 128))
    if S5 + 0.6 < t < S5 + 3.2: tag(d, e, V(HOLE[0], HOLE[1] + 1.8, HOLE[2]), "BACA", t, S5 + 0.7, off=(230, -80), col=(74, 222, 128), size=48)

# ---------------- render ----------------
def render(t):
    eye, tgt, fov = cam_at(t)
    if "--dbg" in sys.argv: print("cam", round(t, 2), np.round(eye, 2), np.round(tgt, 2), round(fov, 1))
    eng.shadow_begin((0.0, 1.5, 0.0), 10.0); world(t)
    eng.begin(eye, tgt, fov, "#1c2a5c"); world(t)
    im = Image.fromarray(post(eng.end()))
    if PREV: im = im.resize((W, H), Image.LANCZOS)
    return hud(im, t, eng)
if STILL:
    render(STILL[0]).save(STILL[1]); print("kaydedildi", STILL[1]); sys.exit()
if "--stills" in sys.argv:
    i = sys.argv.index("--stills"); ts = [float(x) for x in sys.argv[i + 1].split(",")]; pre = sys.argv[i + 2]
    for tt in ts:
        render(tt).resize((960, 540), Image.LANCZOS).save(f"{pre}_{tt:05.1f}.png"); print("kaydedildi", tt, flush=True)
    sys.exit()
# ---------------- ses ----------------
NS = int(TOTAL * SR) + SR
def tvec(dur): return np.arange(int(dur * SR)) / SR
def sfx_noise(dur, lp=40, decay=0.4, g=1.0, seed=1):
    n = int(dur * SR); r = np.random.default_rng(seed); x = r.standard_normal(n)
    if lp > 1: x = np.convolve(x, np.ones(lp) / lp, mode="same") * math.sqrt(lp) * 0.6
    return (x * np.exp(-np.arange(n) / SR / decay) * g).astype(np.float32)
def sfx_whoosh(dur=0.6, g=1.0):
    n = int(dur * SR); r = np.random.default_rng(1); x = r.standard_normal(n)
    lp = np.convolve(x, np.ones(60) / 60, mode="same"); env = np.sin(np.pi * np.clip(np.arange(n) / SR / dur, 0, 1)) ** 2
    return (lp * env * 6.0 * g).astype(np.float32)
def sfx_ding(f=880, dur=0.9):
    t_ = tvec(dur)
    return ((np.sin(2 * np.pi * f * t_) + 0.4 * np.sin(2 * np.pi * f * 2.01 * t_)) * np.exp(-t_ * 5)).astype(np.float32) * 0.5
def sfx_pop(dur=0.25):
    t_ = tvec(dur); f = 600 * np.exp(-t_ * 22) + 150
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t_ * 14) * 0.8).astype(np.float32)
def sfx_boing(dur=0.5):
    t_ = tvec(dur); f = 280 + 220 * np.sin(2 * np.pi * 7 * t_) * np.exp(-t_ * 4)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t_ * 5) * 0.6).astype(np.float32)
def sfx_splash(dur=0.8): return sfx_noise(dur, 14, 0.25, 0.9, 7)
def sfx_clank(dur=0.3):
    t_ = tvec(dur)
    return ((np.sin(2 * np.pi * 1800 * t_) + 0.5 * np.sin(2 * np.pi * 2900 * t_)) * np.exp(-t_ * 22) * 0.4).astype(np.float32)
def sfx_tada():
    out = np.zeros(int(1.6 * SR), np.float32)
    for k, f in enumerate((523, 659, 784, 1047)):
        s = int(k * 0.12 * SR); dd = sfx_ding(f, 1.0); out[s:s + len(dd)] += dd[: len(out) - s] * 0.8
    return out
def sfx_buzz(dur=1.2):
    t_ = tvec(dur); f = 90 + 8 * np.sin(2 * np.pi * 30 * t_)
    return (np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.18 * np.minimum(1, t_ / 0.1) * np.minimum(1, (dur - t_) / 0.2)).astype(np.float32)
voice = np.zeros(NS, np.float32); fx = np.zeros(NS, np.float32)
def _unused(dur=1.6):
    t_ = tvec(dur); f = 55 + 10 * np.sin(2 * np.pi * 0.6 * t_)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * (np.sin(np.pi * t_ / dur) ** 2) * 0.5 + sfx_noise(dur, 80, 0.7, 0.12, 3) * (np.sin(np.pi * t_ / dur) ** 2)).astype(np.float32)
voice = np.zeros(NS, np.float32); fx = np.zeros(NS, np.float32)
def put(arr, a, at, g=1.0):
    s = int(at * SR); e_ = min(NS, s + len(a))
    if 0 <= s < NS: arr[s:e_] += a[: e_ - s] * g
for c in CL: put(voice, c["audio"], c["start"])
for t0 in (S1 + D1 * 0.6, S2, S3, S4, S5): put(fx, sfx_whoosh(0.6, 0.5), t0 - 0.3, 0.5)
put(fx, sfx_pop(0.3), T_FIRE, 0.9)
put(fx, sfx_noise(T_OUT - T_FIRE, 4, 1e5, 0.07, 11), T_FIRE, 1.0)
put(fx, sfx_noise(S3 - 0.5 - (T_RELIT - 0.0) + 100, 4, 1e5, 0.0, 1), 0.0, 0.0) if False else None
put(fx, sfx_boing(0.5), S2 + 2.4, 0.6)
put(fx, sfx_boing(0.6), T_RJUMP, 0.6)
for k in range(5): put(fx, sfx_clank(0.3), T_RJUMP + 0.9 + 0.35 * k if T_RJUMP + 0.9 + 0.35 * k < T_HOLE else T_HOLE - 0.1, 0.5)
put(fx, sfx_pop(0.3), T_HOLE, 0.9)
put(fx, sfx_noise(S5 + 3.0 - T_RAIN, 6, 1e6, 0.12, 5), T_RAIN, 0.8)
put(fx, sfx_noise(1.4, 4, 0.5, 0.5, 9), T_OUT, 0.8)
put(fx, sfx_clank(0.5), T_LID, 1.0); put(fx, sfx_pop(0.3), T_RELIT, 0.9)
put(fx, sfx_noise(T_CH1 - T_CH0, 30, 1e5, 0.12, 2), T_CH0, 0.6)
put(fx, sfx_clank(0.4), T_CH1, 0.9)
put(fx, sfx_ding(1320, 0.8), S5 + 0.6, 0.7); put(fx, sfx_tada(), S5 + 2.2, 0.6)
put(fx, sfx_boing(0.5), T_FOXBACK + 3.3, 0.5)
mus = music.make_music(TOTAL + 1.0, "rahat"); mus = music.duck(mus, voice, depth=0.5) * 0.45
n = min(mus.shape[1], NS)
mix = np.zeros((2, NS), np.float32); mix[:, :n] += mus[:, :n]
mix += voice[None, :] * 1.0 + fx[None, :] * 0.8
mix = mix[:, : int(TOTAL * SR)]
mix /= max(1.0, np.abs(mix).max() / 0.95)
wav = OUT / "ses.wav"; music.write_wav(wav, mix)

# ---------------- video ----------------
vid = OUT / "video.mp4"
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
       "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(vid)]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for k in range(NFR):
    fr = render(k / FPS)
    p.stdin.write(np.asarray(fr).tobytes())
    if k % 60 == 0: print("kare", k, "/", NFR, flush=True)
p.stdin.close(); p.wait()
print("video:", vid, round(vid.stat().st_size / 1e6, 1), "MB")

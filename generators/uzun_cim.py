"""UZUN BOLUM 2 (yatay 1920x1080, ~50 sn, 3B, komedi, zincirleme): "Cimler diz boyu: kalkmadan nasil bicersin?"
Zincir: at getir (cicekleri de yer, ortada uyur) -> robot getir (citi de bicer) -> robotu tekerlekli kutuya kilitle (kutu kacar) -> cim bicme makinesi.
Gercek modeller (calisma aninda indirilir, depoda YOK): Horse (three.js ornegi, mirada), RobotExpressive (Tomas Laulhe CC0), erkek karakter man3d.Man (CC0).
Kullanim: python uzun_cim.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]"""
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
TMP = Path("/tmp/uzun2"); TMP.mkdir(exist_ok=True)
MDL = Path("/tmp/mdl"); MDL.mkdir(exist_ok=True)
W, H, FPS, SR = 1920, 1080, 30, 44100
RW, RH = (960, 540) if PREV else (1920, 1080)
UZUN_NO = 2

# ---------------- modelleri indir ----------------
def fetch(name, url):
    p = MDL / name
    if not p.exists() or p.stat().st_size < 1000:
        subprocess.run(["curl", "-sL", "-o", str(p), url], check=True)
    return p
HORSE = fetch("Horse.glb", "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Horse.glb")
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
    ("fahrettin", "Bahçede çimler diz boyu. Hepsi senin. Biçmeye üşeniyorsun. O zaman bir at getirirsin.",
     "Bahçede çimler *diz boyu.* Hepsi senin. Biçmeye *üşeniyorsun.* O zaman bir _at_ getirirsin."),
    ("fahrettin", "Ama at çimleri yerken çiçekleri de yer. Sonra bahçenin ortasına yatıp uyur. Çimin yarısı hâlâ uzun.",
     "Ama at çimleri yerken *çiçekleri de yer.* Sonra bahçenin ortasına yatıp *uyur.* Çimin yarısı hâlâ *uzun.*"),
    ("fahrettin", "O zaman atın yerine bir robot getirirsin. Ama robot çimle birlikte çiti de biçer. Tahtalar uçar, robot hâlâ dönüyor.",
     "O zaman atın yerine bir _robot_ getirirsin. Ama robot çimle birlikte *çiti de biçer.* Tahtalar *uçar,* robot hâlâ dönüyor."),
    ("fahrettin", "O zaman robotu tekerlekli bir kutuya kilitlersin. Ama kutu kaçar, sen de arkasından koşarsın. Bahçe baştan sona biçilir.",
     "O zaman robotu tekerlekli bir _kutuya_ kilitlersin. Ama kutu *kaçar,* sen de arkasından *koşarsın.* Bahçe baştan sona biçilir."),
    ("fahrettin", "Tebrikler! Çim biçme makinesini icat ettin. At uyuyor, çiçekler gitti, ama çimler kısa. Sen olsan ne icat ederdin? Yorumlara yaz.",
     "Tebrikler! _Çim biçme makinesini_ icat ettin. At uyuyor, çiçekler *gitti,* ama çimler kısa. Sen olsan ne icat ederdin? Yorumlara yaz."),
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
t_cur = 2.0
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
    t_cur += len(a) / SR + (1.0 if i < 4 else 0.0)
S1, S2, S3, S4, S5 = [c["start"] for c in CL]
D1, D2, D3, D4, D5 = [c["dur"] for c in CL]
TOTAL = S5 + D5 + 3.6
NFR = int(TOTAL * FPS)
print("TOTAL", round(TOTAL, 1), [round(c["start"], 1) for c in CL])
# ---------------- motor + modeller ----------------
eng = Engine(RW, RH)
def loadprop(key, path, size):
    parts = glbload.load_parts(str(path)); lo, hi = glbload.bounds(parts); ext = hi - lo
    eng.add_mesh(key, parts, S(size / ext[1]) @ T(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2))
loadprop("robot", ROBOT, 2.3)
loadprop("horse", HORSE, 2.3)
MAN = Man(eng, "man", height=1.9)
rng0 = np.random.default_rng(7)

# ---------------- bahce ----------------
LX, LZ = 6.4, 4.4           # cim alani yarim olculeri
FZ = -4.3                   # cit hatti
FBED = V(3.6, 0, -2.3)        # cicek yatagi
MAN_P0 = V(-2.6, 0, 3.6)
def V(*a): return np.array(a, float)
GR = []
for gx in np.arange(-LX + 0.3, LX, 0.5):
    for gz in np.arange(-LZ + 0.7, LZ + 0.2, 0.5):
        if abs(gx - FBED[0]) < 1.5 and abs(gz - FBED[2]) < 1.2: continue
        if math.hypot(gx - MAN_P0[0], gz - MAN_P0[2]) < 1.5: continue
        GR.append((gx + rng0.uniform(-0.15, 0.15), gz + rng0.uniform(-0.15, 0.15), rng0.uniform(0.85, 1.15), rng0.integers(0, 3), rng0.uniform(-0.15, 0.15)))
GR = np.array(GR); NG = len(GR)
GCOL = ["#4fae3c", "#5cc044", "#3f9a34"]
FLW = []
for i in range(9):
    a = i * 2.4; r = 0.25 + 0.17 * (i % 3) + 0.2 * (i // 3)
    FLW.append((FBED[0] + 1.05 * (-1 + (i % 3)) + rng0.uniform(-0.1, 0.1), FBED[2] + 0.75 * (-1 + (i // 3)) + rng0.uniform(-0.1, 0.1)))
FLW = np.array(FLW)
FCOL = ["#ff5d8f", "#ffd23f", "#ff8c42", "#c77dff", "#ff5d8f", "#ffd23f", "#ff8c42", "#c77dff", "#ff5d8f"]
PICK = np.arange(-5.9, 6.0, 0.5)

def garden(e, t):
    # zemin
    e.draw("rbox", T(0, -0.3, 0) @ S(2 * LX + 8, 0.6, 2 * LZ + 8), "#58a940", mat=1, spec=0.05)
    e.draw("rbox", T(0, -0.29, 0.0) @ S(2 * LX + 0.6, 0.62, 2 * LZ + 0.4), "#6dbb4a", mat=1, spec=0.05, cast=False)
    # patika
    for k in range(7):
        e.draw("rbox", T(-1.0 + 0.08 * k, 0.01, 4.55 - 0.0 * k) @ S(0.1, 0.02, 0.1), "#8fd16a", cast=False) if False else None
    # ev (arka)
    e.draw("rbox", T(0, 2.5, -6.3) @ S(15, 5.0, 1.2), "#f3dfb8", mat=2, spec=0.05)
    e.draw("rbox", T(0, 5.3, -6.3) @ S(16, 0.7, 2.2), "#b5523b", spec=0.15)
    e.draw("rbox", T(-4.8, 6.1, -6.3) @ S(1.0, 1.3, 1.0), "#8c8c92", spec=0.1)
    for wx in (-4.2, 4.2):
        e.draw("rbox", T(wx, 2.7, -5.64) @ S(2.0, 1.6, 0.12), "#ffffff", spec=0.3)
        e.draw("box", T(wx, 2.7, -5.58) @ S(1.7, 1.3, 0.05), "#9fd8ff", 0.5, cast=False)
        e.draw("box", T(wx, 2.7, -5.55) @ S(0.07, 1.3, 0.05), "#ffffff", cast=False)
    e.draw("rbox", T(0, 1.3, -5.64) @ S(1.6, 2.6, 0.12), "#b5523b", spec=0.2)
    e.draw("sphere", T(0.5, 1.2, -5.55) @ S(0.16), "#ffd166", spec=0.8)
    # agaclar
    for (tx, tz, ts) in ((-8.2, -2.0, 1.2), (8.0, -3.0, 1.35), (-7.8, 4.6, 1.0), (9.0, 3.5, 1.1), (-3.0, -9.5, 1.5), (4.0, -10.5, 1.6)):
        e.draw("cyl", T(tx, 1.2 * ts, tz) @ S(0.55 * ts, 2.4 * ts, 0.55 * ts), "#7b5a3a")
        e.draw("sphere", T(tx, 3.2 * ts, tz) @ S(3.0 * ts, 2.6 * ts, 3.0 * ts), "#2f8f4a")
        e.draw("sphere", T(tx + 0.6 * ts, 4.0 * ts, tz - 0.3 * ts) @ S(2.0 * ts, 1.8 * ts, 2.0 * ts), "#3aa856")
    # uzak daglar
    for (mx, mw, mh, c) in ((-10, 12, 5.0, "#8fb3c9"), (4, 14, 6.5, "#7ea3bd"), (16, 10, 4.5, "#8fb3c9")):
        e.draw("sphere", T(mx, 0, -22) @ S(mw, mh * 2, 6), c, mat=2, cast=False)
    # bulutlar
    for (cx, cy_, cz) in ((-6, 9, -14), (3, 11, -18), (10, 8.5, -12)):
        for j in range(3):
            e.draw("sphere", T(cx + 1.3 * j, cy_ + 0.2 * (j % 2), cz) @ S(2.2, 1.0, 1.2), "#ffffff", cast=False, emissive=0.5)
    # yan citler (sabit)
    for sx in (-LX - 0.4, LX + 0.4):
        for zz in np.arange(-3.9, 4.6, 0.9):
            e.draw("rbox", T(sx, 0.6, zz) @ S(0.1, 1.2, 0.2), "#fffaf0", spec=0.1)
        e.draw("rbox", T(sx, 0.4, 0.3) @ S(0.06, 0.1, 9.0), "#fffaf0", cast=False)
        e.draw("rbox", T(sx, 0.9, 0.3) @ S(0.06, 0.1, 9.0), "#fffaf0", cast=False)
    # cicek yatagi toprak
    e.draw("rbox", T(FBED[0], 0.05, FBED[2]) @ S(3.6, 0.12, 2.4), "#6b4a34", cast=False)

def tcut_array():
    """her cim kumesi icin kesilme zamani (at/robot/kutu)."""
    ts = np.arange(0.0, TOTAL, 1 / 30.0); tc = np.full(NG, 1e9)
    P = GR[:, :2]
    for st, r, a, b in ((horse_cut, 1.05, S2, S3), (robot_cut, 0.95, S3, S4), (mower_cut, 1.15, S4, TOTAL)):
        for tt in ts:
            if tt < a or tt > b: continue
            c = st(tt)
            if c is None: continue
            d = np.hypot(P[:, 0] - c[0], P[:, 1] - c[2])
            hit = (d < r) & (tc > tt); tc[hit] = tt
    return tc

def grass_draw(e, t):
    for i in range(NG):
        gx, gz, hs, ci, lean = GR[i]
        k = ease(seg(t, TC[i], TC[i] + 0.25))
        h = 1.05 * hs * (1 - 0.9 * k)
        e.draw("rbox", T(gx, h / 2, gz) @ Rz(lean * (1 - k)) @ S(0.34, h, 0.34), GCOL[int(ci)], spec=0.05, cast=(h > 0.5 and i % 3 == 0))

def flowers_draw(e, t):
    for i in range(len(FLW)):
        k = 1.0 - ease(seg(t, FCUT[i], FCUT[i] + 0.2))
        if k <= 0.02: continue
        x, z = FLW[i]
        e.draw("cyl", T(x, 0.3 * k, z) @ S(0.06, 0.6 * k, 0.06), "#2f8f4a", cast=False)
        e.draw("sphere", T(x, 0.68 * k, z) @ S(0.34 * k, 0.2 * k, 0.34 * k), FCOL[i], spec=0.2, cast=False)
        e.draw("sphere", T(x, 0.72 * k, z) @ S(0.12 * k), "#ffe066", cast=False)

def picket_fall_t(i):
    return PF[i]

def fence_draw(e, t):
    for i, x in enumerate(PICK):
        u = seg(t, PF[i], PF[i] + 0.8)
        hop = 1.3 * 4 * u * (1 - u)
        ang = 1.5 * ease(u)
        M = T(x, hop, FZ) @ Rx(ang) @ Rz(0.6 * math.sin(u * 3.14)) if u > 0 else T(x, 0, FZ)
        e.draw("rbox", M @ T(0, 0.6, 0) @ S(0.24, 1.2, 0.09), "#fffaf0", spec=0.1)
        e.draw("rbox", M @ T(0.25, 0.4, -0.04) @ S(0.5, 0.1, 0.06), "#e6dfd0", cast=False)
        e.draw("rbox", M @ T(0.25, 0.9, -0.04) @ S(0.5, 0.1, 0.06), "#e6dfd0", cast=False)

# ---------------- hayvan / robot / kutu durumlari ----------------
HORSE_SC = 1.0
def fac_horse(dx, dz): return Ry(math.atan2(dx, dz))            # yerel +z -> (dx,dz)
def horse_state(t):
    """konum, yon, mod: walk | eat | sleep | off"""
    a = S2 - 1.2
    if t < a: return V(-LX - 4.0, 0, 0.8), V(1, 0, 0), "off"
    P = [(a, V(-LX - 3.5, 0, 0.8)), (S2 + 0.96, V(-4.0, 0, 0.8)), (S2 + 2.4, V(-1.5, 0, 0.4)), (S2 + 3.36, V(1.5, 0, -0.6)),
         (S2 + 4.0, V(2.2, 0, -1.3))]
    if t < P[-1][0]:
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); d = d / n if n > 0.01 else V(1, 0, 0)
        return p, d, ("walk" if t < S2 + 3.7 else "eat")
    t_eat_end = P[-1][0] + 1.9
    if t < t_eat_end: return P[-1][1], V(0.7, 0, -0.7), "eat"
    k = seg(t, t_eat_end, t_eat_end + 1.1)
    p = lerp_v(P[-1][1], V(0.4, 0, 1.2), ease(k))
    mode = "walk" if k < 1 else "sleep"
    return p, V(1, 0, 0.1) if k >= 1 else V(-0.4, 0, 1), mode
def horse_cut(t):
    p, d, mode = horse_state(t)
    if mode in ("walk", "eat"): return p + d * 1.3
    return None
def horse_eat_end(): return S2 + 5.0 + 2.4

ROB_IN = V(LX + 3.5, 0, 3.0)
def robot_state(t):
    a = S3 + 0.9
    if t < a: return ROB_IN, V(-1, 0, 0), "off"
    rs = ((S4 - 1.2) - (S3 + 0.9)) / 8.6
    P = [(a, ROB_IN), (a + 1.6 * rs, V(4.5, 0, 2.6)), (a + 3.2 * rs, V(-3.5, 0, 2.6)), (a + 3.7 * rs, V(-3.7, 0, 1.2)), (a + 5.2 * rs, V(3.0, 0, 1.0)),
         (a + 5.8 * rs, V(4.0, 0, -2.6)), (a + 6.4 * rs, V(-5.8, 0, -3.5)), (a + 8.6 * rs, V(5.8, 0, -3.5))]
    if t < P[-1][0]:
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); d = d / n if n > 0.01 else V(1, 0, 0)
        return p, d, ("walk" if t < a + 1.6 * rs else "mow")
    return P[-1][1], V(-1, 0, 0.3), "mow"
def robot_cut(t):
    p, d, mode = robot_state(t)
    return p if mode == "mow" else None
PF = np.zeros(len(PICK))
def _compute_pf():
    ts = np.arange(S3, S4, 1 / 30.0); out = np.full(len(PICK), 1e9)
    for tt in ts:
        p, d, mode = robot_state(tt)
        if mode != "mow" or p[2] > -2.9: continue
        hit = (np.abs(PICK - p[0]) < 0.9) & (out > tt); out[hit] = tt
    out[out > 1e8] = S4 + 5.0
    return out
def robot_draw(e, t):
    p, d, mode = robot_state(t)
    if mode == "off": return
    if t > S4 - 0.9: return
    M = T(*p) @ fac_z(d[0], d[2])
    bob = wob = spin = 0.0
    if mode == "walk": bob = 0.12 * abs(math.sin(t * 11)); wob = 0.08 * math.sin(t * 11)
    if mode == "mow": spin = t * 14.0; bob = 0.05 * abs(math.sin(t * 20))
    e.draw_mesh("robot", M @ T(0, bob, 0) @ Ry(spin) @ Rz(wob), spec=0.2, tint=(1.6, 1.6, 1.6))
    if mode == "mow":
        e.draw("cyl", T(p[0], 0.18, p[2]) @ Ry(t * 40) @ S(1.5, 0.03, 0.14), "#c9ced6", spec=0.9, cast=False)
        e.draw("cyl", T(p[0], 0.18, p[2]) @ Ry(t * 40 + 1.57) @ S(1.5, 0.03, 0.14), "#c9ced6", spec=0.9, cast=False)
        r = np.random.default_rng(int(t * 30) % 97)
        for j in range(10):
            a = r.uniform(0, 6.28); rr = r.uniform(0.4, 1.3)
            e.draw("box", T(p[0] + rr * math.cos(a), 0.3 + r.uniform(0, 0.9), p[2] + rr * math.sin(a)) @ Rx(j + t * 9) @ S(0.08, 0.02, 0.2), "#7bd157", cast=False)

M_IN = V(LX + 4.0, 0, -0.5)
def mower_state(t):
    a = S4 + 1.2
    if t < a: return M_IN, V(-1, 0, 0), "off"
    ms = ((S5 + 1.0) - (S4 + 1.2)) / 12.5
    P = [(a, V(0.5, 0, 0.6)), (a + 0.7 * ms, V(0.5, 0, 0.6)), (a + 1.9 * ms, V(-5.4, 0, 3.0)), (a + 2.9 * ms, V(-5.4, 0, 1.4)), (a + 4.3 * ms, V(5.5, 0, 1.4)),
         (a + 5.4 * ms, V(5.5, 0, -0.3)), (a + 7.0 * ms, V(-5.5, 0, -0.3)), (a + 8.0 * ms, V(-5.5, 0, -1.9)), (a + 9.6 * ms, V(5.5, 0, -1.9)),
         (a + 10.5 * ms, V(5.5, 0, 3.3)), (a + 12.5 * ms, V(-5.0, 0, 3.4))]
    if t < P[-1][0]:
        tt = max(t, a + 0.7 * ms)
        if t < a + 0.7 * ms:
            u = seg(t, a - 0.5, a + 0.7 * ms); p = lerp_v(M_IN, V(0.5, 0, 0.6), ease(u)); return p, V(-1, 0, 0.1), "roll"
        p = path_at(P, tt); q = path_at(P, tt + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); d = d / n if n > 0.01 else V(1, 0, 0)
        return p, d, "roll"
    return P[-1][1], V(-1, 0, 0), "park"
def mower_cut(t):
    p, d, mode = mower_state(t)
    return p if mode == "roll" else None

def mower_draw(e, t):
    p, d, mode = mower_state(t)
    if mode == "off": return
    k = pop(t, S4 - 0.1, 0.6) if t < S4 + 0.9 else 1.0
    M = T(*p) @ fac_z(d[0], d[2]) @ S(max(0.05, k))
    shake = 0.03 * math.sin(t * 40) if mode == "roll" else 0.0
    e.draw("rbox", M @ T(0, 0.65 + shake, 0) @ S(1.5, 0.8, 1.9), "#d1495b", spec=0.4)
    e.draw("rbox", M @ T(0, 1.1, 0.0) @ S(1.55, 0.1, 1.95), "#8c2f39", spec=0.4, cast=False)
    for wx in (-0.8, 0.8):
        for wz in (-0.7, 0.7):
            e.draw("cyl", M @ T(wx, 0.3, wz) @ Rz(math.pi / 2) @ Rx(t * 12 * (1 if mode == "roll" else 0)) @ S(0.6, 0.18, 0.6), "#2b2d42", spec=0.2)
    # kutudan cikan robot (ust yarim)
    e.draw_mesh("robot", M @ T(0, 0.55, 0.0) @ Ry(t * 9 if mode == "roll" else 0.0) @ S(0.62, 0.62, 0.62), spec=0.2, tint=(1.6, 1.6, 1.6))
    # tutamak (arkada, -z yerel)
    e.draw("rbox", M @ T(0, 1.15, -1.05) @ Rx(0.6) @ S(1.3, 0.07, 0.07), "#c9ced6", spec=0.7)
    for sx in (-0.65, 0.65): e.draw("rbox", M @ T(sx, 0.9, -1.1) @ Rx(0.3) @ S(0.07, 0.55, 0.07), "#c9ced6", spec=0.7)
    if mode == "roll":
        e.draw("cyl", T(p[0], 0.16, p[2]) @ Ry(t * 45) @ S(1.6, 0.03, 0.15), "#c9ced6", spec=0.9, cast=False)
        r = np.random.default_rng(int(t * 30) % 89)
        for j in range(10):
            a_ = r.uniform(0, 6.28); rr = r.uniform(0.5, 1.4)
            e.draw("box", T(p[0] + rr * math.cos(a_), 0.3 + r.uniform(0, 1.0), p[2] + rr * math.sin(a_)) @ Rx(j + t * 9) @ S(0.08, 0.02, 0.2), "#7bd157", cast=False)
def horse_draw(e, t):
    p, d, mode = horse_state(t)
    if mode == "off": return
    bob = 0.0; pitch = 0.0
    if mode == "walk": bob = 0.08 * abs(math.sin(t * 7)); 
    if mode == "eat": pitch = 0.0; bob = 0.03 * abs(math.sin(t * 9))
    if mode == "sleep":
        M = T(p[0], 0.55, p[2]) @ fac_horse(d[0], d[2]) @ Rz(math.pi / 2) @ T(0, -0.5, 0)
        e.draw_mesh("horse", M, spec=0.1, tint=(0.95, 0.95, 1.0))
        return
    e.draw_mesh("horse", T(p[0], bob, p[2]) @ fac_horse(d[0], d[2]) @ Rx(pitch), spec=0.1)

# ---------------- erkek karakter ----------------
def man_state(t):
    if t < S4 + 1.3: return MAN_P0, V(0.7, 0, -1.0), "stand"
    mp, md, mm = mower_state(t)
    if mm == "off" or mm == "park" and False: return MAN_P0, V(0.7, 0, -1.0), "stand"
    if mm == "park": 
        return mp + V(1.4, 0, 1.4), V(-0.7, 0, -0.7), "stand"
    back = -md
    return mp + back * 1.9, md, "walk"
def man_draw(e, t):
    p, d, mode = man_state(t)
    if mode == "walk":
        MAN.walk(t * 9.0, amp=0.55, bounce=0.04)
        MAN.pose_arms(left=(0.3, 0.0, 0.5), right=(-0.3, 0.0, 0.5))
    else:
        MAN.stand(); MAN.arms_down()
        if t < S1 + D1 * 0.5:
            if t > S1 + 0.8: MAN.pose_arms(left=(0.5, -0.1, 0.4), right=(-0.5, -0.1, 0.4))
            MAN.look(0.15 * math.sin(t * 1.3), 0.0)
        elif t < S2 + 1.5: MAN.pose_arms(right=(-0.4, 0.5, 0.3))
        elif t < S3: MAN.pose_arms(left=(0.4, 0.9, 0.2), right=(-0.4, 0.9, 0.2)); MAN.look(0.2 * math.sin(t * 8), 0.0)
        elif t < S4: MAN.pose_arms(right=(-0.15, 0.95, 0.3)); MAN.look(0.2 * math.sin(t * 5), 0.0)
        elif t < S5: MAN.pose_arms(left=(0.4, 0.8, 0.2), right=(-0.4, 0.8, 0.2))
        else:
            MAN.pose_arms(left=(0.5, 0.05, 0.3), right=(-0.35, 0.95, 0.3)); MAN.look(0.2 * math.sin(t * 3), 0.0)
    MAN.push()
    expr = 0.5 if (S1 <= t <= S1 + D1 or S3 <= t <= S3 + D3 or S5 <= t <= S5 + 2.5) else 0.15
    MAN.draw(T(*p) @ fac_z(d[0], d[2]), expr=expr, eyes=1.2 if t > S3 else 1.0)

def sparkles(e, t, t0, pos, n=26, dur=1.4, rad=3.0):
    if t < t0 or t > t0 + dur: return
    k = (t - t0) / dur; r = np.random.default_rng(5)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); b = r.uniform(0.3, 1.3)
        p = V(pos[0] + math.cos(a) * rad * k * b, pos[1] + 1.0 + 2.5 * k * r.uniform(0.3, 1.0) - 2.0 * k * k, pos[2] + math.sin(a) * rad * k * b)
        e.draw("sphere", T(*p) @ S(0.24 * (1 - k) + 0.04), ["#ffe066", "#7ff7ff", "#ff7bd5", "#9bf6a2"][i % 4], 1.0, cast=False)

def world(t):
    garden(eng, t); grass_draw(eng, t); flowers_draw(eng, t); fence_draw(eng, t)
    horse_draw(eng, t); robot_draw(eng, t); mower_draw(eng, t); man_draw(eng, t)
    sparkles(eng, t, S5 + 2.2, V(0.0, 0.5, 1.0), rad=3.5)


MSC = ((S5 + 1.0) - (S4 + 1.2)) / 12.5
PF = _compute_pf()
TC = tcut_array()
FCUT = np.array([S2 + 4.15 + 0.17 * i for i in range(len(FLW))])
print("PF", np.round(PF.min(), 1), np.round(PF.max(), 1), "TC pct <S4", float(np.mean(TC < S4)), "<S5", float(np.mean(TC < S5)), "max", float(np.max(TC[TC < 1e8])))
# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
WPS = [
    K(0.0, (3.2, 3.4, 9.0), (-2.4, 1.0, 1.8), 52),
    K(S1 + D1 * 0.35, (-0.2, 2.8, 8.4), (-3.0, 1.2, 2.4), 48),
    K(S1 + D1 * 0.75, (2.5, 3.6, 8.5), (-2.5, 0.9, 1.0), 52),
    K(S1 + D1 + 0.4, (6.0, 3.8, 8.5), (-3.0, 1.2, 0.5), 54),
    K(S2 + 0.6, (0.0, 3.0, 7.0), (-2.5, 1.2, 0.5), 52),
    K(S2 + 2.4, (-3.5, 3.4, 5.5), (1.0, 1.0, -0.5), 52),
    K(S2 + 4.1, (0.5, 2.6, 3.8), (3.2, 0.8, -2.2), 50),
    K(S2 + 5.9, (7.5, 3.6, 4.5), (3.0, 0.8, -1.5), 52),
    K(S3 - 0.3, (5.5, 3.4, 7.0), (0.4, 0.6, 1.0), 52),
    K(S3 + 0.0, (2.5, 3.4, 8.5), (5.5, 1.2, 2.5), 52),
    K(S3 + 1.9, (-1.5, 3.6, 7.5), (0.5, 1.0, 2.0), 54),
    K(S3 + 3.7, (6.5, 3.8, 6.5), (-1.0, 0.9, -0.5), 54),
    K(S3 + 5.3, (-5.5, 2.4, 1.6), (0.5, 1.0, -3.4), 54),
    K(S3 + 7.0, (5.5, 3.0, 2.0), (-1.5, 1.0, -3.6), 54),
    K(S4 - 0.3, (0.0, 4.6, 9.0), (0.0, 0.8, 0.0), 56),
    K(S4 + 0.5, (7.5, 3.6, 6.5), (1.0, 0.9, 0.5), 52),
    K(S4 + 3.5, (-4.0, 4.2, 8.0), (-1.0, 0.8, 1.0), 56),
    K(S4 + 7.0, (7.0, 5.0, 6.5), (0.0, 0.6, 0.0), 56),
    K(S5 - 0.4, (-6.5, 6.0, 5.0), (0.5, 0.4, 0.5), 58),
    K(S5 + 0.2, (3.5, 3.2, 7.5), (-1.5, 1.2, 1.5), 52),
    K(S5 + 2.5, (0.0, 2.6, 5.8), (0.0, 1.1, 0.8), 50),
    K(TOTAL + 0.5, (-3.0, 3.4, 7.8), (0.5, 0.9, 0.2), 54),
]
WPS.sort(key=lambda w: w[0])
def cam_at(t):
    tt = max(WPS[0][0], min(WPS[-1][0], t))
    eye = path_at([(w[0], w[1]) for w in WPS], tt); tgt = path_at([(w[0], w[2]) for w in WPS], tt)
    fov = float(path_at([(w[0], np.array([w[3]])) for w in WPS], tt)[0])
    def smooth(fn):
        ps = [fn(t + dt)[0] for dt in (-0.5, -0.25, 0.0, 0.2)]
        return sum(ps) / len(ps)
    if S4 + 1.3 < t < S5 + 1.0:
        k = 0.8 * min(1.0, seg(t, S4 + 1.3, S4 + 2.0)) * (1 - seg(t, S5 + 0.2, S5 + 1.0))
        tgt = tgt * (1 - k) + (smooth(mower_state) + V(0, 0.9, 0)) * k
    elif S3 + 0.9 < t < S4 - 0.5:
        k = 0.6 * min(1.0, seg(t, S3 + 0.9, S3 + 1.6)) * (1 - seg(t, S4 - 1.2, S4 - 0.5))
        tgt = tgt * (1 - k) + (smooth(robot_state) + V(0, 1.0, 0)) * k
    elif S2 - 1.0 < t < S2 + 7.5:
        k = 0.45 * min(1.0, seg(t, S2 - 1.0, S2 + 0.2)) * (1 - seg(t, S2 + 6.5, S2 + 7.5))
        tgt = tgt * (1 - k) + (smooth(horse_state) + V(0, 1.0, 0)) * k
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
    (0.0, "SORUN: DİZ BOYU ÇİM", "biçmeye üşeniyorsun"),
    (S1 + D1 * 0.6, "ÇÖZÜM 1: AT", "ama çiçekleri de yer"),
    (S2, "SORUN: ÇİÇEKLER GİTTİ", "at ortada uyuyakaldı"),
    (S3, "ÇÖZÜM 2: ROBOT", "ama çiti de biçer"),
    (S4, "ÇÖZÜM 3: KUTU", "ama kutu kaçar"),
    (S5, "SONUÇ: ÇİM BİÇME MAKİNESİ", "at uyuyor, çim kısa"),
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
        center(d, 392, "YARIN 12:00 · UZUN BÖLÜM 3", fnt(54), (56, 189, 248), stroke=4, sfill=(10, 12, 28))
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
    if S1 + 0.8 < t < S1 + D1 * 0.55: tag(d, e, V(-1.5, 1.3, 1.0), "ÇİM: DİZ BOYU", t, S1 + 0.9, off=(0, -140), col=RED)
    hp, hd, hm = horse_state(t)
    if hm != "off" and S2 - 1.0 < t < S2 + 5.0: tag(d, e, V(hp[0], 3.0, hp[2]), "AT", t, S2 - 0.9, off=(-120, -120))
    if S2 + 4.1 < t < S2 + 7.5:
        n = sum(1 for i in range(len(FLW)) if t < FCUT[i] + 0.2)
        tag(d, e, V(FBED[0], 0.9, FBED[2]), f"ÇİÇEK: {n}", t, S2 + 4.1, off=(0, -170), col=RED)
        if n < 9: bang(d, e, V(FBED[0], 1.8, FBED[2]), t, S2 + 4.5)
    if hm == "sleep" and t < S3 + 0.5: tag(d, e, V(hp[0], 1.4, hp[2]), "UYUYOR · ZZZ", t, S2 + 7.0, off=(0, -150))
    rp, rd, rm = robot_state(t)
    if rm != "off" and S3 + 0.8 < t < S4 - 0.8: tag(d, e, V(rp[0], 3.5, rp[2]), "ROBOT", t, S3 + 0.9, off=(-120, -110))
    if S3 + 5.0 < t < S4 - 0.3:
        n = int(sum(1 for i in range(len(PICK)) if t < PF[i]))
        tag(d, e, V(0, 1.0, FZ), f"ÇİT: {n}/{len(PICK)} TAHTA", t, S3 + 5.0, off=(0, -190), col=RED, size=42)
        if n < len(PICK) - 3: bang(d, e, V(rp[0], 2.9, rp[2]), t, S3 + 5.6)
    mp, md, mm = mower_state(t)
    if mm != "off" and S4 + 1.0 < t < S5 + 0.6: tag(d, e, V(mp[0], 1.9, mp[2]), "KUTU", t, S4 + 1.1, off=(-150, -120))
    if S4 + 2.0 < t < S5 + D5 - 3.2: tag(d, e, V(mp[0], 2.6, mp[2]), f"BİÇİLEN ÇİM: %{mowed_pct(t)}", t, S4 + 2.0, off=(220, -150), col=(74, 222, 128), size=40)
    if S5 + 0.6 < t < S5 + 3.0: tag(d, e, V(mp[0], 1.6, mp[2]), "ÇİM BİÇME MAKİNESİ", t, S5 + 0.7, off=(-230, -150), col=(74, 222, 128), size=44)

# ---------------- render ----------------
def render(t):
    eye, tgt, fov = cam_at(t)
    if "--dbg" in sys.argv: print("cam", round(t, 2), np.round(eye, 2), np.round(tgt, 2), round(fov, 1))
    eng.shadow_begin((0.0, 1.5, 0.0), 12.0); world(t)
    eng.begin(eye, tgt, fov, "#9fd8ff"); world(t)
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
def sfx_snore(dur=1.6):
    t_ = tvec(dur); f = 55 + 10 * np.sin(2 * np.pi * 0.6 * t_)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * (np.sin(np.pi * t_ / dur) ** 2) * 0.5 + sfx_noise(dur, 80, 0.7, 0.12, 3) * (np.sin(np.pi * t_ / dur) ** 2)).astype(np.float32)
voice = np.zeros(NS, np.float32); fx = np.zeros(NS, np.float32)
def put(arr, a, at, g=1.0):
    s = int(at * SR); e_ = min(NS, s + len(a))
    if 0 <= s < NS: arr[s:e_] += a[: e_ - s] * g
for c in CL: put(voice, c["audio"], c["start"])
for t0 in (S1 + D1 * 0.6, S2, S3, S4, S5): put(fx, sfx_whoosh(0.6, 0.5), t0 - 0.3, 0.5)
put(fx, sfx_boing(0.5), S2 - 0.8, 0.6)
for k in range(8): put(fx, sfx_pop(0.2), S2 + 1.8 + 0.5 * k, 0.4)
for i in range(len(FLW)): put(fx, sfx_pop(0.2), FCUT[i], 0.6)
put(fx, sfx_snore(1.8), S2 + 7.1, 0.8)
put(fx, sfx_boing(0.6), S3 + 0.9, 0.6)
put(fx, sfx_buzz(S4 - 1.0 - (S3 + 2.2)), S3 + 2.2, 0.5)
for i in range(len(PICK)): put(fx, sfx_clank(0.3), PF[i], 0.35)
put(fx, sfx_pop(0.3), S4 - 0.1, 0.9); put(fx, sfx_clank(0.4), S4 + 0.9, 0.9)
put(fx, sfx_buzz(S5 + 1.0 - (S4 + 1.6)), S4 + 1.6, 0.6)
put(fx, sfx_boing(0.5), S4 + 2.2, 0.6)
put(fx, sfx_ding(1320, 0.8), S5 + 0.6, 0.7); put(fx, sfx_tada(), S5 + 2.2, 0.6)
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

"""BONUS (TAM 3B, surekli hareketli kamera, komedi): "Evini ucretsiz dizayn edeyim mi?"
Sahibin fikri (2026-12-01): dizayncinin evi yikip bastan yaptigi zincirleme saçmalik:
kamyon, dev vinc, tuglalar, UFO, alci ucagi, helikopterler, jet kedi, bomba, at, cati, dinozor + garaj, kedi drift, ISINLANMA + butonlar.
Karakterler: Man (CC0 iskeletli erkek, man3d.py) = dizayncı, person() = bizim adam. Konusma TTS (fahrettin / fettah).
Kullanim: python dizayn_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek] [--cam x y z tx ty tz fov]"""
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
from karakter3d import person, line  # noqa: E402
from man3d import Man  # noqa: E402
import glbload  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PREV = "--prev" in sys.argv
STILL = None
if "--still" in sys.argv:
    i = sys.argv.index("--still"); STILL = (float(sys.argv[i + 1]), sys.argv[i + 2])
TMP = Path("/tmp/dizayn"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
RW, RH = (540, 960) if PREV else (1080, 1920)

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
def fac_x(dx, dz): return Ry(math.atan2(-dz, dx))      # yerel +x -> (dx,dz)  (person, dino)
def fac_z(dx, dz): return Ry(math.atan2(dx, dz))       # yerel +z -> (dx,dz)  (Man)
def fac_cat(dx, dz): return Ry(math.atan2(-dx, -dz))   # kedi yerel -z -> (dx,dz)
def herm(p0, p1, m0, m1, h, u):
    u2, u3 = u * u, u * u * u
    return (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * h * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * h * m1
def path_at(pts, t):
    """pts: [(t, np.array)] artan zaman; Catmull-Rom tarzi Hermite."""
    if t <= pts[0][0]: return np.asarray(pts[0][1], float)
    if t >= pts[-1][0]: return np.asarray(pts[-1][1], float)
    i = 0
    while i < len(pts) - 2 and t > pts[i + 1][0]: i += 1
    a, b = pts[i], pts[i + 1]
    h = b[0] - a[0]; u = (t - a[0]) / h
    pa = pts[i - 1] if i > 0 else a
    pb = pts[i + 2] if i + 2 < len(pts) else b
    m0 = (np.asarray(b[1], float) - np.asarray(pa[1], float)) / max(1e-3, b[0] - pa[0])
    m1 = (np.asarray(pb[1], float) - np.asarray(a[1], float)) / max(1e-3, pb[0] - a[0])
    return herm(np.asarray(a[1], float), np.asarray(b[1], float), m0, m1, h, u)
def poly_len(P):
    P = np.asarray(P, float); d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(d)])
def poly_at(P, cl, s):
    """Cokgen uzerinde yay uzunlugu s'deki nokta ve yon."""
    P = np.asarray(P, float); s = max(0.0, min(cl[-1] - 1e-6, s))
    i = int(np.searchsorted(cl, s, side="right") - 1); i = min(i, len(P) - 2)
    u = (s - cl[i]) / max(1e-9, cl[i + 1] - cl[i])
    d = P[i + 1] - P[i]; d = d / max(1e-9, np.linalg.norm(d))
    return P[i] + (P[i + 1] - P[i]) * u, d
def smooth_poly(P, n=10):
    """Koseleri yuvarlat (Chaikin)."""
    P = [np.asarray(p, float) for p in P]
    for _ in range(3):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q += [a * 0.75 + b * 0.25, a * 0.25 + b * 0.75]
        Q.append(P[-1]); P = Q
    return np.array(P)

_orig_project = Engine.project
def _safe_project(self, pt):
    v = self.VP @ np.array([pt[0], pt[1], pt[2], 1.0])
    if v[3] <= 0.05: return (-99999.0, -99999.0)
    return ((v[0] / v[3] + 1) * 0.5 * self.W, (1 - (v[1] / v[3] + 1) * 0.5) * self.H)
Engine.project = _safe_project

# ---------------- konusma (TTS) ----------------
LINES = [
    ("d1", "Evini ücretsiz dizayn edeyim mi?", "Evini _ücretsiz_ dizayn edeyim mi?", "fahrettin", "DİZAYNCI"),
    ("d2", "Et bakalım.", "Et bakalım.", "fettah", "BİZİM ADAM"),
    ("d3", "Yok.", "*Yok.*", "fahrettin", "DİZAYNCI"),
    ("d4", "Ne? Ne? Işınlanmayı neden ben yapmıyorum peki?", "*NE?* *NE?* Işınlanmayı neden _ben_ yapmıyorum peki?", "fettah", "BİZİM ADAM"),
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
CL = {}
for key, say, show, voice, who in LINES:
    wp = TMP / f"{key}.wav"
    if not wp.exists(): synth(say, wp, voice, "dolgun")
    a = load_wav(wp)
    env = np.abs(a); idx = np.where(env > 0.02)[0]
    lead = idx[0] / SR if len(idx) else 0.0
    tail = idx[-1] / SR if len(idx) else len(a) / SR
    clean, toks = parse(show)
    wts = [len(w) + 1.5 + (2.5 if w[-1] in ".,:!?" else 0.0) for w, _ in toks]
    tot = sum(wts); tb = []; acc = 0.0
    for wgt in wts:
        tb.append((lead + (tail - lead) * acc / tot, lead + (tail - lead) * (acc + wgt) / tot)); acc += wgt
    CL[key] = dict(text=clean, toks=toks, tb=tb, audio=a, dur=len(a) / SR, who=who, start=0.0)

# ---------------- zaman cizelgesi (saniye) ----------------
CL["d1"]["start"] = 3.7
CL["d2"]["start"] = CL["d1"]["start"] + CL["d1"]["dur"] + 0.30
B0 = CL["d2"]["start"] + CL["d2"]["dur"] + 0.25          # kamyon / bosaltma
TR_IN, TR_PARK, TR_GO, TR_END = B0 - 0.6, B0 + 0.7, B0 + 4.7, B0 + 5.9
FLY0, FLY_DT, FLY_DUR = B0 + 0.8, 0.42, 0.95
C0 = B0 + 5.4                                            # vinc
HIT = dict(F=C0 + 1.7, L=C0 + 2.5, R=C0 + 3.3, B=C0 + 4.1)
B1 = C0 + 4.8                                            # tugla yagmuru
U0 = B1 + 2.6                                            # UFO
P0 = U0 + 3.0                                            # alci ucagi
H0 = P0 + 2.6                                            # helikopterler
K0 = H0 + 2.7                                            # jet kedi (5 sn)
X0 = K0 + 5.0                                            # bomba
Z0 = X0 + 3.0                                            # at
R0 = Z0 + 2.9                                            # cati
Y0 = R0 + 3.1                                            # araba: yok
G0 = Y0 + 1.9                                            # dinozorlar + garaj
F0 = G0 + 3.5                                            # kedi drift
S0 = F0 + 3.0                                            # fiske / isinlanma
CL["d3"]["start"] = Y0 + 0.45
CL["d4"]["start"] = S0 + 0.9
SNAP2 = S0 + 5.1
DK0 = SNAP2 + 0.5
BTN = [DK0 + 1.3, DK0 + 2.2, DK0 + 3.1]
BACK = DK0 + 4.1
TOTAL = BACK + 4.6
NFR = int(TOTAL * FPS)
for k, c in CL.items():
    print(k, f"{c['start']:.1f}-{c['start'] + c['dur']:.1f}", c["text"])
print("TOTAL", round(TOTAL, 1), "s; B0", round(B0, 1), "C0", round(C0, 1), "U0", round(U0, 1), "K0", round(K0, 1), "X0", round(X0, 1), "S0", round(S0, 1))

# ---------------- motor + modeller ----------------
eng = Engine(RW, RH)
UP = "/mnt/user-data/uploads/"
def loadprop(key, path, size, axis=1, only=None, skip=None):
    parts = glbload.load_parts(path, only=only, skip=skip)
    lo, hi = glbload.bounds(parts); ext = hi - lo
    eng.add_mesh(key, parts, S(size / ext[axis]) @ T(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2))
CATGLB = Path(UP + "b3a82bf6-macdonald.glb").exists()
if CATGLB: loadprop("cat", UP + "b3a82bf6-macdonald.glb", 1.5)
APT = UP + "b08c1e3c-studio_apartment_vray_baked_textures_included.glb"
HAVE_APT = Path(APT).exists()
if HAVE_APT:
    parts = glbload.load_parts(APT, skip=["walls_clear", "ceeling", "plinth", "electric_", "outside_window", "outdoor_walls",
                                          "entrance_door", "zamok", "doorstep", "AM109", "window_Material", "otkosy", "Box8424_window",
                                          "detal_0_6", "lampframe", "self_illum", "curtains", "bath_walls", "door_bath", "Box8425"])
    eng.add_mesh("apt", parts, S(1.5) @ T(-0.21, 0.0, 0.755))
HORSE = Path("/tmp/props/Horse.glb").exists()
if HORSE: loadprop("horse", "/tmp/props/Horse.glb", 3.2)
MAN = Man(eng, "man", height=2.4)

# ---------------- dunya olculeri ----------------
HX, HZ, WT, WH = 2.73, 6.7, 0.3, 4.2
DX, DW, DH = 1.38, 1.5, 3.2
EAVE, RIDGE = 0.9, 1.9
TZ = -10.3                       # kamyon seridi
SOFA = (-1.0, -2.9)
MAN_IN = (0.95, -4.3)
YARD_MAN = (3.7, -9.0)
YARD_CL = (-0.6, -9.2)
G_CX, G_CZ, G_W, G_D, G_H = HX + WT + 2.4, 0.8, 4.8, 5.6, 3.5

# ---- duvar parcalari (boyama / sivama / dusme icin) ----
def make_pieces():
    P = []
    def add(w, x0, x1, y0, y1, z0, z1):
        P.append(dict(w=w, c=V((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), s=V(x1 - x0, y1 - y0, z1 - z0), y0=y0, y1=y1))
    xL, xR = -HX - WT, HX + WT
    def run(w, a, b, n, fn):
        for i in range(n): fn(a + (b - a) * i / n, a + (b - a) * (i + 1) / n)
    zf0, zf1 = -HZ - WT, -HZ
    run("F", xL, DX - DW / 2, 2, lambda a, b: add("F", a, b, 0, WH, zf0, zf1))
    run("F", DX + DW / 2, xR, 2, lambda a, b: add("F", a, b, 0, WH, zf0, zf1))
    add("F", DX - DW / 2, DX + DW / 2, DH, WH, zf0, zf1)
    run("B", xL, xR, 4, lambda a, b: add("B", a, b, 0, WH, HZ, HZ + WT))
    run("L", -HZ, HZ, 8, lambda a, b: add("L", -HX - WT, -HX, 0, WH, a, b))
    run("R", -HZ, HZ, 8, lambda a, b: add("R", HX, HX + WT, 0, WH, a, b))
    return P
PIECES = make_pieces()
NRM = dict(F=V(0, 0, -1), B=V(0, 0, 1), L=V(-1, 0, 0), R=V(1, 0, 0))

# ---- kedi yolu (jet boyama) ----
CAT_OUT = [(9, -9.5), (4.7, -8.6), (-4.7, -8.6), (-4.8, -4), (-4.8, 8.6), (4.8, 8.6), (4.8, 0.5), (4.8, -8.0), (DX, -8.7), (DX, -5.2)]
CAT_IN = [(DX, -5.2), (1.9, -3.2), (2.2, 5.9), (0.0, 6.1), (-2.2, 5.9), (-2.3, -3.0), (-2.2, -6.0), (0.0, -6.0), (DX, -5.0)]
CAT_PATH = smooth_poly(CAT_OUT + CAT_IN[1:])
CAT_CL = poly_len(CAT_PATH)
CAT_SPEED = CAT_CL[-1] / 4.9
n_out = len(smooth_poly(CAT_OUT))
S_SPLIT = float(CAT_CL[min(len(CAT_CL) - 1, n_out + 1)])
def cat_run_pos(t):
    s = (t - K0) * CAT_SPEED
    if s < 0:
        d = (CAT_PATH[1] - CAT_PATH[0]); d /= np.linalg.norm(d)
        return CAT_PATH[0] - d * (-s), d
    return poly_at(CAT_PATH, CAT_CL, s)
def paint_time_for(pt, inner):
    """Parcanin boyanma zamani: kedinin yola en yakin gectigi an."""
    ss = np.linspace(0, CAT_CL[-1], 600)
    best = None; bd = 1e9
    for s in ss:
        if inner and s < S_SPLIT: continue
        if not inner and s > S_SPLIT: continue
        p, _ = poly_at(CAT_PATH, CAT_CL, s)
        d = math.hypot(p[0] - pt[0], p[1] - pt[2])
        if d < bd: bd = d; best = s
    return K0 + best / CAT_SPEED
for p in PIECES:
    nn = NRM[p["w"]]
    p["tp_out"] = paint_time_for(p["c"] + nn * (WT / 2 + 0.4), False)
    p["tp_in"] = paint_time_for(p["c"] - nn * (WT / 2 + 0.4), True)

# ---- alci ucagi yolu + sicrama noktalari ----
PL_PTS = smooth_poly([(-34, -12.5), (-9, -12.5), (8, -12.5), (11, -9.5), (11, 0), (11, 9.5), (8, 12.5), (-8, 12.5), (-11, 9.5), (-11, 0), (-11, -9.5), (-9, -12.5), (6, -14), (44, -17)])
PL_CL = poly_len(PL_PTS)
PL_SPEED = PL_CL[-1] / 3.0
def plane_state(t):
    s = (t - P0) * PL_SPEED
    p, d = poly_at(PL_PTS, PL_CL, s)
    return V(p[0], 5.6 + 0.4 * math.sin(t * 5), p[1]), d
rng = np.random.default_rng(7)
SPLATS = []
for i in range(110):
    w = "FBLR"[i % 4]
    nn = NRM[w]
    if w in "FB":
        x = rng.uniform(-HX - 0.2, HX + 0.2); z = (-HZ - WT if w == "F" else HZ + WT) + nn[2] * 0.02
        pt = V(x, rng.uniform(0.3, WH - 0.2), z)
    else:
        z = rng.uniform(-HZ, HZ); x = (-HX - WT if w == "L" else HX + WT) + nn[0] * 0.02
        pt = V(x, rng.uniform(0.3, WH - 0.2), z)
    best = None; bd = 1e9
    for s in np.linspace(0, PL_CL[-1], 400):
        p, _ = poly_at(PL_PTS, PL_CL, s)
        d = math.hypot(p[0] - pt[0], p[1] - pt[2])
        if d < bd: bd = d; best = s
    SPLATS.append(dict(w=w, p=pt, n=nn, size=rng.uniform(0.25, 0.7), t=P0 + best / PL_SPEED + 0.05, col=["#f7f3ea", "#ece7da", "#ffffff"][i % 3]))

# ---- pencereler + at yolu ----
WINS = [("F", -1.35, 2.3), ("L", -4.2, 2.3), ("L", 0.0, 2.3), ("L", 4.2, 2.3), ("R", -4.2, 2.3), ("R", 0.0, 2.3), ("R", 4.2, 2.3), ("B", -1.0, 2.3), ("B", 1.2, 2.3)]
HORSE_PTS = smooth_poly([(-14, -12.5), (-6, -9.2), (5.4, -9.0), (6.4, -4.5), (6.4, 0.5), (6.4, 9.0), (3.0, 9.8), (-3.0, 9.8), (-6.4, 9.0), (-6.4, 0.0), (-6.4, -8.0), (-9.5, -12.0), (-16, -15)])
HORSE_CL = poly_len(HORSE_PTS)
HORSE_SPEED = HORSE_CL[-1] / 2.9
def win_center(w, a, y):
    nn = NRM[w]
    if w in "FB": return V(a, y, (-HZ - WT if w == "F" else HZ + WT)) + nn * 0.02
    return V((-HX - WT if w == "L" else HX + WT), y, a) + nn * 0.02
WIN_T = []
for (w, a, y) in WINS:
    c = win_center(w, a, y)
    best = None; bd = 1e9
    for s in np.linspace(0, HORSE_CL[-1], 400):
        p, _ = poly_at(HORSE_PTS, HORSE_CL, s)
        d = math.hypot(p[0] - c[0], p[1] - c[2])
        if d < bd: bd = d; best = s
    WIN_T.append(Z0 + best / HORSE_SPEED + 0.1)

# ---------------- eski esyalar ----------------
def f_sofa(e, M):
    e.draw("rbox", M @ T(0, 0.28, 0) @ S(3.0, 0.56, 1.4), "#4a6fa5", spec=0.15)
    e.draw("rbox", M @ T(0, 0.62, 0.08) @ S(2.55, 0.26, 1.0), "#5b82bd", spec=0.15)
    e.draw("rbox", M @ T(0, 1.05, -0.55) @ S(3.0, 1.2, 0.4), "#4a6fa5", spec=0.15)
    for k in (-1, 1): e.draw("rbox", M @ T(k * 1.5, 0.72, 0) @ S(0.36, 0.84, 1.4), "#41608f", spec=0.15)
    e.draw("rbox", M @ T(-0.9, 1.0, -0.2) @ Rz(0.3) @ S(0.6, 0.6, 0.18), "#ffd166", spec=0.1)
def f_table(e, M):
    e.draw("rbox", M @ T(0, 0.45, 0) @ S(1.7, 0.12, 0.95), "#a9794f", spec=0.3)
    for ax in (-0.75, 0.75):
        for az in (-0.35, 0.35): e.draw("cyl", M @ T(ax, 0.2, az) @ S(0.12, 0.4, 0.12), "#7a5336")
    e.draw("rbox", M @ T(0.4, 0.55, 0) @ S(0.5, 0.06, 0.2), "#222222")
def f_lamp(e, M):
    e.draw("cyl", M @ T(0, 0.06, 0) @ S(0.8, 0.12, 0.8), "#444444")
    e.draw("cyl", M @ T(0, 1.6, 0) @ S(0.1, 3.0, 0.1), "#555555", spec=0.5)
    e.draw("cyl", M @ T(0, 3.2, 0) @ S(0.9, 0.7, 0.9), "#fff1c1", 0.9, spec=0.0, cast=False)
def f_shelf(e, M):
    e.draw("rbox", M @ T(0, 1.5, 0) @ S(2.2, 3.0, 0.7), "#8a5a3c", spec=0.25)
    cols = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#9b5de5"]
    for r in range(4):
        e.draw("rbox", M @ T(0, 0.4 + r * 0.72, 0.05) @ S(2.1, 0.06, 0.7), "#5a3a26", cast=False)
        for b in range(7):
            e.draw("rbox", M @ T(-0.9 + b * 0.3, 0.7 + r * 0.72, 0.1) @ S(0.2, 0.5 + 0.1 * ((b + r) % 3), 0.45), cols[(b + r) % 5], cast=False)
def f_tv(e, M):
    e.draw("rbox", M @ T(0, 0.5, 0) @ S(2.4, 1.0, 0.85), "#8a5a3c", spec=0.3)
    e.draw("rbox", M @ T(0, 1.75, 0) @ S(2.2, 1.4, 0.12), "#15151c", spec=0.6)
    e.draw("box", M @ T(0, 1.75, 0.07) @ S(2.0, 1.2, 0.02), "#3a7bd5", 0.7, cast=False)
def f_plant(e, M):
    e.draw("cyl", M @ T(0, 0.4, 0) @ S(0.8, 0.8, 0.8), "#c1664a")
    for k in range(6):
        a = k * 1.05
        e.draw("sphere", M @ T(0.3 * math.cos(a), 1.3 + 0.15 * (k % 2), 0.3 * math.sin(a)) @ S(0.55, 0.9, 0.45), "#3fa65b" if k % 2 else "#2f8f4a")
def f_rug(e, M):
    e.draw("cyl", M @ T(0, 0.04, 0) @ S(3.8, 0.08, 2.8), "#c84b4b", mat=3, spec=0.0)
    e.draw("cyl", M @ T(0, 0.09, 0) @ S(3.4, 0.02, 2.4), "#e07a5f", mat=3, spec=0.0, cast=False)
def f_chair(e, M):
    e.draw("rbox", M @ T(0, 0.3, 0) @ S(1.3, 0.6, 1.2), "#e76f51", spec=0.15)
    e.draw("rbox", M @ T(0, 0.95, -0.5) @ S(1.3, 1.1, 0.3), "#e76f51", spec=0.15)
    for k in (-1, 1): e.draw("rbox", M @ T(k * 0.62, 0.65, 0) @ S(0.2, 0.5, 1.2), "#cf5b3e", spec=0.15)
# ad, cizici, ev(x,z,yaw), bed(lx,ly,lz,yaw,scale)  -- ev yerel +z'si yaw ile doner
ITEMS = [
    ("rug", f_rug, (-1.0, -3.4, 0.0), (-3.2, 1.55, -0.2, 0.0, 0.55)),
    ("sofa", f_sofa, (SOFA[0], SOFA[1] - 0.0, math.pi), (-2.9, 1.7, 0.4, 0.0, 0.52)),
    ("tv", f_tv, (-1.1, -6.2, 0.0), (-1.2, 1.55, -0.45, 0.2, 0.5)),
    ("table", f_table, (-1.0, -4.8, 0.0), (-3.7, 1.55, -0.55, 0.3, 0.6)),
    ("shelf", f_shelf, (-2.35, 2.5, math.pi / 2), (-0.2, 1.55, 0.5, 1.2, 0.45)),
    ("chair", f_chair, (1.6, -1.2, math.pi * 0.85), (-2.0, 1.55, -0.2, 0.7, 0.62)),
    ("lamp", f_lamp, (-2.2, -0.9, 0.0), (-3.6, 1.55, 0.7, 0.0, 0.5)),
    ("plant", f_plant, (2.05, -5.7, 0.0), (-0.1, 1.55, -0.55, 0.0, 0.7)),
]

def truck_x(t):
    if t < TR_GO: return lerp(-40.0, 3.8, ease(seg(t, TR_IN, TR_PARK))) if t < TR_PARK else 3.8
    return lerp(3.8, 22.0, ease(seg(t, TR_GO, TR_END)) ** 1.3)
def truck_M(t):
    return T(truck_x(t), 0, TZ)
def item_pose(i, t):
    """Esyanin dunya matrisi; ucus + kamyon ustunde bekleyis."""
    name, fn, (hx, hz, hy), (bx, by, bz, byaw, bs) = ITEMS[i]
    t0 = FLY0 + i * FLY_DT
    Mt = truck_M(t)
    bed_world = (Mt @ np.array([bx, by, bz, 1.0]))[:3]
    if t < t0:
        return T(hx, 0, hz) @ Ry(hy), 1.0, False
    k = seg(t, t0, t0 + FLY_DUR)
    if k >= 1.0:
        # kamyonda: hafif sallanma
        sway = 0.02 * math.sin(t * 7 + i)
        return T(*bed_world) @ Ry(byaw) @ Rz(sway) @ S(bs), bs, True
    door = V(DX, 2.4, -HZ - 0.3)
    start = V(hx, 0.0, hz)
    if k < 0.45:
        p = ballistic(start, door, ease(k / 0.45), 1.6); sc = lerp(1.0, 0.55, ease(k / 0.45))
    else:
        u = (k - 0.45) / 0.55
        p = ballistic(door, bed_world, ease(u), 2.4); sc = lerp(0.55, bs, ease(u))
    spin = 0.0
    sq = 1.0
    if k > 0.93: sq = 1.0 - 0.18 * math.sin((k - 0.93) / 0.07 * math.pi)
    return T(*p) @ Ry(hy + (byaw - hy) * ease(k)) @ Rz(0.35 * math.sin(k * math.pi)) @ S(sc, sc * sq, sc), sc, True

# ---------------- cizim yardimcilari ----------------
ALPHA = []
def A(shape, M, color, emissive=0.0, alpha=0.5, depth_write=False, **kw):
    ALPHA.append((shape, np.asarray(M, float), color, emissive, alpha, depth_write, kw))
def flush_alpha(e):
    if e.mode == "shadow":
        ALPHA.clear(); return
    eye = getattr(e, "eye", np.zeros(3))
    ALPHA.sort(key=lambda a: -np.linalg.norm(a[1][:3, 3] - eye))
    for shape, M, col, em, al, dw, kw in ALPHA:
        e.draw(shape, M, col, em, al, dw, **kw)
    ALPHA.clear()

def puffs(t, t0, pos, n=7, spread=1.6, size=1.4, dur=1.4, color="#cfc8bd", up=1.4, seed=1):
    if t < t0 or t > t0 + dur: return
    r = np.random.default_rng(seed); k = (t - t0) / dur
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); d = r.uniform(0.3, 1.0)
        p = V(pos[0] + math.cos(a) * spread * d * (0.3 + k), pos[1] + up * k * r.uniform(0.5, 1.2), pos[2] + math.sin(a) * spread * d * (0.3 + k))
        s = size * (0.5 + 0.9 * k) * r.uniform(0.7, 1.2)
        A("sphere", T(*p) @ S(s), color, 0.25, 0.6 * (1 - k) ** 1.2)

def debris(e, t, t0, pos, n=10, v=5.0, dur=1.3, seed=3, color="#b9b2a4"):
    if t < t0 or t > t0 + dur: return
    r = np.random.default_rng(seed); k = t - t0
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); sp = v * r.uniform(0.4, 1.0); vy = v * r.uniform(0.6, 1.4)
        p = V(pos[0] + math.cos(a) * sp * k, max(0.1, pos[1] + vy * k - 9.0 * k * k), pos[2] + math.sin(a) * sp * k)
        e.draw("rbox", T(*p) @ Rx(k * 7 + i) @ Rz(k * 5 + i) @ S(r.uniform(0.2, 0.55), r.uniform(0.15, 0.3), r.uniform(0.2, 0.4)), color, cast=False)

def sparkles(t, t0, pos, n=14, dur=1.0, rad=2.0, cols=("#ffe066", "#7ff7ff", "#ff7bd5")):
    if t < t0 or t > t0 + dur: return
    k = (t - t0) / dur; r = np.random.default_rng(5)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); b = r.uniform(-0.6, 1.0)
        p = V(pos[0] + math.cos(a) * rad * k * (1 - b * 0.3), pos[1] + 1.0 + b * rad * k, pos[2] + math.sin(a) * rad * k * (1 - b * 0.3))
        A("sphere", T(*p) @ S(0.28 * (1 - k) + 0.04), cols[i % 3], 1.0, 1.0 - k * 0.7)

# ---------------- sahne: arazi ----------------
def scenery(e, t):
    e.draw("rbox", T(0, -0.25, 0) @ S(320, 0.4, 320), "#79b85a", mat=7, spec=0.02, cast=False)
    e.draw("rbox", T(0, -0.05, -30.0) @ S(320, 0.1, 10), "#3b4050", spec=0.1, cast=False)
    for i in range(-14, 15):
        e.draw("box", T(i * 6.0, 0.02, -30.0) @ S(2.6, 0.04, 0.35), "#e9e2c9", cast=False)
    e.draw("rbox", T(DX, 0.0, -17.0) @ S(2.0, 0.08, 20), "#d9cdb8", spec=0.1, cast=False)       # patika
    e.draw("rbox", T(0, 0.0, 0) @ S(2 * HX + 2 * WT + 2.6, 0.06, 2 * HZ + 2 * WT + 2.6), "#a58a62", mat=0, spec=0.0, cast=False)  # arsa (toprak)
    r = np.random.default_rng(21)
    for i in range(26):
        x = r.uniform(-90, 90); z = r.uniform(34, 90) if i % 2 else r.uniform(-90, -44)
        if abs(x) < 6 and z < 0: continue
        h = r.uniform(5, 9)
        e.draw("cyl", T(x, h * 0.3, z) @ S(0.9, h * 0.6, 0.9), "#6b4a2f", cast=False)
        e.draw("sphere", T(x, h * 0.8, z) @ S(h * 0.7, h * 0.8, h * 0.7), "#3f9d4a" if i % 3 else "#2f8a45", cast=False)
    for i, (x, z) in enumerate(((-26, -40), (-8, -42), (16, -41), (34, -43), (-34, 44), (0, 48), (30, 46))):
        e.draw("rbox", T(x, 2.5, z) @ S(8, 5, 6), ["#f4a261", "#e9c46a", "#a8dadc", "#e76f51"][i % 4], cast=False)
        e.draw("rbox", T(x, 5.4, z) @ S(9, 1.2, 7), "#6d597a", cast=False)
    for i, (x, z, s) in enumerate(((-70, 120, 70), (20, 130, 90), (90, 110, 60), (-100, -110, 80), (60, -120, 70))):
        e.draw("sphere", T(x, s * 0.18, z) @ S(s, s * 0.5, s * 0.8), "#6f8fa8", cast=False)
    for i in range(7):
        cx, cz = -80 + i * 30, 70 + (i % 3) * 20
        for k in range(3):
            e.draw("sphere", T(cx + k * 6, 38 + (k % 2) * 2, cz) @ S(11, 5, 7), "#ffffff", 0.6, cast=False)
    # bahce cicekleri + cit
    for k in range(8):
        e.draw("sphere", T(-4.5 + k * 1.3, 0.35, -8.0) @ S(0.8, 0.7, 0.8), "#3d9a4d", cast=False)
        e.draw("sphere", T(-4.5 + k * 1.3, 0.75, -8.0) @ S(0.25), ["#ff6b9a", "#ffd166", "#ffffff"][k % 3], 0.3, cast=False)

# ---------------- sahne: ev ----------------
def door_open_amt(t):
    """0..1; adam yaklasinca kapi kendi aciliyor, 7. sn civari kapanir (yeni evde kapali)."""
    if t < 1.5: return 0.0
    if t < 2.1: return ease(seg(t, 1.5, 2.1))
    if t < B0 + 0.6: return 1.0
    if t < B0 + 3.0: return 1.0
    return 0.0

def fall_matrix(w, k):
    ang = (math.pi / 2) * (k ** 2.1)
    if w == "F": P = V(0, 0, -HZ - WT); R = Rx(-ang)
    elif w == "B": P = V(0, 0, HZ + WT); R = Rx(ang)
    elif w == "L": P = V(-HX - WT, 0, 0); R = Rz(ang)
    else: P = V(HX + WT, 0, 0); R = Rz(-ang)
    return T(*P) @ R @ T(*(-P))

def roof_slab(e, side, M, col="#b5503c"):
    ang = math.atan2(RIDGE, HX + EAVE)
    L = math.hypot(HX + EAVE, RIDGE) + 0.5
    cx = side * (HX + EAVE) / 2; cy = WH + RIDGE / 2
    e.draw("rbox", M @ T(cx, cy + 0.12, 0) @ Rz(-side * ang) @ S(L, 0.3, 2 * HZ + 2 * WT + 1.6), col, mat=8, spec=0.1)

def roof_full(e, M, col="#b5503c"):
    for sd in (-1, 1): roof_slab(e, sd, M, col)
    e.draw("rbox", M @ T(0, WH + RIDGE + 0.28, 0) @ S(0.5, 0.35, 2 * HZ + 2 * WT + 1.8), "#8c3a2b", spec=0.1)
    # on/arka alin ucgenleri (basamakli)
    for zz in (-HZ - WT / 2, HZ + WT / 2):
        for j in range(6):
            wdt = (HX + WT) * 2 * (1 - j / 6.0) * 0.98
            e.draw("rbox", M @ T(0, WH + 0.15 + j * RIDGE / 6.0, zz) @ S(wdt, RIDGE / 6.0 + 0.04, WT), "#e8d4b0", cast=False)
    e.draw("rbox", M @ T(-1.2, WH + 2.1, 3.2) @ S(0.8, 1.6, 0.8), "#a05a45", spec=0.1)   # baca

def house(e, t):
    # zemin plakasi (hep var)
    e.draw("rbox", T(0, -0.17, 0) @ S(2 * HX + 2 * WT, 0.3, 2 * HZ + 2 * WT), "#b98a5e", mat=1, spec=0.25)
    old = t < HIT["B"] + 1.6
    new_vis = t >= U0 + 1.55
    hb = ease(seg(t, U0 + 1.65, U0 + 2.65))
    # ---- eski ev ----
    if old:
        for p in PIECES:
            w = p["w"]; k = seg(t, HIT[w], HIT[w] + 0.95)
            M = np.eye(4)
            if k > 0:
                M = fall_matrix(w, k)
                if k >= 1.0:
                    kk = seg(t, HIT[w] + 0.95, HIT[w] + 1.55)
                    M = M @ np.eye(4); M = np.diag([1, max(0.02, 1 - kk), 1, 1.0]) @ M
            col = "#6fb3b8" if w == "F" else ("#e3b98c" if w == "L" else ("#e8c9a0" if w == "R" else "#d98f7a"))
            e.draw("rbox", M @ T(*p["c"]) @ S(*p["s"]), col, mat=2, spec=0.05, cast=False if k > 0 else True)
        # tavan + cati
        kroof = seg(t, HIT["F"] + 0.05, HIT["F"] + 1.0)
        if kroof < 1.0 or t < HIT["F"] + 1.6:
            for sd in (-1, 1):
                if kroof <= 0: M = np.eye(4)
                else:
                    P = V(sd * (HX + EAVE), WH, 0)
                    a = sd * 2.0 * kroof ** 2
                    M = T(sd * 2.0 * kroof ** 2, -4.3 * kroof ** 2, 0) @ T(*P) @ Rz(a) @ T(*(-P))
                if t > HIT["F"] + 1.0:
                    kk = seg(t, HIT["F"] + 1.0, HIT["F"] + 1.5); M = np.diag([1, max(0.02, 1 - kk), 1, 1.0]) @ M
                if t < HIT["F"] + 1.5: roof_slab(e, sd, M)
            if kroof <= 0:
                e.draw("rbox", T(0, WH + 0.1, 0) @ S(2 * HX, 0.2, 2 * HZ), "#f5efe4", cast=False)
                e.draw("rbox", T(0, WH + RIDGE + 0.28, 0) @ S(0.5, 0.35, 2 * HZ + 2 * WT + 1.8), "#8c3a2b", spec=0.1)
                for zz in (-HZ - WT / 2, HZ + WT / 2):
                    for j in range(6):
                        wdt = (HX + WT) * 2 * (1 - j / 6.0) * 0.98
                        e.draw("rbox", T(0, WH + 0.15 + j * RIDGE / 6.0, zz) @ S(wdt, RIDGE / 6.0 + 0.04, WT), "#e8d4b0", cast=False)
                e.draw("rbox", T(-1.2, WH + 2.1, 3.2) @ S(0.8, 1.6, 0.8), "#a05a45", spec=0.1)
        # eski kapi
        if seg(t, HIT["F"], HIT["F"] + 0.2) <= 0 or True:
            kF = seg(t, HIT["F"], HIT["F"] + 0.95)
            MF = fall_matrix("F", kF) if kF > 0 else np.eye(4)
            if kF >= 1.0:
                kk = seg(t, HIT["F"] + 0.95, HIT["F"] + 1.55); MF = np.diag([1, max(0.02, 1 - kk), 1, 1.0]) @ MF
            ang = 1.45 * ease(door_open_amt(t))
            hx = DX - DW / 2
            Hn = MF @ T(hx, 0, -HZ - 0.12) @ Ry(-ang)
            e.draw("rbox", Hn @ T(DW / 2, DH / 2, 0) @ S(DW, DH, 0.14), "#c8553d", spec=0.3)
            e.draw("rbox", Hn @ T(DW / 2, DH / 2 + 0.7, 0.08) @ S(1.1, 1.0, 0.04), "#a8402c", spec=0.2)
            e.draw("rbox", Hn @ T(DW / 2, DH / 2 - 0.8, 0.08) @ S(1.1, 1.0, 0.04), "#a8402c", spec=0.2)
            e.draw("sphere", Hn @ T(DW - 0.2, 1.6, 0.16) @ S(0.14), "#ffd166", spec=0.8)
            for sx in (-1, 1):
                e.draw("rbox", MF @ T(DX + sx * (DW / 2 + 0.07), DH / 2, -HZ - 0.15) @ S(0.16, DH + 0.1, 0.34), "#fff5e1", spec=0.2)
            # sensor kutusu
            e.draw("rbox", MF @ T(DX, DH + 0.35, -HZ - 0.45) @ S(0.9, 0.3, 0.35), "#37474f", spec=0.4)
            led = door_open_amt(t) > 0.1
            e.draw("sphere", MF @ T(DX, DH + 0.35, -HZ - 0.65) @ S(0.13), "#ff3b3b" if led else "#31ff7a", 1.0, cast=False)
            # ic mekan: tavan
            if t < HIT["F"] + 0.3:
                e.draw("rbox", T(0, WH - 0.05, 0) @ S(2 * HX, 0.1, 2 * HZ), "#f5efe4", cast=False)
    # ---- yeni ev ----
    if new_vis:
        rngc = np.random.default_rng(2)
        for pi_, p in enumerate(PIECES):
            w = p["w"]; nn = NRM[w]
            ytop = hb * WH
            if ytop <= p["y0"] + 1e-3: continue
            y1 = min(p["y1"], ytop); y0 = p["y0"]
            c = p["c"].copy(); s = p["s"].copy(); c[1] = (y0 + y1) / 2; s[1] = y1 - y0
            e.draw("rbox", T(*c) @ S(*s), "#c4553b", mat=5, spec=0.05)
            ax = 2 if w in "FB" else 0
            # sıva (alci) astari: helikopter dalgasi ile asagidan yukari
            hp = ease(seg(t, H0 + 1.0, H0 + 2.1))
            for side, lining_col, tp in ((1, "out", p["tp_out"]), (-1, "in", p["tp_in"])):
                yt = min(y1, hp * WH)
                if yt > y0 + 1e-3:
                    pc = p["c"].copy(); ps = p["s"].copy(); pc[1] = (y0 + yt) / 2; ps[1] = yt - y0
                    ps[ax] = 0.05; pc = pc + nn * side * (WT / 2 + 0.02)
                    painted = t >= tp
                    if painted:
                        col = "#f6d6a8" if side == 1 else "#bfe6df"
                        if side == 1 and w == "F": col = "#f2c28a"
                    else:
                        col = "#f1ece0"
                    e.draw("rbox", T(*pc) @ S(*ps), col, spec=0.08, cast=False)
        # yeni kapi + sensor
        if t >= U0 + 2.7:
            e.draw("rbox", T(DX, DH / 2, -HZ - 0.1) @ S(DW, DH, 0.14), "#2a9d8f", spec=0.3)
            e.draw("sphere", T(DX + DW / 2 - 0.2, 1.6, -HZ - 0.22) @ S(0.14), "#ffd166", spec=0.8)
            for sx in (-1, 1):
                e.draw("rbox", T(DX + sx * (DW / 2 + 0.07), DH / 2, -HZ - 0.15) @ S(0.16, DH + 0.1, 0.34), "#fff5e1", spec=0.2)
        # alci sicramalari
        for sp in SPLATS:
            if t < sp["t"]: continue
            k = seg(t, sp["t"], sp["t"] + 0.18)
            hp = ease(seg(t, H0 + 1.0, H0 + 2.1))
            if sp["p"][1] < hp * WH - 0.05: continue
            flat = 1.0 - 0.8 * ease(seg(t, H0 + 0.4, H0 + 1.0))
            sz = sp["size"] * pop(t, sp["t"], 0.18)
            if sz <= 0.02: continue
            Mn = T(*(sp["p"] + sp["n"] * 0.04))
            if abs(sp["n"][2]) > 0.5: sc = S(sz, sz * 0.9, 0.12 * flat + 0.02)
            else: sc = S(0.12 * flat + 0.02, sz * 0.9, sz)
            e.draw("sphere", Mn @ sc, sp["col"], spec=0.1, cast=False)
        # sicrayan alci damlalari (ucaktan duvara)
        for sp in SPLATS:
            if sp["t"] - 0.22 < t < sp["t"]:
                kk = (t - (sp["t"] - 0.22)) / 0.22
                pp, _ = plane_state(sp["t"] - 0.22)
                q = pp + (sp["p"] - pp) * kk + V(0, 0.8 * math.sin(kk * math.pi), 0)
                e.draw("sphere", T(*q) @ S(0.28), "#ffffff", 0.3, cast=False)
    # ---- ic dizayn (bomba sonrasi) ----
    if HAVE_APT and t >= X0 + 1.1:
        k = pop(t, X0 + 1.1, 0.5)
        e.draw_mesh("apt", T(0, 0.0, 0) @ S(max(0.05, k)) , spec=0.1)
    # ---- cati (helikopterden) ----
    if t >= R0 + 2.0:
        rb = 1.0 + 0.0
        roof_full(e, T(0, 0, 0))
    # ---- camlar (at) ----
    for i, (w, a, y) in enumerate(WINS):
        if t < WIN_T[i] or not new_vis: continue
        c = win_center(w, a, y); nn = NRM[w]
        k = pop(t, WIN_T[i], 0.3)
        if k <= 0.02: continue
        wv = 1.5 * k; hv = 1.6 * k
        if w in "FB": fs = lambda sx, sy: S(sx, sy, 0.08); cs = lambda dx, dy: T(c[0] + dx, c[1] + dy, c[2])
        else: fs = lambda sx, sy: S(0.08, sy, sx); cs = lambda dx, dy: T(c[0], c[1] + dy, c[2] + dx)
        for sgn in (1, -1):
            off = nn * sgn * (WT + 0.0) * 0.0
        for (dx, dy, sx, sy) in ((0, hv / 2, wv + 0.16, 0.12), (0, -hv / 2, wv + 0.16, 0.12), (-wv / 2, 0, 0.12, hv), (wv / 2, 0, 0.12, hv), (0, 0, 0.07, hv), (0, 0, wv, 0.07)):
            e.draw("rbox", cs(dx, dy) @ fs(sx, sy), "#fffaf0", spec=0.3, cast=False)
        A("box", cs(0, 0) @ fs(wv, hv), "#9fdcff", 0.35, 0.5)
        # ic taraf
        c2 = c - nn * (WT + 0.04)
        if w in "FB": cs2 = lambda dx, dy: T(c2[0] + dx, c2[1] + dy, c2[2])
        else: cs2 = lambda dx, dy: T(c2[0], c2[1] + dy, c2[2] + dx)
        A("box", cs2(0, 0) @ fs(wv, hv), "#9fdcff", 0.35, 0.4)
    # ---- garaj ----
    if t >= G0 + 2.25:
        garage(e, t, T(G_CX, 0, G_CZ), 1.0)

def garage(e, t, M, sc):
    ho = ease(seg(t, F0 + 0.35, F0 + 0.9)) * (1 - ease(seg(t, F0 + 2.1, F0 + 2.6)))
    hw, hd = G_W / 2, G_D / 2
    e.draw("rbox", M @ T(0, G_H / 2, 0) @ S(G_W, G_H, G_D), "#f2d3a4", spec=0.05)
    e.draw("rbox", M @ T(0, G_H + 0.15, 0) @ S(G_W + 0.5, 0.32, G_D + 0.5), "#8d99ae", spec=0.1)
    e.draw("rbox", M @ T(0, G_H + 0.4, 0) @ S(G_W - 0.6, 0.2, G_D - 0.5), "#6c757d", spec=0.1)
    zf = -hd - 0.02
    e.draw("box", M @ T(0, 1.45, zf) @ S(3.5, 2.9, 0.06), "#08080d", cast=False)
    n_p = 8
    for j in range(n_p):
        y = 2.9 - (j + 0.5) * (2.9 / n_p)
        # kalkarken paneller yukari ve ust uste toplanir
        y_open = 2.9 + 0.12 * (n_p - j)
        yy = lerp(y, y_open, ho)
        e.draw("rbox", M @ T(0, yy, zf - 0.04) @ S(3.5, 2.9 / n_p - 0.03, 0.08), "#d8dee9" if j % 2 else "#cfd6e2", spec=0.3, cast=False)
    e.draw("rbox", M @ T(0, 3.0, zf - 0.12) @ S(3.9, 0.18, 0.12), "#8d99ae", cast=False)
    for sx in (-1, 1): e.draw("rbox", M @ T(sx * 1.85, 1.45, zf - 0.1) @ S(0.2, 3.0, 0.14), "#8d99ae", cast=False)

# ---------------- araclar / makineler ----------------
def draw_truck(e, t):
    if t < TR_IN - 0.1 or truck_x(t) > 20.5 + 6 and t > TR_END: return
    x = truck_x(t); M = T(x, 0, TZ)
    rot = x * 1.2
    e.draw("rbox", M @ T(-0.9, 1.15, 0) @ S(8.4, 0.5, 3.0), "#454b57", spec=0.2)                    # sasi
    e.draw("rbox", M @ T(-2.4, 1.46, 0) @ S(5.0, 0.18, 2.9), "#a47148", mat=1, spec=0.2)             # kasa tabani
    for sz in (-1, 1):
        e.draw("rbox", M @ T(-2.4, 2.0, sz * 1.5) @ S(5.0, 1.0, 0.16), "#d62828", spec=0.2)          # kasa yan
    e.draw("rbox", M @ T(-4.95, 2.0, 0) @ S(0.16, 1.0, 3.0), "#d62828", spec=0.2)
    e.draw("rbox", M @ T(-0.0, 2.0, 0) @ S(0.16, 1.0, 3.0), "#d62828", spec=0.2)
    e.draw("rbox", M @ T(2.6, 2.7, 0) @ S(3.0, 2.8, 3.0), "#ff8c1a", spec=0.3)                       # kabin
    e.draw("rbox", M @ T(4.0, 2.95, 0) @ S(0.2, 1.3, 2.5), "#8fd3ff", 0.35, spec=0.6)                # on cam
    for sz in (-1, 1):
        e.draw("rbox", M @ T(2.9, 3.0, sz * 1.52) @ S(1.4, 1.2, 0.1), "#8fd3ff", 0.3, spec=0.6)       # yan cam
        e.draw("sphere", M @ T(4.1, 1.7, sz * 1.0) @ S(0.5), "#fff3b0", 1.0, cast=False)             # far
        e.draw("rbox", M @ T(3.8, 3.75, sz * 1.6) @ S(0.2, 0.7, 0.2), "#222222", cast=False)
    e.draw("rbox", M @ T(4.2, 1.1, 0) @ S(0.5, 0.5, 3.1), "#2b2d33", spec=0.2)                       # tampon
    e.draw("rbox", M @ T(2.6, 4.2, 0) @ S(3.0, 0.16, 3.1), "#e57200", spec=0.2)
    for wx in (-3.4, -1.7, 3.0):
        for sz in (-1, 1):
            Wm = M @ T(wx, 0.85, sz * 1.5)
            e.draw("cyl", Wm @ Rx(math.pi / 2) @ S(1.7, 0.55, 1.7), "#1a1a1f", spec=0.1)
            e.draw("cyl", Wm @ Rx(math.pi / 2) @ S(0.85, 0.6, 0.85), "#c9ced6", spec=0.5)
            e.draw("box", Wm @ T(0, 0, sz * 0.31) @ Rz(rot) @ S(0.7, 0.12, 0.05), "#555a66", cast=False)
    for i in range(len(ITEMS)):
        Mi, sc, flying = item_pose(i, t)
        if flying or t >= FLY0 + i * FLY_DT:
            ITEMS[i][1](e, Mi)

def draw_old_items(e, t):
    for i, (name, fn, (hx, hz, hy), _) in enumerate(ITEMS):
        if t < FLY0 + i * FLY_DT:
            fn(e, T(hx, 0, hz) @ Ry(hy))

# ---- vinc ----
CR_BASE = V(-15.5, 0, -4.0)
def crane_x(t):
    return lerp(-46.0, CR_BASE[0], ease(seg(t, C0 - 0.2, C0 + 1.2))) - 40.0 * ease(seg(t, HIT["B"] + 1.1, HIT["B"] + 3.2))
BALL_KEYS = [
    (C0 - 0.3, V(-9, 7.0, -4)), (C0 + 0.7, V(-8.5, 6.2, -9.5)),
    (HIT["F"] - 0.5, V(0.3, 3.9, -13.5)), (HIT["F"], V(0.4, 2.7, -7.0)), (HIT["F"] + 0.5, V(0.4, 3.6, -11.5)),
    (HIT["L"] - 0.55, V(-11.0, 4.3, -0.5)), (HIT["L"], V(-3.0, 2.8, -0.4)), (HIT["L"] + 0.5, V(-6.8, 3.5, -0.5)),
    (HIT["R"] - 0.9, V(0.0, 10.0, 0.0)), (HIT["R"] - 0.45, V(11.0, 5.0, -0.5)), (HIT["R"], V(3.1, 2.8, -0.4)), (HIT["R"] + 0.5, V(7.0, 3.6, -0.5)),
    (HIT["B"] - 0.9, V(0.5, 9.0, 0.0)), (HIT["B"] - 0.45, V(0.5, 4.5, 13.0)), (HIT["B"], V(0.5, 2.8, 7.1)), (HIT["B"] + 0.5, V(0.5, 4.0, 11.0)),
    (HIT["B"] + 1.3, V(-9, 7.0, 4)),
]
def crane_draw(e, t):
    x0 = crane_x(t)
    if x0 < -44 or t < C0 - 0.3: return
    base = V(x0, 0, CR_BASE[2]); M = T(*base)
    for sz in (-1, 1):
        e.draw("rbox", M @ T(0, 0.8, sz * 2.3) @ S(8.2, 1.6, 1.9), "#2d2f36", spec=0.15)
        for k in range(6): e.draw("cyl", M @ T(-3.2 + k * 1.3, 0.85, sz * 3.3) @ Rx(math.pi / 2) @ S(1.1, 0.3, 1.1), "#555966", cast=False)
    e.draw("rbox", M @ T(0, 2.3, 0) @ S(6.4, 1.8, 4.4), "#ffc300", spec=0.3)
    e.draw("rbox", M @ T(1.9, 3.6, -1.0) @ S(2.2, 2.0, 2.0), "#ffd93d", spec=0.3)
    e.draw("rbox", M @ T(2.9, 3.7, -1.0) @ S(0.15, 1.3, 1.6), "#8fd3ff", 0.3, spec=0.6)
    e.draw("rbox", M @ T(-3.3, 2.5, 0) @ S(1.6, 2.2, 3.9), "#3a3d45", spec=0.2)
    pivot = base + V(0.8, 4.2, 0.6)
    ball = path_at(BALL_KEYS, t)
    if t < BALL_KEYS[0][0]: ball = BALL_KEYS[0][1]
    tip = ball + V(0, 7.5, 0)
    # tip, baza gore: bom uzunlugu degisir (teleskopik)
    d = tip - pivot; L = np.linalg.norm(d)
    n_seg = 6
    line(e, pivot, tip, 0.42, "#ffc300")
    line(e, pivot + d * 0.0 + V(0, 0.5, 0), tip + V(0, 0.5, 0.0), 0.12, "#2d2f36")
    for j in range(1, n_seg):
        p = pivot + d * (j / n_seg)
        e.draw("sphere", T(*p) @ S(0.9), "#e0a800", spec=0.4, cast=False)
    e.draw("sphere", T(*tip) @ S(1.0), "#2d2f36", spec=0.4)
    line(e, tip, ball + V(0, 0.9, 0), 0.07, "#222222")
    e.draw("sphere", T(*ball) @ S(1.9), "#2b2d33", spec=0.8)
    e.draw("sphere", T(ball[0] - 0.3, ball[1] + 0.4, ball[2] - 0.3) @ S(0.5), "#7b7f8c", 0.25, cast=False)

# ---- tugla makineleri ----
MACH = [(-9.5, -11.0, 0.9), (9.5, -11.0, 2.2), (-9.5, 11.0, 0.9), (9.5, 11.0, 2.2)]
PILES = [(-1.2, -3.8), (1.3, -3.8), (-1.2, 3.8), (1.3, 3.8)]
def mach_k(t):
    return ease(seg(t, B1, B1 + 0.9)) * (1 - ease(seg(t, U0 + 1.3, U0 + 2.2)))
BR = np.random.default_rng(4)
BRICKS = []
cnt = [0, 0, 0, 0]
for i in range(150):
    k = i % 4
    r_ = cnt[k]; cnt[k] += 1
    lvl = r_ // 7
    BRICKS.append(dict(k=k, t=B1 + 0.9 + i * 0.011, x=PILES[k][0] + BR.uniform(-1.0, 1.0), z=PILES[k][1] + BR.uniform(-1.0, 1.0),
                       y=0.15 + 0.3 * lvl, yaw=BR.uniform(0, 3.14), col=["#c4553b", "#b04a33", "#d06a4a", "#a8452f"][i % 4]))
def machines(e, t):
    km = mach_k(t)
    if km <= 0.02: return
    for idx, (mx, mz, _) in enumerate(MACH):
        pile = V(PILES[idx][0], 0, PILES[idx][1])
        base = V(mx, 0, mz)
        out = base + (base - V(0, 0, 0)) / np.linalg.norm(base) * 14.0 * (1 - km)
        M = T(*out)
        dire = V(-math.copysign(1, mx), 0, 0) * 0 + (V(0, 0, 0) - base); dire[1] = 0; dire /= np.linalg.norm(dire)
        yaw = math.atan2(dire[0], dire[2])
        Mr = M @ Ry(yaw)
        e.draw("rbox", Mr @ T(0, 0.6, 0) @ S(2.6, 1.0, 4.2), "#2d2f36", spec=0.2)
        e.draw("rbox", Mr @ T(0, 1.7, 0) @ S(2.4, 1.6, 3.4), "#ffc300", spec=0.3)
        e.draw("rbox", Mr @ T(0, 2.9, -0.8) @ S(1.8, 1.0, 1.4), "#ffd93d", spec=0.3)
        e.draw("rbox", Mr @ T(0, 2.95, -0.1) @ S(1.5, 0.7, 0.1), "#8fd3ff", 0.3)
        e.draw("rbox", Mr @ T(0, 2.4, 1.5) @ S(2.0, 1.4, 0.8), "#3a3d45")
        top = out + V(0, 3.3, 0)
        hop = V(pile[0] + 0.0, 10.3, pile[2])
        line(e, top, hop + V(0, 1.5, 0), 0.22, "#ffc300")
        e.draw("sphere", T(*top) @ S(0.7), "#2d2f36", cast=False)
        # hazne
        tilt = 0.5 * ease(seg(t, B1 + 0.9, B1 + 1.2))
        e.draw("rbox", T(*hop) @ Rz(0.4 if idx % 2 else -0.4) @ S(2.4, 1.6, 2.4), "#ff8c1a", spec=0.2)
        e.draw("rbox", T(hop[0], hop[1] + 0.82, hop[2]) @ S(2.0, 0.15, 2.0), "#4a2f1d", cast=False)
    # tuglalar
    if t < U0 + 1.75:
        for b in BRICKS:
            if t < b["t"]: continue
            k = seg(t, b["t"], b["t"] + 0.65)
            hop = V(PILES[b["k"]][0], 10.0, PILES[b["k"]][1])
            y = lerp(hop[1], b["y"], k ** 1.6)
            x = lerp(hop[0], b["x"], ease(k)); z = lerp(hop[2], b["z"], ease(k))
            e.draw("rbox", T(x, y, z) @ Ry(b["yaw"] + k * 5) @ Rx(0.3 * (1 - k)) @ S(0.62, 0.28, 0.32), b["col"], spec=0.05, cast=k >= 1.0)

# ---- UFO ----
def ufo_pos(t):
    k = ease(seg(t, U0, U0 + 1.4)); out = ease(seg(t, U0 + 3.0, U0 + 3.9))
    return V(0.0, lerp(40.0, 15.0, k) + 30 * out, 0.0 + 9.0 * out)
def ufo_draw(e, t):
    if t < U0 - 0.05 or t > U0 + 4.0: return
    p = ufo_pos(t); spin = t * 2.2
    M = T(*p) @ Rz(0.06 * math.sin(t * 3)) @ Rx(0.05 * math.cos(t * 2.4))
    e.draw("cyl", M @ T(0, 0, 0) @ S(9.0, 0.55, 9.0), "#9aa6bb", spec=0.6)
    e.draw("cyl", M @ T(0, 0.35, 0) @ S(7.2, 0.5, 7.2), "#b7c2d6", spec=0.6)
    e.draw("sphere", M @ T(0, -0.35, 0) @ S(5.2, 1.8, 5.2), "#7a859b", spec=0.5)
    e.draw("sphere", M @ T(0, 0.9, 0) @ S(3.4, 2.0, 3.4), "#68e0a5", spec=0.4)      # alien kafasi
    for sx in (-1, 1): e.draw("sphere", M @ T(sx * 0.55, 1.05, 1.35) @ S(0.55, 0.8, 0.3), "#101018", spec=0.6)
    for j in range(12):
        a = spin + j * math.pi / 6
        col = ["#ffe066", "#7ff7ff", "#ff7bd5"][j % 3]
        e.draw("sphere", M @ T(4.1 * math.cos(a), -0.05, 4.1 * math.sin(a)) @ S(0.45), col, 1.0, cast=False)
    A("sphere", M @ T(0, 1.0, 0) @ S(4.4, 3.0, 4.4), "#a9f1ff", 0.4, 0.38)
    # isin
    on = seg(t, U0 + 1.4, U0 + 1.55) * (1 - seg(t, U0 + 2.8, U0 + 3.0))
    if on > 0:
        h = p[1] - 0.6
        fl = 0.85 + 0.15 * math.sin(t * 40)
        A("cyl", T(p[0], h / 2, p[2]) @ S(7.0, h, 7.0), "#7ff7ff", 0.9, 0.22 * fl * on)
        A("cyl", T(p[0], h / 2, p[2]) @ S(4.0, h, 4.0), "#ffffff", 0.9, 0.2 * fl * on)
        # zemindeki dikdortgen
        rw, rd = 2 * HX + 2 * WT + 0.6, 2 * HZ + 2 * WT + 0.6
        A("box", T(0, 0.1, 0) @ S(rw, 0.05, rd), "#7ff7ff", 0.9, 0.35 * on * fl)
        for (cx, cz, sx, sz) in ((0, -rd / 2, rw, 0.35), (0, rd / 2, rw, 0.35), (-rw / 2, 0, 0.35, rd), (rw / 2, 0, 0.35, rd)):
            e.draw("box", T(cx, 0.15, cz) @ S(sx, 0.2, sz), "#e8ffff", 1.0, cast=False)

# ---- ucak ----
def plane_draw(e, t):
    if t < P0 - 0.05 or t > P0 + 3.1: return
    p, d = plane_state(t)
    yaw = math.atan2(d[0], d[1])     # (x,z) yonu
    bank = 0.0
    p2, d2 = plane_state(t + 0.08)
    cross = d[0] * d2[1] - d[1] * d2[0]
    bank = max(-0.7, min(0.7, cross * 30))
    M = T(*p) @ Ry(yaw - math.pi / 2 * 0 + 0.0) @ Rz(bank) @ S(1.5)     # yerel +z ileri
    e.draw("cyl", M @ Rx(math.pi / 2) @ S(1.05, 3.4, 1.05), "#f0f4ff", spec=0.4)
    e.draw("sphere", M @ T(0, 0, 1.85) @ S(1.05, 1.05, 1.0), "#e63946", spec=0.4)
    e.draw("sphere", M @ T(0, 0.52, 0.35) @ S(0.8, 0.6, 1.2), "#8fd3ff", 0.3, spec=0.7)
    e.draw("rbox", M @ T(0, 0.1, 0.4) @ S(5.2, 0.12, 0.95), "#e63946", spec=0.3)
    e.draw("rbox", M @ T(0, 0.9, -1.55) @ S(0.1, 0.9, 0.7), "#e63946", spec=0.3)
    e.draw("rbox", M @ T(0, 0.15, -1.55) @ S(1.8, 0.1, 0.55), "#f0f4ff", spec=0.3)
    e.draw("rbox", M @ T(0, -0.55, 0.2) @ S(0.8, 0.6, 1.4), "#ffffff", spec=0.3)         # alci deposu
    a = t * 90
    e.draw("rbox", M @ T(0, 0, 2.15) @ Rz(a) @ S(2.2, 0.16, 0.05), "#2b2d33", cast=False)
    # alci puskurtme
    for i in range(10):
        q = p - V(d[0], 0, d[1]) * (0.6 + i * 0.6) + V(0.0, -0.4 - 0.1 * i, 0.0)
        A("sphere", T(*q) @ S(0.5 + 0.1 * i), "#ffffff", 0.3, 0.5 * (1 - i / 10))

# ---- helikopterler ----
def heli(e, M, t, rot, color="#e63946", scale=1.0):
    M = M @ S(scale)
    e.draw("sphere", M @ T(0, 0, 0) @ S(2.5, 2.0, 3.6), color, spec=0.5)
    e.draw("sphere", M @ T(0, 0.35, 0.95) @ S(2.0, 1.5, 1.9), "#8fd3ff", 0.25, spec=0.7)
    line(e, (M @ np.array([0, 0.2, -1.4, 1]))[:3], (M @ np.array([0, 0.5, -5.2, 1]))[:3], 0.2 * scale, color)
    e.draw("rbox", M @ T(0, 1.0, -5.0) @ S(0.1, 1.1, 0.7), "#ffffff", spec=0.3)
    e.draw("rbox", M @ T(0.15, 0.55, -5.2) @ Rx(rot * 2) @ S(0.06, 1.2, 0.1), "#2b2d33", cast=False)
    e.draw("cyl", M @ T(0, 1.15, 0) @ S(0.3, 0.5, 0.3), "#2b2d33")
    for k in range(2):
        e.draw("rbox", M @ T(0, 1.42, 0) @ Ry(rot + k * math.pi / 2) @ S(9.0, 0.08, 0.4), "#2b2d33", cast=False)
    A("cyl", M @ T(0, 1.42, 0) @ S(9.0, 0.02, 9.0), "#ffffff", 0.2, 0.16)
    for sx in (-1, 1):
        e.draw("cyl", M @ T(sx * 1.0, -1.15, 0) @ Rx(math.pi / 2) @ S(0.12, 3.2, 0.12), "#2b2d33", cast=False)
        for zz in (-0.7, 0.8): line(e, (M @ np.array([sx * 0.8, -0.7, zz, 1]))[:3], (M @ np.array([sx * 1.0, -1.15, zz, 1]))[:3], 0.06 * scale, "#2b2d33")
HELI_HOVER = [(V(-8.5, 8.5, -9.0), V(1, 0, 1)), (V(9.5, 8.0, -4.0), V(-1, 0, 0.3)), (V(0.5, 9.0, 11.5), V(0, 0, -1))]
def helis_draw(e, t):
    if t < H0 - 0.05 or t > H0 + 3.3: return
    rot = t * 60
    for idx, (hp, fw) in enumerate(HELI_HOVER):
        kin = ease(seg(t, H0, H0 + 0.9)); kout = ease(seg(t, H0 + 2.6, H0 + 3.3))
        far = hp * 0 + V(hp[0] * 3.0, hp[1] + 30, hp[2] * 3.0)
        p = hp + (far - hp) * ((1 - kin) + kout)
        yaw = math.atan2(fw[0], fw[2])
        pitch = 0.18 * (1 - kin) + 0.2 * kout + 0.03 * math.sin(t * 5 + idx)
        M = T(*p) @ Ry(yaw) @ Rx(pitch)
        heli(e, M, t, rot + idx, ["#e63946", "#118ab2", "#ff9f1c"][idx], 1.15)
        if H0 + 0.7 < t < H0 + 2.7:
            for j in range(3):
                ph = ((t * 1.8 + j / 3 + idx * 0.2) % 1.0)
                A("torus", T(hp[0], 0.12, hp[2]) @ S(2.5 + 9.0 * ph, 0.5, 2.5 + 9.0 * ph), "#ffffff", 0.7, 0.3 * (1 - ph))
            puffs(t, H0 + 0.8, V(hp[0], 0.3, hp[2]), n=6, spread=3.4, size=2.0, dur=1.8, up=0.6, seed=idx + 9, color="#e8e2d6")

# ---- jet kedi ----
def cat_draw(e, t, pos, d, sc=0.95, lean=0.0, sq=1.0, tint=(1, 1, 1)):
    if not CATGLB: return
    Mc = T(*pos) @ fac_cat(d[0], d[1]) @ Rz(lean) @ S(sc * 0.85, sc * 0.95, sc * sq)
    e.draw_mesh("cat", Mc, tint=tint)

def cat_jet(e, t):
    if t < K0 - 0.3 or t > K0 + 5.3: return
    p, d = cat_run_pos(t)
    pos = V(p[0], 0.05 + 0.12 * abs(math.sin(t * 22)), p[1])
    cat_draw(e, t, pos, V(d[0], 0, d[1]) if len(d) == 2 else d, 1.6, 0.0, 1.3)
    # boya fiskirtmasi (gecen yolda renkli damlalar)
    for j in range(14):
        s_ = (t - K0) * CAT_SPEED - j * 0.55
        if s_ < 0: continue
        q, dd = poly_at(CAT_PATH, CAT_CL, s_)
        col = ["#ff6b9a", "#ffd166", "#06d6a0", "#4cc9f0", "#9b5de5"][j % 5]
        A("sphere", T(q[0], 0.6 + 0.35 * math.sin(j * 1.7 + t * 9), q[1]) @ S(0.45 * (1 - j / 16)), col, 0.6, 0.85)
    # hiz cizgileri
    for j in range(5):
        q = pos - V(d[0], 0, d[1]) * (1.2 + j * 0.9) + V(0, 0.6 + 0.2 * j, 0.0)
        A("box", T(*q) @ fac_cat(d[0], d[1]) @ S(0.08, 0.08, 1.2), "#ffffff", 0.8, 0.5 * (1 - j / 6))

# ---- bomba ----
def bomb_draw(e, t):
    if t < X0 - 0.05: return
    k = seg(t, X0, X0 + 1.1)
    if k < 1.0:
        y = lerp(40.0, 0.7, k ** 1.7)
        M = T(0, y, 0) @ Rz(0.15 * math.sin(t * 7)) @ S(1.7)
        e.draw("sphere", M @ S(1.0, 1.0, 1.0) @ T(0, 0, 0) @ S(0.9, 1.3, 0.9), "#1d1f27", spec=0.7)
        e.draw("sphere", M @ T(0, -0.62, 0) @ S(0.45), "#e63946", spec=0.5)
        for a_ in range(4):
            e.draw("rbox", M @ Ry(a_ * math.pi / 2) @ T(0.36, 0.72, 0) @ S(0.06, 0.34, 0.34), "#e63946", cast=False)
        e.draw("sphere", M @ T(0, 0.88, 0) @ S(0.16), "#ffcf33", 1.0, cast=False)
    # patlama
    ke = seg(t, X0 + 1.1, X0 + 2.3)
    if 0 < ke < 1.0:
        A("sphere", T(0, 2.5, 0) @ S(14.0 * ke ** 0.5), "#fff4c2", 1.0, 0.8 * (1 - ke))
        A("sphere", T(0, 2.5, 0) @ S(9.0 * ke ** 0.6), "#ff9f1c", 1.0, 0.7 * (1 - ke))
        A("torus", T(0, 0.3, 0) @ S(24.0 * ke, 1.0, 24.0 * ke), "#ffffff", 0.8, 0.5 * (1 - ke))
        puffs(t, X0 + 1.1, V(0, 1.0, 0), n=14, spread=5.0, size=3.0, dur=2.0, up=6.0, seed=3, color="#6e6a66")
        debris(e, t, X0 + 1.1, V(0, 2.0, 0), n=18, v=9.0, dur=1.4, seed=8, color="#8c8780")

# ---- at ----
def horse_state(t):
    s = (t - Z0) * HORSE_SPEED
    p, d = poly_at(HORSE_PTS, HORSE_CL, s)
    return p, d
def horse_draw(e, t):
    if not HORSE or t < Z0 - 0.4 or t > Z0 + 3.3: return
    p, d = horse_state(t)
    bob = 0.35 * abs(math.sin(t * 13))
    pos = V(p[0], bob, p[1])
    M = T(*pos) @ Ry(math.atan2(d[0], d[1]) + HORSE_YAW) @ Rx(0.1 * math.sin(t * 13)) @ S(1.0)
    e.draw_mesh("horse", M, tint=(1.35, 0.8, 0.42), spec=0.2)
    if Z0 - 0.1 < t < Z0 + 3.0:
        for j in range(3):
            q = pos - V(d[0], 0, d[1]) * (1.6 + j * 1.0)
            A("sphere", T(q[0], 0.3 + 0.2 * j, q[2]) @ S(0.9 + 0.5 * j), "#cdbfa5", 0.2, 0.35 * (1 - j / 3))
HORSE_YAW = 0.0

# ---- cati helikopteri ----
def roof_heli(e, t):
    if t < R0 - 0.1 or t > R0 + 3.3: return
    kin = ease(seg(t, R0, R0 + 1.1)); klo = ease(seg(t, R0 + 1.1, R0 + 2.0)); kout = ease(seg(t, R0 + 2.3, R0 + 3.1))
    hp = V(0.0, lerp(34.0, 15.0, kin) - 6.0 * klo, lerp(30.0, 0.0, kin)) + V(40.0 * kout, 22.0 * kout, 8.0 * kout)
    rot = t * 60
    M = T(*hp) @ Ry(math.pi * 0.5) @ Rx(0.12 * (1 - kin))
    heli(e, M, t, rot, "#ff9f1c", 2.0)
    if t < R0 + 2.1:
        # cati askisi: heli altinda
        roof_y = hp[1] - 10.5
        roof_y = max(0.0, roof_y)
        if t > R0 + 1.9: roof_y = 0.0
        for sx in (-2.2, 2.2):
            for sz in (-5.0, 5.0):
                line(e, V(hp[0] + sx * 0.4, hp[1] - 1.5, hp[2] + sz * 0.1), V(sx, roof_y + WH + RIDGE, sz), 0.07, "#2b2d33")
        roof_full(e, T(0, roof_y, 0))
        if t >= R0 + 1.85:
            puffs(t, R0 + 1.85, V(0, WH, 0), n=10, spread=6.0, size=2.2, dur=1.3, up=1.0, seed=17)

# ---- dinozorlar ----
def dino(e, M, t, ph, col="#4caf50", acc="#ff9800", jaw=0.2, sc=1.8):
    Mm = M @ S(sc)
    bob = 0.12 * abs(math.sin(ph)); Mb = Mm @ T(0, bob, 0)
    P = lambda x, y, z: (Mb @ np.array([x, y, z, 1.0]))[:3]
    e.draw("sphere", Mb @ T(0.1, 2.5, 0) @ S(2.8, 2.3, 1.9), col, spec=0.2)
    e.draw("sphere", Mb @ T(-1.0, 2.4, 0) @ S(2.0, 2.0, 1.7), col, spec=0.2)
    e.draw("sphere", Mb @ T(0.35, 2.1, 0) @ S(2.0, 1.4, 1.5), "#e8f5c8", spec=0.1, cast=False)  # karin
    sway = 0.35 * math.sin(ph * 0.5)
    for j, (x, y, s_) in enumerate(((-2.1, 2.4, 1.3), (-3.0, 2.2, 1.0), (-3.8, 2.0, 0.75), (-4.5, 1.85, 0.5), (-5.1, 1.75, 0.3))):
        e.draw("sphere", Mb @ T(x, y, sway * (j + 1) * 0.35) @ S(s_ * 1.2, s_, s_ * 0.95), col, spec=0.2)
    for j in range(6):
        e.draw("sphere", Mb @ T(0.6 - j * 0.55, 3.55 - 0.05 * j + (0 if j < 4 else -0.2), 0) @ S(0.35, 0.55, 0.3), acc, cast=False)
    # boyun + kafa
    e.draw("sphere", Mb @ T(1.3, 3.5, 0) @ Rz(-0.4) @ S(1.2, 1.9, 1.1), col, spec=0.2)
    hx, hy = 2.5, 4.35
    e.draw("rbox", Mb @ T(hx, hy, 0) @ Rz(-0.1) @ S(2.3, 1.3, 1.5), col, spec=0.25)
    e.draw("rbox", Mb @ T(hx - 0.1, hy - 0.62 - jaw * 0.6, 0) @ Rz(-0.1 - jaw) @ S(1.9, 0.38, 1.2), "#7cc47a", spec=0.2)
    for sz in (-1, 1):
        e.draw("sphere", Mb @ T(hx + 0.6, hy + 0.5, sz * 0.62) @ S(0.55), "#ffffff", spec=0.5)
        e.draw("sphere", Mb @ T(hx + 0.78, hy + 0.5, sz * 0.7) @ S(0.28), "#101018", spec=0.6)
        e.draw("sphere", Mb @ T(hx + 1.15, hy + 0.2, sz * 0.3) @ S(0.16), "#2b3a2b", cast=False)
        for j in range(4):
            e.draw("sphere", Mb @ T(hx + 0.35 + j * 0.28, hy - 0.62, sz * 0.5) @ S(0.17, 0.3, 0.14), "#ffffff", cast=False)
    e.draw("rbox", Mb @ T(hx + 0.1, hy + 0.7, 0) @ S(0.5, 0.25, 1.1), acc, cast=False)
    # kisa kollar
    for sz in (-1, 1):
        line(e, P(1.2, 2.4, sz * 0.8), P(1.9, 1.9, sz * 0.95), 0.12 * sc, col)
        e.draw("sphere", Mb @ T(1.95, 1.85, sz * 0.95) @ S(0.3), "#f4f1de", cast=False)
    # bacaklar (faz)
    for k, sz in enumerate((-1, 1)):
        a = ph + k * math.pi
        a1 = 0.7 * math.sin(a); a2 = a1 - 0.9 * max(0.0, math.cos(a)) - 0.2
        hip = (-0.6, 1.9, sz * 0.85)
        kn = (hip[0] + 1.1 * math.sin(a1), hip[1] - 1.1 * math.cos(a1), hip[2])
        ft = (kn[0] + 1.0 * math.sin(a2 + 0.5), max(0.2, kn[1] - 1.0 * math.cos(a2 + 0.5)), kn[2])
        e.draw("sphere", Mb @ T(*hip) @ S(1.3, 1.5, 1.0), col, spec=0.2)
        line(e, P(*hip), P(*kn), 0.36 * sc, col)
        e.draw("sphere", Mb @ T(*kn) @ S(0.8), col, spec=0.2)
        line(e, P(*kn), P(*ft), 0.28 * sc, "#3e8e41")
        e.draw("rbox", Mb @ T(ft[0] + 0.35, max(0.2, ft[1] - 0.1), ft[2]) @ S(1.1, 0.35, 0.8), "#2b3a2b", spec=0.2)
DINOS = [
    (0, "#4caf50", "#ff9800", V(5.35, 0, -13.0)),
    (1, "#9b6bd6", "#ffd166", V(-3.6, 0, -15.0)),
    (2, "#f4a261", "#2a9d8f", V(-11.0, 0, -12.0)),
]
def dino_path(idx, t):
    """Her dinozor: uzaktan kosarak gelir, sonra durur; (konum, yon, kosuyor mu)."""
    tgt = DINOS[idx][3]
    t_arr = G0 + 2.6 + idx * 0.1
    t_start = G0 - 0.4 - idx * 0.15
    start = V(-34.0 + idx * 8.0, 0, -52.0 - idx * 6.0)
    if t < t_start: return None
    k = seg(t, t_start, t_arr)
    p = start + (tgt - start) * ease(k) ** 0.9
    ka = seg(t, F0 - 0.3 + idx * 0.1, F0 + 1.8)
    if ka > 0:
        away = V(-60.0 - idx * 10, 0, -70.0)
        p = tgt + (away - tgt) * ease(ka) ** 1.2
        d = away - tgt; d[1] = 0; d /= np.linalg.norm(d)
        return p, d, True
    d = tgt - start; d[1] = 0; d /= np.linalg.norm(d)
    if k >= 1.0:
        d = V(0, 0, 1.0) if idx == 0 else V(0.35, 0, 1.0); d /= np.linalg.norm(d)
        return p, d, False
    return p, d, True
def garage_flight(t):
    """Garaj: dinozorun agzinda, sonra yere birakilir."""
    k = seg(t, G0 + 1.85, G0 + 2.35)
    mouth_pt = V(5.35 + 0.0, 6.4, -13.0 + 3.6)
    final = V(G_CX, 0, G_CZ)
    if k <= 0: return mouth_pt, 0.5, 0
    p = ballistic(mouth_pt, final + V(0, 0, 0), k, 2.0)
    sc = lerp(0.5, 1.0, ease(k))
    return p, sc, k
def dinos_draw(e, t):
    for idx, (ph0, col, acc, tgt) in enumerate(DINOS):
        st = dino_path(idx, t)
        if st is None: continue
        p, d, run = st
        ph = t * (11.0 if run else 1.5) + idx * 1.3
        jaw = 0.55 if t > G0 + 2.3 and idx == 0 and t < G0 + 3.3 else (0.18 + 0.1 * math.sin(t * 6))
        if idx == 0 and t < G0 + 2.4: jaw = 0.05
        dino(e, T(*p) @ fac_x(d[0], d[2]), t, ph, col, acc, jaw)
        if run:
            puffs(t, int(t * 5) / 5.0, V(p[0], 0.3, p[2]), n=3, spread=2.4, size=2.0, dur=0.8, up=0.5, seed=idx + int(t * 5), color="#cdbfa5")
    # ağızdaki garaj
    if G0 + 0.5 < t < G0 + 2.25:
        p0 = dino_path(0, t)[0]
        gp = V(p0[0], 6.0, p0[2] + 3.4)
        garage(e, t, T(*gp) @ S(0.5) @ T(0, -G_H / 2, 0), 0.5)
    elif G0 + 2.25 <= t < G0 + 2.25 + 0.001:
        pass
    kf = seg(t, G0 + 1.85, G0 + 2.35)
    if 0 < kf < 1.0:
        p, sc, _ = garage_flight(t)
        garage(e, t, T(p[0], p[1], p[2]) @ S(sc) @ T(0, 0, 0), sc)
    if t > G0 + 2.3:
        puffs(t, G0 + 2.3, V(G_CX, 0.4, G_CZ), n=12, spread=5.0, size=2.6, dur=1.5, up=1.5, seed=31)
        # sarsinti: bos

# ---- kedi drift ----
def cat_drift_state(t):
    """(konum, yon, derece, duman)"""
    u = t - F0
    gx = G_CX; gz_front = G_CZ - G_D / 2
    if u < 1.0:
        k = u / 1.0
        p = V(lerp(-16.0, gx - 3.4, ease(k) ** 0.8), 0.05, -8.4)
        return p, V(1, 0, 0), 0.0, False
    if u < 1.75:
        k = ease((u - 1.0) / 0.75)
        ang = k * (math.pi / 2)
        c = V(gx - 3.4, 0, -8.4)
        pos = V(gx - 3.4 + 3.4 * math.sin(ang), 0.05, -8.4 + 3.4 * (1 - math.cos(ang)) * 0.0 + 4.0 * k)
        pos = V(lerp(gx - 3.4, gx, k) + 0.9 * math.sin(k * math.pi), 0.05, lerp(-8.4, gz_front - 0.4, k))
        dyaw = math.pi / 2 * k
        d = V(math.cos(dyaw), 0, math.sin(dyaw))
        return pos, d, -0.55 * math.sin(k * math.pi) - 0.3 * k, True
    if u < 2.25:
        k = (u - 1.75) / 0.5
        return V(gx, 0.05, lerp(gz_front - 0.4, G_CZ + 1.4, ease(k))), V(0, 0, 1), 0.0, True
    if u < 2.55:
        k = (u - 2.25) / 0.3
        return V(gx, 0.05, G_CZ + 1.4 - 0.4 * k), V(math.sin(k * 3.5), 0, math.cos(k * 3.5)), 0.5, True
    k = (u - 2.55) / 0.5
    return V(gx, 0.05, lerp(G_CZ + 1.0, gz_front - 3.5, ease(k))), V(0, 0, -1), 0.0, k < 0.8
def drift_draw(e, t):
    if t < F0 - 0.1 or t > F0 + 3.2: return
    p, d, lean, smoke = cat_drift_state(t)
    if t > F0 + 3.05: p = V(G_CX, 0.05, G_CZ - G_D / 2 - 3.5)
    dd = d if np.linalg.norm(d) > 0.01 else V(0, 0, -1)
    cat_draw(e, t, p, dd, 1.5, lean, 1.1)
    if smoke:
        for j in range(5):
            q = p - dd * (0.4 + j * 0.5) + V(0, 0.2 + 0.12 * j, 0)
            A("sphere", T(*q) @ S(0.9 + 0.35 * j), "#e8e8ee", 0.2, 0.45 * (1 - j / 5.5))
    # fren izleri
    u = t - F0
    if u > 1.0:
        for j in range(12):
            tt = F0 + 1.0 + j * 0.06
            if tt > t: break
            pp = cat_drift_state(tt)[0]
            e.draw("box", T(pp[0], 0.04, pp[2]) @ S(0.25, 0.02, 0.8), "#2b2d33", cast=False)

# ---- bizim adam + dizayncı ----
def seat_state():
    return dict(legs=((1.45, 0.05), (1.45, 0.05)), arms=((0.9, 1.0), (0.9, 1.0)), head=0.0, face=0.04, eyes=1.0, lean=0.18, hip=0.72)
CL_PATH_OUT = [(SOFA[0], SOFA[1]), (0.9, -4.4), (DX, -6.0), (DX, -8.4), YARD_CL]
def classic_state(t):
    """bizim adam: kanepede oturur, sonra cikip avluda bekler."""
    st = seat_state(); st["pos"] = V(SOFA[0], 0, SOFA[1] - 0.05); st["dir"] = V(0, 0, -1)
    st["walk"] = None
    if t < B0 + 0.1:
        st["head"] = 0.04 * math.sin(t * 1.3)
        if t > 1.6: st["head"] = 0.22 * ease(seg(t, 1.6, 2.0))
        if CL["d1"]["start"] < t < B0: st["face"] = 0.18; st["eyes"] = 1.2
        if t > CL["d2"]["start"] and t < B0: st["face"] = 0.12
        return st
    # kalkis + yuruyus
    walk = [V(SOFA[0], 0, SOFA[1]), V(0.8, 0, -4.6), V(DX, 0, -6.4), V(DX, 0, -8.6), V(YARD_CL[0], 0, YARD_CL[1])]
    cl = poly_len([(p[0], p[2]) for p in walk])
    u = seg(t, B0 + 0.3, B0 + 2.6)
    s = ease(u) * cl[-1] if u < 1 else cl[-1]
    pt, dd = poly_at([(p[0], p[2]) for p in walk], cl, s)
    st["pos"] = V(pt[0], 0, pt[1])
    ang = 0.0
    if u < 1:
        st["dir"] = V(dd[0], 0, dd[1]); st["walk"] = t * 9.0
        st["lean"] = 0.06; st["hip"] = 0.95; st["legs"] = None
        st["arms"] = None
    else:
        st["dir"] = V(0.25, 0, 1.0); st["lean"] = 0.0; st["hip"] = 0.97; st["legs"] = ((0, 0), (0, 0))
        st["arms"] = ((0.1, 0.1), (0.1, 0.1)); st["eyes"] = 1.2; st["face"] = 0.15
        st["head"] = 0.05 * math.sin(t * 2)
    return st
LEG0 = ((0.0, 0.0), (0.0, 0.0))
def walk_legs(ph, amp=0.62):
    out = []
    for k in range(2):
        p = ph + k * math.pi
        a1 = amp * math.sin(p); bend = 0.9 * max(0.0, math.cos(p))
        out.append((a1, a1 - bend))
    return tuple(out)
def classic_draw(e, t):
    st = classic_state(t)
    if DARK0 <= t < BACK: return
    if t >= S0 + 0.1:
        # tepki + son fiske
        pass
    face = st.get("face", 0.1); eyes = st.get("eyes", 1.0)
    if st["walk"] is not None:
        ph = st["walk"]
        legs = walk_legs(ph, 0.62); arms = ((0.5 * math.sin(ph + math.pi), 0.5 * math.sin(ph + math.pi) + 0.4), (0.5 * math.sin(ph), 0.5 * math.sin(ph) + 0.4))
        person(e, T(*st["pos"]) @ fac_x(st["dir"][0], st["dir"][2]), 0.95, 0.06, 0.0, legs, arms, face=0.14, eyes=1.1, t=t)
        return
    legs, arms = st["legs"] if st["legs"] is not None else seat_state()["legs"], st["arms"]
    hip = st["hip"]
    M = T(*st["pos"]) @ fac_x(st["dir"][0], st["dir"][2])
    # tepkiler
    if t > Y0 and t < G0 + 0.2:      # araba yok: omuz silkme
        arms = ((2.6, 2.4), (2.6, 2.4)); face = 0.25
    if HIT["F"] - 0.2 < t < HIT["B"] + 1.5: face = 0.28; eyes = 1.35; arms = ((2.8, 2.9), (2.8, 2.9))
    if K0 < t < K0 + 5.0: face = 0.25; eyes = 1.3
    if X0 + 1.0 < t < X0 + 2.0: face = 0.3; eyes = 1.4; arms = ((2.7, 2.7), (2.7, 2.7))
    if G0 + 1.0 < t < G0 + 3.0: face = 0.3; eyes = 1.4; arms = ((1.2, 1.3), (1.2, 1.3))
    if t > S0 + 0.3 and t < SNAP2 + 0.2:
        face = 0.2; eyes = 1.4; arms = ((0.5, 0.6), (2.7, 2.9)) if t < SNAP2 - 0.3 else ((0.5, 0.6), (3.0, 3.2))
    person(e, M, hip, st["lean"], st.get("head", 0.0), legs if legs is not None else LEG0, arms, face=face, eyes=eyes, t=t)

# ---- Man (dizayncı) ----
def man_pos(t):
    """(konum, yon, durum)"""
    z0 = -17.0
    t_walk_end = 3.45
    if t < t_walk_end:
        z = z0 + 3.7 * t
        zdoor = -HZ
        x = DX if z < -5.0 else lerp(DX, MAN_IN[0], seg(z, -5.0, MAN_IN[1]))
        z = min(z, MAN_IN[1])
        return V(x, 0, z), V(0, 0, 1) if z < -5.0 else V(-0.4, 0, 0.45), "walk"
    d_look = V(SOFA[0] - MAN_IN[0], 0, SOFA[1] - MAN_IN[1]); d_look /= np.linalg.norm(d_look)
    if t < B0 + 1.2: return V(MAN_IN[0], 0, MAN_IN[1]), d_look, "talk"
    walk = [V(MAN_IN[0], 0, MAN_IN[1]), V(DX, 0, -6.0), V(DX, 0, -8.8), V(YARD_MAN[0], 0, YARD_MAN[1])]
    cl = poly_len([(p[0], p[2]) for p in walk])
    u = seg(t, B0 + 1.2, B0 + 3.3)
    if u < 1:
        pt, dd = poly_at([(p[0], p[2]) for p in walk], cl, ease(u) * cl[-1])
        return V(pt[0], 0, pt[1]), V(dd[0], 0, dd[1]), "walk"
    # avlu: bakis yonu olaya gore
    look = V(0.0, 0, 2.0)
    if C0 - 1 < t < U0: look = V(-0.5, 0, 1.0)
    if t > K0 - 1: look = V(-0.3, 0, 1.0)
    look = look / np.linalg.norm(look)
    if Y0 - 0.2 < t < G0 - 0.3: return V(YARD_MAN[0] - 1.2, 0, YARD_MAN[1]), V(-0.15, 0, 1.0) / np.linalg.norm(V(-0.15, 0, 1.0)), "shrug"
    if t >= SNAP2 - 2.0: pass
    return V(YARD_MAN[0], 0, YARD_MAN[1]), look, "idle"
def man_draw(e, t):
    if t >= S0 + 0.9 and DARK0 <= t: pass
    # fiske sonrasi kaybolur
    gone_t = S0 + 0.55
    if t >= gone_t + 0.35: return
    p, d, mode = man_pos(t)
    sc = 1.0
    if t >= gone_t: sc = max(0.04, 1 - ease(seg(t, gone_t, gone_t + 0.3)))
    if mode == "walk":
        MAN.walk(t * 7.0, amp=0.48)
    elif mode == "shrug":
        MAN.stand(); MAN.arms_down()
        MAN.pose_arms(left=(0.5, -0.1, 0.4), right=(-0.5, -0.1, 0.4))
        if t > Y0 + 0.4: MAN.look(0.3 * math.sin(t * 5), 0.0)
    else:
        MAN.stand(); MAN.arms_down()
        if mode == "talk":
            g = math.sin(t * 4.0)
            if CL["d1"]["start"] <= t <= CL["d1"]["start"] + CL["d1"]["dur"]:
                MAN.pose_arms(right=(-0.4, 0.05 + 0.1 * g, 0.5))
        elif mode == "idle":
            if S0 - 0.1 < t < S0 + 0.45:
                MAN.pose_arms(right=(-0.12, 0.2, 0.42))    # fiske
            else:
                MAN.look(0.2 * math.sin(t * 1.2), 0.0)
    MAN.push()
    expr = 0.45 if mode in ("talk",) else (0.1 if mode != "shrug" else -0.1)
    M = T(*p) @ fac_z(d[0], d[2]) @ S(sc)
    MAN.draw(M, expr=expr, eyes=1.0)
    if S0 + 0.45 < t < S0 + 1.6:
        sparkles(t, S0 + 0.5, V(p[0], 0.2, p[2]), n=18, dur=1.1, rad=2.6)

DARK0 = SNAP2 + 0.45
DARKC = V(300.0, 0, 0.0)
BTN_POS = [V(298.0, 0, 4.2), V(300.0, 0, 5.0), V(302.0, 0, 4.2)]
BTN_COL = ["#2f80ff", "#ff2d2d", "#ffb300"]
BTN_TXT = ["BEĞEN", "ABONE OL", "YORUM YAP"]
def dark_world(e, t):
    e.draw("cyl", T(300, -0.3, 2) @ S(46, 0.4, 46), "#0c1328", spec=0.5, cast=False)
    for i in range(-10, 11):
        e.draw("box", T(300 + i * 2.2, 0.0, 2) @ S(0.06, 0.04, 44), "#18f0ff", 0.9, cast=False)
        e.draw("box", T(300, 0.0, 2 + i * 2.2) @ S(44, 0.04, 0.06), "#18f0ff", 0.9, cast=False)
    for i in range(14):
        a = i * 0.9
        e.draw("sphere", T(300 + 18 * math.cos(a), 6 + 4 * math.sin(a * 2.3), 18 * math.sin(a) + 2) @ S(0.25), "#ffffff", 1.0, cast=False)
    for j in range(3):
        pres = seg(t, BTN[j], BTN[j] + 0.25) * (1 - seg(t, BTN[j] + 0.25, BTN[j] + 0.8))
        lit = 1.0 if t >= BTN[j] else 0.0
        bp = BTN_POS[j]
        e.draw("cyl", T(bp[0], 0.2, bp[2]) @ S(2.6, 0.4, 2.6), "#20263b", spec=0.3)
        y = 0.55 - 0.18 * (1 if t >= BTN[j] and t < BTN[j] + 0.4 else 0)
        e.draw("cyl", T(bp[0], y, bp[2]) @ S(2.2, 0.35, 2.2), BTN_COL[j], 0.55 + 0.4 * lit, spec=0.5)
        if lit and t < BTN[j] + 1.0:
            kk = (t - BTN[j]) / 1.0
            A("torus", T(bp[0], 0.6, bp[2]) @ S(2.4 + 4 * kk, 0.5, 2.4 + 4 * kk), BTN_COL[j], 1.0, 0.7 * (1 - kk))
    # bizim adam: butonlara tek tek ziplar
    pos = V(300.0, 0, 1.4); d = V(0, 0, 1.0); hop = 0.0
    for j in range(3):
        a0 = (BTN[j] - 0.55) if j else (DK0 + 0.15)
        a1 = BTN[j]
        if a0 <= t <= a1 + 0.15:
            prev = V(300.0, 0, 1.4) if j == 0 else BTN_POS[j - 1] + V(0, 0, -0.9)
            tgt = BTN_POS[j] + V(0, 0.35, 0)
            k = seg(t, a0, a1)
            pos = ballistic(prev, tgt, k, 1.4) if k < 1.0 else tgt
            d = tgt - prev; d[1] = 0; d = d / max(1e-6, np.linalg.norm(d))
            break
        if t > a1 + 0.15:
            pos = BTN_POS[j] + V(0, 0.55, -0.9); d = V(0, 0, 1.0)
    person(e, T(*pos) @ fac_x(d[0], d[2]), 0.95, 0.0, 0.0, ((0.3, 0.1), (-0.3, 0.1)), ((2.2, 2.3), (2.2, 2.3)), face=0.3, eyes=1.3, t=t)

# ---------------- dunya ----------------
def world(t):
    ALPHA.clear()
    if DARK0 <= t < BACK:
        dark_world(eng, t); flush_alpha(eng); return
    scenery(eng, t)
    house(eng, t)
    draw_old_items(eng, t)
    draw_truck(eng, t)
    crane_draw(eng, t)
    machines(eng, t)
    ufo_draw(eng, t)
    plane_draw(eng, t)
    helis_draw(eng, t)
    cat_jet(eng, t)
    horse_draw(eng, t)
    roof_heli(eng, t)
    bomb_draw(eng, t)
    dinos_draw(eng, t)
    drift_draw(eng, t)
    classic_draw(eng, t)
    man_draw(eng, t)
    # vinc vurus tozu / molozlari
    for w, th in HIT.items():
        c = {"F": V(0, 2.2, -7.2), "L": V(-3.0, 2.2, 0), "R": V(3.1, 2.2, 0), "B": V(0, 2.2, 7.2)}[w]
        puffs(t, th, c, n=9, spread=3.0, size=2.4, dur=1.7, up=1.8, seed=ord(w))
        debris(eng, t, th, c, n=10, v=6.0, dur=1.2, seed=ord(w) + 1)
    # UFO ile tuglalarin birlesmesi: parilti
    if U0 + 1.5 < t < U0 + 2.7:
        for i in range(10):
            a = i * 0.7 + t * 8
            A("sphere", T(math.cos(a) * 3.0, 1.0 + 3.0 * ((t * 2 + i * 0.3) % 1), math.sin(a) * 6.0) @ S(0.25), "#ffffff", 1.0, 0.8)
    # donusen kedi tepkisi / isinlanma
    if BACK <= t < BACK + 1.0:
        sparkles(t, BACK, V(YARD_CL[0], 0, YARD_CL[1]), n=20, dur=1.0, rad=2.4)
    flush_alpha(eng)

# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
def build_wp():
    wp = []
    # A: gelis (dis) + ic
    wp += [K(0.0, (7.5, 3.6, -22.0), (1.4, 1.9, -7.0), 62), K(1.4, (4.6, 2.6, -14.5), (1.4, 2.0, -7.0), 62), K(2.7, (-0.6, 2.8, -11.0), (1.4, 1.9, -6.0), 62), K(3.3, (-0.4, 3.2, -10.6), (1.4, 1.8, -5.0), 60)]
    return wp
CAMSEGS = []
def seg_cam(t0, t1, wps): CAMSEGS.append((t0, t1, sorted(wps, key=lambda w: w[0])))
# 1) dis gelis
seg_cam(0.0, 3.35, [K(0.0, (8.0, 3.6, -23.0), (1.4, 1.9, -7.0), 62), K(1.3, (4.8, 2.6, -15.5), (1.4, 2.0, -7.0), 62), K(2.4, (0.0, 2.7, -12.5), (1.4, 1.9, -6.0), 62), K(3.4, (-2.0, 3.0, -11.0), (1.4, 1.8, -4.8), 62)])
# 2) ic sohbet
seg_cam(3.35, B0 + 0.55, [K(3.35, (3.9, 2.0, -5.9), (-0.3, 1.4, -3.4), 66), K(CL["d1"]["start"] + 1.0, (2.6, 2.6, -2.4), (-0.4, 1.5, -4.0), 64), K(CL["d2"]["start"] - 0.1, (2.2, 2.3, -5.6), (-1.0, 1.4, -2.9), 60), K(B0 + 0.6, (1.4, 2.4, -6.4), (-1.0, 1.4, -3.2), 60)])
# 3) kamyon: avlu
seg_cam(B0 + 0.55, C0 + 0.5, [K(B0 + 0.55, (9.0, 3.2, -16.0), (1.4, 2.0, -8.5), 62), K(B0 + 2.2, (-5.0, 3.4, -15.5), (2.0, 2.2, -8.8), 62), K(B0 + 4.0, (5.0, 4.8, -17.5), (5.0, 1.8, -9.0), 62), K(B0 + 5.2, (12.0, 3.0, -17.0), (11.0, 2.0, -9.0), 62), K(C0 + 0.6, (6.0, 5.0, -19.0), (0.0, 2.5, -4.0), 66)])
# 4) vinc
seg_cam(C0 + 0.5, B1 + 0.4, [K(C0 + 0.5, (-6.0, 5.0, -21.0), (-6.0, 4.0, -4.0), 68), K(HIT["F"], (7.0, 3.4, -16.0), (0.0, 2.6, -7.0), 62), K(HIT["L"] - 0.2, (-14.0, 4.0, -12.0), (-3.0, 2.6, -1.0), 62), K(HIT["R"] - 0.2, (14.0, 5.5, -12.0), (3.0, 2.8, 0.0), 62), K(HIT["B"] - 0.2, (12.0, 4.5, 10.0), (0.5, 2.8, 5.0), 62), K(B1 + 0.5, (-4.0, 12.0, -22.0), (0.0, 2.0, 0.0), 64)])
# 5) tugla + UFO + ucak
seg_cam(B1 + 0.4, U0 + 3.2, [K(B1 + 0.4, (-4.0, 12.0, -22.0), (0.0, 3.0, 0.0), 64), K(B1 + 1.8, (14.0, 10.0, -16.0), (0.0, 4.0, 0.0), 62), K(U0 + 0.8, (-20.0, 9.0, -25.0), (0.0, 9.0, 0.0), 64), K(U0 + 1.9, (-19.0, 5.5, -25.0), (0.0, 5.0, 0.0), 62), K(U0 + 3.3, (-14.0, 5.0, -19.0), (0.0, 3.0, -3.0), 62)])
# 6) alci ucagi + helikopter
seg_cam(U0 + 3.2, K0 - 0.1, [K(U0 + 3.2, (-12.0, 4.0, -16.0), (-4.0, 4.0, -9.0), 62), K(P0 + 1.0, (-2.0, 12.0, -22.0), (4.0, 3.0, -6.0), 64), K(P0 + 2.4, (20.0, 9.0, -4.0), (4.0, 3.5, 0.0), 62), K(H0 + 1.0, (16.0, 6.0, -14.0), (0.0, 3.0, 0.0), 66), K(H0 + 2.4, (-14.0, 4.0, -15.0), (0.0, 3.0, 0.0), 64), K(K0 - 0.1, (-9.0, 3.0, -13.0), (2.0, 1.4, -9.0), 62)])
# 7) jet kedi (5 sn)
seg_cam(K0 - 0.1, X0 - 0.2, [K(K0 - 0.1, (-9.0, 3.0, -13.0), (4.0, 1.2, -9.0), 62), K(K0 + 1.2, (9.0, 10.0, -19.0), (0.0, 1.0, -6.0), 62), K(K0 + 2.0, (-14.0, 11.0, -7.0), (-2.0, 0.5, 2.0), 64), K(K0 + 3.0, (-7.0, 14.0, 18.0), (0.5, 0.5, 2.0), 64), K(K0 + 3.8, (8.0, 13.0, 6.0), (0.5, 0.5, 0.0), 66), K(X0 - 0.2, (8.0, 12.0, -10.0), (0.0, 1.0, 0.0), 66)])
# 8) bomba
seg_cam(X0 - 0.2, Z0 - 0.1, [K(X0 - 0.2, (8.0, 12.0, -10.0), (0.0, 2.0, 0.0), 64), K(X0 + 1.2, (-9.0, 8.0, -9.0), (0.0, 2.5, 0.0), 64), K(X0 + 2.2, (-5.0, 9.5, -2.0), (0.5, 0.8, 1.0), 66), K(Z0 - 0.1, (-9.0, 10.0, 6.0), (0.0, 0.8, 0.0), 66)])
# 9) at
seg_cam(Z0 - 0.1, R0 - 0.1, [K(Z0 - 0.1, (-13.0, 5.0, -16.0), (-4.0, 1.6, -9.0), 62), K(Z0 + 0.8, (10.0, 5.5, -17.0), (3.0, 2.0, -6.0), 64), K(Z0 + 1.6, (15.0, 6.0, 4.0), (5.0, 2.0, 2.0), 62), K(Z0 + 2.4, (3.0, 7.0, 18.0), (0.0, 2.2, 7.0), 62), K(R0 - 0.1, (-14.0, 8.0, 6.0), (-1.0, 3.0, 0.0), 62)])
# 10) cati
seg_cam(R0 - 0.1, Y0 - 0.1, [K(R0 - 0.1, (-14.0, 8.0, 6.0), (0.0, 7.0, 0.0), 64), K(R0 + 1.4, (12.0, 9.0, -12.0), (0.0, 7.5, 0.0), 64), K(R0 + 2.4, (-16.0, 8.0, -14.0), (0.0, 4.5, 0.0), 62), K(Y0 - 0.1, (-12.0, 3.4, -18.0), (2.0, 2.0, -10.0), 62)])
# 11) araba: yok
seg_cam(Y0 - 0.1, G0 + 0.6, [K(Y0 - 0.1, (-1.0, 2.8, -16.0), (2.4, 2.3, -9.0), 54), K(Y0 + 0.9, (0.6, 2.6, -15.0), (2.6, 2.3, -9.0), 46), K(G0 + 0.6, (-6.0, 4.0, -19.0), (0.0, 3.0, -6.0), 62)])
# 12) dinozorlar + garaj
seg_cam(G0 + 0.6, F0 - 0.1, [K(G0 + 0.6, (-6.0, 4.0, -19.0), (0.0, 3.0, -8.0), 62), K(G0 + 1.6, (16.0, 5.0, -21.0), (5.0, 3.0, -9.0), 66), K(G0 + 2.5, (18.0, 7.0, -3.0), (5.0, 2.0, 0.0), 60), K(F0 - 0.1, (3.0, 6.0, -20.0), (4.0, 1.5, -6.0), 62)])
# 13) kedi drift
seg_cam(F0 - 0.1, S0 - 0.1, [K(F0 - 0.1, (-10.0, 2.5, -14.0), (-4.0, 1.0, -8.4), 64), K(F0 + 1.0, (-1.0, 4.0, -15.0), (4.0, 1.0, -7.5), 64), K(F0 + 1.8, (10.0, 3.2, -13.0), (5.2, 1.2, -3.0), 62), K(F0 + 2.6, (13.0, 5.0, -7.0), (5.3, 1.5, 0.0), 62), K(S0 - 0.1, (6.0, 3.0, -17.0), (3.0, 2.4, -9.0), 58)])
# 14) fiske + isinlanma
seg_cam(S0 - 0.1, DK0, [K(S0 - 0.1, (6.0, 3.0, -17.0), (3.5, 2.4, -9.0), 54), K(S0 + 0.9, (2.0, 2.8, -15.0), (0.0, 2.0, -9.2), 54), K(S0 + 2.8, (-3.5, 2.6, -14.0), (-0.6, 2.2, -9.2), 50), K(SNAP2 - 0.1, (-3.0, 2.6, -12.5), (-0.6, 2.3, -9.2), 44)])
# 15) karanlik
seg_cam(DK0, BACK, [K(DK0, (303.0, 4.0, -6.0), (300.0, 1.4, 2.5), 58), K(BTN[0], (291.0, 4.5, 16.0), (298.5, 1.2, 3.8), 56), K(BTN[1], (300.0, 6.0, 19.0), (300.0, 1.2, 4.0), 56), K(BTN[2], (309.0, 4.5, 15.0), (301.5, 1.2, 3.8), 56), K(BACK, (300.0, 9.0, 21.0), (300.0, 1.0, 4.0), 56)])
# 16) donus + tur
seg_cam(BACK, TOTAL + 1.0, [K(BACK, (-4.0, 2.4, -14.5), (-0.6, 2.2, -9.2), 52), K(BACK + 1.6, (-14.0, 5.0, -20.0), (0.0, 3.0, -4.0), 62), K(BACK + 3.2, (-22.0, 8.0, 4.0), (2.0, 3.0, 0.0), 62), K(TOTAL + 1.0, (-14.0, 12.0, 24.0), (2.0, 3.0, 0.0), 64)])
CAMO = None
if "--cam" in sys.argv:
    i = sys.argv.index("--cam"); v = [float(x) for x in sys.argv[i + 1:i + 8]]
    CAMO = (V(*v[0:3]), V(*v[3:6]), v[6])
def cam_at(t):
    if CAMO is not None: return CAMO
    seg_ = CAMSEGS[0]
    for sgm in CAMSEGS:
        if sgm[0] <= t < sgm[1]: seg_ = sgm; break
    else:
        seg_ = CAMSEGS[-1]
    wps = seg_[2]
    tt = max(wps[0][0], min(wps[-1][0], t))
    out = []
    for k in (1, 2, 3):
        pts = [(w[0], np.asarray(w[k], float)) for w in wps]
        out.append(path_at(pts, tt))
    e, g, f = out
    e = e + V(0.06 * math.sin(t * 1.9), 0.05 * math.sin(t * 2.7 + 1), 0.06 * math.sin(t * 1.3 + 2))
    return e, g, float(f)

# ---------------- HUD ----------------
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
    (0.0, "ÖNCE: DİZAYNCI GELİR", "kapı kendi açılır"),
    (B0, "ADIM 1: EŞYALARI BOŞALT", "hepsi kamyona"),
    (C0, "ADIM 2: ESKİ EVİ YIK", "dev vinç"),
    (B1, "ADIM 3: TUĞLA İNDİR", "yukarıdan"),
    (U0, "ADIM 4: UFO ZEMİNİ KURAR", "ışın at, duvar çıksın"),
    (P0, "ADIM 5: ALÇI UÇAĞI", "geçerken sıçrat"),
    (H0, "ADIM 6: HELİKOPTERLE DÜZLE", "dümdüz olsun"),
    (K0, "ADIM 7: JET KEDİ BOYAR", "5 saniyede iç ve dış"),
    (X0, "ADIM 8: İÇ DİZAYN", "bomba!"),
    (Z0, "ADIM 9: AT CAMLARI TAKAR", "yürüdüğü her yere"),
    (R0, "ADIM 10: ÇATI", "helikopter oturtur"),
    (Y0, "ADIM 11: ARABA", "elimizde yok"),
    (G0, "ADIM 12: GARAJ", "dinozor getirir"),
    (F0, "ADIM 13: KEDİ DRİFT", "garaja park"),
    (S0, "SON: ÜCRETSİZ DİZAYN", "fiyat: 0 TL"),
]
def stage_of(t):
    cur = STAGES[0]
    for s in STAGES:
        if t >= s[0]: cur = s
    return cur
def hud(img, t, e):
    if DARK0 <= t < BACK:
        title, sub = "IŞINLANDIN: BUTONLARA BAS", "hepsine basınca geri dönersin"
    else:
        _, title, sub = stage_of(t)
    n = [i for i, s in enumerate(STAGES) if t >= s[0]][-1]
    band = Image.new("RGBA", (W, 330), (10, 12, 26, 140))
    img.paste(band, (0, 0), band)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((250, 36, 830, 92), 28, fill=(30, 41, 80), outline=AMBER, width=3)
    center(d, 46, "KODLA GÖRELİM · BONUS BÖLÜM", fnt(31), AMBER)
    center(d, 108, title, fnt(52 if len(title) > 24 else 60), INK, stroke=3)
    center(d, 188, sub, fnt(36), AMBER, stroke=2)
    d.rounded_rectangle((330, 252, 750, 316), 20, fill=(20, 24, 44), outline=(74, 222, 128), width=4)
    center(d, 258, "FİYAT: 0 TL", fnt(46), (74, 222, 128), x0=330, x1=750, stroke=2)
    overlays(d, t, e)
    caption(d, t)
    # son soru + sonraki bolum
    if t > TOTAL - 3.4:
        center(d, 1300, "SEN OLSAN EVİNİ NASIL YAPTIRIRDIN?", fnt(46), (255, 226, 90), stroke=5, sfill=(10, 12, 28))
        center(d, 1380, "YARIN 06:00 · BÖLÜM 16", fnt(50), (56, 189, 248), stroke=3)
    # son karartma
    fade = seg(t, TOTAL - 0.8, TOTAL)
    if fade > 0:
        ov = Image.new("RGBA", (W, H), (0, 0, 0, int(255 * fade)))
        img.paste(ov, (0, 0), ov)
    return img

def caption(d, t):
    for key, c in CL.items():
        if c["start"] - 0.05 <= t <= c["start"] + c["dur"] + 0.35:
            rel = t - c["start"]; toks = c["toks"]; tb = c["tb"]
            cur = 0
            for i, (a, b) in enumerate(tb):
                if rel >= a - 0.02: cur = i
            pages = []; page = []; f = fnt(70)
            for i in range(len(toks)):
                trial = page + [i]
                wtxt = " ".join(toks[j][0] for j in trial)
                if len(trial) > 3 or d.textlength(wtxt, font=f) > 900: pages.append(page); page = [i]
                else: page = trial
            if page: pages.append(page)
            pg = next((p for p in pages if cur in p), pages[-1])
            fbig = fnt(80)
            ws = []; xt = 0
            for j in pg:
                fn = fbig if j == cur else f
                ww = d.textlength(toks[j][0], font=fn); ws.append(ww); xt += ww
            sp = 22; x = W / 2 - (xt + sp * (len(pg) - 1)) / 2; y = 1390
            who = c["who"]
            wcol = (255, 190, 80) if who == "DİZAYNCI" else (120, 220, 255)
            center(d, y - 70, who, fnt(36), wcol, stroke=4, sfill=(10, 12, 28))
            for j, ww in zip(pg, ws):
                w_, fl = toks[j]
                col = (255, 84, 84) if fl == "r" else ((45, 226, 210) if fl == "t" else ((255, 226, 90) if j == cur else (255, 255, 255)))
                fn = fbig if j == cur else f
                d.text((x, y - (6 if j == cur else 0)), w_, font=fn, fill=col, stroke_width=7, stroke_fill=(10, 12, 28))
                x += ww + sp
            return

def tag(d, e, p, text, t, t0, off=(0, -170), col=TEAL, size=44):
    k = pop(t, t0, 0.4)
    if k <= 0.01: return
    x, y = e.project(p); x *= W / RW; y *= H / RH
    if x < -5000: return
    f = fnt(size); tw = d.textlength(text, font=f)
    bx, by = x + off[0], y + off[1]
    bx = max(tw / 2 + 50, min(W - tw / 2 - 50, bx)); by = max(380, min(1280, by))
    x = max(30, min(W - 30, x)); y = max(340, min(1500, y))
    d.line((x, y, bx, by), fill=col, width=5)
    d.ellipse((x - 11, y - 11, x + 11, y + 11), fill=col, outline=(255, 255, 255), width=3)
    pw, ph = tw + 44, size + 30
    s = min(1.0, k)
    d.rounded_rectangle((bx - pw / 2 * s, by - ph / 2 * s, bx + pw / 2 * s, by + ph / 2 * s), 22, fill=(10, 40, 48), outline=col, width=5)
    if s > 0.8: d.text((bx - tw / 2, by - size * 0.62), text, font=f, fill=col)
def bang(d, e, p, t, t0, off=(0, -80)):
    k = pop(t, t0, 0.3)
    if k <= 0.01: return
    x, y = e.project(p); x *= W / RW; y *= H / RH
    if x < -5000: return
    bx = max(60, min(W - 60, x + off[0])); by = max(400, min(1300, y + off[1] + 8 * math.sin(t * 9)))
    r = 52 * min(1.1, k)
    d.ellipse((bx - r, by - r, bx + r, by + r), fill=(235, 40, 50), outline=(255, 255, 255), width=6)
    f = fnt(int(r * 1.35)); tw = d.textlength("!", font=f)
    d.text((bx - tw / 2, by - r * 0.85), "!", font=f, fill=(255, 255, 255))
def readout(d, e, p, text, col, t, t0, off=(0, -110), size=36):
    k = pop(t, t0, 0.3)
    if k <= 0.01: return
    x, y = e.project(p); x *= W / RW; y *= H / RH
    if x < -5000: return
    f = fnt(size); tw = d.textlength(text, font=f)
    bx, by = x + off[0], y + off[1]
    bx = max(tw / 2 + 40, min(W - tw / 2 - 40, bx)); by = max(400, min(1280, by))
    d.rounded_rectangle((bx - tw / 2 - 18, by - size * 0.8, bx + tw / 2 + 18, by + size * 0.8), 14, fill=(14, 14, 28), outline=col, width=4)
    d.text((bx - tw / 2, by - size * 0.62), text, font=f, fill=col)

def overlays(d, t, e):
    if DARK0 <= t < BACK:
        for j in range(3):
            p = BTN_POS[j] + V(0, 0.95, 0)
            x, y = e.project(p); x *= W / RW; y *= H / RH
            if x < -5000: continue
            f = fnt(40); tw = d.textlength(BTN_TXT[j], font=f)
            d.text((x - tw / 2, y - 22), BTN_TXT[j], font=f, fill=(255, 255, 255), stroke_width=5, stroke_fill=(10, 12, 28))
        return
    if t < 3.4:
        pass
    if t0 := (B0 + 1.0) <= t < B0 + 2.4: pass
    if C0 + 0.9 < t < HIT["B"] + 1: tag(d, e, crane_ball_pt(t), "YIKIM TOPU", t, C0 + 1.0, off=(-150, -200))
    if B1 + 1.0 < t < U0 + 1.5: tag(d, e, V(0, 6.0, 0), "TUĞLA YAĞMURU", t, B1 + 1.0, off=(0, -220))
    if U0 + 1.0 < t < U0 + 3.0: tag(d, e, ufo_pos(t) + V(0, 0.5, 0), "UFO", t, U0 + 1.0, off=(120, 160))
    if P0 + 0.2 < t < P0 + 2.4: tag(d, e, plane_state(t)[0], "ALÇI UÇAĞI", t, P0 + 0.3, off=(0, -170))
    if H0 + 0.5 < t < H0 + 2.4: tag(d, e, HELI_HOVER[0][0], "HELİKOPTER", t, H0 + 0.6, off=(-30, -170))
    if K0 + 0.3 < t < K0 + 4.6:
        p, dd = cat_run_pos(t); tag(d, e, V(p[0], 1.6, p[1]), "JET KEDİ", t, K0 + 0.4, off=(0, -190), col=RED)
    if X0 - 0.2 < t < X0 + 1.1: tag(d, e, V(0, lerp(40.0, 0.7, seg(t, X0, X0 + 1.1) ** 1.7), 0) + V(0, 1.5, 0), "BOMBA", t, X0 - 0.1, off=(0, -150), col=RED)
    if X0 + 1.7 < t < X0 + 3.0: tag(d, e, V(0, 3.0, 0), "İÇ DİZAYN HAZIR", t, X0 + 1.8, off=(0, -250))
    if Z0 + 0.1 < t < Z0 + 3.0 and HORSE:
        p, dd = horse_state(t); tag(d, e, V(p[0], 3.4, p[1]), "CAM ATI", t, Z0 + 0.2, off=(0, -170))
    if R0 + 0.3 < t < R0 + 2.8: tag(d, e, V(0, WH + RIDGE + 7.0 - 6.0 * ease(seg(t, R0 + 1.1, R0 + 2.0)), 0), "ÇATI", t, R0 + 0.4, off=(150, -120))
    if Y0 + 0.15 < t < G0: readout(d, e, V(YARD_MAN[0] - 1.2, 3.6, YARD_MAN[1]), "ARABA: YOK", RED, t, Y0 + 0.4, off=(0, -190), size=44)
    if G0 + 0.8 < t < G0 + 3.2: tag(d, e, V(5.35, 8.0, -9.5), "GARAJ", t, G0 + 0.9, off=(-130, -150))
    if F0 + 0.3 < t < F0 + 2.4:
        p, dd, _, _ = cat_drift_state(t); tag(d, e, V(p[0], 1.7, p[2]), "KEDİ DRİFT", t, F0 + 0.4, off=(-100, -190), col=RED)
    if S0 + 4.7 < t < SNAP2 + 0.2:
        bang(d, e, V(YARD_CL[0], 3.6, YARD_CL[1]), t, S0 + 4.8, off=(80, -40))
def crane_ball_pt(t):
    return path_at(BALL_KEYS, max(BALL_KEYS[0][0], t)) + V(0, 1.8, 0)

# ---------------- render ----------------
def render(t):
    eye, tgt, fov = cam_at(t)
    dark = DARK0 <= t < BACK
    eng.shadow_begin((300.0, 1.0, 2.0) if dark else (0.0, 2.0, -3.0), 14.0 if dark else 20.0)
    world(t)
    eng.begin(eye, tgt, fov, "#05070f" if dark else "#a6dcff")
    world(t)
    im = Image.fromarray(post(eng.end()))
    if PREV: im = im.resize((W, H), Image.LANCZOS)
    return hud(im, t, eng)

if STILL:
    render(STILL[0]).save(STILL[1]); print("kaydedildi", STILL[1]); sys.exit()
if "--stills" in sys.argv:
    i = sys.argv.index("--stills"); ts = [float(x) for x in sys.argv[i + 1].split(",")]; pre = sys.argv[i + 2]
    for tt in ts:
        render(tt).resize((540, 960), Image.LANCZOS).save(f"{pre}_{tt:05.1f}.png"); print("kaydedildi", tt, flush=True)
    sys.exit()

# ---------------- ses ----------------
NS = int(TOTAL * SR) + SR
def tvec(dur): return np.arange(int(dur * SR)) / SR
def env_ad(n, a, d):
    t_ = np.arange(n) / SR
    return np.minimum(1, t_ / max(1e-3, a)) * np.exp(-t_ / max(1e-3, d))
def sfx_noise(dur, lp=40, decay=0.4, g=1.0, seed=1):
    n = int(dur * SR); r = np.random.default_rng(seed); x = r.standard_normal(n)
    if lp > 1: x = np.convolve(x, np.ones(lp) / lp, mode="same") * math.sqrt(lp) * 0.6
    return (x * np.exp(-np.arange(n) / SR / decay) * g).astype(np.float32)
def sfx_whoosh(dur=0.7, g=1.0):
    n = int(dur * SR); r = np.random.default_rng(1); x = r.standard_normal(n)
    lp = np.convolve(x, np.ones(60) / 60, mode="same"); env = np.sin(np.pi * np.clip(np.arange(n) / SR / dur, 0, 1)) ** 2
    return (lp * env * 6.0 * g).astype(np.float32)
def sfx_ding(f=880, dur=0.9):
    t_ = tvec(dur)
    return ((np.sin(2 * np.pi * f * t_) + 0.4 * np.sin(2 * np.pi * f * 2.01 * t_)) * np.exp(-t_ * 5)).astype(np.float32) * 0.5
def sfx_boom(dur=1.6):
    t_ = tvec(dur); f = 70 * np.exp(-t_ * 2.5) + 25
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t_ * 2.2)
    return (body * 0.9 + sfx_noise(dur, 30, 0.45, 0.9, 5) * 0.8).astype(np.float32)
def sfx_crash(dur=0.9):
    return (sfx_noise(dur, 12, 0.25, 1.0, 2) + 0.6 * sfx_noise(dur, 120, 0.4, 1.0, 3) + 0.5 * np.sin(2 * np.pi * 60 * tvec(dur)) * np.exp(-tvec(dur) * 6)).astype(np.float32) * 0.8
def sfx_engine(dur=2.0, f0=55, f1=95):
    t_ = tvec(dur); f = np.linspace(f0, f1, len(t_))
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) + 0.5 * np.sin(2 * np.pi * np.cumsum(f * 2) / SR) + 0.25 * np.sign(np.sin(2 * np.pi * np.cumsum(f * 0.5) / SR))
    return (x * 0.25 * np.minimum(1, t_ / 0.2) * np.minimum(1, (dur - t_) / 0.3)).astype(np.float32)
def sfx_heli(dur=2.4):
    t_ = tvec(dur); r = np.random.default_rng(9); x = r.standard_normal(len(t_))
    lp = np.convolve(x, np.ones(25) / 25, mode="same")
    gate = 0.5 + 0.5 * np.sin(2 * np.pi * 16 * t_)
    return (lp * gate * 3.0 * np.minimum(1, t_ / 0.4) * np.minimum(1, (dur - t_) / 0.5)).astype(np.float32) * 0.6
def sfx_ufo(dur=3.0):
    t_ = tvec(dur); f = 300 + 120 * np.sin(2 * np.pi * 3 * t_) + 200 * np.sin(2 * np.pi * 0.7 * t_)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.3 * np.minimum(1, t_ / 0.5) * np.minimum(1, (dur - t_) / 0.5)).astype(np.float32)
def sfx_zap(dur=0.6):
    t_ = tvec(dur); f = 2400 * np.exp(-t_ * 5) + 300
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t_ * 4) * 0.5 + sfx_noise(dur, 3, 0.1, 0.3, 4)).astype(np.float32)
def sfx_plane(dur=3.0):
    t_ = tvec(dur); f = 180 + 60 * np.sin(2 * np.pi * 0.3 * t_)
    saw = ((np.cumsum(f) / SR) % 1.0) * 2 - 1
    return (saw * 0.22 * np.sin(np.pi * np.clip(t_ / dur, 0, 1)) + sfx_noise(dur, 20, 5.0, 0.15, 6)).astype(np.float32)
def sfx_hoof(dur=2.9):
    out = np.zeros(int(dur * SR), np.float32)
    for k in range(int(dur * 9)):
        s = int(k / 9 * SR); h = sfx_noise(0.09, 6, 0.025, 1.0, 20 + k % 3)
        out[s:s + len(h)] += h[: len(out) - s] * (0.7 if k % 2 else 0.5)
    return out
def sfx_roar(dur=1.0):
    t_ = tvec(dur); f = 110 + 90 * np.sin(np.pi * t_ / dur) + 12 * np.sin(2 * np.pi * 28 * t_)
    return (np.tanh(2.0 * np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.4 * np.sin(np.pi * np.clip(t_ / dur, 0, 1)) + sfx_noise(dur, 8, 2.0, 0.15, 8)).astype(np.float32)
def sfx_stomp(dur=0.25):
    t_ = tvec(dur)
    return (np.sin(2 * np.pi * 55 * t_) * np.exp(-t_ * 14) * 0.9 + sfx_noise(dur, 25, 0.05, 0.4, 12)).astype(np.float32)
def sfx_screech(dur=0.8):
    t_ = tvec(dur); f = 2400 - 600 * t_ / dur
    return (np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.14 * np.minimum(1, t_ / 0.05) * np.minimum(1, (dur - t_) / 0.2) + sfx_noise(dur, 4, 5, 0.1, 13)).astype(np.float32)
def sfx_snap(dur=0.2):
    return (sfx_noise(dur, 2, 0.02, 1.4, 14) + sfx_ding(2200, dur) * 0.4).astype(np.float32)
def sfx_pop(dur=0.25):
    t_ = tvec(dur); f = 600 * np.exp(-t_ * 22) + 150
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t_ * 14) * 0.8).astype(np.float32)
def sfx_tada():
    out = np.zeros(int(1.6 * SR), np.float32)
    for k, f in enumerate((523, 659, 784, 1047)):
        s = int(k * 0.12 * SR); d = sfx_ding(f, 1.0); out[s:s + len(d)] += d[: len(out) - s] * 0.8
    return out
def sfx_meow(dur=0.5):
    t_ = tvec(dur); f = 520 + 340 * np.sin(np.pi * t_ / dur)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t_ / dur) * 0.35).astype(np.float32)
def sfx_glass(dur=0.5):
    t_ = tvec(dur)
    return ((np.sin(2 * np.pi * 3200 * t_) + 0.6 * np.sin(2 * np.pi * 4700 * t_)) * np.exp(-t_ * 14) * 0.3).astype(np.float32)
def sfx_whistle(dur=1.0):
    t_ = tvec(dur); f = 2200 * np.exp(-t_ * 0.9)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.2 * np.minimum(1, t_ / 0.05)).astype(np.float32)

voice = np.zeros(NS, np.float32); fx = np.zeros(NS, np.float32)
def put(arr, a, at, g=1.0):
    s = int(at * SR); e_ = min(NS, s + len(a))
    if 0 <= s < NS: arr[s:e_] += a[: e_ - s] * g
for c in CL.values(): put(voice, c["audio"], c["start"])
for i, (t0, *_r) in enumerate(STAGES[1:], 1): put(fx, sfx_whoosh(0.6, 0.5), t0 - 0.3, 0.5)
put(fx, sfx_ding(1320, 0.8), 1.7, 0.6); put(fx, sfx_ding(990, 0.8), 1.85, 0.6)    # kapi sensoru
put(fx, sfx_engine(2.4, 50, 85), TR_IN, 0.6); put(fx, sfx_engine(1.9, 70, 140), TR_GO, 0.6)
for i in range(len(ITEMS)): put(fx, sfx_whoosh(0.5, 0.7), FLY0 + i * FLY_DT, 0.5); put(fx, sfx_stomp(), FLY0 + i * FLY_DT + FLY_DUR, 0.6)
put(fx, sfx_engine(1.5, 40, 55), C0, 0.5)
for w, th in HIT.items(): put(fx, sfx_crash(1.0), th - 0.02, 1.0); put(fx, sfx_boom(1.0), th, 0.45)
put(fx, sfx_engine(2.0, 45, 60), B1, 0.45)
for i in range(0, 150, 2): put(fx, sfx_stomp(0.12), B1 + 0.9 + i * 0.011 + 0.55, 0.12)
put(fx, sfx_ufo(3.6), U0, 0.9); put(fx, sfx_zap(0.8), U0 + 1.45, 0.9); put(fx, sfx_pop(), U0 + 1.7, 1.0)
put(fx, sfx_plane(3.2), P0 - 0.1, 0.9)
for i in range(0, len(SPLATS), 3): put(fx, sfx_noise(0.12, 3, 0.04, 0.5, 30 + i), SPLATS[i]["t"], 0.5)
put(fx, sfx_heli(3.3), H0, 0.9)
put(fx, sfx_whistle(1.0), K0 - 0.3, 0.7); put(fx, sfx_meow(0.6), K0, 0.7)
for k in range(10): put(fx, sfx_pop(0.18), K0 + 0.4 + k * 0.45, 0.35)
put(fx, sfx_whistle(1.1), X0, 0.9); put(fx, sfx_boom(2.2), X0 + 1.1, 1.0); put(fx, sfx_tada(), X0 + 1.7, 0.45)
put(fx, sfx_hoof(3.0), Z0, 0.9)
for i, tw in enumerate(WIN_T): put(fx, sfx_glass(0.5), tw, 0.9)
put(fx, sfx_heli(3.2), R0, 0.8); put(fx, sfx_stomp(0.3), R0 + 1.9, 1.0); put(fx, sfx_crash(0.5), R0 + 1.9, 0.5)
put(fx, sfx_stomp(0.4), Y0 + 0.2, 0.4)
for k in range(8): put(fx, sfx_stomp(0.25), G0 + 0.3 + k * 0.28, 0.8)
put(fx, sfx_roar(1.1), G0 + 0.8, 0.8); put(fx, sfx_roar(0.9), G0 + 1.5, 0.6)
put(fx, sfx_boom(1.4), G0 + 2.3, 0.9)
put(fx, sfx_engine(1.0, 90, 150), F0, 0.5); put(fx, sfx_screech(0.9), F0 + 1.0, 0.8); put(fx, sfx_screech(0.5), F0 + 2.3, 0.6)
put(fx, sfx_snap(0.2), S0 + 0.1, 1.0); put(fx, sfx_zap(0.6), S0 + 0.35, 0.9)
put(fx, sfx_snap(0.2), SNAP2, 1.0); put(fx, sfx_zap(0.7), SNAP2 + 0.25, 0.9)
for j in range(3): put(fx, sfx_pop(0.3), BTN[j], 1.0); put(fx, sfx_ding([660, 880, 1100][j], 0.9), BTN[j] + 0.03, 0.8)
put(fx, sfx_zap(0.8), BACK - 0.05, 0.9); put(fx, sfx_tada(), BACK + 0.2, 0.6)
UM = Path("/tmp/user_music.wav")
if UM.exists():
    with wave.open(str(UM)) as w_:
        um = np.frombuffer(w_.readframes(w_.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32).T / 32768.0
    st0 = int(48 * SR); need = int((TOTAL + 1.0) * SR)
    seg_ = um[:, st0:st0 + need].copy()
    f_ = int(0.8 * SR); seg_[:, :f_] *= np.linspace(0, 1, f_); seg_[:, -int(1.2 * SR):] *= np.linspace(1, 0, int(1.2 * SR))
    mus = music.duck(seg_, voice, depth=0.4) * 0.45
    print("muzik: sahibin verdigi dosya (48 sn'den)")
else:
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

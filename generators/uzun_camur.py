"""UZUN BOLUM 4 (yatay 1920x1080, ~50 sn, 3B, komedi, zincirleme): "Sut kamyonu camura saplandi: nasil cikarirsin?"
Zincir: camurda kamyon -> at bagla (kamyon firlar, citi yikar, goletle dusar) -> robota cektir (robot kamyonu camura geri ceker, yine saplanir) -> halati direge bagla, ati direk etrafinda dondur (cikrik/vinc) -> kamyon yavasca cikar.
Gercek modeller (calisma aninda indirilir, depoda YOK): CesiumMilkTruck (Khronos glTF-Sample-Assets, Cesium CC-BY), Horse (three.js, mirada), RobotExpressive (Tomas Laulhe CC0), erkek karakter man3d.Man (CC0).
Kullanim: python uzun_camur.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Kisim: uzun_cim.py uretici dosyasindan turetilmistir."""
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
from karakter3d import line  # noqa: E402
TMP = Path("/tmp/uzun4"); TMP.mkdir(exist_ok=True)
MDL = Path("/tmp/mdl"); MDL.mkdir(exist_ok=True)
W, H, FPS, SR = 1920, 1080, 30, 44100
RW, RH = (960, 540) if PREV else (1920, 1080)
UZUN_NO = 4

def fetch(name, url):
    p = MDL / name
    if not p.exists() or p.stat().st_size < 1000:
        subprocess.run(["curl", "-sL", "-o", str(p), url], check=True)
    return p
HORSE = fetch("Horse.glb", "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Horse.glb")
ROBOT = fetch("RobotExpressive.glb", "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/RobotExpressive/RobotExpressive.glb")
TRUCK = fetch("CesiumMilkTruck.glb", "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CesiumMilkTruck/glTF-Binary/CesiumMilkTruck.glb")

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


SCENES = [
    ("fahrettin", "Köy yolunda süt kamyonu çamura saplandı. Tekerler dönüyor ama kamyon kıpırdamıyor. O zaman bir at bağlarsın.",
     "Köy yolunda süt kamyonu *çamura saplandı.* Tekerler dönüyor ama kamyon *kıpırdamıyor.* O zaman bir _at_ bağlarsın."),
    ("fahrettin", "Ama at çok güçlü. Kamyon çamurdan fırlar, çiti yıkar ve gölete düşer.",
     "Ama at *çok güçlü.* Kamyon çamurdan fırlar, *çiti yıkar* ve *gölete* düşer."),
    ("fahrettin", "O zaman robota çektirirsin. Ama robot kamyonu çamura geri çeker. Kamyon yine saplanır.",
     "O zaman _robota_ çektirirsin. Ama robot kamyonu *çamura geri* çeker. Kamyon *yine saplanır.*"),
    ("fahrettin", "O zaman halatı bir direğe bağlarsın. Atı direğin etrafında döndürürsün. Halat sarılır, kamyon yavaşça çamurdan çıkar.",
     "O zaman halatı bir _direğe_ bağlarsın. Atı direğin etrafında *döndürürsün.* Halat sarılır, kamyon *yavaşça* çamurdan çıkar."),
    ("fahrettin", "Tebrikler! Vinci icat ettin. Kamyon kurtuldu, süt biraz dökülmüş. Sen olsan ne icat ederdin? Yorumlara yaz.",
     "Tebrikler! _Vinci_ icat ettin. Kamyon kurtuldu, *süt* biraz dökülmüş. Sen olsan ne icat ederdin? Yorumlara yaz."),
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
    t_cur += len(a) / SR + (1.5 if i < 4 else 0.0)
S1, S2, S3, S4, S5 = [c["start"] for c in CL]
D1, D2, D3, D4, D5 = [c["dur"] for c in CL]
TOTAL = S5 + D5 + 4.4
NFR = int(TOTAL * FPS)
print("TOTAL", round(TOTAL, 1), [round(c["start"], 1) for c in CL])

# ---------------- motor + modeller ----------------
eng = Engine(RW, RH)
def loadprop(key, path, size):
    parts = glbload.load_parts(str(path)); lo, hi = glbload.bounds(parts); ext = hi - lo
    eng.add_mesh(key, parts, S(size / ext[1]) @ T(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2))
loadprop("robot", ROBOT, 2.3)
loadprop("horse", HORSE, 2.3)
_tp = glbload.load_parts(str(TRUCK))
_body = [p for p in _tp if p["name"] != "Wheels"]
_wh = [p for p in _tp if p["name"] == "Wheels"]
eng.add_mesh("tbody", _body, np.eye(4))
WHC = []
for i, p in enumerate(_wh):
    c = (p["v"].min(0) + p["v"].max(0)) / 2
    WHC.append(c)
    eng.add_mesh(f"twh{i}", [p], T(-c[0], -c[1], -c[2]))
TS = 0.9                      # kamyon olcegi
MAN = Man(eng, "man", height=1.9)
rng0 = np.random.default_rng(7)

# ---------------- dunya ----------------
POST = V(7.4, 0, 0)
FX = 8.0                      # cit hatti
PONDX = 10.6                  # golet baslangici
MUD = (-2.5, 2.5, -1.9, 1.9)  # x0,x1,z0,z1
PICK = np.arange(-7.0, 7.01, 0.5)
ZONE = 2.3

def world_static(e, t):
    e.draw("rbox", T(5, -0.3, 0) @ S(70, 0.6, 46), "#6fb446", mat=1, spec=0.05)
    # yol
    e.draw("rbox", T(-4.0, 0.015, 0) @ S(25.0, 0.05, 5.2), "#b08a5c", mat=1, spec=0.05, cast=False)
    e.draw("rbox", T(-4.0, 0.03, 1.8) @ S(25.0, 0.02, 0.5), "#9c7a50", cast=False)
    e.draw("rbox", T(-4.0, 0.03, -1.8) @ S(25.0, 0.02, 0.5), "#9c7a50", cast=False)
    # camur cukuru
    e.draw("rbox", T((MUD[0] + MUD[1]) / 2, 0.04, 0) @ S(MUD[1] - MUD[0], 0.05, MUD[3] - MUD[2]), "#5a3b24", mat=1, spec=0.35, cast=False)
    e.draw("rbox", T(-0.8, 0.07, 0.9) @ S(1.6, 0.03, 0.9), "#7a5233", spec=0.5, cast=False)
    e.draw("rbox", T(1.2, 0.07, -0.8) @ S(1.2, 0.03, 0.7), "#7a5233", spec=0.5, cast=False)
    # golet
    e.draw("cyl", T(14.6, 0.03, 0) @ S(8.4, 0.05, 10.5), "#3aa3e0", spec=0.6, cast=False, emissive=0.25)
    for k in range(3):
        r = 1.0 + ((t * 0.6 + k / 3.0) % 1.0) * 3.0
        e.draw("cyl", T(15.0, 0.07, 1.5 * (k - 1)) @ S(r, 0.01, r * 0.8), "#bfe6ff", cast=False, emissive=0.3)
    # nilufer ve kamis
    for (px_, pz_) in ((12.5, -3.8), (17.0, 3.0), (18.2, -2.0)):
        e.draw("cyl", T(px_, 0.08, pz_) @ S(0.9, 0.03, 0.9), "#3f9a34", cast=False)
    # agaclar
    for (tx, tz, ts) in ((-9.0, -6.5, 1.4), (-4.0, -8.5, 1.5), (1.5, -7.5, 1.3), (6.5, -9.0, 1.6), (12.0, -8.0, 1.4), (-8.5, 7.0, 1.3), (20.0, -4.0, 1.5), (19.0, 6.0, 1.3), (-13.0, 0.0, 1.6)):
        e.draw("cyl", T(tx, 1.2 * ts, tz) @ S(0.55 * ts, 2.4 * ts, 0.55 * ts), "#7b5a3a")
        e.draw("sphere", T(tx, 3.2 * ts, tz) @ S(3.0 * ts, 2.6 * ts, 3.0 * ts), "#2f8f4a")
        e.draw("sphere", T(tx + 0.6 * ts, 4.0 * ts, tz - 0.3 * ts) @ S(2.0 * ts, 1.8 * ts, 2.0 * ts), "#3aa856")
    # samanlik / kulube (arka)
    e.draw("rbox", T(-6.0, 1.1, -5.4) @ S(3.2, 2.2, 2.4), "#c9553d", mat=2, spec=0.05)
    e.draw("rbox", T(-6.0, 2.5, -5.4) @ S(3.6, 0.7, 2.8), "#7a2f22", spec=0.1)
    e.draw("rbox", T(-6.0, 0.9, -4.17) @ S(1.2, 1.8, 0.08), "#f3e4c4")
    # dag ve bulut
    for (mx, mw, mh, c) in ((-6, 14, 6.0, "#8fb3c9"), (10, 16, 7.5, "#7ea3bd"), (26, 12, 5.0, "#8fb3c9"), (-22, 12, 5.5, "#7ea3bd")):
        e.draw("sphere", T(mx, 0, -26) @ S(mw, mh * 2, 7), c, mat=2, cast=False)
    for (cx, cy_, cz) in ((-6, 10, -16), (4, 12, -20), (14, 9.5, -14), (-14, 11, -18)):
        for j in range(3):
            e.draw("sphere", T(cx + 1.4 * j, cy_ + 0.2 * (j % 2), cz) @ S(2.4, 1.1, 1.3), "#ffffff", cast=False, emissive=0.5)

def sink_mud(x): return 0.3 * ease(seg(2.6 - x, 0.0, 2.2))
def sink_pond(x): return 0.55 * ease(seg(x - 10.9, 0.0, 2.3))

# ---------------- olay zamanlari ----------------
T_HP = S2 + 0.1             # at cekmeye baslar
T_POP = S2 + 1.0            # kamyon cikar
TP0, TP1 = T_POP, T_POP + 2.9
XP = 13.2                   # golette durdugu x
T_R0 = S3 + 0.9             # robot yerine varir
T_RW = S3 + 1.3             # robot geri geri yurur
T_RE = S3 + 5.2             # robot durur (kamyon camurda)
RX0, RXE = 8.4, -4.6
XT_STUCK = 0.0
RLEN = 4.6
T_A = S4 + 1.3              # cikrik donmeye baslar
T_B = S4 + D4 - 0.5
XT_END = 4.8

def robot_x(t):
    if t < T_RW: return RX0
    return lerp(RX0, RXE, ease(seg(t, T_RW, T_RE)) * 0.7 + 0.3 * seg(t, T_RW, T_RE))
def truck_x(t):
    if t < T_POP: return 0.0
    if t < TP1:
        u = seg(t, T_POP, TP1); return XP * (u ** 1.7)
    if t < T_RW: return XP
    if t < T_A:
        return max(XT_STUCK, min(XP, robot_x(t) + RLEN))
    return XT_END * ease(seg(t, T_A, T_B)) if True else 0.0
def truck_state(t):
    x = truck_x(t); y = 0.0; pitch = 0.0; yaw_j = 0.0; mode = "roll"
    y -= sink_mud(x) if (t < TP0 or t >= T_RW) else 0.0
    if T_POP - 0.05 <= t < TP1: y -= sink_mud(x)
    y -= sink_pond(x)
    pitch += 0.28 * sink_pond(x) / 0.55
    if t < T_POP:
        mode = "stuck"
        if t > T_HP: x += 0.12 * math.sin(t * 22) * seg(t, T_HP, T_POP); y += 0.03 * math.sin(t * 31)
        else: y += 0.02 * math.sin(t * 28)
    elif t < TP0 + 0.5:
        y += 0.5 * math.sin(math.pi * seg(t, T_POP, TP0 + 0.5)); pitch -= 0.1 * math.sin(math.pi * seg(t, T_POP, TP0 + 0.5))
    if TP1 <= t < T_RW:
        y += 0.05 * math.sin(t * 3.2); pitch += 0.03 * math.sin(t * 2.4)
    if T_RW <= t < T_A and sink_mud(x) > 0.05 and x <= XT_STUCK + 0.05: mode = "stuck"
    if t >= T_A and t < T_B: mode = "stuck"
    return V(x, y, 0.0), pitch, mode
def truck_front(t): return truck_state(t)[0][0] + 2.1
def _scan(fn, a, b):
    for tt in np.arange(a, b, 1 / 60.0):
        if fn(tt): return tt
    return b
T_FENCE = _scan(lambda tt: truck_front(tt) >= FX - 0.05, T_POP, TP1)
T_PONDIN = _scan(lambda tt: truck_front(tt) >= PONDX, T_POP, TP1)
T_MUDIN = _scan(lambda tt: truck_x(tt) <= XT_STUCK + 0.01 and tt > T_RW, T_RW, T_A)
print("T_POP %.1f fence %.1f pond %.1f TP1 %.1f | S3 %.1f mudin %.1f RE %.1f | S4 %.1f A %.1f B %.1f | S5 %.1f TOTAL %.1f" % (T_POP, T_FENCE, T_PONDIN, TP1, S3, T_MUDIN, T_RE, S4, T_A, T_B, S5, TOTAL))
assert TP1 < S3 - 0.2, ("S2 cok kisa", TP1, S3)
assert T_RE < S4 - 0.2, ("S3 cok kisa", T_RE, S4)
assert T_B > T_A + 3.0

def truck_draw(e, t):
    p, pitch, mode = truck_state(t)
    M = T(*p) @ Ry(math.pi / 2) @ Rx(pitch) @ S(TS)
    e.draw_mesh("tbody", M, spec=0.25)
    if mode == "stuck": spin = t * 20.0
    else: spin = -p[0] / (0.43 * TS)
    for i, c in enumerate(WHC):
        e.draw_mesh(f"twh{i}", M @ T(c[0], c[1], c[2]) @ Rx(spin), spec=0.1)
    # camur firlatmasi
    if mode == "stuck" and t < T_POP + 0.1 and t > S1 + 0.3:
        r = np.random.default_rng(int(t * 30) % 211)
        for sg in (-0.95, 0.95):
            for j in range(5):
                v = r.uniform(1.0, 2.6); ang = r.uniform(0.4, 1.2); u = (t * 7 + j * 0.2) % 0.6
                pos = V(p[0] - 1.2 - v * 0.8 * u * math.cos(ang), 0.2 + v * math.sin(ang) * u - 4.0 * u * u, sg * 0.9 * TS + r.uniform(-0.2, 0.2))
                if pos[1] > 0.05: e.draw("sphere", T(*pos) @ S(0.13), "#4a2f1c", cast=False)
    if mode == "stuck" and T_MUDIN - 0.1 < t < T_A:
        r = np.random.default_rng(int(t * 30) % 97)
        for j in range(8):
            u = (t * 6 + j * 0.25) % 0.7; pos = V(p[0] - 1.2 - 1.4 * u, 0.2 + 2.0 * u - 4.0 * u * u, r.uniform(-1, 1) * 0.9)
            if pos[1] > 0.05: e.draw("sphere", T(*pos) @ S(0.12), "#4a2f1c", cast=False)

# ---------------- at ----------------
def fac_horse(dx, dz): return Ry(math.atan2(dx, dz))
H0 = V(4.8, 0, 2.4)
TH0 = S1 + D1 * 0.45          # at gorunur olur
TH1 = S1 + D1 * 0.9           # at kamyonun onune varir
HEND = POST + 2.2 * V(math.cos(2.1), 0, math.sin(2.1))
def circ_angle(t): return 2.1 + 2 * math.pi * 3.0 * ease(seg(t, T_A, T_B))
def horse_state(t):
    if t < TH0: return H0 + V(8, 0, 6), V(-1, 0, -0.6), "off"
    if t < TH1:
        P = [(TH0, V(13, 0, 7.5)), (lerp(TH0, TH1, 0.5), V(8.5, 0, 5.0)), (TH1, H0)]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); return p, (d / n if n > 0.01 else V(-1, 0, 0)), "walk"
    if t < T_POP - 0.2: return H0, V(1, 0, 0.0), "idle"
    if t < T_POP + 2.0:
        P = [(T_POP - 0.2, H0), (T_POP + 0.3, V(5.6, 0, 2.5)), (T_POP + 1.8, HEND)]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); return p, (d / n if n > 0.01 else V(1, 0, 0)), "run"
    if t < T_A:
        return HEND, V(0.5, 0, 1.0) if t > T_POP + 2.6 else V(1, 0, 0.3), "idle"
    th = circ_angle(t)
    p = POST + 2.2 * V(math.cos(th), 0, math.sin(th)); d = V(-math.sin(th), 0, math.cos(th))
    return p, d, ("walk" if t < T_B + 0.2 else "idle")
def horse_draw(e, t):
    p, d, mode = horse_state(t)
    if mode == "off": return
    bob = 0.0
    if mode == "walk": bob = 0.08 * abs(math.sin(t * 7))
    if mode == "run": bob = 0.18 * abs(math.sin(t * 12))
    if t >= T_B + 0.2 and mode == "idle": d = V(0.3, 0, 1.0)
    e.draw_mesh("horse", T(p[0], bob, p[2]) @ fac_horse(d[0], d[2]), spec=0.1)

# ---------------- robot ----------------
def fac_z(dx, dz): return Ry(math.atan2(dx, dz))
RZ = 3.6
def robot_state(t):
    if t < S3 - 0.4: return V(14, 0, 6.5), V(-1, 0, 0), "off"
    if t < T_R0:
        P = [(S3 - 0.4, V(14, 0, 6.5)), (lerp(S3 - 0.4, T_R0, 0.5), V(11, 0, 4.2)), (T_R0, V(RX0, 0, RZ))]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); return p, (d / n if n > 0.01 else V(-1, 0, 0)), "walk"
    if t < T_RW: return V(RX0, 0, RZ), V(-1, 0, 0), "idle"
    if t < T_RE + 0.3: return V(robot_x(t), 0, RZ), V(-1, 0, 0), ("pull" if t < T_RE else "idle")
    return V(RXE, 0, RZ), V(-1, 0, 0), "idle"
def robot_draw(e, t):
    p, d, mode = robot_state(t)
    if mode == "off": return
    bob = wob = lean = 0.0
    if mode in ("walk", "pull"): bob = 0.1 * abs(math.sin(t * 11)); wob = 0.07 * math.sin(t * 11)
    if mode == "pull": lean = 0.18
    e.draw_mesh("robot", T(p[0], bob, p[2]) @ fac_z(d[0], d[2]) @ Rx(lean) @ Rz(wob), spec=0.2, tint=(1.6, 1.6, 1.6))

# ---------------- ip (halat) ----------------
def rope(e, a, b, sag=0.0, r=0.045, col="#e8d3a0"):
    a = np.asarray(a, float); b = np.asarray(b, float); n = 10
    if np.linalg.norm(b - a) < 0.02: return
    pts = [a + (b - a) * (i / n) - V(0, sag * 4 * (i / n) * (1 - i / n), 0) for i in range(n + 1)]
    for i in range(n): line(e, pts[i], pts[i + 1], r, col)

def ropes_draw(e, t):
    tp, pitch, mode = truck_state(t)
    front = V(tp[0] + 2.1, 0.95 + tp[1], 0.0); rear = V(tp[0] - 2.1, 0.95 + tp[1], 0.0)
    hp, hd, hm = horse_state(t)
    # at - kamyon
    if TH1 <= t < T_FENCE + 0.15:
        hr = V(hp[0] - 0.6 * hd[0], 1.3, hp[2] - 0.6 * hd[2])
        k = ease(seg(t, TH1, TH1 + 0.5))
        rope(e, hr, lerp_v(hr, front, k), sag=0.25 if t < T_POP else 0.0)
    # robot - kamyon
    if T_R0 + 0.2 <= t < S4 - 0.3:
        rp, rd, rm = robot_state(t)
        rb_ = V(rp[0] + 0.4, 1.2, rp[2])
        k = ease(seg(t, T_R0 + 0.2, T_R0 + 0.7))
        taut = t >= T_RW
        rope(e, rb_, lerp_v(rb_, rear, k), sag=0.0 if taut else 0.35)
    # cikrik halati
    if t >= S4 + 0.3:
        spool = V(POST[0], 2.6, 0.0)
        k = ease(seg(t, S4 + 0.3, S4 + 1.0))
        rope(e, lerp_v(front, spool, 1 - 0 * k) if False else front, lerp_v(front, spool, k), sag=0.0)

def winch_draw(e, t):
    if t < S4 - 0.3: return
    k = max(0.03, pop(t, S4 - 0.2, 0.5))
    e.draw("cyl", T(POST[0], 1.5 * k, 0) @ S(0.3, 3.0 * k, 0.3), "#7b5a3a")
    e.draw("cyl", T(POST[0], 2.6, 0) @ S(0.9 * k, 0.5 * k, 0.9 * k), "#a77b52", spec=0.3)
    e.draw("sphere", T(POST[0], 3.1, 0) @ S(0.4 * k), "#5a3d2a")
    th = circ_angle(t)
    c = V(POST[0] + 1.1 * math.cos(th), 1.4, 1.1 * math.sin(th))
    e.draw("rbox", T(*c) @ Ry(-th) @ S(2.3 * k, 0.14, 0.14), "#8c6a47", spec=0.2)

# ---------------- cit + sut ----------------
def _pf():
    out = np.full(len(PICK), 1e9)
    for tt in np.arange(T_POP, TP1 + 0.2, 1 / 60.0):
        f = truck_front(tt)
        for i, z in enumerate(PICK):
            if abs(z) < ZONE and f >= FX - 0.15 - 0.2 * abs(z) and out[i] > tt: out[i] = tt
    return out
PF = _pf()
def fence_draw(e, t):
    for i, z in enumerate(PICK):
        u = seg(t, PF[i], PF[i] + 0.8)
        if u > 0:
            ang = 1.45 * ease(u); hop = 0.5 * 4 * u * (1 - u)
            M = T(FX + 0.5 * u, hop, z) @ Rz(-ang)
        else: M = T(FX, 0, z)
        e.draw("rbox", M @ T(0, 0.6, 0) @ S(0.1, 1.2, 0.26), "#fffaf0", spec=0.1)
        e.draw("rbox", M @ T(0, 0.4, 0.25) @ S(0.06, 0.1, 0.5), "#e6dfd0", cast=False)
        e.draw("rbox", M @ T(0, 0.9, 0.25) @ S(0.06, 0.1, 0.5), "#e6dfd0", cast=False)

def milk(e, t, t0, pos, n=30, dur=1.2, spd=3.5, seed=3):
    if not (t0 <= t < t0 + dur): return
    r = np.random.default_rng(seed); k = t - t0
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); v = r.uniform(0.4, 1.0) * spd; up = r.uniform(2.0, 5.0)
        p = V(pos[0] + math.cos(a) * v * k, pos[1] + up * k - 6.0 * k * k, pos[2] + math.sin(a) * v * k)
        if p[1] < 0.05: continue
        sz = 0.2 * (1 - k / dur) + 0.04
        e.draw("sphere", T(*p) @ S(sz), "#ffffff", cast=False, emissive=0.6)

def milk_pct(t):
    if t < T_FENCE: return 100
    if t < T_PONDIN: return int(lerp(100, 70, seg(t, T_FENCE, T_PONDIN)))
    if t < T_PONDIN + 1.5: return int(lerp(70, 40, seg(t, T_PONDIN, T_PONDIN + 1.5)))
    if t < T_MUDIN: return 40
    if t < T_MUDIN + 1.0: return int(lerp(40, 30, seg(t, T_MUDIN, T_MUDIN + 1.0)))
    return 30

# ---------------- erkek karakter ----------------
MP0 = V(-3.1, 0, 0.0)
def man_state(t):
    if t < T_POP + 0.3: return MP0, V(1, 0, 0), "push"
    P = [(T_POP + 0.3, MP0), (T_POP + 1.5, V(-1.5, 0, 3.2)), (T_POP + 3.2, V(0.5, 0, 4.6))]
    if t < P[-1][0]:
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); return p, (d / n if n > 0.01 else V(1, 0, 0)), "walk"
    d = V(0.7, 0, -1.0)
    if t > S5: d = V(0.9, 0, -1.0)
    return V(0.5, 0, 4.6), d, "stand"
def man_draw(e, t):
    p, d, mode = man_state(t)
    if mode == "walk":
        MAN.walk(t * 9.0, amp=0.55, bounce=0.04); MAN.pose_arms(left=(0.3, 0.0, 0.5), right=(-0.3, 0.0, 0.5))
    else:
        MAN.stand(); MAN.arms_down()
        if mode == "push": MAN.pose_arms(left=(0.5, 0.75, 0.2), right=(-0.5, 0.75, 0.2)); MAN.look(0.1 * math.sin(t * 10), 0.0)
        elif t < S3: MAN.pose_arms(left=(0.4, 0.9, 0.2), right=(-0.4, 0.9, 0.2)); MAN.look(0.2 * math.sin(t * 8), 0.0)
        elif t < S4: MAN.pose_arms(right=(-0.15, 0.95, 0.3)); MAN.look(0.2 * math.sin(t * 5), 0.0)
        elif t < S5: MAN.pose_arms(left=(0.4, 0.8, 0.2), right=(-0.4, 0.8, 0.2))
        else: MAN.pose_arms(left=(0.5, 0.05, 0.3), right=(-0.35, 0.95, 0.3)); MAN.look(0.2 * math.sin(t * 3), 0.0)
    MAN.push()
    expr = 0.5 if (S1 <= t <= S1 + 3 or S3 <= t <= S3 + 3 or S5 <= t <= S5 + 2.5) else 0.15
    MAN.draw(T(*p) @ fac_z(d[0], d[2]), expr=expr, eyes=1.2 if t > S3 else 1.0)

def sparkles(e, t, t0, pos, n=26, dur=1.4, rad=3.0):
    if t < t0 or t > t0 + dur: return
    k = (t - t0) / dur; r = np.random.default_rng(5)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); b = r.uniform(0.3, 1.3)
        p = V(pos[0] + math.cos(a) * rad * k * b, pos[1] + 1.0 + 2.5 * k * r.uniform(0.3, 1.0) - 2.0 * k * k, pos[2] + math.sin(a) * rad * k * b)
        e.draw("sphere", T(*p) @ S(0.24 * (1 - k) + 0.04), ["#ffe066", "#7ff7ff", "#ff7bd5", "#9bf6a2"][i % 4], 1.0, cast=False)

def world(t):
    world_static(eng, t); fence_draw(eng, t)
    truck_draw(eng, t); horse_draw(eng, t); robot_draw(eng, t); man_draw(eng, t)
    winch_draw(eng, t); ropes_draw(eng, t)
    tp = truck_state(t)[0]
    milk(eng, t, T_FENCE, V(FX, 1.4, 0), n=32, dur=1.3, spd=4.0, seed=3)
    milk(eng, t, T_PONDIN, V(PONDX + 1.5, 0.3, 0), n=40, dur=1.5, spd=5.0, seed=4)
    milk(eng, t, T_MUDIN, V(tp[0], 0.5, 0), n=18, dur=1.0, spd=3.0, seed=8)
    sparkles(eng, t, S5 + 2.2, V(4.8, 0.5, 0.0), rad=3.5)

PXN = 0


# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
WPS = [
    K(0.0, (4.5, 3.2, 9.5), (-0.5, 1.3, 0.3), 52),
    K(S1 + D1 * 0.3, (-0.5, 2.8, 8.0), (-0.8, 1.2, 0.2), 48),
    K(S1 + D1 * 0.55, (-4.5, 1.6, 6.0), (-0.2, 1.0, 0.0), 52),
    K(S1 + D1 * 0.8, (7.5, 3.0, 8.5), (4.0, 1.2, 1.2), 52),
    K(S2 - 0.3, (2.0, 3.0, 9.5), (3.0, 1.2, 0.8), 54),
    K(T_POP + 0.2, (7.0, 3.4, 9.0), (4.5, 1.2, 0.3), 56),
    K(T_FENCE - 0.4, (7.0, 3.2, 8.5), (8.5, 1.0, 0.0), 58),
    K(T_FENCE + 0.9, (13.0, 4.5, 11.0), (11.0, 0.8, 0.3), 56),
    K(T_PONDIN + 1.5, (14.0, 4.0, 9.5), (13.5, 0.6, 0.0), 52),
    K(S3 - 0.2, (11.5, 4.2, 10.5), (11.5, 0.8, 1.5), 54),
    K(T_R0 + 0.3, (7.5, 3.2, 8.5), (10.5, 1.0, 1.0), 54),
    K(T_RW + 1.4, (6.0, 3.6, 8.0), (7.0, 1.0, 1.0), 54),
    K(T_MUDIN - 0.5, (0.5, 3.4, 9.5), (-0.5, 1.0, 1.0), 56),
    K(T_RE + 0.4, (-2.0, 3.6, 10.5), (-2.2, 1.0, 1.0), 58),
    K(S4 - 0.2, (3.0, 4.0, 9.5), (3.5, 1.3, 0.5), 54),
    K(S4 + 2.3, (9.5, 4.0, 6.5), (7.0, 1.5, 0.4), 56),
    K(S4 + 4.8, (7.4, 7.5, 7.5), (6.0, 0.8, 0.3), 56),
    K(T_B + 0.3, (1.8, 3.2, 8.5), (4.5, 1.3, 0.5), 54),
    K(S5 - 0.3, (-1.5, 3.0, 9.5), (4.5, 1.4, 0.5), 52),
    K(S5 + 2.5, (7.5, 2.8, 7.5), (4.8, 1.4, 0.5), 52),
    K(TOTAL + 0.5, (3.0, 3.4, 9.5), (5.0, 1.2, 0.5), 54),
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
    (0.0, "SORUN: ÇAMURDA KAMYON", "tekerler dönüyor"),
    (S1 + D1 * 0.6, "ÇÖZÜM 1: AT", "ama at çok güçlü"),
    (S2, "SORUN: GÖLETTE KAMYON", "çit yıkıldı, süt döküldü"),
    (S3, "ÇÖZÜM 2: ROBOT", "ama robot çamura geri çekti"),
    (S4, "ÇÖZÜM 3: DİREK", "at döner, halat sarılır"),
    (S5, "SONUÇ: VİNÇ", "kamyon kurtuldu"),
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
        center(d, 392, "YARIN 12:00 · UZUN BÖLÜM 5", fnt(54), (56, 189, 248), stroke=4, sfill=(10, 12, 28))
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
def overlays(d, t, e):
    tp, pitch, mode = truck_state(t)
    top = V(tp[0], 3.2, 0.0)
    if S1 + 0.6 < t < S2 + 0.5: tag(d, e, top, "SÜT KAMYONU", t, S1 + 0.7, off=(-60, -140))
    if S1 + 1.0 < t < T_POP: tag(d, e, V(0.3, 0.2, 1.7), "ÇAMUR", t, S1 + 1.1, off=(150, 120), col=RED)
    hp, hd, hm = horse_state(t)
    if hm != "off" and TH1 - 0.5 < t < T_POP + 1.5: tag(d, e, V(hp[0], 3.0, hp[2]), "AT", t, TH1 - 0.4, off=(-110, -120))
    if T_FENCE - 0.1 < t < T_PONDIN + 1.5: bang(d, e, V(FX, 2.2, 0), t, T_FENCE, off=(0, -20))
    if T_FENCE < t < S3 + 1.0: tag(d, e, V(FX, 1.4, -3.0), "ÇİT: YIKILDI", t, T_FENCE + 0.2, off=(0, -170), col=RED)
    if T_PONDIN + 0.4 < t < S3 + 2.0: tag(d, e, V(14.5, 0.3, 2.5), "GÖLET", t, T_PONDIN + 0.5, off=(80, -190), col=(110, 190, 255))
    if T_FENCE < t < S5 + D5 - 3.2 and t > S2: tag(d, e, V(tp[0], 2.9, 0.0) + V(0, 0, 0), f"SÜT: %{milk_pct(t)}", t, S2 + 0.4, off=(150, -150), col=(255, 226, 90), size=38) if t < S4 + 3.0 else None
    rp, rd, rm = robot_state(t)
    if rm != "off" and S3 + 0.4 < t < S4 - 0.5: tag(d, e, V(rp[0], 3.3, rp[2]), "ROBOT", t, S3 + 0.5, off=(-60, -120))
    if T_MUDIN - 0.1 < t < S4 + 0.4: bang(d, e, V(tp[0], 3.2, 0), t, T_MUDIN, off=(0, -50))
    if S4 + 0.2 < t < S5 + 0.4: tag(d, e, V(POST[0], 3.2, 0), "DİREK", t, S4 + 0.3, off=(110, -130))
    if T_A + 0.5 < t < T_B + 1.0:
        pct = int(100 * (tp[0] / XT_END))
        tag(d, e, V(tp[0], 2.9, 0.0), f"ÇAMURDAN ÇIKIŞ: %{max(0, min(100, pct))}", t, T_A + 0.5, off=(-80, -160), col=(74, 222, 128), size=40)
    if S5 + 0.6 < t < S5 + 3.0: tag(d, e, V(POST[0], 3.2, 0), "VİNÇ", t, S5 + 0.7, off=(100, -150), col=(74, 222, 128), size=48)

# ---------------- render ----------------
def render(t):
    eye, tgt, fov = cam_at(t)
    if "--dbg" in sys.argv: print("cam", round(t, 2), np.round(eye, 2), np.round(tgt, 2), round(fov, 1))
    eng.shadow_begin((6.0, 1.0, 0.0), 15.5); world(t)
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
def put(arr, a, at, g=1.0):
    s = int(at * SR); e_ = min(NS, s + len(a))
    if 0 <= s < NS: arr[s:e_] += a[: e_ - s] * g
for c in CL: put(voice, c["audio"], c["start"])
for t0 in (S1 + D1 * 0.6, S2, S3, S4, S5): put(fx, sfx_whoosh(0.6, 0.5), t0 - 0.3, 0.5)
put(fx, sfx_buzz(T_POP - (S1 + 0.4)), S1 + 0.4, 0.5)
put(fx, sfx_boing(0.5), TH1, 0.6)
put(fx, sfx_boing(0.6), T_POP, 0.7)
put(fx, sfx_whoosh(1.4, 0.8), T_POP + 0.5, 0.6)
for i in range(len(PICK)):
    if PF[i] < 1e8: put(fx, sfx_clank(0.3), PF[i], 0.35)
put(fx, sfx_splash(1.2), T_PONDIN, 0.9)
put(fx, sfx_boing(0.5), S3 + 0.1, 0.5)
put(fx, sfx_buzz(T_RE - T_RW), T_RW, 0.45)
put(fx, sfx_splash(0.8), T_MUDIN, 0.7); put(fx, sfx_clank(0.4), T_MUDIN, 0.7)
put(fx, sfx_pop(0.3), S4 - 0.2, 0.9)
put(fx, sfx_buzz(T_B - T_A), T_A, 0.4)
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
"""UZUN BOLUM 5 (yatay 1920x1080, ~50 sn, 3B, komedi, zincirleme): "Agacin tepesindeki elmalari nasil toplarsin?"
Zincir: elmalar yuksekte -> at bagla (agac kokunden sokulur, devrilir, elmalar goletle yagar) -> robotu gonder (robot agir, goletle batar) -> devrilen agaci kopru yap (govdenin ustunden yuru, elmalari topla).
Gercek modeller (calisma aninda indirilir, depoda YOK): Horse (three.js, mirada), RobotExpressive (Tomas Laulhe CC0), erkek karakter man3d.Man (CC0).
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
TMP = Path("/tmp/uzun5"); TMP.mkdir(exist_ok=True)
MDL = Path("/tmp/mdl"); MDL.mkdir(exist_ok=True)
W, H, FPS, SR = 1920, 1080, 30, 44100
RW, RH = (960, 540) if PREV else (1920, 1080)
UZUN_NO = 5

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


SCENES = [
    ("fahrettin", "Elma ağacının tepesinde kıpkırmızı elmalar var. Ama çok yüksekte. O zaman bir at bağlarsın.",
     "Ağacın tepesinde *kıpkırmızı elmalar* var. Ama *çok yüksekte.* O zaman bir _at_ bağlarsın."),
    ("fahrettin", "Ama at çok güçlü. Ağaç kökünden sökülür, devrilir ve elmalar gölete yağar.",
     "Ama at *çok güçlü.* Ağaç *kökünden sökülür,* devrilir ve elmalar *gölete* yağar."),
    ("fahrettin", "O zaman robotu gönderirsin. Ama robot çok ağır. Gölete batar, elmalar yüzmeye devam eder.",
     "O zaman _robotu_ gönderirsin. Ama robot *çok ağır.* Gölete *batar,* elmalar yüzmeye devam eder."),
    ("fahrettin", "O zaman devrilen ağacı köprü yaparsın. Gövdenin üstünden yürürsün, yapraklara çıkarsın ve elmaları tek tek toplarsın.",
     "O zaman *devrilen ağacı* _köprü_ yaparsın. Gövdenin üstünden *yürürsün,* yapraklara çıkarsın ve elmaları tek tek toplarsın."),
    ("fahrettin", "Tebrikler! Köprüyü icat ettin. Elmalar ıslak ama tatlı. Sen olsan ne icat ederdin? Yorumlara yaz.",
     "Tebrikler! _Köprüyü_ icat ettin. Elmalar *ıslak* ama tatlı. Sen olsan ne icat ederdin? Yorumlara yaz."),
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
    t_cur += len(a) / SR + (1.8 if i < 4 else 0.0)
S1, S2, S3, S4, S5 = [c["start"] for c in CL]
D1, D2, D3, D4, D5 = [c["dur"] for c in CL]
TOTAL = S5 + D5 + 5.4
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

# ---------------- dunya ----------------
TX0 = 6.0                     # elma agaci kok x
NAPPLE = 12
PONDX = 10.6

def world_static(e, t):
    e.draw("rbox", T(5, -0.3, 0) @ S(70, 0.6, 46), "#6fb446", mat=1, spec=0.05)
    # cicekli cimen lekeleri
    rr = np.random.default_rng(3)
    for i in range(40):
        x = rr.uniform(-14, 9); z = rr.uniform(-6, 9)
        if abs(z) < 1.0 and 5.0 < x < 9.0: continue
        e.draw("sphere", T(x, 0.06, z) @ S(0.11, 0.07, 0.11), ["#ffd166", "#ffffff", "#ef476f"][i % 3], cast=False)
    # golet
    e.draw("cyl", T(14.6, 0.03, 0) @ S(8.4, 0.05, 10.5), "#3aa3e0", spec=0.6, cast=False, emissive=0.25)
    for k in range(3):
        r = 1.0 + ((t * 0.6 + k / 3.0) % 1.0) * 3.0
        e.draw("cyl", T(15.8, 0.07, 1.5 * (k - 1) + 1.5) @ S(r, 0.01, r * 0.8), "#bfe6ff", cast=False, emissive=0.3)
    for (px_, pz_) in ((12.5, -3.8), (17.0, 3.0), (18.2, -2.0), (16.5, -3.0)):
        e.draw("cyl", T(px_, 0.08, pz_) @ S(0.9, 0.03, 0.9), "#3f9a34", cast=False)
    # diger agaclar
    for (tx, tz, ts) in ((-9.0, -6.5, 1.4), (-4.0, -8.5, 1.5), (1.5, -7.5, 1.3), (6.5, -9.0, 1.6), (12.0, -8.0, 1.4), (-8.5, 7.0, 1.3), (20.0, -4.0, 1.5), (19.0, 6.0, 1.3), (-13.0, 0.0, 1.6)):
        e.draw("cyl", T(tx, 1.2 * ts, tz) @ S(0.55 * ts, 2.4 * ts, 0.55 * ts), "#7b5a3a")
        e.draw("sphere", T(tx, 3.2 * ts, tz) @ S(3.0 * ts, 2.6 * ts, 3.0 * ts), "#2f8f4a")
        e.draw("sphere", T(tx + 0.6 * ts, 4.0 * ts, tz - 0.3 * ts) @ S(2.0 * ts, 1.8 * ts, 2.0 * ts), "#3aa856")
    # kulube
    e.draw("rbox", T(-6.0, 1.1, -5.4) @ S(3.2, 2.2, 2.4), "#c9553d", mat=2, spec=0.05)
    e.draw("rbox", T(-6.0, 2.5, -5.4) @ S(3.6, 0.7, 2.8), "#7a2f22", spec=0.1)
    e.draw("rbox", T(-6.0, 0.9, -4.17) @ S(1.2, 1.8, 0.08), "#f3e4c4")
    # cit (sabit, arkada)
    for x in np.arange(-12, 8, 1.0):
        e.draw("rbox", T(x, 0.6, -3.6) @ S(0.12, 1.2, 0.26), "#fffaf0", spec=0.1)
    e.draw("rbox", T(-2, 0.4, -3.6) @ S(20, 0.1, 0.06), "#e6dfd0", cast=False)
    e.draw("rbox", T(-2, 0.9, -3.6) @ S(20, 0.1, 0.06), "#e6dfd0", cast=False)
    # dag ve bulut
    for (mx, mw, mh, c) in ((-6, 14, 6.0, "#8fb3c9"), (10, 16, 7.5, "#7ea3bd"), (26, 12, 5.0, "#8fb3c9"), (-22, 12, 5.5, "#7ea3bd")):
        e.draw("sphere", T(mx, 0, -26) @ S(mw, mh * 2, 7), c, mat=2, cast=False)
    for (cx, cy_, cz) in ((-6, 10, -16), (4, 12, -20), (14, 9.5, -14), (-14, 11, -18)):
        for j in range(3):
            e.draw("sphere", T(cx + 1.4 * j, cy_ + 0.2 * (j % 2), cz) @ S(2.4, 1.1, 1.3), "#ffffff", cast=False, emissive=0.5)

# ---------------- olay zamanlari ----------------
TH0 = S1 + D1 * 0.45          # at gorunur olur
TH1 = S1 + D1 * 0.9           # at agacin yanina varir, ip baglanir
T_HP = S2 + 0.1               # at cekmeye baslar
T_F0 = S2 + 0.7               # agac devrilmeye baslar
T_F1 = T_F0 + 1.7             # agac yatti
T_DET = T_F1 - 0.45           # elmalar kopar
T_R0 = S3 + 0.2               # robot gorunur
T_RS0 = S3 + D3 * 0.42        # batmaya baslar
T_RS1 = T_RS0 + 2.4
T_W0 = S4 + 0.3               # adam yuruyor
T_W1 = S4 + 4.4               # elmalarin yanina varir
T_C0 = T_W1 + 0.3
SPC = min(0.28, (S5 - 0.5 - T_C0) / NAPPLE)
print("TH1 %.1f HP %.1f F0 %.1f F1 %.1f | S3 %.1f RS0 %.1f RS1 %.1f | S4 %.1f W0 %.1f W1 %.1f C0 %.1f spc %.2f | S5 %.1f TOTAL %.1f" % (TH1, T_HP, T_F0, T_F1, S3, T_RS0, T_RS1, S4, T_W0, T_W1, T_C0, SPC, S5, TOTAL))
assert T_F1 + 1.6 < S3 - 0.1, ("S2 cok kisa", T_F1, S3)
assert T_RS1 < S4 - 0.2, ("S3 cok kisa", T_RS1, S4)
assert SPC > 0.12, ("S4 cok kisa", SPC)

# ---------------- agac ----------------
TPIV = V(TX0, 0.3, 0.0)
def tree_angle(t):
    if t < T_HP: return 0.0
    if t < T_F0: return 0.035 * math.sin((t - T_HP) * 16) * seg(t, T_HP, T_F0) * 1.5
    u = seg(t, T_F0, T_F1)
    return 1.5 * u * u
def tree_M(t):
    return T(*TPIV) @ Rz(-tree_angle(t))
_ra = np.random.default_rng(11)
APL = []
for i in range(NAPPLE):
    th = _ra.uniform(0, 2 * math.pi); ph = _ra.uniform(0.25, 1.1)
    APL.append(V(1.45 * math.sin(ph) * math.cos(th), 5.3 + 1.2 * math.cos(ph), abs(1.45 * math.sin(ph) * math.sin(th)) * 0.9 + 0.2))
# gollete dusme hedefleri (x kucukten buyuge)
_tg = []
for i in range(NAPPLE):
    _tg.append(V(12.9 + 0.55 * (i % 4) + _ra.uniform(-0.15, 0.15), 0.13, -1.9 + 1.9 * (i // 4) + _ra.uniform(-0.3, 0.3)))
TGT = sorted(_tg, key=lambda v: v[0])
CT = [T_C0 + i * SPC for i in range(NAPPLE)]
def man_pose(t):
    P = [(T_W0, V(1.5, 0, 4.5)), (T_W0 + 1.3, V(4.3, 0, 1.5)), (T_W0 + 2.0, V(5.8, 0.72, 0.0)), (T_W1 - 1.0, V(10.0, 0.98, 0.0)), (T_W1, V(11.9, 1.72, 0.0))]
    if t <= T_W0: return V(1.5, 0, 4.5), V(1, 0, -0.55), "stand"
    if t < T_W1:
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(1, 0, 0)), "walk"
    return V(11.9, 1.72, 0.0), V(1, 0, 0.0), "stand"
def apple_pos(i, t):
    """(konum, olcek) ya da None"""
    ct = CT[i]
    if t < T_DET:
        return (tree_M(t) @ np.array([*APL[i], 1.0]))[:3], 1.0
    p0 = (tree_M(T_DET) @ np.array([*APL[i], 1.0]))[:3]
    tl = T_F1 + 0.15 + 0.07 * i
    if t < tl:
        return ballistic(p0, TGT[i], seg(t, T_DET, tl), 1.6), 1.0
    fp = V(TGT[i][0] + 0.06 * math.sin(t * 1.7 + i), TGT[i][1] + 0.035 * math.sin(t * 3 + i * 1.3), TGT[i][2] + 0.05 * math.cos(t * 1.4 + i))
    if t < ct: return fp, 1.0
    u = seg(t, ct, ct + 0.35)
    if u >= 1.0: return None
    mp, md, mm = man_pose(ct)
    hand = V(mp[0] + 0.55, mp[1] + 1.25, mp[2])
    return lerp_v(fp, hand, ease(u)) + V(0, 0.8 * math.sin(math.pi * u), 0), 1.0 - 0.85 * u
def n_collected(t): return sum(1 for i in range(NAPPLE) if t >= CT[i] + 0.35)
def tree_draw(e, t):
    M = tree_M(t)
    e.draw("cyl", M @ T(0, 2.2, 0) @ S(0.62, 5.0, 0.62), "#7b5a3a")
    e.draw("cyl", M @ T(0, 0.0, 0) @ S(0.9, 0.5, 0.9), "#6b4a2e")
    for (lx, ly, lz, sx, sy, sz, c) in ((0, 5.3, 0, 3.1, 2.6, 3.1, "#2f8f4a"), (0.9, 5.9, 0.3, 2.0, 1.8, 2.0, "#3aa856"), (-0.8, 5.0, -0.4, 2.0, 1.7, 2.0, "#2a8444")):
        e.draw("sphere", M @ T(lx, ly, lz) @ S(sx, sy, sz), c)
    for i in range(NAPPLE):
        r = apple_pos(i, t)
        if r is None: continue
        p, s_ = r
        e.draw("sphere", T(*p) @ S(0.42 * s_), "#e5252a", spec=0.6)
        e.draw("sphere", T(p[0], p[1] + 0.38 * s_, p[2]) @ S(0.07 * s_, 0.11 * s_, 0.07 * s_), "#4a3320", cast=False)
def rope(e, a, b, sag=0.0, r=0.045, col="#e8d3a0"):
    a = np.asarray(a, float); b = np.asarray(b, float); n = 10
    if np.linalg.norm(b - a) < 0.02: return
    pts = [a + (b - a) * (i / n) - V(0, sag * 4 * (i / n) * (1 - i / n), 0) for i in range(n + 1)]
    for i in range(n): line(e, pts[i], pts[i + 1], r, col)

# ---------------- at ----------------
def fac_horse(dx, dz): return Ry(math.atan2(dx, dz))
H0 = V(8.6, 0, 3.7)
HEND = V(12.4, 0, 7.0)
def horse_state(t):
    if t < TH0: return V(16, 0, 9), V(-1, 0, -0.6), "off"
    if t < TH1:
        P = [(TH0, V(16, 0, 9)), (lerp(TH0, TH1, 0.5), V(12, 0, 6.0)), (TH1, H0)]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); return p, (d / n if n > 0.01 else V(-1, 0, 0)), "walk"
    if t < T_HP: return H0, V(1, 0, 0.5), "idle"
    if t < T_F1 + 0.3:
        P = [(T_HP, H0), (T_F1 + 0.3, HEND)]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); return p, (d / n if n > 0.01 else V(1, 0, 0)), "run"
    return HEND, V(1, 0, 0.6), "idle"
def horse_draw(e, t):
    p, d, mode = horse_state(t)
    if mode == "off": return
    bob = 0.0
    if mode == "walk": bob = 0.08 * abs(math.sin(t * 7))
    if mode == "run": bob = 0.18 * abs(math.sin(t * 12))
    e.draw_mesh("horse", T(p[0], bob, p[2]) @ fac_horse(d[0], d[2]), spec=0.1)

# ---------------- robot ----------------
RW1 = V(12.3, 0, 1.9)
def robot_state(t):
    if t < T_R0: return V(13, 0, 9), V(-1, 0, 0), "off"
    P = [(T_R0, V(13.0, 0, 9.0)), (lerp(T_R0, T_RS0, 0.55), V(10.0, 0, 4.6)), (T_RS0, V(10.9, 0, 3.0)), (T_RS1, RW1)]
    p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
    dd = d / n if n > 0.01 else V(1, 0, -0.5)
    sink = 2.1 * ease(seg(t, T_RS0 + 0.2, T_RS1))
    if t >= T_RS1: return RW1 + V(0, -sink, 0), V(1, 0, -0.5), "gone"
    return p + V(0, -sink, 0), dd, ("walk" if t < T_RS0 + 0.2 else "sink")
def robot_draw(e, t):
    p, d, mode = robot_state(t)
    if mode in ("off", "gone"): return
    bob = wob = 0.0
    if mode == "walk": bob = 0.1 * abs(math.sin(t * 11)); wob = 0.07 * math.sin(t * 11)
    if mode == "sink": wob = 0.12 * math.sin(t * 9)
    e.draw_mesh("robot", T(p[0], p[1] + bob, p[2]) @ fac_z(d[0], d[2]) @ Rz(wob), spec=0.2, tint=(1.6, 1.6, 1.6))
def bubbles(e, t):
    if not (T_RS0 + 0.1 < t < T_RS1 + 1.6): return
    r = np.random.default_rng(2)
    for i in range(14):
        u = ((t - T_RS0) * 0.7 + r.uniform(0, 1)) % 1.0
        e.draw("sphere", T(RW1[0] + r.uniform(-0.5, 0.5), 0.1 + 1.8 * u, RW1[2] + r.uniform(-0.5, 0.5)) @ S(0.1 + 0.06 * r.uniform()), "#e6f6ff", cast=False, emissive=0.5)

# ---------------- ip ----------------
def ropes_draw(e, t):
    if TH1 <= t < T_F1 + 0.5:
        hp, hd, hm = horse_state(t)
        hr = V(hp[0] - 0.6 * hd[0], 1.3, hp[2] - 0.6 * hd[2])
        tp = (tree_M(t) @ np.array([0, 3.0, 0, 1.0]))[:3] + V(0, 0, 0.35)
        k = ease(seg(t, TH1, TH1 + 0.5))
        rope(e, hr, lerp_v(hr, tp, k), sag=0.3 if t < T_HP else 0.0)

def splash(e, t, t0, pos, n=30, dur=1.2, spd=3.5, seed=3):
    if not (t0 <= t < t0 + dur): return
    r = np.random.default_rng(seed); k = t - t0
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); v = r.uniform(0.4, 1.0) * spd; up = r.uniform(2.0, 5.0)
        p = V(pos[0] + math.cos(a) * v * k, pos[1] + up * k - 6.0 * k * k, pos[2] + math.sin(a) * v * k)
        if p[1] < 0.05: continue
        sz = 0.18 * (1 - k / dur) + 0.04
        e.draw("sphere", T(*p) @ S(sz), "#cfeeff", cast=False, emissive=0.6)

# ---------------- erkek karakter ----------------
def man_draw(e, t):
    p, d, mode = man_pose(t)
    if mode == "walk":
        MAN.walk(t * 9.0, amp=0.55, bounce=0.04); MAN.pose_arms(left=(0.3, 0.0, 0.5), right=(-0.3, 0.0, 0.5))
    else:
        MAN.stand(); MAN.arms_down()
        if t < S3: MAN.pose_arms(left=(0.4, 0.9, 0.2), right=(-0.4, 0.9, 0.2)); MAN.look(0.2 * math.sin(t * 6), 0.0)
        elif t < S4: MAN.pose_arms(right=(-0.15, 0.95, 0.3)); MAN.look(0.2 * math.sin(t * 5), 0.0)
        elif t < S5: MAN.pose_arms(left=(0.5, 0.9, 0.2), right=(-0.5, 0.9, 0.2)); MAN.look(0.15 * math.sin(t * 7), 0.0)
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
    world_static(eng, t)
    tree_draw(eng, t); horse_draw(eng, t); robot_draw(eng, t); man_draw(eng, t)
    ropes_draw(eng, t); bubbles(eng, t)
    splash(eng, t, T_F1 - 0.2, V(11.6, 0.3, 0.0), n=40, dur=1.4, spd=5.0, seed=4)
    for i in range(NAPPLE):
        splash(eng, t, T_F1 + 0.15 + 0.07 * i + 0.0, TGT[i], n=5, dur=0.6, spd=1.6, seed=20 + i)
    splash(eng, t, T_RS0 + 0.4, V(11.6, 0.2, 2.4), n=30, dur=1.2, spd=4.0, seed=8)
    sparkles(eng, t, S5 + 2.2, V(11.9, 1.7, 0.0), rad=3.0)

PXN = 0


# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
WPS = [
    K(0.0, (2.0, 2.4, 10.5), (6.0, 4.5, 0.0), 52),
    K(S1 + D1 * 0.35, (3.0, 2.6, 9.5), (6.0, 4.9, 0.0), 54),
    K(S1 + D1 * 0.7, (11.0, 2.8, 8.2), (7.5, 1.3, 1.5), 52),
    K(S2 - 0.2, (9.5, 3.2, 9.5), (7.5, 2.0, 0.5), 54),
    K(T_F0 + 0.3, (3.0, 3.5, 9.0), (7.5, 2.5, 0.0), 58),
    K(T_F1, (9.0, 4.5, 10.5), (12.0, 0.6, 0.0), 56),
    K(T_F1 + 1.4, (14.5, 3.8, 9.5), (13.5, 0.5, 0.5), 54),
    K(S3 - 0.2, (15.5, 3.8, 9.0), (13.5, 0.5, 0.8), 54),
    K(S3 + D3 * 0.3, (9.5, 3.2, 8.0), (11.5, 0.8, 2.6), 52),
    K(T_RS0 + 1.2, (10.5, 2.6, 6.4), (12.2, 0.2, 2.2), 50),
    K(S4 - 0.2, (8.0, 4.0, 10.0), (9.0, 0.8, 0.5), 54),
    K(T_W0 + 1.5, (4.0, 2.8, 5.2), (7.0, 0.8, 0.0), 54),
    K(T_W1 - 0.8, (7.5, 3.8, 6.5), (10.5, 1.0, 0.0), 54),
    K(T_W1 + 1.2, (10.0, 4.6, 7.5), (12.6, 1.2, 0.0), 50),
    K(S5 - 0.3, (8.0, 4.6, 9.5), (11.8, 1.4, 0.0), 52),
    K(S5 + 2.5, (15.0, 4.2, 8.0), (12.0, 1.8, 0.0), 50),
    K(TOTAL + 0.5, (12.0, 4.2, 10.5), (12.0, 1.6, 0.0), 54),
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
    (0.0, "SORUN: ELMALAR YÜKSEKTE", "merdiven yok"),
    (S1 + D1 * 0.6, "ÇÖZÜM 1: AT", "ama at çok güçlü"),
    (S2, "SORUN: ELMALAR GÖLETTE", "ağaç devrildi"),
    (S3, "ÇÖZÜM 2: ROBOT", "ama robot battı"),
    (S4, "ÇÖZÜM 3: KÖPRÜ", "devrik ağaç gövdesi"),
    (S5, "SONUÇ: KÖPRÜ", "elmalar toplandı"),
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
        center(d, 392, "YARIN 12:00 · UZUN BÖLÜM 6", fnt(54), (56, 189, 248), stroke=4, sfill=(10, 12, 28))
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
    if 0.8 < t < T_F0 + 0.3: tag(d, e, V(TX0, 5.9, 0.4), "ELMALAR", t, 1.0, off=(-120, -90), col=(255, 120, 120))
    hp, hd, hm = horse_state(t)
    if hm != "off" and TH1 - 0.5 < t < T_F1: tag(d, e, V(hp[0], 3.0, hp[2]), "AT", t, TH1 - 0.4, off=(100, -120))
    if TH1 + 0.3 < t < T_F0 + 0.5: tag(d, e, V(TX0, 3.0, 0.4), "İP", t, TH1 + 0.4, off=(-110, -90))
    if T_F0 + 0.2 < t < T_F1 + 0.8: bang(d, e, (tree_M(t) @ np.array([0, 5.5, 0, 1.0]))[:3] + V(0, 0.8, 0), t, T_F0 + 0.2, off=(0, -20))
    if T_F1 + 0.4 < t < S4 + 0.3: tag(d, e, V(TX0 + 2.5, 0.9, 0.0), "AĞAÇ: DEVRİLDİ", t, T_F1 + 0.5, off=(-120, -150), col=RED)
    if T_F1 + 0.8 < t < S3 + 2.0: tag(d, e, V(14.2, 0.2, 0.0), "ELMALAR GÖLETTE", t, T_F1 + 0.9, off=(60, -170), col=(110, 190, 255))
    rp, rd, rm = robot_state(t)
    if rm in ("walk", "sink") and S3 + 0.4 < t < T_RS1: tag(d, e, V(rp[0], rp[1] + 3.2, rp[2]), "ROBOT", t, S3 + 0.5, off=(-100, -110))
    if T_RS0 + 0.5 < t < T_RS1 + 1.2:
        bang(d, e, V(RW1[0], 2.4, RW1[2]), t, T_RS0 + 0.5, off=(0, -30))
        tag(d, e, V(RW1[0], 0.3, RW1[2]), "ROBOT: BATIYOR", t, T_RS0 + 0.7, off=(100, 150), col=RED)
    if S4 + 0.2 < t < T_W0 + 3.0: tag(d, e, V(TX0 + 3.0, 0.9, 0.0), "KÖPRÜ", t, S4 + 0.3, off=(-60, -150), col=(74, 222, 128), size=46)
    if T_C0 - 0.2 < t < S5 + 1.5:
        mp, md, mm = man_pose(t)
        tag(d, e, V(mp[0], mp[1] + 2.4, mp[2]), f"ELMA: {n_collected(t)}/{NAPPLE}", t, T_C0 - 0.1, off=(-40, -120), col=(255, 226, 90), size=44)
    if S5 + 0.6 < t < S5 + 3.0: tag(d, e, V(9.0, 0.9, 0.0), "KÖPRÜ", t, S5 + 0.7, off=(-100, -160), col=(74, 222, 128), size=48)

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
put(fx, sfx_boing(0.5), TH1, 0.6)
put(fx, sfx_buzz(T_F0 - T_HP), T_HP, 0.45)
put(fx, sfx_noise(1.7, 80, 1.2, 0.7, 5), T_F0, 0.6)
put(fx, sfx_splash(1.2), T_F1 - 0.1, 0.9)
for i in range(NAPPLE): put(fx, sfx_pop(0.2), T_F1 + 0.15 + 0.07 * i, 0.35)
put(fx, sfx_boing(0.5), S3 + 0.1, 0.5)
put(fx, sfx_buzz(T_RS0 - T_R0), T_R0, 0.4)
put(fx, sfx_splash(1.0), T_RS0 + 0.3, 0.8); put(fx, sfx_clank(0.4), T_RS0 + 0.6, 0.7)
for k in range(6): put(fx, sfx_pop(0.2), T_RS0 + 0.8 + 0.3 * k, 0.4)
put(fx, sfx_pop(0.3), S4 - 0.2, 0.9)
for i in range(NAPPLE): put(fx, sfx_ding(600 + 45 * i, 0.5), CT[i] + 0.3, 0.45)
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
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=open("/tmp/kumanda/ffmpeg.err", "w"))
for k in range(NFR):
    fr = render(k / FPS)
    p.stdin.write(np.asarray(fr).tobytes())
    if k % 60 == 0: print("kare", k, "/", NFR, flush=True)
p.stdin.close(); p.wait()
print("video:", vid, round(vid.stat().st_size / 1e6, 1), "MB")
"""UZUN BOLUM 1 (yatay 1920x1080, ~50 sn, 3B, komedi, zincirleme): "Bulasiklar dag gibi: robot, tilki, kedi"
Zincir: robot yikar (ama kediyi de yikar) -> tilki bekci (ama tabak kacirir, robot onu da yikar) -> hepsini kutuya kapat (kopuk tasar) -> bulasik makinesi.
Gercek modeller (calisma aninda indirilir, depoda YOK): Fox (Khronos: PixelMannen CC0, rig tomkranis CC-BY), RobotExpressive (three.js ornegi, Tomas Laulhe CC0),
kedi (sahibin yukledigi MacDonald, Kasugay; yoksa atlanir), erkek karakter man3d.Man (CC0).
Kullanim: python uzun_bulasik.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]"""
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
TMP = Path("/tmp/uzun1"); TMP.mkdir(exist_ok=True)
MDL = Path("/tmp/mdl"); MDL.mkdir(exist_ok=True)
W, H, FPS, SR = 1920, 1080, 30, 44100
RW, RH = (960, 540) if PREV else (1920, 1080)
UZUN_NO = 1

# ---------------- modelleri indir ----------------
def fetch(name, url):
    p = MDL / name
    if not p.exists() or p.stat().st_size < 1000:
        subprocess.run(["curl", "-sL", "-o", str(p), url], check=True)
    return p
FOX = fetch("Fox.glb", "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Fox/glTF-Binary/Fox.glb")
ROBOT = fetch("RobotExpressive.glb", "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/RobotExpressive/RobotExpressive.glb")
CATP = Path("/mnt/user-data/uploads/b3a82bf6-macdonald.glb")
HAVE_CAT = CATP.exists()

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
def fac_fox(dx, dz): return Ry(math.atan2(dz, -dx))     # tilkinin yuzu -x
def fac_cat(dx, dz): return Ry(math.atan2(-dx, -dz))    # kedi yerel -z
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
    ("fahrettin", "Evde bulaşıklar dağ gibi. Hepsi senin. Yıkamaya üşeniyorsun. O zaman bir robot alırsın.",
     "Evde bulaşıklar *dağ* gibi. Hepsi senin. Yıkamaya *üşeniyorsun.* O zaman bir _robot_ alırsın."),
    ("fahrettin", "Ama robot her şeyi yıkar. Tabağı, bardağı, tavayı. Hatta kediyi de yıkar. Kedi sabunlu, kedi çok kızgın.",
     "Ama robot *her şeyi* yıkar. Tabağı, bardağı, tavayı. Hatta *kediyi* de yıkar. Kedi sabunlu, kedi çok kızgın."),
    ("fahrettin", "O zaman tilkiyi bekçi yaparsın. Ama tilki tabakları kapıp kaçar. Robot da tilkiyi yakalar ve onu da yıkar.",
     "O zaman _tilkiyi_ bekçi yaparsın. Ama tilki *tabakları kapıp kaçar.* Robot da tilkiyi yakalar ve onu da *yıkar.*"),
    ("fahrettin", "O zaman hepsini tek bir kutuya kapatırsın: robotu, tilkiyi, kediyi, tabakları. Ama kapıyı kapatınca kutunun kapağı sallanır, içeriden garip sesler gelir, sonra köpük taşar.",
     "O zaman hepsini tek bir _kutuya_ kapatırsın: robotu, tilkiyi, kediyi, tabakları. Ama kapıyı kapatınca kutunun kapağı *sallanır,* içeriden garip sesler gelir, sonra *köpük taşar.*"),
    ("fahrettin", "Tebrikler! Bulaşık makinesini icat ettin. Robot içeride, tilki tertemiz, kedi ise kaçtı. Sen olsan ne icat ederdin? Yorumlara yaz.",
     "Tebrikler! _Bulaşık makinesini_ icat ettin. Robot içeride, tilki tertemiz, kedi ise *kaçtı.* Sen olsan ne icat ederdin? Yorumlara yaz."),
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
loadprop("fox", FOX, 1.3)
loadprop("robot", ROBOT, 2.3)
if HAVE_CAT: loadprop("cat", CATP, 1.1)
MAN = Man(eng, "man", height=1.9)

# ---------------- oda ----------------
RX, RZ, RHT = 5.3, 4.3, 3.9      # yarim genislik x, yarim derinlik z, yukseklik
SINK = V(-1.6, 1.15, -3.6)
RACK = V(-3.4, 1.15, -3.6)
STACK = V(1.3, 1.15, -3.6)
BOXC = V(0.0, 0, 0.4)
DOORP = V(-RX + 0.3, 0, 1.0)

def room(e, t):
    e.draw("rbox", T(0, -0.2, 0) @ S(2 * RX + 1.2, 0.4, 2 * RZ + 1.2), "#b98a5e", mat=1, spec=0.25)
    for sx, sz, w, d, c in ((0, -RZ - 0.15, 2 * RX + 1.2, 0.3, "#9fd6d0"), (0, RZ + 0.15, 2 * RX + 1.2, 0.3, "#f2d3a4"),
                            (-RX - 0.15, 0, 0.3, 2 * RZ + 0.6, "#e8c9a0"), (RX + 0.15, 0, 0.3, 2 * RZ + 0.6, "#e3b98c")):
        e.draw("rbox", T(sx, RHT / 2, sz) @ S(w, RHT, d), c, mat=2, spec=0.05, cast=False)
    e.draw("rbox", T(0, RHT + 0.1, 0) @ S(2 * RX + 1.2, 0.25, 2 * RZ + 1.2), "#f5efe4", cast=False)
    e.draw("box", T(0, 0.12, -RZ + 0.02) @ S(2 * RX, 0.24, 0.06), "#fff5e1", cast=False)
    # lamba
    e.draw("cyl", T(0, RHT - 0.5, 0) @ S(0.06, 1.0, 0.06), "#444444", cast=False)
    e.draw("sphere", T(0, RHT - 0.9, 0) @ S(0.7, 0.45, 0.7), "#fff1c1", 0.9, cast=False)
    # tezgah + dolap + lavabo
    e.draw("rbox", T(-0.8, 0.55, -RZ + 0.65) @ S(8.6, 1.1, 1.2), "#7f5539", spec=0.2)
    e.draw("rbox", T(-0.8, 1.13, -RZ + 0.65) @ S(8.7, 0.1, 1.3), "#e9e4d8", spec=0.5)
    e.draw("rbox", T(SINK[0], 1.15, SINK[2]) @ S(1.5, 0.08, 0.9), "#2f3a44", spec=0.6, cast=False)
    e.draw("cyl", T(SINK[0] - 0.1, 1.7, -RZ + 0.35) @ S(0.12, 1.0, 0.12), "#c9ced6", spec=0.8)
    e.draw("cyl", T(SINK[0] - 0.1, 2.15, -RZ + 0.65) @ Rx(math.pi / 2) @ S(0.12, 0.6, 0.12), "#c9ced6", spec=0.8)
    for k in range(5):
        e.draw("rbox", T(-4.2 + k * 1.9, 3.0, -RZ + 0.45) @ S(1.7, 1.2, 0.8), "#a9794f" if k % 2 else "#8d6340", spec=0.2)
    # buzdolabi
    e.draw("rbox", T(4.3, 1.6, -RZ + 0.8) @ S(1.5, 3.2, 1.4), "#dfe6ee", spec=0.5)
    e.draw("rbox", T(4.3, 1.9, -RZ + 1.55) @ S(1.4, 0.04, 0.05), "#8d99ae", cast=False)
    e.draw("rbox", T(3.7, 1.9, -RZ + 1.55) @ S(0.08, 1.2, 0.1), "#8d99ae")
    # pencere (sag duvar) + kapi (sol duvar) + poster + raf
    e.draw("rbox", T(RX - 0.05, 2.3, -1.0) @ S(0.1, 1.8, 2.6), "#fffaf0", spec=0.3, cast=False)
    e.draw("box", T(RX - 0.1, 2.3, -1.0) @ S(0.06, 1.6, 2.4), "#bfe6ff", 0.6, cast=False)
    e.draw("box", T(RX - 0.12, 2.3, -1.0) @ S(0.06, 1.6, 0.08), "#fffaf0", cast=False)
    e.draw("rbox", T(-RX + 0.1, 1.7, DOORP[2]) @ S(0.16, 3.4, 1.8), "#c8553d", spec=0.3)
    e.draw("sphere", T(-RX + 0.28, 1.6, DOORP[2] - 0.6) @ S(0.16), "#ffd166", spec=0.8)
    e.draw("rbox", T(-RX + 0.06, 2.6, 3.0) @ S(0.08, 1.1, 1.5), "#ef476f", cast=False)
    e.draw("rbox", T(2.0, 2.4, RZ - 0.1) @ S(2.0, 1.4, 0.1), "#118ab2", cast=False)
    e.draw("rbox", T(2.0, 2.4, RZ - 0.16) @ S(1.7, 1.1, 0.06), "#ffd166", cast=False)
    e.draw("rbox", T(-2.6, 1.9, RZ - 0.3) @ S(2.4, 0.12, 0.5), "#8a5a3c")
    for k in range(4): e.draw("cyl", T(-3.4 + k * 0.5, 2.3, RZ - 0.3) @ S(0.3, 0.6, 0.3), ["#ef476f", "#06d6a0", "#ffd166", "#9b5de5"][k])
    # masa + sandalye (on plan, sag)
    e.draw("rbox", T(3.6, 1.0, 2.2) @ S(2.0, 0.14, 1.6), "#a9794f", spec=0.3)
    for ax in (-0.85, 0.85):
        for az in (-0.65, 0.65): e.draw("cyl", T(3.6 + ax, 0.5, 2.2 + az) @ S(0.14, 1.0, 0.14), "#7a5336")
    e.draw("rbox", T(-3.4, 0.2, 2.6) @ S(1.6, 0.4, 1.0), "#e76f51")           # puf
    e.draw("rbox", T(-RX + 0.7, 0.9, -2.6) @ S(1.2, 1.8, 1.0), "#3fa65b", spec=0.1)   # bitki kabi
    for k in range(5):
        e.draw("sphere", T(-RX + 0.7 + 0.25 * math.cos(k * 1.3), 2.1 + 0.15 * (k % 2), -2.6 + 0.25 * math.sin(k * 1.3)) @ S(0.8, 1.0, 0.7), "#2f8f4a")

def plate(e, p, col="#f4f1de", rim="#d9d4c1", s=0.9, tilt=0.0, spin=0.0):
    M = T(*p) @ Ry(spin) @ Rz(tilt)
    e.draw("cyl", M @ S(s, 0.05, s), col, spec=0.5, cast=False)
    e.draw("cyl", M @ T(0, 0.03, 0) @ S(s * 0.62, 0.03, s * 0.62), rim, spec=0.4, cast=False)

# ---------------- bulasik dagi ----------------
N_STACK = 34
def stack_count(t):
    return int(6 + (N_STACK - 6) * ease(seg(t, 0.0, S1 + D1 * 0.45)))
FLY_N = 9
def plate_fly_t(k): return S2 + 0.25 + k * 0.17
def stack_remaining(t):
    n = stack_count(t)
    if t < S2: return n
    taken = sum(1 for k in range(FLY_N) if t >= plate_fly_t(k))
    return max(8, n - taken * 3)
def plate_color(i): return ["#f4f1de", "#a8dadc", "#ffd6a5", "#fdffb6", "#caffbf"][i % 5]
def stack_draw(e, t):
    n = stack_remaining(t)
    wob = 0.04 * math.sin(t * 6) * min(1.0, n / 30)
    for i in range(n):
        y = STACK[1] + 0.06 * i
        if i > 14 and t < S1 + D1 and i == n - 1:
            pass
        plate(e, V(STACK[0] + wob * (i / 8.0) + 0.05 * math.sin(i * 2.1), y, STACK[2] + 0.05 * math.cos(i * 1.7)), plate_color(i), "#cfcab8", 0.95 - 0.015 * (i % 4), 0.0, i * 0.5)
    # tezgahta dagilmis kirli tabaklar
    for k in range(6):
        plate(e, V(-3.3 + 0.55 * k, 1.2 + 0.03 * k, -2.9 + 0.1 * math.sin(k)), "#e0cba8", "#bfa97f", 0.8, 0.0, k)
    # sinek: yikanmis raf
    nw = sum(1 for k in range(FLY_N) if t >= plate_fly_t(k) + 0.55)
    for k in range(nw):
        plate(e, V(RACK[0], RACK[1] + 0.07 * k, RACK[2]), "#ffffff", "#c9f1ff", 0.9, 0.0, k)
def flying_plates(e, t):
    for k in range(FLY_N):
        t0 = plate_fly_t(k)
        if t0 <= t < t0 + 0.55:
            u = (t - t0) / 0.55
            p = ballistic(STACK + V(0, 0.9, 0), RACK + V(0, 0.3, 0), ease(u), 1.3 if u < 0.5 else 1.3)
            plate(e, p, "#ffffff", "#c9f1ff", 0.9, 0.5 * math.sin(u * 6), u * 9)

def foam(e, c, n, rad, k, seed=1, up=1.0, col="#ffffff"):
    if k <= 0.01: return
    r = np.random.default_rng(seed)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); d = r.uniform(0.15, 1.0) ** 0.7; h = r.uniform(0.0, 1.0)
        p = V(c[0] + math.cos(a) * rad * d, c[1] + up * h * k * 0.6, c[2] + math.sin(a) * rad * d)
        e.draw("sphere", T(*p) @ S(0.22 * k + 0.12 * r.uniform(0.5, 1.2) * k), col, 0.15, cast=False)

# ---------------- robot ----------------
ROB_DOOR = V(-RX + 1.0, 0, DOORP[2])
def robot_state(t):
    """konum, yon, mod"""
    arrive0 = S1 + D1 * 0.62
    if t < arrive0: return ROB_DOOR + V(-3.0, 0, 0), V(1, 0, 0), "off"
    k = seg(t, arrive0, arrive0 + 1.3)
    w = [ROB_DOOR, V(-3.0, 0, -0.6), V(-1.9, 0, -2.2)]
    if k < 1.0:
        u = k * 2.0
        if u < 1.0: p = ROB_DOOR + (w[1] - ROB_DOOR) * u
        else: p = w[1] + (w[2] - w[1]) * (u - 1.0)
        d = (w[1] - ROB_DOOR) if u < 1.0 else (w[2] - w[1]); d = V(d[0], 0, d[2]); d /= np.linalg.norm(d)
        return p, d, "walk"
    if t < S3 + 0.3: return w[2], V(0.2, 0, -1), "wash"
    if t < S3 + D3 * 0.55:
        # tilkiyi kovalar
        fp = fox_state(t)[0]
        p = w[2] + (V(fp[0], 0, fp[2]) - w[2]) * 0.0
        k2 = seg(t, S3 + 0.3, S3 + D3 * 0.55)
        q = w[2] + (V(0.4, 0, 0.2) - w[2]) * ease(k2)
        d = V(fp[0] - q[0], 0, fp[2] - q[2]); n = np.linalg.norm(d); d = d / n if n > 0.01 else V(0, 0, 1)
        return q, d, "chase"
    if t < S4 + D4 * 0.35: return V(0.4, 0, 0.2), V(0, 0, 1), "wash"
    if t < S4 + D4 * 0.5:
        return V(0.4, 0, 0.2), V(0, 0, 1), "wash"
    if t < S4 + D4 * 0.75: return BOXC + V(0, 1.0, 0), V(0, 0, 1), "inbox"
    if t < S5 + 1.4: return BOXC + V(0, 1.0, 0), V(0, 0, 1), "inbox"
    k = seg(t, S5 + 1.4, S5 + 2.0)
    return ballistic(BOXC + V(0, 1.0, 0), V(-2.5, 0, 0.5), k, 1.6), V(0.5, 0, 1), ("hop" if k < 1 else "wave")
def robot_draw(e, t):
    p, d, mode = robot_state(t)
    if mode == "off": return
    if mode == "inbox" and t < S5 + 1.4: return
    M = T(*p) @ fac_z(d[0], d[2])
    bob = 0.0; wob = 0.0; spin = 0.0; sq = 1.0
    if mode in ("walk", "chase", "hop"):
        bob = 0.12 * abs(math.sin(t * 11)); wob = 0.08 * math.sin(t * 11)
    if mode == "wash":
        spin = t * 9.0; bob = 0.05 * abs(math.sin(t * 14))
    if mode == "wave":
        wob = 0.07 * math.sin(t * 6)
    e.draw_mesh("robot", M @ T(0, bob, 0) @ Ry(spin) @ Rz(wob) @ S(1.0, sq, 1.0), spec=0.2)
    if mode == "wash":
        foam(e, V(p[0], 1.4, p[2]), 14, 1.1, ease(seg(t, S2 - 0.5, S2 + 0.5)) if S2 - 0.5 < t < S3 + 0.2 else 0.6, seed=4, up=1.2)

# ---------------- tilki ----------------
def fox_state(t):
    if t < S3 - 0.5: return V(-RX - 3.0, 0, DOORP[2]), V(1, 0, 0), "off"
    k = seg(t, S3 - 0.5, S3 + 0.6)
    if k < 1.0:
        return V(-RX + 0.7 + (3.2 - 0.7) * 0 + (2.9) * k * 0.0, 0, DOORP[2]) * 0 + V(lerp(-RX + 0.6, 1.9, ease(k)), 0, lerp(DOORP[2], -2.6, ease(k))), V(1, 0, -0.6), "run"
    if t < S3 + D3 * 0.28: return V(1.9, 0, -2.6), V(0, 0, 1), "guard"
    if t < S3 + D3 * 0.55:
        # tabak kapip kacar: elips uzerinde
        u = (t - (S3 + D3 * 0.28)) / (D3 * 0.27)
        a = u * 2 * math.pi * 1.3
        return V(0.3 + 2.8 * math.cos(a), 0, 0.2 + 1.8 * math.sin(a)), V(-math.sin(a), 0, math.cos(a)), "run"
    if t < S4 + D4 * 0.3: return V(2.0, 0, 0.8), V(-0.3, 0, 1), "clean"
    if t < S4 + D4 * 0.78:
        k = seg(t, S4 + D4 * 0.3, S4 + D4 * 0.45)
        return ballistic(V(2.0, 0, 0.8), BOXC + V(0.2, 1.0, 0), k, 1.5), V(-0.4, 0, -0.3), "run"
    if t < S5 + 1.7: return BOXC + V(0.2, 1.0, 0), V(0, 0, 1), "inbox"
    k = seg(t, S5 + 1.7, S5 + 2.3)
    return ballistic(BOXC + V(0.2, 1.0, 0), V(2.4, 0, 0.9), k, 1.4), V(-0.5, 0, 1), ("run" if k < 1 else "clean")
def fox_draw(e, t):
    p, d, mode = fox_state(t)
    if mode == "off": return
    if mode == "inbox" and (S4 + D4 * 0.78 > t or t < S5 + 1.7): return
    bob = 0.0
    if mode == "run": bob = 0.18 * abs(math.sin(t * 15))
    if mode == "guard": bob = 0.03 * math.sin(t * 5)
    tint = (1.0, 1.0, 1.0)
    if mode == "clean" or (S4 + D4 * 0.3 <= t): tint = (1.35, 1.2, 1.15)
    e.draw_mesh("fox", T(*p) @ fac_fox(d[0], d[2]) @ T(0, bob, 0), tint=tint, spec=0.1)
    if S3 + D3 * 0.28 < t < S3 + D3 * 0.55:
        plate(e, p + V(0, 1.15 + bob, 0), "#f4f1de", "#cfcab8", 0.9, 0.3, t * 6)
    if mode == "clean" and t >= S3 + D3 * 0.55:
        foam(e, p + V(0, 0.7, 0), 12, 0.7, 1.0 - 0.5 * seg(t, S3 + D3 * 0.55 + 1.0, S4 + D4 * 0.3), seed=8, up=0.6)

# ---------------- kedi ----------------
def cat_state(t):
    """konum, yon, mod, foam"""
    home = V(2.8, 0, 0.0)
    t_grab = S2 + D2 * 0.55; t_sink = t_grab + 0.5; t_out = S3 - 0.2
    if t < t_grab: return home, V(-0.6, 0, 1), "sit", 0.0
    if t < t_sink: return ballistic(home, SINK + V(0, 0.05, 0.2), seg(t, t_grab, t_sink), 1.6), V(0, 0, 1), "fly", 0.0
    if t < t_out: return SINK + V(0, 0.05, 0.2), V(0, 0, 1), "sink", 1.0
    if t < S3 + 0.7:
        return ballistic(SINK + V(0, 0.05, 0.2), V(-0.2, 0, 1.6), seg(t, t_out, S3 + 0.7), 1.8), V(0.4, 0, 1), "fly", 0.9
    if t < S4 + D4 * 0.35: return V(-0.2, 0, 1.6), V(0.6, 0, 1), "sit", 0.7
    if t < S4 + D4 * 0.78:
        k = seg(t, S4 + D4 * 0.35, S4 + D4 * 0.5)
        return ballistic(V(-0.2, 0, 1.6), BOXC + V(-0.2, 1.0, 0), k, 1.5), V(0, 0, 1), "fly", 0.6
    if t < S5 + 1.1: return BOXC + V(-0.2, 1.0, 0), V(0, 0, 1), "inbox", 0.0
    k = seg(t, S5 + 1.1, S5 + 1.8)
    if k < 1.0: return ballistic(BOXC + V(-0.2, 1.0, 0), V(-2.6, 0, 1.4), k, 1.6), V(-1, 0, 0.3), "fly", 0.0
    k2 = seg(t, S5 + 1.8, S5 + 2.8)
    return V(-2.6, 0, 1.4) + (DOORP + V(0.4, 0, 0) - V(-2.6, 0, 1.4)) * ease(k2) ** 1.5, V(-1, 0, 0.2), "run", 0.0
def cat_draw(e, t):
    if not HAVE_CAT: return
    p, d, mode, fm = cat_state(t)
    if mode == "inbox" and t < S5 + 1.1: return
    bob = 0.0
    if mode == "run": bob = 0.12 * abs(math.sin(t * 20))
    if mode == "sink": bob = 0.05 * math.sin(t * 9)
    sc = 0.95
    e.draw_mesh("cat", T(*p) @ fac_cat(d[0], d[2]) @ T(0, bob, 0) @ S(sc), tint=(1.1, 1.1, 1.1))
    if fm > 0.01: foam(e, p + V(0, 0.5, 0), 16, 0.8, fm, seed=11, up=0.9)

# ---------------- kutu (bulasik makinesi) ----------------
def box_k(t): return pop(t, S4 - 0.2, 0.55)
def door_open(t):
    close = ease(seg(t, S4 + D4 * 0.78, S4 + D4 * 0.78 + 0.35))
    op = ease(seg(t, S5 + 0.9, S5 + 1.4))
    if t < S4 + D4 * 0.78: return 1.0
    if t < S5 + 0.9: return 1.0 - close
    return op
def dishwasher(e, t):
    k = box_k(t)
    if k <= 0.02: return
    shake = 0.0
    if S4 + D4 * 0.78 + 0.35 < t < S5 + 0.9: shake = 0.05 * math.sin(t * 38)
    M = T(BOXC[0] + shake, 0, BOXC[2]) @ S(max(0.03, k))
    e.draw("rbox", M @ T(0, 1.0, 0) @ S(2.8, 2.0, 2.2), "#eef2f6", spec=0.5)
    e.draw("rbox", M @ T(0, 2.05, 0) @ S(2.9, 0.12, 2.3), "#b8c4d2", spec=0.5)
    e.draw("rbox", M @ T(0, 1.85, 1.12) @ S(2.6, 0.3, 0.08), "#2f3a44", spec=0.5, cast=False)
    for j, c in enumerate(("#ef476f", "#06d6a0", "#ffd166")):
        e.draw("cyl", M @ T(-0.8 + j * 0.45, 1.86, 1.18) @ Rx(math.pi / 2) @ S(0.22, 0.06, 0.22), c, spec=0.6, cast=False)
    # kapak (on yuzde alt mentese)
    op = door_open(t)
    ang = -1.45 * op
    e.draw("rbox", M @ T(0, 0.05, 1.1) @ Rx(ang) @ T(0, 0.85, 0.04) @ S(2.6, 1.7, 0.1), "#cfd8e3", spec=0.6)
    e.draw("rbox", M @ T(0, 0.05, 1.1) @ Rx(ang) @ T(0, 1.55, 0.12) @ S(1.6, 0.08, 0.1), "#8d99ae", spec=0.6, cast=False)
    # kopuk
    fk = ease(seg(t, S4 + D4 * 0.78 + 0.2, S4 + D4 + 0.5))
    if t >= S5 + 0.9: fk *= 1.0 - ease(seg(t, S5 + 1.4, S5 + D5 * 0.7))
    if fk > 0.01:
        foam(e, V(BOXC[0], 2.1, BOXC[2]), 46, 1.5 + 0.8 * fk, fk, seed=21, up=2.2 + 1.2 * fk)
        for j in range(4):
            ph = (t * 0.8 + j * 0.25) % 1.0
            e.draw("sphere", T(BOXC[0] + (j - 1.5) * 0.7, 2.4 + 2.4 * ph * fk, BOXC[2] + 1.2) @ S(0.18 + 0.08 * j), "#ffffff", 0.6, cast=False)

def box_plates(e, t):
    for k in range(7):
        t0 = S4 + D4 * 0.5 + k * 0.07
        if t0 <= t < t0 + 0.5:
            u = (t - t0) / 0.5
            p = ballistic(V(-1.2 + 0.4 * k, 1.4, 0.8), BOXC + V(0, 1.4, 0), ease(u), 1.2)
            plate(e, p, plate_color(k), "#cfcab8", 0.9, 0.4 * math.sin(u * 6), u * 8)
    # makineden cikan temiz tabaklar tezgaha
    for k in range(7):
        t0 = S5 + 1.0 + k * 0.1
        if t0 <= t < t0 + 0.7:
            u = (t - t0) / 0.7
            p = ballistic(BOXC + V(0, 1.6, 0.6), V(STACK[0] - 0.6 + 0.0, STACK[1] + 0.06 * k, STACK[2] + 0.1), ease(u), 1.8)
            plate(e, p, "#ffffff", "#c9f1ff", 0.9, 0.3 * math.sin(u * 5), u * 8)
        elif t >= t0 + 0.7:
            plate(e, V(STACK[0] - 0.6, STACK[1] + 0.06 * k, STACK[2] + 0.1), "#ffffff", "#c9f1ff", 0.9, 0.0, k)

# ---------------- erkek karakter ----------------
MAN_P = V(2.5, 0, -1.8)
def man_draw(e, t):
    MAN.stand(); MAN.arms_down()
    d = V(-0.55, 0, -1.0)
    if t < S1 + D1 * 0.5:
        MAN.pose_arms(left=(0.5, -0.1, 0.4), right=(-0.5, -0.1, 0.4)) if t > S1 + 1.0 else None
        MAN.look(0.15 * math.sin(t * 1.3), 0.0)
    elif t < S2 + 0.2:
        MAN.pose_arms(right=(-0.4, 0.5, 0.3))
    elif t < S3:
        MAN.pose_arms(left=(0.4, 0.9, 0.2), right=(-0.4, 0.9, 0.2))     # panik
        MAN.look(0.2 * math.sin(t * 8), 0.0)
        d = V(-0.2, 0, -1.0)
    elif t < S4:
        MAN.pose_arms(right=(-0.15, 0.95, 0.3))                         # elini basina
        d = V(-0.9, 0, -0.6)
    elif t < S5:
        MAN.pose_arms(left=(0.3, 0.2, 0.7), right=(-0.3, 0.2, 0.7))    # kutuyu iter
        d = V(-0.9, 0, -0.1)
    else:
        MAN.pose_arms(left=(0.5, 0.05, 0.3), right=(-0.35, 0.95, 0.3))  # basparmak/zafer
        d = V(-0.8, 0, 0.4)
        MAN.look(0.2 * math.sin(t * 3), 0.0)
    MAN.push()
    expr = 0.5 if (S1 <= t <= S1 + D1 or S3 <= t <= S3 + D3 or S5 <= t <= S5 + 2.5) else 0.15
    MAN.draw(T(*MAN_P) @ fac_z(d[0], d[2]), expr=expr, eyes=1.2 if t > S3 else 1.0)

def sparkles(e, t, t0, pos, n=26, dur=1.4, rad=3.0):
    if t < t0 or t > t0 + dur: return
    k = (t - t0) / dur; r = np.random.default_rng(5)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); b = r.uniform(0.3, 1.3)
        p = V(pos[0] + math.cos(a) * rad * k * b, pos[1] + 1.0 + 2.5 * k * r.uniform(0.3, 1.0) - 2.0 * k * k, pos[2] + math.sin(a) * rad * k * b)
        e.draw("sphere", T(*p) @ S(0.24 * (1 - k) + 0.04), ["#ffe066", "#7ff7ff", "#ff7bd5", "#9bf6a2"][i % 4], 1.0, cast=False)

def world(t):
    room(eng, t)
    stack_draw(eng, t); flying_plates(eng, t); box_plates(eng, t)
    dishwasher(eng, t)
    robot_draw(eng, t); fox_draw(eng, t); cat_draw(eng, t)
    man_draw(eng, t)
    # sink kopugu
    if S2 + D2 * 0.55 + 0.4 < t < S3 + 0.5: foam(eng, SINK + V(0, 0.1, 0), 20, 0.7, 1.0, seed=31, up=0.7)
    sparkles(eng, t, S5 + 2.2, V(0.0, 1.5, 0.4))

# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
WPS = [
    K(0.0, (4.6, 3.0, 3.9), (0.4, 1.2, -2.0), 56),
    K(S1 + D1 * 0.25, (2.6, 2.7, 2.6), (0.8, 1.3, -2.8), 56),
    K(S1 + D1 * 0.6, (-1.6, 2.6, 2.0), (-0.6, 1.2, -2.4), 56),
    K(S1 + D1 + 0.3, (-3.6, 2.9, 3.4), (-1.2, 1.2, -2.2), 56),
    K(S2 + D2 * 0.45, (-0.2, 3.0, 2.8), (-1.0, 1.2, -2.8), 56),
    K(S2 + D2 + 0.3, (2.0, 3.3, 3.2), (-0.2, 1.0, -1.0), 58),
    K(S3 + D3 * 0.25, (4.0, 2.8, 3.4), (1.2, 0.9, -0.8), 58),
    K(S3 + D3 * 0.6, (-2.8, 3.2, 3.6), (0.6, 0.9, 0.0), 58),
    K(S4 + 0.3, (-3.8, 3.2, 3.8), (0.0, 1.2, 0.2), 58),
    K(S4 + D4 * 0.7, (3.8, 2.9, 3.8), (0.0, 1.3, 0.4), 58),
    K(S5 + 0.4, (2.0, 3.0, 3.9), (0.0, 1.4, 0.2), 56),
    K(S5 + 2.2, (4.2, 2.8, 3.6), (0.4, 1.4, 0.0), 58),
    K(TOTAL + 0.5, (3.6, 3.2, 4.0), (0.2, 1.3, -0.6), 58),
]
def cam_at(t):
    tt = max(WPS[0][0], min(WPS[-1][0], t))
    eye = path_at([(w[0], w[1]) for w in WPS], tt); tgt = path_at([(w[0], w[2]) for w in WPS], tt)
    fov = float(path_at([(w[0], np.array([w[3]])) for w in WPS], tt)[0])
    eye = eye + V(0.05 * math.sin(t * 1.9), 0.04 * math.sin(t * 2.7 + 1), 0.05 * math.sin(t * 1.3 + 2))
    return eye, tgt, fov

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
    (0.0, "SORUN: BULAŞIK DAĞI", "yıkamaya üşeniyorsun"),
    (S1 + D1 * 0.6, "ÇÖZÜM 1: ROBOT", "ama her şeyi yıkar"),
    (S2, "SORUN: KEDİ DE YIKANDI", "köpük her yerde"),
    (S3, "ÇÖZÜM 2: TİLKİ BEKÇİ", "ama tabak kaçırır"),
    (S4, "ÇÖZÜM 3: HEPSİ KUTUYA", "kapıyı kapat"),
    (S5, "SONUÇ: BULAŞIK MAKİNESİ", "robot içeride, tilki temiz"),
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
        center(d, 392, "YARIN 12:00 · UZUN BÖLÜM 2", fnt(54), (56, 189, 248), stroke=4, sfill=(10, 12, 28))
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
    if S1 + 0.8 < t < S1 + D1 * 0.55: tag(d, e, STACK + V(0, 1.3, 0), "BULAŞIK DAĞI", t, S1 + 0.9, off=(0, -140), col=RED)
    rp = robot_state(t)[0]
    if S1 + D1 * 0.75 < t < S3 - 0.3: tag(d, e, V(rp[0], 3.3, rp[2]), "ROBOT", t, S1 + D1 * 0.75, off=(-120, -120))
    cp = cat_state(t)[0]
    if S2 + D2 * 0.55 < t < S3 + 0.3 and HAVE_CAT: bang(d, e, V(cp[0], 1.8, cp[2]), t, S2 + D2 * 0.6)
    fp = fox_state(t)[0]
    if S3 - 0.1 < t < S4 - 0.3: tag(d, e, V(fp[0], 1.9, fp[2]), "TİLKİ", t, S3, off=(0, -140))
    if S3 + D3 * 0.3 < t < S3 + D3 * 0.65: bang(d, e, V(fp[0], 2.8, fp[2]), t, S3 + D3 * 0.32)
    if S4 + 0.4 < t < S5 + 0.8: tag(d, e, V(BOXC[0], 2.2, BOXC[2] + 1.0), "KUTU", t, S4 + 0.5, off=(-200, -100))
    if S4 + D4 * 0.9 < t < S5 + 0.9: bang(d, e, V(BOXC[0] + 0.6, 4.2, BOXC[2]), t, S4 + D4 * 0.92)
    if S5 + 0.3 < t < S5 + 2.8: tag(d, e, V(BOXC[0], 2.4, BOXC[2] + 1.0), "BULAŞIK MAKİNESİ", t, S5 + 0.4, off=(-250, -120), col=(74, 222, 128), size=44)

# ---------------- render ----------------
def render(t):
    eye, tgt, fov = cam_at(t)
    eng.shadow_begin((0.0, 1.5, 0.0), 9.0); world(t)
    eng.begin(eye, tgt, fov, "#cfe9f5"); world(t)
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
for k in range(FLY_N): put(fx, sfx_clank(0.3), plate_fly_t(k) + 0.55, 0.5)
put(fx, sfx_boing(0.6), S1 + D1 * 0.62 + 1.2, 0.5); put(fx, sfx_splash(0.9), S2 + D2 * 0.55 + 0.5, 0.9)
put(fx, sfx_boing(0.5), S3 - 0.3, 0.5)
for k in range(6): put(fx, sfx_clank(0.25), S3 + D3 * 0.3 + k * 0.4, 0.4)
put(fx, sfx_splash(0.9), S3 + D3 * 0.55, 0.9)
put(fx, sfx_pop(0.3), S4 - 0.1, 0.9)
for k in range(10): put(fx, sfx_pop(0.2), S4 + D4 * 0.5 + k * 0.13, 0.5)
put(fx, sfx_clank(0.4), S4 + D4 * 0.78 + 0.3, 0.9); put(fx, sfx_buzz(S5 + 0.9 - (S4 + D4 * 0.78 + 0.4)), S4 + D4 * 0.78 + 0.4, 0.8)
put(fx, sfx_splash(1.5), S4 + D4 * 0.85, 0.8)
put(fx, sfx_ding(1320, 0.8), S5 + 0.9, 0.7); put(fx, sfx_tada(), S5 + 2.2, 0.6)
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

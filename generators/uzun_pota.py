"""UZUN BOLUM 21 (yatay 1920x1080, ~43 sn, 3B, komedi, zincirleme, OKUL BAHCESI): "Pota cok yuksek, top girmiyor: at, robot, bas asagi pota!"
uzun_kule.py dosyasindan turetilmistir (mk_pota)."""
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
Path("/tmp/uzun21").mkdir(exist_ok=True)
TMP = Path("/tmp/uzun21_tts"); TMP.mkdir(exist_ok=True)
MDL = Path("/tmp/mdl"); MDL.mkdir(exist_ok=True)
W, H, FPS, SR = 1920, 1080, 30, 44100
RW, RH = (960, 540) if PREV else (1920, 1080)
UZUN_NO = 21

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
    ("fahrettin", "Pota çok yüksek ve top içeri girmiyor. Potaya çıkamazsın. O zaman potayı ipe bağlayıp ata çektirirsin.",
     "_Pota çok yüksek_ ve top *içeri girmiyor.* Potaya çıkamazsın. O zaman _potayı_ ipe bağlayıp _ata_ çektirirsin."),
    ("fahrettin", "Ama at çok güçlü. Pota devrilir ve çember çimene düşer.",
     "Ama at *çok güçlü.* Pota *devrilir* ve çember yere düşer."),
    ("fahrettin", "O zaman robotu potayı dikmeye gönderirsin. Ama robot potayı baş aşağı diker.",
     "O zaman _robotu_ potayı dikmeye gönderirsin. Ama robot potayı *baş aşağı diker.*"),
    ("fahrettin", "Şimdi pota baş aşağı, çember yerde ve tahta tepede.",
     "Şimdi pota *baş aşağı,* çember *yerde* ve top hâlâ *elinde.*"),
    ("fahrettin", "Tebrikler! Baş aşağı potayı icat ettin. Top içeri girdi, sayı iki sıfır! Ama rakip yokmuş, sahada tek başınaymışsın. Sen olsan ne icat ederdin? Yorumlara yaz.",
     "Tebrikler! _Baş aşağı potayı_ icat ettin. Top girdi, sayı *iki sıfır!* Ama *rakip yokmuş,* sahada tek başınaymışsın. Sen olsan ne icat ederdin? Yorumlara yaz."),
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
    t_cur += len(a) / SR + (2.0 if i < 4 else 0.0)
S1, S2, S3, S4, S5 = [c["start"] for c in CL]
D1, D2, D3, D4, D5 = [c["dur"] for c in CL]
TOTAL = S5 + D5 + 4.0
NFR = int(TOTAL * FPS)
print("TOTAL", round(TOTAL, 1), [round(c["start"], 1) for c in CL])
# ---------------- motor + modeller ----------------
eng = Engine(RW, RH)
def loadprop(key, path, size):
    parts = glbload.load_parts(str(path)); lo, hi = glbload.bounds(parts); ext = hi - lo
    eng.add_mesh(key, parts, S(size / ext[1]) @ T(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2))
loadprop("horse", HORSE, 2.3)
loadprop("robot", ROBOT, 2.3)
MAN = Man(eng, "man", height=1.9)

# ---------------- olay zamanlari ----------------
PUL = V(0.0, 2.6, 0.0)          # makara
TAP = V(6.6, 0.0, -2.3)         # cesme diregi
TIP = V(5.95, 1.0, -2.3)        # musluk agzi
HZ = 0.2                        # at seridi (z)
BR_HOOK = V(-3.2, 4.1, -1.4)    # dal ucu
BR_HANG = V(-3.2, 3.2, -1.4)    # asili kova merkezi
T_P0 = S1 + D1 * 0.5            # at cekmeye baslar
T_FAST = S2 + 0.3               # at hizlanir
T_LAUNCH = S2 + 1.6             # agac kokten soekulur (at yolu icin ad korundu)
T_LIE = T_LAUNCH + 1.0          # agac yere yatti
T_R0 = S3 + 0.1                 # robot gorunur
T_RA = S3 + D3 * 0.32           # robot agacin yanina gelir, iter
T_UP = T_RA + 1.4               # agac dik
T_OVER = T_UP + 0.9             # ters yone yatti
T_HAT = S5 + D5 * 0.40           # sapka
print("P0 %.1f FAST %.1f UPROOT %.1f LIE %.1f | R0 %.1f RA %.1f UP %.1f OVER %.1f | S4 %.1f | S5 %.1f HAT %.1f TOTAL %.1f" % (T_P0, T_FAST, T_LAUNCH, T_LIE, T_R0, T_RA, T_UP, T_OVER, S4, S5, T_HAT, TOTAL))
assert T_FAST < T_LAUNCH < S3 and T_LIE < S3 + 0.3 and T_OVER < S4 - 0.2 and T_HAT < S5 + D5 - 1.5, "zamanlama"

# ---------------- hareket ----------------
HORSE_P = [(0.0, V(3.0, 0, HZ)), (T_P0, V(3.0, 0, HZ)), (T_FAST, V(5.6, 0, HZ)), (T_LAUNCH, V(8.0, 0, HZ)),
           (T_LAUNCH + 1.4, V(10.4, 0, HZ)), (T_LAUNCH + 2.4, V(11.0, 0, HZ)), (TOTAL + 1, V(11.0, 0, HZ))]
def horse_pos(t): return path_at(HORSE_P, t)
def harness(t):
    p = horse_pos(t); return V(p[0] - 0.9, 1.1, HZ)
_L0 = float(np.linalg.norm(harness(T_P0) - PUL)); LTOT = _L0 + 5.0
def bucket_rope_y(t):
    L = float(np.linalg.norm(harness(t) - PUL)); return min(2.05, PUL[1] - (LTOT - L))
def bucket_state(t):
    """(merkez, donus, mod) mod: rope | fly | hang | head | float | none"""
    if t < T_LAUNCH: return V(0.0, bucket_rope_y(t) - 0.0, 0.0), 0.0, "rope"
    if t < T_LAND:
        k = (t - T_LAUNCH) / (T_LAND - T_LAUNCH)
        return ballistic(V(0, 2.05, 0), BR_HANG, ease(k) * 0.0 + k, 2.2), 9.0 * k, "fly"
    if t < T_ON:
        sw = 0.25 * math.exp(-(t - T_LAND) * 0.9) * math.sin((t - T_LAND) * 5.5)
        return BR_HANG + V(sw, 0, 0.5 * sw), sw * 0.5, "hang"
    rp, rd, rm = robot_state(t)
    return V(rp[0], rp[1] + 2.0, rp[2]), 0.0, "head"

def man_pose(t):
    P0 = V(2.3, 0, 3.5)
    if t < T_W0: return P0, V(-2.3, 0, -3.5), "stand"
    if t < T_W1:
        k = ease(seg(t, T_W0, T_W1)); q = lerp_v(P0, V(6.0, 0, -3.6), k)
        return q, V(3.7, 0, -7.1), "walk"
    return V(6.0, 0, -3.6), V(0.25, 0, 1.0), "tap"
def man_draw(e, t):
    p, d, mode = man_pose(t)
    if mode == "walk":
        MAN.walk(t * 9.0, amp=0.55, bounce=0.04); MAN.pose_arms(left=(0.3, 0.0, 0.5), right=(-0.3, 0.0, 0.5))
    else:
        MAN.stand(); MAN.arms_down()
        if t < T_P0: MAN.pose_arms(left=(0.3, 0.9, 0.3), right=(-0.3, 0.2, 0.2)); MAN.look(0.2 * math.sin(t * 3), 0.0)
        elif t < T_LAUNCH + 0.3: MAN.pose_arms(left=(0.4, 0.5, 0.2), right=(-0.4, 0.5, 0.2)); MAN.look(0.15 * math.sin(t * 6), 0.0)
        elif t < T_FULL: MAN.pose_arms(left=(0.5, 1.2, 0.2), right=(-0.5, 1.2, 0.2)); MAN.look(0.25 * math.sin(t * 5), 0.0)
        elif mode == "stand": MAN.pose_arms(left=(0.5, 1.4, 0.3), right=(-0.5, 1.4, 0.3)); MAN.look(0.25 * math.sin(t * 9), 0.0)
        else: MAN.pose_arms(left=(0.3, 0.4, 0.2), right=(-0.3, 0.9, 0.5)); MAN.look(0.0, 0.0)
    MAN.push()
    expr = 0.5 if (S1 <= t <= S1 + 3 or T_FULL <= t <= T_FULL + 3 or t >= S5) else 0.15
    MAN.draw(T(*p) @ fac_z(d[0], d[2]), expr=expr, eyes=1.2 if t > S3 else 1.0)

def robot_state(t):
    """(konum, yon, mod)"""
    if t < T_R0: return V(-9.5, 0, 3.0), V(1, 0, -0.3), "off"
    P = [(T_R0, V(-9.5, 0, 3.0)), (lerp(T_R0, T_RJ, 0.55), V(-6.2, 0, 1.8)), (T_RJ, V(-3.2, 0, -1.3))]
    if t < T_RJ:
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(1, 0, -0.3)), "walk"
    if t < T_RJ + 0.9:
        k = (t - T_RJ) / 0.9
        return V(-3.2, 1.3 * 4 * k * (1 - k), -1.3), V(0.2, 0, 1.0), "jump"
    BL = [(T_RJ + 0.9, V(-3.2, 0, -1.3)), (T_RJ + 1.9, V(-2.3, 0, 1.2)), (T_RJ + 2.8, V(-3.3, 0, 1.9)), (T_FS - 0.4, V(-1.9, 0, 0.6)), (T_FS, V(-1.75, 0, 0.1))]
    if t < T_FS:
        p = path_at(BL, t); q = path_at(BL, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(1, 0, 0)), "blind"
    if t < T_FALL + 0.1:
        k = (t - T_FS) / (T_FALL + 0.1 - T_FS)
        return ballistic(V(-1.75, 0, 0.1), V(0, -1.96, 0.0), k, 2.1), V(1, 0, 0.1), "fall"
    return V(0, water_level(t) - 2.0, 0.0), V(0.3, 0, 1.0), "well"
def water_level(t): return 0.04 + 0.89 * ease(seg(t, T_RISE0, T_FULL))
def robot_draw(e, t):
    p, d, mode = robot_state(t)
    if mode == "off": return
    bob = wob = 0.0; yaw = 0.0
    if mode == "walk": bob = 0.1 * abs(math.sin(t * 11)); wob = 0.07 * math.sin(t * 11)
    if mode == "blind": bob = 0.08 * abs(math.sin(t * 8)); wob = 0.2 * math.sin(t * 5); yaw = 0.35 * math.sin(t * 3.1)
    if mode == "fall": wob = 0.5 * math.sin(t * 9); yaw = 6.0 * (t - T_FS)
    if mode == "well": wob = 0.1 * math.sin(t * 3); bob = 0.05 * math.sin(t * 4)
    base = fac_z(d[0], d[2])
    e.draw_mesh("robot", T(p[0], p[1] + bob, p[2]) @ Ry(yaw) @ base @ Rz(wob), spec=0.2, tint=(1.6, 1.6, 1.6))

def horse_draw(e, t):
    p = horse_pos(t); sp = float(np.linalg.norm(horse_pos(t + 0.1) - p)) / 0.1
    bob = 0.18 * abs(math.sin(t * 12)) * min(1.0, sp * 0.5) + 0.02 * math.sin(t * 2.0)
    e.draw_mesh("horse", T(p[0], bob, p[2]) @ fac_z(1.0, 0.0), spec=0.1)

def draw_bucket(e, p, ang=0.0, water=False, tilt=0.0):
    M = T(*p) @ Rz(tilt) @ Rx(ang * 0.0) @ Ry(ang)
    e.draw("cyl", M @ S(0.9, 0.8, 0.9), "#b9bec9", spec=0.6)
    e.draw("cyl", M @ T(0, 0.405, 0) @ S(0.98, 0.07, 0.98), "#7b8190", spec=0.4)
    if water: e.draw("cyl", M @ T(0, 0.36, 0) @ S(0.8, 0.03, 0.8), "#4aa8ff", cast=False, emissive=0.4, spec=0.8)
    e.draw("rbox", M @ T(0, 0.62, 0) @ S(0.95, 0.07, 0.07), "#5d6270", cast=False)
    for sx in (-0.47, 0.47): e.draw("rbox", M @ T(sx, 0.5, 0) @ S(0.06, 0.38, 0.06), "#5d6270", cast=False)
def bucket_draw(e, t):
    p, ang, mode = bucket_state(t)
    if mode == "rope":
        if p[1] > -0.3: draw_bucket(e, p, 0.0, water=True)
        top = V(p[0], p[1] + 0.62, p[2])
        line(e, top, V(0.0, PUL[1] - 0.05, 0.0), 0.045, "#a67c3d")
        h = harness(t); line(e, V(0.0, PUL[1] - 0.05, 0.12), h, 0.045, "#a67c3d")
    elif mode == "fly":
        draw_bucket(e, p, ang, water=False, tilt=0.3 * math.sin(ang))
        line(e, p + V(0, 0.6, 0), p + V(0.5, 1.6, 0.2), 0.04, "#a67c3d")
        h = harness(T_LAUNCH); hh = horse_pos(t)
        line(e, V(hh[0] - 0.9, 1.1, HZ), V(hh[0] - 2.6, 0.06, HZ + 0.3), 0.04, "#a67c3d")
    elif mode == "hang":
        draw_bucket(e, p, 0.0, water=False, tilt=ang)
        line(e, p + V(0, 0.62, 0), BR_HOOK, 0.045, "#a67c3d")
        hh = horse_pos(t); line(e, V(hh[0] - 0.9, 1.1, HZ), V(hh[0] - 2.6, 0.06, HZ + 0.3), 0.04, "#a67c3d")
    else:
        draw_bucket(e, p, 0.0, water=False)
        hh = horse_pos(t); line(e, V(hh[0] - 0.9, 1.1, HZ), V(hh[0] - 2.6, 0.06, HZ + 0.3), 0.04, "#a67c3d")
    if mode != "rope" and T_LAND <= t < T_ON and False: pass

def drops(e, t, p0, vel, life, n, seed, rate=1.1, col="#9fdcff", sz=0.1, spread=0.0):
    r = np.random.default_rng(seed)
    for i in range(n):
        ph = (t * rate + i / n + r.uniform(0, 0.05)) % 1.0; tau = ph * life
        sx = r.uniform(-spread, spread); sz_ = r.uniform(-spread, spread)
        v = np.asarray(vel, float) + V(sx, r.uniform(-0.4, 0.4), sz_)
        p = np.asarray(p0, float) + v * tau - V(0, 4.9 * tau * tau, 0)
        if p[1] < 0.04: continue
        e.draw("sphere", T(*p) @ S(sz), col, cast=False, emissive=0.6)
def spray(e, t, t0, pos, n=44, life=1.9):
    if not (t0 <= t <= t0 + life): return
    tau = t - t0; r = np.random.default_rng(23)
    for i in range(n):
        v = V(r.uniform(-3.0, 1.2), r.uniform(1.5, 5.0), r.uniform(-1.8, 1.8))
        p = pos + v * tau - V(0, 4.9 * tau * tau, 0)
        if p[1] < 0.05: continue
        e.draw("sphere", T(*p) @ S(0.12), "#7cc4ff", cast=False, emissive=0.6)
def sparkles(e, t, t0, pos, n=26, dur=1.4, rad=3.0):
    if t < t0 or t > t0 + dur: return
    k = (t - t0) / dur; r = np.random.default_rng(5)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); b = r.uniform(0.3, 1.3)
        p = V(pos[0] + math.cos(a) * rad * k * b, pos[1] + 0.5 + 2.5 * k * r.uniform(0.3, 1.0) - 2.0 * k * k, pos[2] + math.sin(a) * rad * k * b)
        e.draw("sphere", T(*p) @ S(0.24 * (1 - k) + 0.04), ["#ffe066", "#7ff7ff", "#ff7bd5", "#9bf6a2"][i % 4], 1.0, cast=False)

def round_tree(e, x, z, ts):
    e.draw("cyl", T(x, 1.1 * ts, z) @ S(0.6 * ts, 2.2 * ts, 0.6 * ts), "#7a5230")
    e.draw("sphere", T(x, 3.1 * ts, z) @ S(3.2 * ts, 2.8 * ts, 3.2 * ts), "#3f8f3a")
    e.draw("sphere", T(x + 0.3 * ts, 4.2 * ts, z - 0.2 * ts) @ S(2.2 * ts, 2.0 * ts, 2.2 * ts), "#4aa043")

def world_static(e, t):
    e.draw("rbox", T(5, -0.3, 0) @ S(70, 0.6, 46), "#6fb446", mat=1, spec=0.05)
    rr = np.random.default_rng(3)
    for i in range(46):
        x = rr.uniform(-14, 14); z = rr.uniform(-5, 8)
        if abs(x) < 3.6 and abs(z) < 3.6: continue
        e.draw("sphere", T(x, 0.06, z) @ S(0.11, 0.07, 0.11), ["#ffd166", "#ffffff", "#ef476f"][i % 3], cast=False)
    for (mx, mw, mh, c) in ((-8, 16, 5.0, "#7fc25f"), (10, 18, 6.5, "#6fb350"), (28, 14, 4.5, "#7fc25f"), (-24, 12, 5.5, "#6fb350")):
        e.draw("sphere", T(mx, 0, -28) @ S(mw, mh * 2, 8), c, mat=2, cast=False)
    e.draw("sphere", T(-16, 15, -26) @ S(3.4), "#fff3a0", cast=False, emissive=1.0)
    for (cx, cy_, cz) in ((12, 11.5, -16), (-10, 12, -20), (22, 10, -14)):
        for j in range(3):
            e.draw("sphere", T(cx + 1.5 * j, cy_ + 0.2 * (j % 2), cz) @ S(2.6, 1.2, 1.4), "#ffffff", cast=False, emissive=0.55)
    for (tx, tz, ts) in ((-11.0, -5.5, 1.3), (-8.5, -9.0, 1.5), (1.0, -8.0, 1.3), (12.0, -7.0, 1.4), (16.0, 1.5, 1.2), (15.0, 6.0, 1.3), (-14.0, 4.0, 1.4)):
        round_tree(e, tx, tz, ts)
    # ahir
    e.draw("rbox", T(-14, 2.0, -9) @ S(6.0, 4.0, 5.0), "#b8402f", mat=2, spec=0.05)
    e.draw("rbox", T(-14, 4.3, -9) @ S(6.8, 0.7, 5.8), "#6b3a2a")
    e.draw("rbox", T(-14, 1.3, -6.45) @ S(1.8, 2.6, 0.1), "#f3e4c4")
    # cit
    for x in np.arange(-12, 14, 1.3):
        e.draw("rbox", T(x, 0.55, -5.2) @ S(0.14, 1.1, 0.14), "#c89b64", spec=0.05)
    for yy in (0.4, 0.85):
        e.draw("rbox", T(1.0, yy, -5.2) @ S(26.5, 0.1, 0.06), "#d7b07a", cast=False)

def well_draw(e, t):
    if t >= T_FALL:
        lvl = water_level(t)
        e.draw("cyl", T(0, lvl, 0) @ S(1.7, 0.05, 1.7), "#3f9bff", cast=False, emissive=0.35, spec=0.8)
    if t >= T_FULL:
        k = ease(seg(t, T_FULL, T_FULL + 3.4)); r_ = 1.45 + 3.0 * k
        e.draw("cyl", T(0, 0.03, 0) @ S(2 * r_, 0.04, 2 * r_ * 0.96), "#69b7ff", cast=False, emissive=0.3, spec=0.8)
        for a in range(10):
            th = a * 0.628 + 0.2
            drops(e, t, V(1.05 * math.cos(th), 1.0, 1.05 * math.sin(th)), V(1.5 * math.cos(th), 2.0, 1.5 * math.sin(th)), 0.9, 6, 40 + a, rate=1.3, spread=0.25, sz=0.11)
        drops(e, t, V(0, 1.1, 0), V(0, 5.0, 0), 1.2, 16, 99, rate=1.0, spread=0.6, sz=0.12)
def tap_draw(e, t):
    if t < T_TAP: return
    k = ease(seg(t, T_TAP, T_TAP + 2.5))
    e.draw("rbox", T(5.95, 0.3 + 0.28 * k, TAP[2]) @ S(1.3, 0.04, 0.7), "#58b4ff", cast=False, emissive=0.3, spec=0.8)
    drops(e, t, TIP + V(0, -0.05, 0), V(0.0, -0.4, 0.0), 0.5, 12, 77, rate=2.2, sz=0.07)

TS = 0.8
def tree_state(t):
    hx = horse_pos(min(t, T_LAUNCH))[0]
    px = -5.2 + 0.9 * (hx - 3.0)
    if t < T_LAUNCH: th = 0.0
    elif t < T_LIE: th = 1.52 * seg(t, T_LAUNCH, T_LIE) ** 2
    elif t < T_RA: th = 1.52
    elif t < T_UP: th = 1.52 * (1 - ease(seg(t, T_RA, T_UP)))
    elif t < T_OVER: th = -1.52 * seg(t, T_UP, T_OVER) ** 2
    else: th = -1.52
    return px, th
def tree_M(t):
    px, th = tree_state(t)
    return T(px, 0.4 * abs(math.sin(th)), -1.8) @ Rz(-th) @ S(TS, TS, TS)
def tree_pt(t, ly, lx=0.0):
    return (tree_M(t) @ np.array([lx, ly, 0.0, 1.0]))[:3]
def tree_draw(e, t):
    M = tree_M(t)
    e.draw("cyl", M @ T(0, 2.4, 0) @ S(1.0, 4.8, 1.0), "#6b4a2f")
    for (fx, fy, fz, sx, sy, sz) in ((0, 6.1, 0, 5.2, 3.4, 5.2), (-1.8, 5.4, 0.6, 3.6, 2.6, 3.6), (1.5, 5.9, -0.8, 3.2, 2.4, 3.2), (-0.6, 7.0, -0.6, 3.0, 2.2, 2.2 + 0.8)):
        e.draw("sphere", M @ T(fx, fy, fz) @ S(sx, sy, sz), "#3d8b37")
    e.draw("rbox", M @ T(1.0, 4.1, 0.25) @ Ry(0.12) @ S(1.9, 0.2, 0.2), "#6b4a2f")
    if t >= T_LAUNCH:
        for k in range(5):
            a_ = k * 1.256
            e.draw("rbox", M @ T(0.5 * math.cos(a_), -0.15, 0.5 * math.sin(a_)) @ Rz(0.5 * math.cos(a_)) @ S(0.9, 0.3, 0.3), "#8a6a48")
def rope_draw(e, t):
    hh = horse_pos(t); hz = V(hh[0] - 0.9, 1.1, HZ)
    if t < T_LAUNCH:
        top = tree_pt(t, 1.5, 0.5)
        line(e, top, hz, 0.05, "#a67c3d")
    else:
        line(e, hz, V(hh[0] - 2.6, 0.06, HZ + 0.3), 0.04, "#a67c3d")
        line(e, V(hh[0] - 2.6, 0.06, HZ + 0.3), tree_pt(t, 1.5, 0.5) * 0 + V(hh[0] - 4.2, 0.05, HZ + 0.5), 0.04, "#a67c3d")
def hat_draw(e, t):
    p, d, mode = man_pose(t)
    e.draw("cyl", T(p[0], 1.84, p[2]) @ S(0.95, 0.05, 0.95), "#e9c46a", spec=0.1)
    e.draw("cyl", T(p[0], 1.97, p[2]) @ S(0.55, 0.26, 0.55), "#e9c46a", spec=0.1)
    e.draw("cyl", T(p[0], 1.91, p[2]) @ S(0.57, 0.07, 0.57), "#c1121f", spec=0.1)
def dust(e, t, t0, pos, n=18, dur=1.2):
    if not (t0 <= t < t0 + dur): return
    r = np.random.default_rng(31); k = (t - t0) / dur
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); rr = r.uniform(0.3, 1.8) * (0.4 + k)
        e.draw("sphere", T(pos[0] + math.cos(a) * rr, 0.25 + 0.9 * k * r.uniform(0.3, 1.0), pos[2] + math.sin(a) * rr) @ S(0.35 * (1 - 0.5 * k)), "#d9c7a3", alpha=0.7, cast=False)
def world(t):
    world_static(eng, t); tree_draw(eng, t); rope_draw(eng, t)
    horse_draw(eng, t); robot_draw(eng, t); man_draw(eng, t); hat_draw(eng, t)
    dust(eng, t, T_LAUNCH, V(tree_state(T_LAUNCH)[0], 0, -1.8), n=20, dur=1.3)
    dust(eng, t, T_LIE - 0.1, V(tree_state(T_LAUNCH)[0] + 1.5, 0, -1.8), n=16, dur=1.0)
    dust(eng, t, T_OVER - 0.1, V(tree_state(T_LAUNCH)[0] - 2.5, 0, -1.8), n=20, dur=1.2)
    sparkles(eng, t, T_HAT, V(2.3, 2.2, 3.5), n=12, dur=1.0, rad=1.1)

FD = "/usr/share/fonts/truetype/dejavu/"
FB = {}
def fnt(sz):
    if sz not in FB: FB[sz] = ImageFont.truetype(FD + "DejaVuSans-Bold.ttf", sz)
    return FB[sz]
INK = (240, 244, 255); AMBER = (251, 191, 36); TEAL = (45, 226, 210); RED = (255, 77, 77)
def center(d, y, text, f, fill, x0=0, x1=W, stroke=0, sfill=(0, 0, 0)):
    w = d.textlength(text, font=f)
    d.text(((x0 + x1) / 2 - w / 2, y), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=sfill)
# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
WPS = [K(0.0, (6.0, 3.0, 8.6), (1.0, 1.6, 0.0), 54), K(1.0, (6.0, 3.0, 8.6), (1.0, 1.6, 0.0), 54)]
def cam_at(t):
    tt = max(WPS[0][0], min(WPS[-1][0], t))
    eye = path_at([(w[0], w[1]) for w in WPS], tt); tgt = path_at([(w[0], w[2]) for w in WPS], tt)
    fov = float(path_at([(w[0], np.array([w[3]])) for w in WPS], tt)[0])
    eye = eye + V(0.05 * math.sin(t * 1.9), 0.04 * math.sin(t * 2.7 + 1), 0.05 * math.sin(t * 1.3 + 2))
    return eye, tgt, fov

FD = "/usr/share/fonts/truetype/dejavu/"
STAGES = [(0.0, "", "")]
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
        center(d, 392, "YARIN 12:00 · UZUN BÖLÜM 22", fnt(54), (56, 189, 248), stroke=4, sfill=(10, 12, 28))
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
    if k <= 0.2: return
    x, y = proj(e, p)
    if x < -5000: return
    f = fnt(size); tw = d.textlength(text, font=f)
    bx, by = x + off[0], y + off[1]
    bx = max(tw / 2 + 40, min(W - tw / 2 - 40, bx)); by = max(230, min(820, by))
    x = max(30, min(W - 30, x)); y = max(200, min(1000, y))
    d.line((x, y, bx, by), fill=col, width=5)
    d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=col, outline=(255, 255, 255), width=3)
    pw, ph = tw + 40, size + 28; s = max(0.06, min(1.0, k))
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
def water_status(t):
    if t < T_P0: return "KUYUDA SU: 14 m AŞAĞIDA", (110, 190, 255)
    if t < T_LAUNCH: return "KOVADA SU: 12 L", (110, 230, 150)
    if t < T_RISE0: return "KOVADA SU: 0 L", (255, 90, 90)
    if t < T_FULL:
        m = int(round(14 * (1 - ease(seg(t, T_RISE0, T_FULL)))))
        return f"KUYUDA SU: {m} m AŞAĞIDA", (110, 190, 255)
    if t < T_TAP: return "KUYU TAŞIYOR!", (255, 190, 70)
    return "ÇEŞME: SU AKIYOR", (80, 240, 160)
def overlays(d, t, e):
    st, col = water_status(t)
    d.rounded_rectangle((W - 640, 22, W - 30, 92), 20, fill=(20, 24, 44), outline=col, width=4)
    center(d, 34, st, fnt(32), col, x0=W - 640, x1=W - 30, stroke=2)
    if 0.8 < t < T_P0 + 0.5: tag(d, e, V(0.0, 1.1, 0.0), "KUYU", t, 0.9, off=(-190, -150), col=(110, 190, 255), size=46)
    if T_P0 < t < T_LAUNCH: tag(d, e, horse_pos(t) + V(0, 2.5, 0), "AT", t, T_P0 + 0.2, off=(60, -110))
    if T_P0 + 0.8 < t < T_LAUNCH - 0.2:
        bp = bucket_state(t)[0]
        if bp[1] > 0.9: tag(d, e, bp + V(0, 0.2, 0.3), "KOVA", t, T_P0 + 0.8, off=(-170, 20), col=(110, 190, 255), size=42)
    if T_LAND < t < S3 - 0.2:
        bang(d, e, BR_HANG + V(0, 0.9, 0), t, T_LAND, off=(150, -20))
        tag(d, e, BR_HANG + V(0, 0.0, 0.0), "KOVA DALDA", t, T_LAND + 0.2, off=(-230, 140), col=RED, size=46)
    rp, rd, rm = robot_state(t)
    if rm in ("walk", "jump") and T_R0 < t < T_RJ + 0.8: tag(d, e, V(rp[0], 2.9, rp[2]), "ROBOT", t, T_R0 + 0.3, off=(130, -90))
    if T_ON + 0.3 < t < T_FALL - 0.2:
        bang(d, e, V(rp[0], 3.4, rp[2]), t, T_ON + 0.3, off=(90, -20))
        tag(d, e, V(rp[0], 2.0, rp[2]), "GÖRMÜYOR", t, T_ON + 0.5, off=(-210, 120), col=RED, size=46)
    if T_FULL - 0.4 < t < T_W0 + 0.5:
        bang(d, e, V(0, 2.8, 0), t, T_FULL - 0.4, off=(130, -20))
        tag(d, e, V(1.0, 0.9, 0.0), "TAŞIYOR!", t, T_FULL - 0.2, off=(210, 150), col=RED, size=46)
    if T_W0 - 1.2 < t < T_TAP + 3.0: tag(d, e, TAP + V(-0.4, 1.9, 0), "ÇEŞME", t, T_W0 - 1.0, off=(150, -160), col=(80, 240, 160), size=50)

# ===== Uzun 14 ozel: gunes, golge, agac =====
def man_pose(t): return V(2.3, 0, 3.5), V(-2.3, 0, -3.5), "stand"
def man_draw(e, t):
    p, d, mode = man_pose(t)
    MAN.stand(); MAN.arms_down()
    if t < T_LAUNCH: MAN.pose_arms(left=(0.4, 0.5, 0.2), right=(-0.4, 0.5, 0.2)); MAN.look(0.15 * math.sin(t * 4), 0.0)
    elif t < S4: MAN.pose_arms(left=(0.3, 0.9, 0.3), right=(-0.3, 0.3, 0.2)); MAN.look(0.2 * math.sin(t * 5), 0.0)
    elif t < T_HAT: MAN.pose_arms(left=(0.6, 1.3, 0.3), right=(-0.4, 1.0, 0.3)); MAN.look(0.25 * math.sin(t * 9), 0.0)
    else: MAN.pose_arms(left=(0.5, 1.5, 0.3), right=(-0.4, 1.7, 0.3)); MAN.look(0.0, 0.0)
    MAN.push()
    expr = 0.5 if (t >= T_HAT) else (-0.5 if S4 <= t else 0.15)
    MAN.draw(T(*p) @ fac_z(d[0], d[2]), expr=expr, eyes=1.2 if t > S3 else 1.0)
RPOS = V(-1.3, 0, 0.9)
def robot_state(t):
    if t < T_R0: return V(-9.5, 0, 3.0), V(1, 0, -0.3), "off"
    if t < T_RA:
        P = [(T_R0, V(-9.5, 0, 3.0)), (lerp(T_R0, T_RA, 0.6), V(-5.0, 0, 2.2)), (T_RA, RPOS)]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(1, 0, -0.3)), "walk"
    return RPOS, V(0.1, 0, -1.0), ("push" if t < T_OVER + 0.5 else "stand")
def robot_draw(e, t):
    p, d, mode = robot_state(t)
    if mode == "off": return
    bob = wob = 0.0; lean = 0.0
    if mode == "walk": bob = 0.1 * abs(math.sin(t * 11)); wob = 0.07 * math.sin(t * 11)
    if mode == "push": lean = 0.35 + 0.1 * math.sin(t * 9); bob = 0.05 * abs(math.sin(t * 9))
    if mode == "stand": wob = 0.1 * math.sin(t * 3)
    base = fac_z(d[0], d[2])
    e.draw_mesh("robot", T(p[0], p[1] + bob, p[2]) @ base @ Rx(lean) @ Rz(wob), spec=0.2, tint=(1.6, 1.6, 1.6))
WPS = [
    K(0.0, (6.0, 3.0, 8.6), (1.0, 1.6, 0.0), 54),
    K(T_P0 - 0.6, (4.5, 2.8, 7.0), (-1.0, 1.8, -0.5), 54),
    K(T_P0 + 1.0, (2.0, 2.6, 4.5), (-3.2, 2.2, -1.5), 52),
    K(T_FAST, (3.5, 3.2, 5.8), (-1.5, 2.0, -1.0), 52),
    K(T_LAUNCH - 0.3, (2.5, 3.0, 4.5), (-1.0, 2.5, -1.5), 50),
    K(T_LIE + 0.5, (-3.6, 3.4, 3.0), (1.2, 0.9, -1.8), 54),
    K(S3 - 0.2, (-4.2, 3.0, 3.6), (0.8, 0.9, -1.6), 54),
    K(T_R0 + 1.4, (-4.0, 2.4, 6.5), (-3.0, 1.2, 1.0), 54),
    K(T_RA, (-4.8, 2.2, 3.2), (-1.2, 1.6, -0.8), 52),
    K(T_UP, (0.8, 3.0, 5.2), (-1.5, 3.0, -1.5), 52),
    K(T_OVER + 0.6, (3.0, 3.4, 4.8), (-3.5, 1.0, -1.5), 52),
    K(S4 + 0.3, (1.6, 2.4, 0.0), (2.3, 1.9, 3.5), 48),
    K(S5 + 0.2, (0.8, 2.7, -0.2), (2.3, 1.9, 3.5), 50),
    K(T_HAT, (1.4, 2.3, 0.9), (2.3, 1.95, 3.5), 40),
    K(TOTAL + 0.5, (1.7, 2.2, 1.6), (2.3, 1.95, 3.5), 34),
]
WPS.sort(key=lambda w: w[0])
STAGES = [
    (0.0, "SORUN: GÖLGE ÇOK UZAKTA", "güneş yakıyor, ağaç uzakta"),
    (T_P0, "ÇÖZÜM 1: AT", "ağacı ipten çektirelim"),
    (S2, "SORUN: AĞAÇ DEVRİLDİ", "at çok hızlı çekti, kökünden söküldü"),
    (S3, "ÇÖZÜM 2: ROBOT", "ağacı diksin"),
    (T_UP, "SORUN: TERS YÖNE DEVRİLDİ", "robot çok sert itti"),
    (S4, "SORUN: GÖLGE YERDE", "güneş daha da yakıyor"),
    (S5, "SONUÇ: ŞAPKA BAŞINDAYMIŞ", "hiç çıkarmamışsın"),
]
def heat(t):
    if t < T_HAT: return 31 + int(round(16 * ease(seg(t, 0.0, S4 + 3.0))))
    return 38
def overlays(d, t, e):
    if t < T_HAT: st, col = f"SICAKLIK: {heat(t)} °C", ((255, 190, 70) if heat(t) < 42 else (255, 90, 90))
    else: st, col = "ŞAPKA: GÖLGE VAR", (80, 240, 160)
    d.rounded_rectangle((W - 640, 22, W - 30, 92), 20, fill=(20, 24, 44), outline=col, width=4)
    center(d, 34, st, fnt(32), col, x0=W - 640, x1=W - 30, stroke=2)
    if 0.8 < t < T_P0 + 0.5: tag(d, e, tree_pt(t, 3.0), "AĞAÇ", t, 0.9, off=(-190, -90), col=(80, 240, 160), size=46)
    if T_P0 < t < T_LAUNCH: tag(d, e, horse_pos(t) + V(0, 2.5, 0), "AT", t, T_P0 + 0.2, off=(60, -110))
    if T_LAUNCH < t < S3 - 0.1:
        bang(d, e, tree_pt(t, 3.0), t, T_LAUNCH + 0.1, off=(150, -20))
        tag(d, e, tree_pt(t, 1.2, 0.5), "KÖKÜNDEN SÖKÜLDÜ", t, T_LAUNCH + 0.3, off=(-200, 150), col=RED, size=42)
    rp, rd, rm = robot_state(t)
    if rm in ("walk", "push") and T_R0 < t < T_UP: tag(d, e, V(rp[0], 3.1, rp[2]), "ROBOT", t, T_R0 + 0.3, off=(130, -90))
    if T_OVER - 0.2 < t < S4 + 1.5:
        bang(d, e, tree_pt(t, 3.5), t, T_OVER - 0.2, off=(130, -40))
        tag(d, e, tree_pt(t, 2.5), "TERS YÖNE", t, T_OVER, off=(-190, 150), col=RED, size=46)
    if S4 + 0.4 < t < S4 + D4 + 0.8:
        tag(d, e, V(2.3, 0.05, 2.0), "GÖLGE: YERDE", t, S4 + 0.5, off=(-210, -140), col=RED, size=42)
    if T_HAT < t < T_HAT + 2.6:
        bang(d, e, V(2.3, 2.5, 3.5), t, T_HAT, off=(150, -10))
        tag(d, e, V(2.3, 2.15, 3.5), "ŞAPKA BAŞINDA!", t, T_HAT + 0.2, off=(-240, 90), col=(80, 240, 160), size=48)


# ===== Uzun 15 ozel: ahir, kapi =====
DX, DZ = -4.0, 0.2          # kapinin mentese (alt kenar) noktasi, kapi z merkezi
DW, DH = 2.6, 3.4           # kapi genisligi (z), yuksekligi (y)
SIGN = 0
def door_state(t):
    """th: devrilme (rad, +x yonune), phi: kendi duzleminde donus, sw: dikey mentese ustunde acilma"""
    th = 0.0; phi = 0.0; sw = 0.0
    if t < T_LAUNCH: th = 0.05 * ease(seg(t, T_P0, T_LAUNCH)) * (1 + math.sin(t * 17))
    elif t < T_LIE: th = 1.5 * seg(t, T_LAUNCH, T_LIE) ** 2
    elif t < T_RA: th = 1.5
    elif t < T_UP: th = 1.5 * (1 - ease(seg(t, T_RA, T_UP)))
    else: th = 0.0
    if t >= T_UP: phi = math.pi * ease(seg(t, T_UP, T_OVER))
    if t >= T_HAT: sw = -1.3 * ease(seg(t, T_HAT, T_HAT + 1.0))
    return th, phi, sw
def door_M(t):
    th, phi, sw = door_state(t)
    return (T(DX + 0.0, 0.12 * math.sin(th), DZ) @ Rz(-th) @ T(0, 0, -DW / 2) @ Ry(sw) @ T(0, 0, DW / 2) @ T(0.0, DH / 2, 0) @ Rx(phi))
def door_pt(t, lx=0.0, ly=0.0, lz=0.0):
    return (door_M(t) @ np.array([lx, ly, lz, 1.0]))[:3]
def barn_draw(e, t):
    # on duvar (kapi acikligi z in [-1.1, 1.5], y<3.4)
    e.draw("rbox", T(DX - 0.05, 2.2, -2.2) @ S(0.3, 4.4, 2.2), "#b8402f", mat=2, spec=0.05)
    e.draw("rbox", T(DX - 0.05, 2.2, 2.4) @ S(0.3, 4.4, 1.8), "#b8402f", mat=2, spec=0.05)
    e.draw("rbox", T(DX - 0.05, 3.95, DZ) @ S(0.3, 1.1, DW + 0.1), "#b8402f", mat=2, spec=0.05)
    e.draw("rbox", T(DX - 0.05, 5.0, 0.0) @ S(0.3, 1.5, 6.9), "#b8402f", mat=2, spec=0.05)
    e.draw("rbox", T(DX + 0.05, 5.0, 0.0) @ S(0.1, 0.8, 1.2), "#1b1410", cast=False)      # samanlik penceresi
    for zz in (-3.3, 3.3):
        e.draw("rbox", T(-6.65, 2.2, zz) @ S(5.3, 4.4, 0.3), "#a63a2b", mat=2, spec=0.05)
    e.draw("rbox", T(-9.1, 2.6, 0.0) @ S(0.3, 5.2, 6.9), "#6e2a20", mat=2)
    e.draw("rbox", T(-6.6, 5.1, -1.7) @ Rx(-0.5) @ S(5.8, 0.26, 4.0), "#5c3426")
    e.draw("rbox", T(-6.6, 5.1, 1.7) @ Rx(0.5) @ S(5.8, 0.26, 4.0), "#5c3426")
    # pervaz (beyaz)
    for (c_, s_) in (((DX + 0.02, 1.7, DZ - DW / 2 - 0.08), (0.34, 3.5, 0.16)), ((DX + 0.02, 1.7, DZ + DW / 2 + 0.08), (0.34, 3.5, 0.16)), ((DX + 0.02, 3.45, DZ), (0.34, 0.16, DW + 0.4))):
        e.draw("rbox", T(*c_) @ S(*s_), "#f3e4c4", cast=False)
    # ic: saman ve yem
    e.draw("box", T(-6.6, 0.02, 0.0) @ S(5.2, 0.04, 6.4), "#6a4b2e", cast=False)
    for (bx_, by_, bz_) in ((-5.6, 0.45, -1.9), (-5.6, 0.45, -0.7), (-5.6, 1.35, -1.3), (-7.2, 0.45, 1.6), (-7.9, 0.45, -1.6)):
        e.draw("rbox", T(bx_, by_, bz_) @ S(1.5, 0.9, 1.0), "#e8c75a", spec=0.05)
    e.draw("rbox", T(-4.9, 0.55, 1.0) @ S(0.95, 1.1, 0.8), "#d9c9a3", spec=0.05)
    e.draw("rbox", T(-4.9, 1.0, 1.0) @ S(0.55, 0.12, 0.5), "#7a5230", cast=False)
def door_draw(e, t):
    M = door_M(t)
    e.draw("rbox", M @ S(0.16, DH, DW), "#c0462f", mat=2, spec=0.1)
    for k in range(5):
        e.draw("rbox", M @ T(0.09, 0.0, -DW / 2 + 0.22 + k * (DW - 0.44) / 4) @ S(0.03, DH - 0.2, 0.05), "#8e2f20", cast=False)
    for sgn in (-1, 1):
        e.draw("rbox", M @ T(0.1, 0.0, 0.0) @ Rx(sgn * 0.82) @ S(0.05, 0.16, 3.9), "#f3e4c4", cast=False)
    e.draw("rbox", M @ T(0.1, 0.62, 0.0) @ S(0.03, 0.42, 1.0), "#fff7e6", cast=False)       # yazi levhasi
    e.draw("rbox", M @ T(0.12, 0.62, 0.0) @ S(0.02, 0.1, 0.7), "#3a2a20", cast=False)
    e.draw("sphere", M @ T(0.2, -0.3, 0.9) @ S(0.24, 0.24, 0.24), "#ffd166", spec=0.8)       # kol (kapi duz iken sag altta)
    e.draw("rbox", M @ T(0.14, -0.3, 0.9) @ S(0.08, 0.5, 0.08), "#7b6a4a", cast=False)
def rope_draw(e, t):
    hh = horse_pos(t); hz = V(hh[0] - 0.9, 1.1, HZ)
    if t < T_LAUNCH:
        line(e, door_pt(t, 0.2, -0.3, 0.9), hz, 0.05, "#a67c3d")
    else:
        line(e, hz, V(hh[0] - 2.6, 0.06, HZ + 0.3), 0.04, "#a67c3d")
        line(e, V(hh[0] - 2.6, 0.06, HZ + 0.3), V(hh[0] - 4.2, 0.05, HZ + 0.5), 0.04, "#a67c3d")
def world(t):
    world_static(eng, t); barn_draw(eng, t); door_draw(eng, t); rope_draw(eng, t)
    horse_draw(eng, t); robot_draw(eng, t); man_draw(eng, t)
    dust(eng, t, T_LAUNCH, V(DX + 0.6, 0, DZ), n=20, dur=1.3)
    dust(eng, t, T_LIE - 0.1, V(DX + 2.5, 0, DZ), n=16, dur=1.0)
    dust(eng, t, T_UP - 0.1, V(DX + 0.6, 0, DZ), n=14, dur=1.0)
    sparkles(eng, t, T_HAT, V(DX + 0.5, 2.0, DZ), n=14, dur=1.2, rad=1.4)
RPOS = V(-2.2, 0, 2.5)
def robot_state(t):
    if t < T_R0: return V(6.5, 0, 3.8), V(-1, 0, 0.0), "off"
    if t < T_RA:
        P = [(T_R0, V(6.5, 0, 3.8)), (lerp(T_R0, T_RA, 0.6), V(1.5, 0, 3.2)), (T_RA, RPOS)]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(1, 0, -0.3)), "walk"
    return RPOS, V(-0.15, 0, -1.0), ("push" if t < T_OVER + 0.5 else "stand")
WPS = [
    K(0.0, (5.5, 3.2, 8.2), (-1.5, 1.8, 0.0), 54),
    K(T_P0 - 0.6, (3.5, 2.8, 5.6), (-2.2, 1.8, 0.2), 54),
    K(T_P0 + 1.0, (0.8, 2.4, 3.9), (-3.6, 1.8, 0.2), 52),
    K(T_FAST, (2.0, 3.0, 5.0), (-1.5, 1.6, 0.2), 52),
    K(T_LAUNCH - 0.3, (-0.4, 3.0, 4.2), (-3.4, 1.6, 0.2), 50),
    K(T_LIE + 0.5, (-1.0, 3.8, 4.2), (-2.4, 0.4, 0.4), 54),
    K(S3 - 0.2, (-2.0, 3.4, 4.6), (-2.3, 0.4, 0.4), 54),
    K(T_R0 + 1.4, (3.5, 2.4, -2.5), (0.0, 1.0, 2.5), 54),
    K(T_RA, (-0.5, 2.6, -3.4), (-2.8, 1.3, 0.8), 52),
    K(T_UP, (0.6, 3.2, -3.0), (-3.6, 2.0, 0.4), 52),
    K(T_OVER + 0.6, (-0.4, 3.0, -3.2), (-3.8, 2.3, 0.3), 52),
    K(S4 + 0.3, (-1.2, 2.4, -3.4), (-3.9, 2.4, 0.3), 48),
    K(S5 + 0.2, (0.0, 2.6, -3.0), (-4.0, 1.9, 0.3), 50),
    K(T_HAT, (-1.4, 2.2, -2.6), (-4.0, 1.8, 0.3), 44),
    K(TOTAL + 0.5, (-2.2, 2.3, -2.4), (-4.3, 1.7, 0.3), 40),
]
WPS.sort(key=lambda w: w[0])
STAGES = [
    (0.0, "SORUN: KAPI KİLİTLİ", "yem ahırın içinde"),
    (T_P0, "ÇÖZÜM 1: AT", "kapıyı ipten çektirelim"),
    (S2, "SORUN: KAPI DEVRİLDİ", "at çok güçlü, menteşeden çıktı"),
    (S3, "ÇÖZÜM 2: ROBOT", "kapıyı yerine taksın"),
    (T_UP, "SORUN: KAPI TERS TAKILDI", "kolu tavanda"),
    (S4, "SORUN: KAPI TERS", "yem hâlâ içeride"),
    (S5, "SONUÇ: KAPIDA İTİN YAZIYORMUŞ", "hiç itmemişsin"),
]
def overlays(d, t, e):
    if t < T_LAUNCH: st, col = "KAPI: KİLİTLİ", (255, 190, 70)
    elif t < T_RA: st, col = "KAPI: YERDE", (255, 90, 90)
    elif t < T_OVER: st, col = "KAPI: TAKILIYOR", (255, 190, 70)
    elif t < T_HAT: st, col = "KAPI: TERS TAKILDI", (255, 90, 90)
    else: st, col = "KAPI: İTİNCE AÇILDI", (80, 240, 160)
    d.rounded_rectangle((W - 640, 22, W - 30, 92), 20, fill=(20, 24, 44), outline=col, width=4)
    center(d, 34, st, fnt(32), col, x0=W - 640, x1=W - 30, stroke=2)
    if 0.8 < t < T_P0 + 0.5: tag(d, e, door_pt(t, 0.2, 0.3, 0.0), "KAPI", t, 0.9, off=(-190, -90), col=(80, 240, 160), size=46)
    if 1.6 < t < T_P0 + 0.5: tag(d, e, V(-5.4, 0.9, -0.6), "YEM", t, 1.7, off=(-60, -170), col=(255, 210, 90), size=44)
    if T_P0 < t < T_LAUNCH: tag(d, e, horse_pos(t) + V(0, 2.5, 0), "AT", t, T_P0 + 0.2, off=(60, -110))
    if T_LAUNCH < t < S3 - 0.1:
        bang(d, e, door_pt(t, 0.0, 0.5, 0.0) + V(0, 1.2, 0), t, T_LAUNCH + 0.1, off=(150, -20))
        tag(d, e, door_pt(t, 0.2, -1.0, 0.9), "MENTEŞEDEN ÇIKTI", t, T_LAUNCH + 0.3, off=(-60, 160), col=RED, size=42)
    rp, rd, rm = robot_state(t)
    if rm in ("walk", "push") and T_R0 < t < T_UP: tag(d, e, V(rp[0], 3.1, rp[2]), "ROBOT", t, T_R0 + 0.3, off=(130, -90))
    if T_OVER - 0.2 < t < S4 + 1.5:
        bang(d, e, door_pt(t, 0.2, 1.8, -0.4), t, T_OVER - 0.2, off=(130, -40))
        tag(d, e, door_pt(t, 0.2, 0.9, 0.0), "TERS TAKILDI", t, T_OVER, off=(240, 150), col=RED, size=46)
    if S4 + 0.4 < t < S4 + D4 + 0.8:
        tag(d, e, door_pt(t, 0.3, 0.3, -0.9), "KOL TAVANDA", t, S4 + 0.5, off=(260, -40), col=RED, size=44)
    if T_HAT < t < T_HAT + 2.8:
        bang(d, e, V(-3.9, 3.9, 0.2), t, T_HAT, off=(150, -10))
        tag(d, e, V(DX + 0.3, 1.9, 0.0), "KAPIDA YAZIYOR: İTİN", t, T_HAT + 0.2, off=(300, -60), col=(80, 240, 160), size=48)

# ===== Uzun 16 ozel: merdiven (kapi artik sabit; sonda itilince acilir) =====
LX, LZ, LH, LW = DX + 0.32, -1.55, 4.4, 1.0
def door_state(t):
    sw = -1.3 * ease(seg(t, T_HAT, T_HAT + 1.0)) if t >= T_HAT else 0.0
    return 0.0, 0.0, sw
def lad_state(t):
    th = -0.06; phi = 0.0
    if t < T_LAUNCH: th = -0.06 + 0.05 * ease(seg(t, T_P0, T_LAUNCH)) * (1 + math.sin(t * 17))
    elif t < T_LIE: th = -0.06 + 1.56 * seg(t, T_LAUNCH, T_LIE) ** 2
    elif t < T_RA: th = 1.5
    elif t < T_UP: th = 1.5 - 1.56 * ease(seg(t, T_RA, T_UP))
    else: th = -0.06
    if t >= T_UP: phi = math.pi * ease(seg(t, T_UP, T_OVER))
    return th, phi
def lad_M(t):
    th, phi = lad_state(t)
    return T(LX, 0.1 * math.sin(max(0.0, th)), LZ) @ Rz(-th) @ T(0, LH / 2, 0) @ Rx(phi)
def lad_pt(t, ly=0.0, lz=0.0, lx=0.0):
    return (lad_M(t) @ np.array([lx, ly, lz, 1.0]))[:3]
def lad_draw(e, t):
    M = lad_M(t)
    for sz in (-1, 1):
        e.draw("rbox", M @ T(0, 0, sz * LW / 2) @ S(0.12, LH, 0.1), "#c9a56a", spec=0.1)
    for k in range(9):
        e.draw("rbox", M @ T(0.0, -LH / 2 + 0.45 + k * (LH - 0.9) / 8, 0) @ S(0.1, 0.09, LW), "#a67c3d", spec=0.1)
    e.draw("rbox", M @ T(0.0, LH / 2 - 0.14, 0) @ S(0.16, 0.34, LW + 0.16), "#d62828", spec=0.2)
def rope_draw(e, t):
    hh = horse_pos(t); hz = V(hh[0] - 0.9, 1.1, HZ)
    if t < T_LAUNCH:
        line(e, lad_pt(t, LH / 2 - 0.4, 0.0, 0.1), hz, 0.05, "#a67c3d")
    else:
        line(e, hz, V(hh[0] - 2.6, 0.06, HZ + 0.3), 0.04, "#a67c3d")
        line(e, V(hh[0] - 2.6, 0.06, HZ + 0.3), V(hh[0] - 4.2, 0.05, HZ + 0.5), 0.04, "#a67c3d")
MANP = V(-2.7, 0, 1.9)
def man_pose(t):
    k = ease(seg(t, T_HAT - 0.9, T_HAT - 0.1))
    return lerp_v(MANP, V(-2.9, 0, 0.3), k), V(-1.0, 0, -0.35 * (1 - k)), "stand"
def man_draw(e, t):
    p, d, mode = man_pose(t)
    MAN.stand(); MAN.arms_down()
    if t < S4: MAN.pose_arms(left=(0.4, 0.5, 0.2), right=(-0.4, 0.5, 0.2)); MAN.look(0.15 * math.sin(t * 4), 0.0)
    elif t < T_HAT: MAN.pose_arms(left=(0.6, 1.3, 0.3), right=(-0.4, 1.0, 0.3)); MAN.look(0.25 * math.sin(t * 5), 0.0)
    else: MAN.pose_arms(left=(0.5, 1.6, 0.3), right=(-0.5, 1.6, 0.3)); MAN.look(0.0, 0.0)
    MAN.push()
    MAN.draw(T(*p) @ fac_z(d[0], d[2]), expr=(0.5 if t >= T_HAT else (-0.5 if t >= S4 else 0.15)), eyes=1.2 if t > S3 else 1.0)
RPOS = V(-1.0, 0, -0.6)
def robot_state(t):
    if t < T_R0: return V(5.5, 0, 2.5), V(-1, 0, 0.0), "off"
    if t < T_RA:
        P = [(T_R0, V(5.5, 0, 2.5)), (lerp(T_R0, T_RA, 0.6), V(2.0, 0, 0.8)), (T_RA, RPOS)]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(0, 0, -1)), "walk"
    return RPOS, V(-0.1, 0, -1.0), ("push" if t < T_OVER + 0.5 else "stand")
def world(t):
    world_static(eng, t); barn_draw(eng, t); door_draw(eng, t); lad_draw(eng, t); rope_draw(eng, t)
    horse_draw(eng, t); robot_draw(eng, t); man_draw(eng, t)
    dust(eng, t, T_LAUNCH + 0.5, V(LX + 2.5, 0, LZ), n=20, dur=1.3)
    dust(eng, t, T_LIE - 0.1, V(LX + 4.0, 0, LZ), n=16, dur=1.0)
    dust(eng, t, T_UP - 0.1, V(LX + 0.6, 0, LZ), n=14, dur=1.0)
    sparkles(eng, t, T_HAT, V(DX + 0.5, 2.0, DZ), n=14, dur=1.2, rad=1.4)
WPS = [
    K(0.0, (5.5, 3.2, 8.2), (-1.5, 1.8, 0.0), 54),
    K(T_P0 - 0.6, (3.0, 2.6, 5.0), (-2.2, 2.0, -0.6), 54),
    K(T_P0 + 1.0, (0.6, 2.4, 3.0), (-3.6, 2.2, -1.4), 52),
    K(T_FAST, (1.6, 3.0, 4.0), (-1.5, 1.8, -1.0), 52),
    K(T_LAUNCH - 0.3, (-0.2, 3.0, 2.6), (-2.6, 2.0, -1.4), 50),
    K(T_LIE + 0.5, (-1.0, 3.8, 3.4), (-1.4, 0.4, -1.4), 54),
    K(S3 - 0.2, (-0.6, 3.4, 3.2), (-1.2, 0.4, -1.4), 54),
    K(T_R0 + 1.4, (3.5, 2.6, 3.5), (0.0, 1.0, -0.4), 54),
    K(T_RA, (-0.2, 2.6, 2.2), (-2.0, 1.2, -1.2), 52),
    K(T_UP, (0.6, 3.2, 2.8), (-3.4, 2.2, -1.5), 52),
    K(T_OVER + 0.6, (-0.4, 3.0, 2.6), (-3.6, 2.4, -1.5), 52),
    K(S4 + 0.3, (0.2, 2.6, 3.2), (-3.7, 2.4, -1.4), 50),
    K(S5 + 0.2, (0.0, 2.4, 3.6), (-3.8, 1.7, 0.2), 50),
    K(T_HAT - 0.3, (-0.6, 2.2, 3.2), (-3.9, 1.7, 0.4), 44),
    K(TOTAL + 0.5, (-1.0, 2.2, 3.0), (-4.2, 1.7, 0.4), 38),
]
WPS.sort(key=lambda w: w[0])
STAGES = [
    (0.0, "SORUN: YEM İÇERİDE", "kapı kilitli sanıyorsun"),
    (T_P0, "ÇÖZÜM 1: AT", "merdiveni ipten sabitlet"),
    (S2, "SORUN: MERDİVEN DEVRİLDİ", "at çok güçlü çekti"),
    (S3, "ÇÖZÜM 2: ROBOT", "merdiveni diksin"),
    (T_UP, "SORUN: BAŞ AŞAĞI DİKTİ", "basamaklar ters kaldı"),
    (S4, "SORUN: MERDİVEN TERS", "yem hâlâ içeride"),
    (S5, "SONUÇ: KAPI İTİNCE AÇILIYORMUŞ", "hiç itmemişsin"),
]
def overlays(d, t, e):
    if t < T_LAUNCH: st, col = "MERDİVEN: SABİT", (255, 190, 70)
    elif t < T_RA: st, col = "MERDİVEN: YERDE", (255, 90, 90)
    elif t < T_OVER: st, col = "MERDİVEN: DİKİLİYOR", (255, 190, 70)
    elif t < T_HAT: st, col = "MERDİVEN: BAŞ AŞAĞI", (255, 90, 90)
    else: st, col = "KAPI: İTİNCE AÇILDI", (80, 240, 160)
    d.rounded_rectangle((W - 640, 22, W - 30, 92), 20, fill=(20, 24, 44), outline=col, width=4)
    center(d, 34, st, fnt(32), col, x0=W - 640, x1=W - 30, stroke=2)
    if 0.8 < t < T_P0 + 0.5: tag(d, e, lad_pt(t, 1.2), "MERDİVEN", t, 0.9, off=(210, -80), col=(80, 240, 160), size=46)
    if 1.6 < t < T_P0 + 0.5: tag(d, e, V(-5.4, 0.9, -0.6), "YEM", t, 1.7, off=(-60, -170), col=(255, 210, 90), size=44)
    if T_P0 < t < T_LAUNCH: tag(d, e, horse_pos(t) + V(0, 2.5, 0), "AT", t, T_P0 + 0.2, off=(60, -110))
    if T_LAUNCH < t < S3 - 0.1:
        bang(d, e, lad_pt(t, 0.0) + V(0, 1.2, 0), t, T_LAUNCH + 0.1, off=(150, -20))
        tag(d, e, lad_pt(t, -1.0), "GERİ DEVRİLDİ", t, T_LAUNCH + 0.3, off=(-60, 160), col=RED, size=42)
    rp, rd, rm = robot_state(t)
    if rm in ("walk", "push") and T_R0 < t < T_UP: tag(d, e, V(rp[0], 3.1, rp[2]), "ROBOT", t, T_R0 + 0.3, off=(130, -90))
    if T_OVER - 0.2 < t < S4 + 1.5:
        bang(d, e, lad_pt(t, 1.6), t, T_OVER - 0.2, off=(130, -40))
        tag(d, e, lad_pt(t, 0.4), "BAŞ AŞAĞI", t, T_OVER, off=(240, 150), col=RED, size=46)
    if S4 + 0.4 < t < S4 + D4 + 0.8:
        tag(d, e, lad_pt(t, 1.8, 0.0), "KIRMIZI UÇ ALTTA", t, S4 + 0.5, off=(260, -40), col=RED, size=44)
    if T_HAT < t < T_HAT + 2.8:
        bang(d, e, V(-3.9, 3.9, 0.2), t, T_HAT, off=(150, -10))
        tag(d, e, V(DX + 0.3, 1.9, 0.0), "KAPIDA YAZIYOR: İTİN", t, T_HAT + 0.2, off=(300, -60), col=(80, 240, 160), size=48)


# ===== Uzun 17 ozel: koy meydani, bayrak diregi =====
FLAGC = "#2b6cb0"
def world_static(e, t):
    e.draw("rbox", T(5, -0.3, 0) @ S(70, 0.6, 46), "#7bb85a", mat=1, spec=0.05)
    # meydan zemini (tas)
    for i in range(16):
        for j in range(7):
            e.draw("box", T(-10.5 + 1.8 * i, 0.012, -5.0 + 1.9 * j) @ S(1.8, 0.03, 1.9), "#cfc6b4" if (i + j) % 2 == 0 else "#bfb6a3", mat=0, cast=False)
    for (mx, mw, mh, c) in ((-8, 16, 5.0, "#7fc25f"), (14, 20, 6.5, "#6fb350"), (-26, 12, 5.5, "#6fb350")):
        e.draw("sphere", T(mx, 0, -34) @ S(mw, mh * 2, 8), c, mat=2, cast=False)
    e.draw("sphere", T(-16, 14, -30) @ S(3.4), "#ffcf7a", cast=False, emissive=1.0)
    for (cx, cy_, cz) in ((12, 11.5, -20), (-10, 12, -24), (22, 10, -18)):
        for j in range(3):
            e.draw("sphere", T(cx + 1.5 * j, cy_ + 0.2 * (j % 2), cz) @ S(2.6, 1.2, 1.4), "#fff1e0", cast=False, emissive=0.55)
    # arka sira binalar (belediye, kahve, firin)
    for k, (bxx, bw, bh, col, rc) in enumerate(((-9.0, 7.0, 5.2, "#e8c98f", "#a8442f"), (-0.5, 8.5, 6.4, "#f1e4c8", "#8d3b2e"), (9.5, 7.5, 4.8, "#d7a98c", "#a8442f"), (17.0, 6.0, 5.4, "#e8c98f", "#6e3a2a"))):
        e.draw("rbox", T(bxx, bh / 2, -9.5) @ S(bw, bh, 4.0), col, mat=0, spec=0.05)
        e.draw("rbox", T(bxx, bh + 0.35, -9.5) @ S(bw + 0.6, 0.7, 4.6), rc, mat=0)
        for q in range(3 if bw > 6.5 else 2):
            wx = bxx - bw / 2 + (q + 0.7) * bw / (3 if bw > 6.5 else 2)
            e.draw("box", T(wx, bh * 0.62, -7.45) @ S(1.1, 1.3, 0.08), "#9fd3ff", mat=0, emissive=0.45, cast=False)
            e.draw("box", T(wx, bh * 0.62, -7.4) @ S(1.3, 0.1, 0.06), "#ffffff", mat=0, cast=False)
        e.draw("box", T(bxx, 1.15, -7.45) @ S(1.3, 2.3, 0.08), "#6b4a2d", mat=0, cast=False)
    # cesme
    e.draw("cyl", T(10.5, 0.3, -3.6) @ S(3.2, 0.6, 3.2), "#b9b3a6", spec=0.2)
    e.draw("cyl", T(10.5, 0.62, -3.6) @ S(2.8, 0.05, 2.8), "#58b4ff", emissive=0.3, spec=0.8, cast=False)
    e.draw("cyl", T(10.5, 1.2, -3.6) @ S(0.4, 1.2, 0.4), "#b9b3a6")
    # agaclar
    for (tx, tz, ts) in ((-12.0, -4.5, 1.3), (4.0, -6.0, 1.2), (14.5, 4.0, 1.2), (-13.0, 4.5, 1.3), (15.5, -6.5, 1.3)):
        round_tree(e, tx, tz, ts)
    # bank
    for bxx in (-6.0, 3.0):
        e.draw("rbox", T(bxx, 0.55, -4.2) @ S(2.2, 0.12, 0.7), "#8a5a34")
        for sx in (-0.9, 0.9):
            e.draw("rbox", T(bxx + sx, 0.27, -4.2) @ S(0.12, 0.55, 0.6), "#4a3a2c")
    # cicek yataklari
    for k in range(10):
        e.draw("sphere", T(-9.5 + 2.2 * k, 0.15, -6.0) @ S(0.5, 0.3, 0.5), ["#ef476f", "#ffd166", "#ffffff"][k % 3])

def barn_draw(e, t): pass
def door_draw(e, t): pass
FHANG = [0.0]
def lad_draw(e, t):
    M = lad_M(t)
    e.draw("cyl", M @ S(0.16, LH, 0.16), "#e9e4d8", spec=0.3)
    e.draw("sphere", M @ T(0, LH / 2 + 0.1, 0) @ S(0.3, 0.3, 0.3), "#ffd166", spec=0.8)
    e.draw("cyl", M @ T(0, -LH / 2 + 0.05, 0) @ S(0.5, 0.1, 0.5), "#8a8f99")
    # bayrak (tepede) + bayrak ipi (halat)
    fy = LH / 2 - 0.55
    e.draw("box", M @ T(0.0, fy, 0.6) @ S(0.05, 0.7, 1.1), FLAGC, spec=0.1)
    e.draw("cyl", M @ T(0.03, fy, 0.6) @ Rx(math.pi / 2) @ S(0.34, 0.03, 0.34), "#ffe066", cast=False)
    line(e, (M @ np.array([0.12, LH / 2 - 0.3, 0.0, 1.0]))[:3], (M @ np.array([0.12, -LH / 2 + 0.7, 0.0, 1.0]))[:3], 0.03, "#a67c3d")
    e.draw("sphere", M @ T(0.14, -LH / 2 + 0.8, 0.0) @ S(0.16, 0.16, 0.16), "#d62828")
def rope_draw(e, t):
    hh = horse_pos(t); hz = V(hh[0] - 0.9, 1.1, HZ)
    if t < T_LAUNCH:
        line(e, lad_pt(t, LH / 2 - 0.6, 0.0, 0.1), hz, 0.05, "#a67c3d")
    else:
        line(e, hz, V(hh[0] - 2.6, 0.06, HZ + 0.3), 0.04, "#a67c3d")
        line(e, V(hh[0] - 2.6, 0.06, HZ + 0.3), V(hh[0] - 4.2, 0.05, HZ + 0.5), 0.04, "#a67c3d")
STAGES = [
    (0.0, "SORUN: BAYRAK TEPEDE", "akşam oldu, bayrak inmeli"),
    (T_P0, "ÇÖZÜM 1: AT", "direği ipten çektirelim"),
    (S2, "SORUN: DİREK DEVRİLDİ", "at çok güçlü çekti"),
    (S3, "ÇÖZÜM 2: ROBOT", "direği diksin"),
    (T_UP, "SORUN: BAŞ AŞAĞI DİKTİ", "bayrak yerde, ucu havada"),
    (S4, "SORUN: DİREK TERS", "bayrak yerde"),
    (S5, "SONUÇ: DİREĞİN İPİ VARMIŞ", "çekince bayrak iniyor"),
]
def overlays(d, t, e):
    if t < T_LAUNCH: st, col = "DİREK: DİK", (255, 190, 70)
    elif t < T_RA: st, col = "DİREK: YERDE", (255, 90, 90)
    elif t < T_OVER: st, col = "DİREK: DİKİLİYOR", (255, 190, 70)
    elif t < T_HAT: st, col = "DİREK: BAŞ AŞAĞI", (255, 90, 90)
    else: st, col = "İP: ÇEKİNCE İNİYOR", (80, 240, 160)
    d.rounded_rectangle((W - 640, 22, W - 30, 92), 20, fill=(20, 24, 44), outline=col, width=4)
    center(d, 34, st, fnt(32), col, x0=W - 640, x1=W - 30, stroke=2)
    if 0.8 < t < T_P0 + 0.5: tag(d, e, lad_pt(t, LH / 2 - 0.5, 0.6), "BAYRAK", t, 0.9, off=(210, -60), col=(80, 240, 160), size=46)
    if 1.6 < t < T_P0 + 0.5: tag(d, e, lad_pt(t, 1.0), "DİREK", t, 1.7, off=(-190, -40), col=(255, 210, 90), size=44)
    if T_P0 < t < T_LAUNCH: tag(d, e, horse_pos(t) + V(0, 2.5, 0), "AT", t, T_P0 + 0.2, off=(60, -110))
    if T_LAUNCH < t < S3 - 0.1:
        bang(d, e, lad_pt(t, 0.0) + V(0, 1.2, 0), t, T_LAUNCH + 0.1, off=(150, -20))
        tag(d, e, lad_pt(t, -1.0), "DEVRİLDİ", t, T_LAUNCH + 0.3, off=(-60, 160), col=RED, size=42)
    rp, rd, rm = robot_state(t)
    if rm in ("walk", "push") and T_R0 < t < T_UP: tag(d, e, V(rp[0], 3.1, rp[2]), "ROBOT", t, T_R0 + 0.3, off=(130, -90))
    if T_OVER - 0.2 < t < S4 + 1.5:
        bang(d, e, lad_pt(t, 1.6), t, T_OVER - 0.2, off=(130, -40))
        tag(d, e, lad_pt(t, 0.4), "BAŞ AŞAĞI", t, T_OVER, off=(240, 150), col=RED, size=46)
    if S4 + 0.4 < t < S4 + D4 + 0.8:
        tag(d, e, lad_pt(t, -1.8, 0.6), "BAYRAK YERDE", t, S4 + 0.5, off=(260, -40), col=RED, size=44)
    if T_HAT < t < T_HAT + 2.8:
        bang(d, e, V(-3.9, 3.9, 0.2), t, T_HAT, off=(150, -10))
        tag(d, e, lad_pt(t, -LH / 2 + 0.8, 0.0, 0.12), "DİREĞİN İPİ VARMIŞ", t, T_HAT + 0.2, off=(300, -60), col=(80, 240, 160), size=48)


# ===== Uzun 18 ozel: ruzgar tarlasi, turbin, evin fisi =====
HX, HZ0 = -6.0, -0.6            # ev merkezi (x, z)
SOCK = V(HX + 1.3, 0.55, HZ0 + 1.32)   # priz (evin on yuzu)
def plug_pos(t):
    k = ease(seg(t, T_HAT - 0.25, T_HAT + 0.15))
    return lerp_v(V(HX + 2.0, 0.07, HZ0 + 2.0), SOCK + V(0.0, 0.0, 0.08), k)
def house_draw(e, t):
    on = t >= T_HAT
    e.draw("rbox", T(HX, 1.2, HZ0) @ S(3.4, 2.4, 2.6), "#6f7fa6", mat=0, spec=0.05)
    e.draw("rbox", T(HX, 2.7, HZ0) @ S(3.9, 0.35, 3.1), "#a8442f", mat=0)
    e.draw("rbox", T(HX, 3.05, HZ0) @ S(2.8, 0.45, 2.4), "#a8442f", mat=0)
    e.draw("box", T(HX + 0.35, 1.35, HZ0 + 1.32) @ S(1.3, 1.1, 0.06), "#fff07a" if on else "#141a2e", mat=0, emissive=(1.0 if on else 0.0), cast=False)
    e.draw("box", T(HX + 0.35, 1.35, HZ0 + 1.30) @ S(1.5, 1.35, 0.05), "#ffffff", mat=0, cast=False)
    e.draw("box", T(HX - 0.8, 0.9, HZ0 + 1.33) @ S(0.8, 1.8, 0.06), "#6b4a2d", mat=0, cast=False)
    e.draw("box", T(*SOCK) @ S(0.22, 0.28, 0.05), "#e9e4d8", mat=0, cast=False)
    # fis + kablo
    P = plug_pos(t)
    line(e, V(HX + 1.6, 0.12, HZ0 + 1.34), P - V(0.0, 0.0, 0.0), 0.035, "#2b2d33")
    e.draw("box", T(*P) @ S(0.16, 0.2, 0.12), "#2b2d33", cast=False)
    e.draw("box", T(*(P + V(0.0, 0.0, 0.07))) @ S(0.1, 0.08, 0.04), "#c9ced6", cast=False)
    if on:
        for k in range(5):
            a_ = k * 1.26
            r_ = 0.7 + 1.3 * seg(t, T_HAT, T_HAT + 1.0)
            e.draw("sphere", T(HX + 0.35 + r_ * math.cos(a_), 1.35 + r_ * math.sin(a_) * 0.8, HZ0 + 1.4) @ S(0.12, 0.12, 0.12), "#fff1a8", emissive=0.9, cast=False,
                   alpha=max(0.0, 1.0 - seg(t, T_HAT + 0.4, T_HAT + 1.3)))

def far_turbine(e, x, z, hgt, t, ph=0.0):
    e.draw("cyl", T(x, hgt / 2, z) @ S(0.35, hgt, 0.35), "#e8ecf2", cast=False)
    for j in range(3):
        e.draw("box", T(x, hgt, z + 0.4) @ Rz(t * 1.2 + ph + j * 2.094) @ T(0, hgt * 0.28, 0) @ S(0.14, hgt * 0.56, 0.05), "#ffffff", cast=False)

def world_static(e, t):
    e.draw("rbox", T(5, -0.3, 0) @ S(70, 0.6, 46), "#8cc863", mat=1, spec=0.05)
    # toprak patika
    e.draw("box", T(-2.0, 0.012, 3.0) @ S(26, 0.03, 2.2), "#b69a6f", mat=0, cast=False)
    for (mx, mw, mh, c, mz) in ((-8, 16, 5.0, "#7fc25f", -34), (14, 20, 6.5, "#6fb350", -34), (-26, 12, 5.5, "#6fb350", -34), (4, 22, 3.2, "#86c764", -20)):
        e.draw("sphere", T(mx, 0, mz) @ S(mw, mh * 2, 8), c, mat=2, cast=False)
    e.draw("sphere", T(16, 15, -30) @ S(3.4), "#ffd88a", cast=False, emissive=1.0)
    for (cx, cy_, cz) in ((-12, 11.5, -20), (4, 12, -24), (20, 10, -18)):
        for j in range(3):
            e.draw("sphere", T(cx + 1.5 * j, cy_ + 0.2 * (j % 2), cz) @ S(2.6, 1.2, 1.4), "#fff1e0", cast=False, emissive=0.55)
    # uzaktaki calisan turbinler
    for k, (fx_, fz_, fh) in enumerate(((-12, -12, 6.0), (-5, -16, 7.0), (4, -14, 6.5), (11, -18, 7.5), (18, -13, 6.0), (-18, -17, 7.0))):
        far_turbine(e, fx_, fz_, fh, t, k * 0.9)
    # cit
    for k in range(18):
        e.draw("box", T(-9.5 + 1.1 * k, 0.45, 5.2) @ S(0.1, 0.9, 0.1), "#8a5a34", mat=0, cast=False)
    e.draw("box", T(0, 0.7, 5.2) @ S(20, 0.08, 0.06), "#a67c3d", mat=0, cast=False)
    e.draw("box", T(0, 0.35, 5.2) @ S(20, 0.08, 0.06), "#a67c3d", mat=0, cast=False)
    for (tx, tz, ts) in ((-12.5, -3.5, 1.3), (-10.0, 3.8, 1.1), (14.5, 4.0, 1.2), (15.5, -6.5, 1.3)):
        round_tree(e, tx, tz, ts)
    for k in range(14):
        e.draw("sphere", T(-9 + 2.0 * k, 0.12, 3.9 + 0.5 * math.sin(k * 2.3)) @ S(0.45, 0.25, 0.45), ["#ef476f", "#ffd166", "#ffffff"][k % 3])
    for (rx, rz, rs) in ((3.0, -4.5, 0.7), (7.5, 2.6, 0.5), (-1.0, 4.0, 0.45)):
        e.draw("sphere", T(rx, rs * 0.35, rz) @ S(rs * 1.5, rs * 0.9, rs * 1.2), "#9aa0a8", mat=2)
    house_draw(e, t)

def lad_draw(e, t):
    M = lad_M(t)
    e.draw("cyl", M @ S(0.3, LH, 0.3), "#f1f3f6", spec=0.35)
    e.draw("cyl", M @ T(0, -LH / 2 + 0.05, 0) @ S(0.7, 0.1, 0.7), "#8a8f99")
    e.draw("rbox", M @ T(0, LH / 2 + 0.05, 0.1) @ S(0.5, 0.45, 0.9), "#dfe4ea", spec=0.3)
    e.draw("sphere", M @ T(0, LH / 2 + 0.05, 0.62) @ S(0.3, 0.3, 0.3), "#d62828", spec=0.4)
    spin = 0.5
    for j in range(3):
        e.draw("rbox", M @ T(0, LH / 2 + 0.05, 0.7) @ Rz(spin + j * 2.094) @ T(0, 0.8, 0) @ S(0.2, 1.6, 0.05), "#ffffff", spec=0.3)

# ===== Uzun 21 ozel: okul bahcesi, basketbol potasi, rakip yok =====
def tree_r(e, x, z, s):
    e.draw("cyl", T(x, 0.9 * s, z) @ S(0.4 * s, 1.8 * s, 0.4 * s), "#7a5230", cast=False)
    e.draw("sphere", T(x, 2.6 * s, z) @ S(2.2 * s, 1.9 * s, 2.2 * s), "#4fae5b", mat=2)
    e.draw("sphere", T(x + 0.5 * s, 3.1 * s, z + 0.2 * s) @ S(1.5 * s, 1.3 * s, 1.5 * s), "#63c26d", mat=2)

def house_draw(e, t):
    """okul binasi + yan duvarda skor panosu yok (skor ekranda yazar)"""
    e.draw("rbox", T(HX - 1.0, 2.2, HZ0 - 7.6) @ S(11.0, 4.4, 3.6), "#d8b48c", mat=0, spec=0.05)
    e.draw("rbox", T(HX - 1.0, 4.55, HZ0 - 7.6) @ S(11.6, 0.35, 4.0), "#b5483a", mat=0)
    for k in range(5):
        for lv in range(2):
            e.draw("box", T(HX - 5.2 + 2.1 * k, 1.5 + 1.8 * lv, HZ0 - 5.78) @ S(1.1, 1.0, 0.06), "#bde0fe", mat=0, emissive=0.5, cast=False)
            e.draw("box", T(HX - 5.2 + 2.1 * k, 1.5 + 1.8 * lv, HZ0 - 5.75) @ S(0.06, 1.0, 0.05), "#ffffff", mat=0, cast=False)
    e.draw("box", T(HX - 1.0, 0.9, HZ0 - 5.78) @ S(1.4, 1.8, 0.07), "#1d4e89", mat=0, cast=False)
    e.draw("rbox", T(HX - 1.0, 5.3, HZ0 - 6.4) @ S(3.2, 0.9, 0.15), "#ffd166", mat=0, emissive=0.3, cast=False)

def world_static(e, t):
    # cimen + beton saha + cizgiler
    e.draw("rbox", T(5, -0.3, 0) @ S(70, 0.6, 46), "#7fc16a", mat=1, spec=0.05)
    e.draw("box", T(-1.0, 0.015, 1.0) @ S(22, 0.03, 8.5), "#8794a0", mat=0, cast=False)
    for (lx_, lz_, lw_, ld_) in ((-1.0, -3.2, 22, 0.12), (-1.0, 5.2, 22, 0.12), (-12.0, 1.0, 0.12, 8.5), (10.0, 1.0, 0.12, 8.5), (-1.0, 1.0, 0.12, 8.5)):
        e.draw("box", T(lx_, 0.035, lz_) @ S(lw_, 0.02, ld_), "#f1f1f1", mat=0, cast=False)
    for k in range(40):
        a_ = k / 40 * 2 * math.pi
        e.draw("box", T(-1.0 + 2.4 * math.cos(a_), 0.035, 1.0 + 2.4 * math.sin(a_)) @ Ry(-a_) @ S(0.5, 0.02, 0.12), "#f1f1f1", mat=0, cast=False)
    # uzak tepeler + gunes + bulutlar
    for (mx, mw, mh, c, mz) in ((-8, 16, 5.0, "#8fcf86", -34), (14, 20, 6.5, "#7fc277", -34), (-26, 12, 5.5, "#7fc277", -34), (4, 22, 3.2, "#97d78f", -20)):
        e.draw("sphere", T(mx, 0, mz) @ S(mw, mh * 2, 8), c, mat=2, cast=False)
    e.draw("sphere", T(16, 15, -30) @ S(3.4), "#fff0b3", cast=False, emissive=1.0)
    for (cx, cy_, cz) in ((-12, 11.5, -20), (4, 12, -24), (20, 10, -18)):
        for j in range(3):
            e.draw("sphere", T(cx + 1.5 * j, cy_ + 0.2 * (j % 2), cz) @ S(2.6, 1.2, 1.4), "#ffffff", cast=False, emissive=0.6)
    # cit + agaclar + bank
    for k in range(18):
        e.draw("box", T(-10.5 + 1.2 * k, 0.6, 6.2) @ S(0.06, 1.2, 0.06), "#5d6b78", mat=0, cast=False)
    e.draw("box", T(0, 1.15, 6.2) @ S(22, 0.05, 0.05), "#5d6b78", mat=0, cast=False)
    e.draw("box", T(0, 0.35, 6.2) @ S(22, 0.05, 0.05), "#5d6b78", mat=0, cast=False)
    for (tx, tz, ts) in ((-12.5, -4.5, 1.2), (14.0, -2.5, 1.3), (16.0, 4.0, 1.1), (-13.0, 4.5, 1.0)):
        tree_r(e, tx, tz, ts)
    e.draw("box", T(5.5, 0.45, -2.4) @ S(2.4, 0.1, 0.5), "#a0522d", mat=1, cast=False)
    e.draw("box", T(5.5, 0.22, -2.4) @ S(2.2, 0.3, 0.1), "#444444", mat=0, cast=False)
    house_draw(e, t)

def hoop_pts(t):
    c = lad_pt(t, LH / 2 - 0.62, 0.62, 0.95)
    return c

def lad_draw(e, t):
    """basketbol potasi: gri direk, beyaz tahta, turuncu cember, ag"""
    M = lad_M(t)
    e.draw("cyl", M @ S(0.2, LH, 0.2), "#6b7580", spec=0.5)
    e.draw("cyl", M @ T(0, -LH / 2 + 0.06, 0) @ S(0.8, 0.12, 0.8), "#444b52")
    e.draw("rbox", M @ T(0.5, LH / 2 - 0.1, 0.0) @ S(1.0, 0.12, 0.14), "#6b7580", spec=0.5)
    e.draw("rbox", M @ T(0.95, LH / 2 - 0.12, 0.0) @ S(1.9, 1.15, 0.08), "#f4f7fb", spec=0.4)
    e.draw("box", M @ T(0.95, LH / 2 - 0.3, 0.05) @ S(0.62, 0.42, 0.02), "#e63946", cast=False)
    e.draw("box", M @ T(0.95, LH / 2 - 0.3, 0.06) @ S(0.5, 0.3, 0.02), "#f4f7fb", cast=False)
    for j in range(14):
        a_ = j / 14 * 2 * math.pi
        e.draw("sphere", M @ T(0.95 + 0.34 * math.cos(a_), LH / 2 - 0.62, 0.55 + 0.34 * math.sin(a_)) @ S(0.075, 0.075, 0.075), "#ff6b1a", spec=0.5)
    e.draw("box", M @ T(0.95, LH / 2 - 0.62, 0.2) @ S(0.07, 0.06, 0.5), "#ff6b1a", cast=False)
    for j in range(8):
        a_ = j / 8 * 2 * math.pi + 0.3
        line(e, (M @ np.array([0.95 + 0.34 * math.cos(a_), LH / 2 - 0.62, 0.55 + 0.34 * math.sin(a_), 1.0]))[:3],
             (M @ np.array([0.95 + 0.2 * math.cos(a_ + 0.5), LH / 2 - 1.05, 0.55 + 0.2 * math.sin(a_ + 0.5), 1.0]))[:3], 0.012, "#ffffff")
    # top: T_HAT'ta potaya girer, sonra siçrar
    if t >= T_HAT - 0.6:
        hp = lad_pt(t, LH / 2 - 0.62, 0.55, 0.95)
        k = seg(t, T_HAT - 0.6, T_HAT)
        if t < T_HAT:
            bp = lerp_v(hp + V(-1.6, 2.2, 1.2), hp + V(0, 0.45, 0), ease(k)) + V(0, 0.9 * math.sin(math.pi * k), 0)
        else:
            u = t - T_HAT; bp = V(hp[0], max(0.3, hp[1] - 0.6 - 0.0) + 0.0, hp[2]) + V(0.35 * u, 0.25 * abs(math.sin(u * 5.0)) * math.exp(-u * 1.2), 0.0)
            bp[1] = 0.3 + 0.55 * abs(math.sin(u * 4.5)) * math.exp(-u * 1.1)
        e.draw("sphere", T(*bp) @ S(0.42, 0.42, 0.42), "#f08a24", spec=0.4)
        e.draw("box", T(*bp) @ Ry(0.5) @ S(0.43, 0.025, 0.43), "#3a2a10", cast=False)

def rope_draw(e, t):
    hh = horse_pos(t); hz = V(hh[0] - 0.9, 1.1, HZ)
    if t < T_LAUNCH:
        line(e, lad_pt(t, LH / 2 - 0.5, 0.0, 0.2), hz, 0.05, "#a67c3d")
    else:
        line(e, hz, V(hh[0] - 2.6, 0.06, HZ + 0.3), 0.04, "#a67c3d")
        line(e, V(hh[0] - 2.6, 0.06, HZ + 0.3), V(hh[0] - 4.2, 0.05, HZ + 0.5), 0.04, "#a67c3d")
def world(t):
    world_static(eng, t); rope_draw(eng, t); lad_draw(eng, t)
    horse_draw(eng, t); robot_draw(eng, t); man_draw(eng, t)
    dust(eng, t, T_LAUNCH + 0.5, V(LX + 2.5, 0, LZ), n=20, dur=1.3)
    dust(eng, t, T_LIE - 0.1, V(LX + 4.0, 0, LZ), n=16, dur=1.0)
    dust(eng, t, T_UP - 0.1, V(LX + 0.6, 0, LZ), n=14, dur=1.0)
    sparkles(eng, t, T_HAT, V(LX + 1.2, 0.8, LZ + 0.6), n=16, dur=1.3, rad=1.3)
STAGES = [
    (0.0, "SORUN: POTA ÇOK YÜKSEK", "top içeri girmiyor"),
    (T_P0, "ÇÖZÜM 1: AT", "potayı ipten indirelim"),
    (S2, "SORUN: POTA DEVRİLDİ", "at çok güçlü çekti"),
    (S3, "ÇÖZÜM 2: ROBOT", "potayı diksin"),
    (T_UP, "SORUN: BAŞ AŞAĞI DİKTİ", "çember yerde, tahta altta"),
    (S4, "SORUN: POTA TERS", "ama çember artık elinin altında"),
    (S5, "SONUÇ: SAYI 2 - 0", "top girdi, rakip yok"),
]
T_CLK = S5 + D5 * 0.70
def overlays(d, t, e):
    if t < T_LAUNCH: st, col = "POTA: DİK", (255, 190, 70)
    elif t < T_RA: st, col = "POTA: YERDE", (255, 90, 90)
    elif t < T_OVER: st, col = "POTA: DİKİLİYOR", (255, 190, 70)
    elif t < T_HAT: st, col = "POTA: BAŞ AŞAĞI", (255, 90, 90)
    else: st, col = "SKOR: 2 - 0", (80, 240, 160)
    d.rounded_rectangle((W - 560, 22, W - 30, 92), 20, fill=(20, 24, 44), outline=col, width=4)
    center(d, 34, st, fnt(32), col, x0=W - 560, x1=W - 30, stroke=2)
    if 0.8 < t < T_P0 + 0.5: tag(d, e, lad_pt(t, LH / 2 - 0.6, 0.55, 0.95), "ÇEMBER", t, 0.9, off=(210, -60), col=(80, 240, 160), size=46)
    if 1.6 < t < T_P0 + 0.5: tag(d, e, lad_pt(t, 0.8), "POTA", t, 1.7, off=(-190, -40), col=(255, 210, 90), size=44)
    if T_P0 < t < T_LAUNCH: tag(d, e, horse_pos(t) + V(0, 2.5, 0), "AT", t, T_P0 + 0.2, off=(60, -110))
    if T_LAUNCH < t < S3 - 0.1:
        bang(d, e, lad_pt(t, 0.0) + V(0, 1.2, 0), t, T_LAUNCH + 0.1, off=(150, -20))
        tag(d, e, lad_pt(t, -1.0), "DEVRİLDİ", t, T_LAUNCH + 0.3, off=(-60, 160), col=RED, size=42)
    rp, rd, rm = robot_state(t)
    if rm in ("walk", "push") and T_R0 < t < T_UP: tag(d, e, V(rp[0], 3.1, rp[2]), "ROBOT", t, T_R0 + 0.3, off=(130, -90))
    if T_OVER - 0.2 < t < S4 + 1.5:
        bang(d, e, lad_pt(t, 1.6), t, T_OVER - 0.2, off=(130, -40))
        tag(d, e, lad_pt(t, 0.4), "BAŞ AŞAĞI", t, T_OVER, off=(240, 150), col=RED, size=46)
    if S4 + 0.4 < t < S4 + D4 + 0.8:
        tag(d, e, lad_pt(t, LH / 2 - 0.6, 0.55, 0.95), "ÇEMBER YERDE", t, S4 + 0.5, off=(260, -40), col=(80, 240, 160), size=44)
    if T_HAT < t < T_CLK:
        bang(d, e, lad_pt(t, LH / 2 - 0.3, 0.5, 0.9) + V(0, 1.2, 0), t, T_HAT, off=(150, -10))
        tag(d, e, lad_pt(t, LH / 2 - 0.62, 0.55, 0.95) + V(0, 0.8, 0), "SAYI! 2 - 0", t, T_HAT + 0.2, off=(120, -120), col=(80, 240, 160), size=52)
    if t >= T_CLK:
        bang(d, e, V(LX + 1.2, 2.0, LZ + 0.6), t, T_CLK, off=(150, -10))
        tag(d, e, V(LX + 1.2, 1.2, LZ + 0.6), "RAKİP: YOK", t, T_CLK + 0.1, off=(120, 170), col=RED, size=58)

# ---------------- render ----------------
def render(t):
    eye, tgt, fov = cam_at(t)
    if "--dbg" in sys.argv: print("cam", round(t, 2), np.round(eye, 2), np.round(tgt, 2), round(fov, 1))
    eng.shadow_begin((2.0, 1.0, 0.0), 16.0); world(t)
    eng.begin(eye, tgt, fov, "#9fd3f5"); world(t)
    im = Image.fromarray(post(eng.end()))
    if PREV: im = im.resize((W, H), Image.LANCZOS)
    hk = 0.0
    if hk > 0.01:
        ov = Image.new("RGBA", (W, H), (255, 120, 30, int(70 * hk))); im = Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB")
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
def sfx_gush(dur=2.0, g=1.0):
    n = int(dur * SR); r = np.random.default_rng(12); x = r.standard_normal(n)
    lp = np.convolve(x, np.ones(9) / 9, mode="same")
    return (lp * 1.1 * np.minimum(1, np.arange(n) / SR * 6) * np.minimum(1, (dur - np.arange(n) / SR) * 3) * 0.6 * g).astype(np.float32)
def sfx_zap(dur=0.8):
    n = int(dur * SR); t_ = np.arange(n) / SR; r = np.random.default_rng(9); x = r.standard_normal(n)
    return (x * np.exp(-t_ * 4) * (0.6 + 0.4 * np.sin(2 * np.pi * 60 * t_)) * 0.7).astype(np.float32)
for c in CL: put(voice, c["audio"], c["start"])
for t0 in (S1 + D1 * 0.5, S2, S3, S4, S5): put(fx, sfx_whoosh(0.6, 0.5), t0 - 0.3, 0.5)
put(fx, sfx_whoosh(1.4, 0.6), T_FAST, 0.5)
for k_ in range(4): put(fx, sfx_clank(0.3), T_P0 + 0.8 * k_, 0.3)
put(fx, sfx_boing(0.5), T_LAUNCH, 0.7); put(fx, sfx_noise(0.5, 6, 0.15, 1.0, 3), T_LAUNCH + 0.05, 0.6); put(fx, sfx_clank(0.5), T_LIE, 0.8)
put(fx, sfx_whoosh(0.8, 0.5), T_R0 + 0.5, 0.4)
for k_ in range(3): put(fx, sfx_pop(0.3), T_RA + 0.4 * k_, 0.5)
put(fx, sfx_whoosh(1.0, 0.8), T_UP, 0.6); put(fx, sfx_clank(0.5), T_OVER, 0.9)
put(fx, sfx_buzz(0.8), S4 + 0.3, 0.4)
put(fx, sfx_pop(0.3), T_HAT, 0.7)
for k_ in range(5): put(fx, sfx_ding(392 if k_ % 2 == 0 else 330, 1.6), T_HAT + 0.35 * k_, 0.8)
put(fx, sfx_ding(1320, 0.8), S5 + 0.4, 0.7); put(fx, sfx_tada(), S5 + 1.8, 0.6)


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
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=open("/tmp/uzun21/ffmpeg.err", "w"))
for k in range(NFR):
    fr = render(k / FPS)
    p.stdin.write(np.asarray(fr).tobytes())
    if k % 60 == 0: print("kare", k, "/", NFR, flush=True)
p.stdin.close(); p.wait()
print("video:", vid, round(vid.stat().st_size / 1e6, 1), "MB")


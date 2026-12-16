"""UZUN BOLUM 12 (yatay 1920x1080, ~45 sn, 3B, komedi, zincirleme, KIS): "Kardan adam icin kar topu: tepeden yuvarla, at, buz!"
Zincir: kar topu tepeden yuvarlanip buyur -> citi yikar, golun buzuna oturur -> at ipten cekince buz catlar, top batar -> sonuc: ayaginin dibindeki kardan kucuk kardan adam yetermis.
Gercek modeller (calisma aninda indirilir, depoda YOK): Horse (three.js, mirada), erkek karakter man3d.Man (CC0).
Kullanim: python uzun_kar.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Kisim: uzun_balkabagi.py uretici dosyasindan turetilmistir."""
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
Path("/tmp/uzun12").mkdir(exist_ok=True)
TMP = Path("/tmp/uzun12_tts"); TMP.mkdir(exist_ok=True)
MDL = Path("/tmp/mdl"); MDL.mkdir(exist_ok=True)
W, H, FPS, SR = 1920, 1080, 30, 44100
RW, RH = (960, 540) if PREV else (1920, 1080)
UZUN_NO = 12

def fetch(name, url):
    p = MDL / name
    if not p.exists() or p.stat().st_size < 1000:
        subprocess.run(["curl", "-sL", "-o", str(p), url], check=True)
    return p
HORSE = fetch("Horse.glb", "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/Horse.glb")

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
    ("fahrettin", "Kardan adam yapacaksın ama kar topun çok küçük. O zaman topu tepeden yuvarlarsın, yuvarlandıkça kar toplayıp büyür.",
     "_Kardan adam_ yapacaksın ama kar topun *çok küçük.* O zaman topu _tepeden_ yuvarlarsın, kar toplayıp *büyür.*"),
    ("fahrettin", "Ama top çok büyür, çiti yıkar ve gölün buzunun üstüne oturur.",
     "Ama top *çok büyür,* _çiti_ *yıkar* ve gölün *buzuna* oturur."),
    ("fahrettin", "O zaman atı çağırıp ipten çektirirsin. Ama at çekince buz çatlar ve top gölete batar.",
     "O zaman _atı_ çağırıp ipten çektirirsin. Ama at çekince *buz çatlar* ve top gölete *batar.*"),
    ("fahrettin", "Artık kar topu da yok, çit de yok, göl de çatlak.",
     "Artık *kar topu* da yok, *çit* de yok, göl de *çatlak.*"),
    ("fahrettin", "Tebrikler! Küçük kardan adamı icat ettin. Meğer ayağının dibindeki kardan yapmak yetermiş. Sen olsan ne icat ederdin? Yorumlara yaz.",
     "Tebrikler! _Küçük kardan adamı_ icat ettin. Meğer *ayağının dibindeki* kardan yapmak yetermiş. Sen olsan ne icat ederdin? Yorumlara yaz."),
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
MAN = Man(eng, "man", height=1.9)
rng0 = np.random.default_rng(7)


def man_pose(t): return MANP, V(6.5, 0, -3.0), "stand"
def man_draw(e, t):
    p, d, mode = man_pose(t)
    MAN.stand(); MAN.arms_down()
    if t < T_W - 0.3: MAN.pose_arms(left=(0.4, 0.5, 0.2), right=(-0.4, 0.9, 0.2)); MAN.look(0.2 * math.sin(t * 3), 0.0)
    elif t < T_W + T_DESC: MAN.pose_arms(left=(0.5, 1.0, 0.2), right=(-0.5, 1.2, 0.3)); MAN.look(0.2 * math.sin(t * 6), 0.0)
    else: MAN.pose_arms(left=(0.5, 1.3, 0.3), right=(-0.5, 1.3, 0.3)); MAN.look(0.2 * math.sin(t * 3), 0.0)
    MAN.push()
    expr = 0.5 if (S1 <= t <= S1 + 3 or t >= S5) else 0.15
    MAN.draw(T(*p) @ fac_z(d[0], d[2]), expr=expr, eyes=1.2 if t > S3 else 1.0)

def sparkles(e, t, t0, pos, n=26, dur=1.4, rad=3.0):
    if t < t0 or t > t0 + dur: return
    k = (t - t0) / dur; r = np.random.default_rng(5)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); b = r.uniform(0.3, 1.3)
        p = V(pos[0] + math.cos(a) * rad * k * b, pos[1] + 0.5 + 2.5 * k * r.uniform(0.3, 1.0) - 2.0 * k * k, pos[2] + math.sin(a) * rad * k * b)
        e.draw("sphere", T(*p) @ S(0.24 * (1 - k) + 0.04), ["#ffe066", "#7ff7ff", "#ff7bd5", "#9bf6a2"][i % 4], 1.0, cast=False)
GC = V(3.6, 0.0, 0.0)
BREAK_X = (-4.0, -3.0, -2.0, -1.0)
def pine(e, x, z, ts):
    e.draw("cyl", T(x, 0.6 * ts, z) @ S(0.45 * ts, 1.2 * ts, 0.45 * ts), "#6b4a2f")
    for j, (rr_, yy_) in enumerate(((3.0, 1.7), (2.3, 2.9), (1.6, 4.0))):
        e.draw("sphere", T(x, yy_ * ts, z) @ S(rr_ * ts, 1.5 * ts, rr_ * ts), "#2f6b4f")
        e.draw("sphere", T(x, (yy_ + 0.4) * ts, z) @ S(rr_ * 0.8 * ts, 0.8 * ts, rr_ * 0.8 * ts), "#f4f8ff", cast=False)

def world_static(e, t):
    e.draw("rbox", T(5, -0.3, 0) @ S(70, 0.6, 46), "#d3e0ec", mat=1, spec=0.1)
    rr = np.random.default_rng(3)
    for i in range(36):
        x = rr.uniform(-12, 9); z = rr.uniform(-6, 9); sz = rr.uniform(0.5, 1.1)
        if 8 < x and 0 < z: continue
        e.draw("sphere", T(x, 0.02, z) @ S(sz, 0.18, sz * 0.8), "#e9f1f9", cast=False)
    e.draw("sphere", T(-17, -2.5, 2) @ S(14, 10, 14), "#e4eef7", spec=0.1)
    # donmus golet (buz)
    e.draw("cyl", T(14.6, 0.03, 0) @ S(8.4, 0.05, 10.5), "#bfe6fa", spec=0.8, cast=False, emissive=0.45)
    for (sx, sz_, w_) in ((12.5, -3.0, 1.6), (16.5, 2.5, 1.2), (17.0, -2.0, 1.4)):
        e.draw("rbox", T(sx, 0.06, sz_) @ Ry(0.6) @ S(w_, 0.01, 0.07), "#ffffff", cast=False, emissive=0.4)
    for (tx, tz, ts) in ((-9.0, -6.5, 1.3), (-4.0, -8.5, 1.4), (1.5, -7.5, 1.2), (6.0, -8.5, 1.5), (12.0, -8.0, 1.3), (-15.0, 9.0, 1.2), (20.0, -4.0, 1.4), (19.0, 6.0, 1.2), (-14.0, -8.0, 1.5)):
        pine(e, tx, tz, ts)
    # kulube + karli cati
    e.draw("rbox", T(-6.0, 1.1, -5.4) @ S(3.2, 2.2, 2.4), "#c9553d", mat=2, spec=0.05)
    e.draw("rbox", T(-6.0, 0.9, -4.17) @ S(1.2, 1.8, 0.08), "#f3e4c4")
    e.draw("rbox", T(-6.0, 2.5, -5.4) @ S(3.7, 0.7, 2.9), "#f1f7ff", spec=0.1)
    # cit (kirilacak kisim fence_draw'da)
    for x in [xx for xx in np.arange(-12, 8, 1.0) if not (1 <= xx <= 5) and xx not in BREAK_X]:
        e.draw("rbox", T(x, 0.6, -3.6) @ S(0.12, 1.2, 0.26), "#fffaf0", spec=0.1)
    for yy in (0.4, 0.9):
        e.draw("rbox", T(-8.25, yy, -3.6) @ S(7.5, 0.1, 0.06), "#e6dfd0", cast=False)
        e.draw("rbox", T(6.75, yy, -3.6) @ S(2.5, 0.1, 0.06), "#e6dfd0", cast=False)
    for (mx, mw, mh, c) in ((-6, 14, 6.0, "#dbe8f3"), (10, 16, 7.5, "#cfe0ee"), (26, 12, 5.0, "#dbe8f3"), (-22, 12, 5.5, "#cfe0ee")):
        e.draw("sphere", T(mx, 0, -26) @ S(mw, mh * 2, 7), c, mat=2, cast=False)
    for (cx, cy_, cz) in ((14, 9.5, -14), (-14, 11, -18)):
        for j in range(3):
            e.draw("sphere", T(cx + 1.4 * j, cy_ + 0.2 * (j % 2), cz) @ S(2.4, 1.1, 1.3), "#e9eef5", cast=False, emissive=0.5)

def fence_draw(e, t):
    for x in BREAK_X:
        k = ease(seg(t, T_FH + 0.05 * (x + 4), T_FH + 0.05 * (x + 4) + 0.6))
        a = k * 1.45
        e.draw("rbox", T(x + 0.15 * k, 0.6 * math.cos(a) + 0.06, -3.6 - 0.6 * math.sin(a)) @ Rx(-a) @ S(0.12, 1.2, 0.26), "#fffaf0", spec=0.1)
    k = ease(seg(t, T_FH, T_FH + 0.5))
    for yy in (0.4, 0.9):
        e.draw("rbox", T(-2.5 + 0.2 * k, yy * (1 - k) + 0.07 * k, -3.6 - 0.35 * k) @ Rz(0.12 * k) @ S(4.0, 0.1, 0.06), "#e6dfd0", cast=False)

def snowfall(e, t):
    r = np.random.default_rng(11)
    for i in range(80):
        x0 = r.uniform(-12, 20); z0 = r.uniform(-5, 10); ph = r.uniform(0, 9); sp = r.uniform(0.9, 1.6)
        y = 9.0 - ((t * sp + ph) % 9.0)
        e.draw("sphere", T(x0 + 0.4 * math.sin(t * 0.8 + i), y, z0) @ S(0.09), "#ffffff", cast=False, emissive=0.8)
# ---------------- olay zamanlari ----------------
T_R0 = S1 + D1 * 0.48           # top tepeden yuvarlanmaya baslar
T_FH = S2 + 1.5                 # cit yikilir
RD = T_FH - T_R0
T_LAND = T_FH + 4.2             # top buza oturur
T_HA = S3 + 1.2                 # at gelir, ip gerilir
T_CR = T_HA + 2.3               # buz catlar
T_SINK = T_CR + 1.3             # top batti
T_W = S5 + 0.4                  # kardan adam
T_DESC = 3.0
M0 = V(13.4, 0.0, 0.5); MSTART = V(12.2, 0.0, 0.5)
SNOW_P = V(8.2, 0.0, 3.3)
MANP = V(6.9, 0, 3.6)
print("R0 %.1f FH %.1f LAND %.1f | S3 %.1f HA %.1f CR %.1f SINK %.1f | S4 %.1f | S5 %.1f W %.1f TOTAL %.1f" % (T_R0, T_FH, T_LAND, S3, T_HA, T_CR, T_SINK, S4, S5, T_W, TOTAL))
assert RD > 3.5 and T_LAND < S3 + 0.5 and T_CR < S4, "zamanlama"

def hill_h(x, z):
    q = ((x + 17) ** 2 + (z - 2) ** 2) / 49.0
    return -2.5 + 5.0 * math.sqrt(max(0.0, 1 - q))
BALL_P = [(T_R0, V(-16.0, 0, 2.0)), (T_R0 + RD * 0.2, V(-13.8, 0, 1.7)), (T_R0 + RD * 0.45, V(-10.8, 0, 1.0)),
          (T_R0 + RD * 0.7, V(-7.5, 0, -0.5)), (T_FH, V(-2.2, 0, -3.7)), (T_FH + 1.3, V(3.0, 0, -4.6)),
          (T_FH + 2.8, V(9.0, 0, -2.4)), (T_LAND, M0)]
def _ball_table(n=700):
    ts = np.linspace(T_R0, T_LAND, n); P = [path_at(BALL_P, t) for t in ts]
    s = [0.0]; ang = [0.0]; rad = [0.4]
    for i in range(1, n):
        ds = float(np.linalg.norm((P[i] - P[i - 1]) * V(1, 0, 1))); s.append(s[-1] + ds)
        r = min(1.8, 0.4 + 0.095 * s[-1]); rad.append(r); ang.append(ang[-1] + ds / r)
    return ts, np.array(rad), np.array(ang)
BT = _ball_table()
def ball_state(t):
    """(merkez, yon, aci, yaricap, gorunur)"""
    d = V(0.8, 0, -0.3)
    if t < T_R0:
        xz = BALL_P[0][1]; r = 0.4; ang = 0.0
    elif t <= T_LAND:
        xz = path_at(BALL_P, t); q = path_at(BALL_P, t + 0.05) - xz; q = V(q[0], 0, q[2]); n = np.linalg.norm(q)
        if n > 1e-4: d = q / n
        r = float(np.interp(t, BT[0], BT[1])); ang = float(np.interp(t, BT[0], BT[2]))
    else:
        r = float(BT[1][-1]); ang = float(BT[2][-1]); d = V(1, 0, 0)
        xz = lerp_v(M0, MSTART, ease(seg(t, T_HA + 0.5, T_CR)))
        if T_HA + 0.5 < t < T_CR: xz = xz + V(0, 0, 0.06 * math.sin(t * 25))
    y = max(r, hill_h(xz[0], xz[2]) + 0.9 * r)
    if t > T_CR + 0.2: y -= 2.5 * r * ease(seg(t, T_CR + 0.2, T_SINK))
    return V(xz[0], y, xz[2]), d, ang, r, t < T_SINK + 0.1
PATCH = [V(0, 1, 0), V(0.9, 0.3, 0.3), V(-0.9, 0.3, 0.3), V(0.3, 0.3, 0.9), V(-0.3, -0.4, 0.9), V(0.4, 0.2, -0.9), V(-0.7, -0.6, 0.3), V(0.7, -0.7, 0.2), V(0, -1, 0.1)]
def kite_pos(t): return ball_state(t)[0], 0.0, 0.0
def kite_draw(e, t):
    p, d, ang, r, vis = ball_state(t)
    if not vis: return
    M = T(*p) @ fac_z(d[0], d[2]) @ Rx(ang)
    e.draw("sphere", M @ S(2 * r), "#ffffff", spec=0.25)
    for u in PATCH:
        u = u / np.linalg.norm(u)
        e.draw("sphere", M @ T(*(u * r * 0.9)) @ S(r * 0.55), "#8fb0d4", spec=0.1, cast=False)
    if T_HA < t < T_CR + 0.4:
        hp, hd, hm = horse_state(t)
        if hm != "gone":
            a0 = V(hp[0] - hd[0] * 0.9, 1.1, hp[2] - hd[2] * 0.9)
            b0 = V(p[0] - r * 0.9, 0.45, p[2])
            hn = 12; hp_ = []
            for i in range(hn + 1):
                u = i / hn; q = lerp_v(a0, b0, u) - V(0, 0.3 * 4 * u * (1 - u), 0); q[1] = max(q[1], 0.1); hp_.append(q)
            for a, b in zip(hp_[:-1], hp_[1:]): line(e, a, b, 0.05, "#a67c3d")

def ice_fx(e, t):
    if t < T_CR - 0.9: return
    pc = V(MSTART[0], 0.085, MSTART[2]); k = ease(seg(t, T_CR - 0.9, T_CR + 0.4))
    for i in range(8):
        a = i * 0.8 + 0.3; L = (1.3 + (i % 3) * 0.8) * k
        dr = V(math.cos(a), 0, math.sin(a)); pr = V(-dr[2], 0, dr[0])
        m = pc + dr * L * 0.5 + pr * 0.25 * (1 if i % 2 else -1); en = pc + dr * L
        line(e, pc, m, 0.05, "#2e5f8c"); line(e, m, en, 0.05, "#2e5f8c")
    d = 3.4 * ease(seg(t, T_CR, T_CR + 0.9))
    if d > 0.05: e.draw("cyl", T(pc[0], 0.08, pc[2]) @ S(d, 0.03, d * 0.95), "#1b5e96", cast=False, emissive=0.25)

def snowman_draw(e, t):
    if t < T_W: return
    s = max(0.03, pop(t, T_W, 0.7)) * 1.4
    M = T(*SNOW_P) @ S(s)
    e.draw("sphere", M @ T(0, 0.38, 0) @ S(0.76), "#ffffff", spec=0.2)
    e.draw("sphere", M @ T(0, 1.0, 0) @ S(0.54), "#ffffff", spec=0.2)
    e.draw("sphere", M @ T(0, 1.46, 0) @ S(0.4), "#ffffff", spec=0.2)
    for sx in (-0.08, 0.08): e.draw("sphere", M @ T(sx, 1.52, 0.17) @ S(0.05), "#222222", cast=False)
    for yy in (0.85, 1.05): e.draw("sphere", M @ T(0, yy, 0.26) @ S(0.06), "#222222", cast=False)
    e.draw("cyl", M @ T(0, 1.46, 0.28) @ Rx(1.5708) @ S(0.07, 0.3, 0.07), "#ff7a1a", cast=False)
    e.draw("cyl", M @ T(0, 1.68, 0) @ S(0.3, 0.2, 0.3), "#3a3a55", cast=False)

HORSE_P = [(T_HA - 2.2, V(13.5, 0, 7.5)), (T_HA - 1.0, V(10.5, 0, 6.0)), (T_HA, V(9.0, 0, 2.2)), (T_HA + 1.2, V(8.4, 0, 1.7)), (T_CR, V(7.6, 0, 1.4)),
           (T_CR + 1.6, V(0.0, 0, -0.6)), (T_CR + 3.2, V(-12.0, 0, -2.5))]
def horse_state(t):
    if t < T_HA - 2.2 or t > T_CR + 3.2: return V(15, 0, 9), V(-1, 0, 0), "gone"
    p = path_at(HORSE_P, t); q = path_at(HORSE_P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
    return p, (d / n if n > 0.01 else V(0, 0, -1)), "run"
def horse_draw(e, t):
    p, d, mode = horse_state(t)
    if mode == "gone": return
    bob = 0.18 * abs(math.sin(t * 12))
    e.draw_mesh("horse", T(p[0], bob, p[2]) @ fac_z(d[0], d[2]), spec=0.1)

def world(t):
    world_static(eng, t); fence_draw(eng, t); ice_fx(eng, t); snowfall(eng, t)
    horse_draw(eng, t); man_draw(eng, t); kite_draw(eng, t); snowman_draw(eng, t)
    sparkles(eng, t, T_FH, V(-2.5, 0.5, -3.8), n=24, dur=1.2, rad=2.4)
    sparkles(eng, t, T_LAND, M0 + V(0, 0.3, 0), n=16, dur=0.9, rad=1.8)
    sparkles(eng, t, T_CR + 0.2, MSTART, n=24, dur=1.2, rad=2.4)
    if T_W + 1.4 < t < T_W + 3.4: sparkles(eng, t, T_W + 1.4, SNOW_P + V(0, 0.2, 0), n=22, dur=1.6, rad=1.8)

# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
WPS = [
    K(0.0, (-5.5, 3.4, 9.0), (-13.0, 1.6, 1.5), 58),
    K(T_R0, (-7.0, 3.2, 6.6), (-14.0, 1.8, 1.8), 54),
    K(T_R0 + RD * 0.45, (-5.0, 2.6, 5.0), (-9.5, 0.8, 0.5), 54),
    K(T_FH - 0.7, (-6.5, 2.4, 3.2), (-3.0, 1.0, -3.0), 56),
    K(T_FH + 0.8, (0.5, 3.4, 2.5), (2.0, 1.2, -4.5), 56),
    K(T_FH + 2.6, (5.0, 3.2, 3.0), (8.5, 1.0, -2.5), 54),
    K(T_LAND - 0.1, (8.8, 3.2, 6.8), (12.8, 1.0, 0.5), 52),
    K(T_HA + 0.2, (9.5, 3.0, 6.5), (11.5, 1.0, 1.6), 52),
    K(T_CR - 0.2, (9.2, 3.6, 5.6), (13.0, 0.3, 0.4), 50),
    K(T_SINK + 0.2, (8.8, 3.8, 5.8), (12.8, 0.2, 0.4), 50),
    K(S4 + 0.3, (7.5, 3.2, 6.0), (12.5, 0.3, 0.5), 52),
    K(T_W - 0.2, (9.5, 2.8, 7.6), (8.0, 1.0, 3.0), 54),
    K(T_W + 1.6, (5.4, 2.4, 8.2), (7.9, 1.0, 3.2), 54),
    K(T_W + T_DESC, (5.6, 2.2, 7.8), (7.8, 1.2, 3.3), 52),
    K(TOTAL + 0.5, (5.0, 2.0, 6.8), (7.6, 1.3, 3.3), 44),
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
    (0.0, "SORUN: BALKABAĞI GÖLDE", "yüzmek yok"),
    (S1 + D1 * 0.5, "ÇÖZÜM 1: AT", "ipten çektirelim"),
    (S2, "SORUN: BALKABAĞI ÇATIDA", "at çok hızlı koştu"),
    (S3, "ÇÖZÜM 2: ROBOT", "çatıdan indirsin"),
    (S4, "SORUN: YİNE GÖLETTE", "ne at işe yaradı, ne robot"),
    (S5, "SONUÇ: YEDEK VARMIŞ", "ayağının dibindeymiş"),
]
STAGES = [
    (0.0, "SORUN: KAR TOPU ÇOK KÜÇÜK", "kardan adam için kar lazım"),
    (S1 + D1 * 0.48, "ÇÖZÜM 1: TEPEDEN YUVARLA", "kar toplayıp büyüsün"),
    (S2, "SORUN: TOP ÇOK BÜYÜDÜ", "çit yıkıldı, buza oturdu"),
    (S3, "ÇÖZÜM 2: AT", "ipten çektirelim"),
    (S4, "SORUN: BUZ ÇATLADI", "top gölete battı"),
    (S5, "SONUÇ: KAR AYAĞININ DİBİNDE", "küçük kardan adam yeter"),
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
        center(d, 392, "YARIN 12:00 · UZUN BÖLÜM 13", fnt(54), (56, 189, 248), stroke=4, sfill=(10, 12, 28))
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
def kite_status(t):
    p, d, ang, r, vis = ball_state(t)
    if t >= T_SINK: return "BATTI", (255, 90, 90)
    if t >= T_CR: return "BATIYOR", (255, 90, 90)
    cm = int(2 * r * 100)
    if t < T_LAND: return f"ÇAP {cm} cm", (110, 190, 255) if t < T_FH else (255, 190, 70)
    return f"BUZDA · ÇAP {cm} cm", (255, 190, 70)
def overlays(d, t, e):
    st, col = kite_status(t)
    d.rounded_rectangle((W - 640, 22, W - 30, 92), 20, fill=(20, 24, 44), outline=col, width=4)
    center(d, 34, f"KAR TOPU: {st}", fnt(34), col, x0=W - 640, x1=W - 30, stroke=2)
    p, _, _, r, vis = ball_state(t)
    if 0.8 < t < T_R0 + 1.5: tag(d, e, p + V(0, 0.7, 0), "KAR TOPU", t, 1.0, off=(-170, -150), col=(110, 190, 255), size=46)
    if T_R0 + 2.5 < t < T_FH - 0.3: tag(d, e, p + V(0, r + 0.2, 0), "BÜYÜYOR!", t, T_R0 + 2.5, off=(-120, -140), col=(255, 190, 70), size=46)
    if T_FH < t < S3 - 0.5:
        bang(d, e, V(-2.5, 1.8, -3.8), t, T_FH, off=(0, -30))
        tag(d, e, V(-2.5, 0.6, -3.8), "ÇİT YIKILDI", t, T_FH + 0.2, off=(-250, 150), col=RED, size=46)
    hp, hd, hm = horse_state(t)
    if hm != "gone" and T_HA < t < T_CR + 0.8: tag(d, e, V(hp[0], 3.0, hp[2]), "AT", t, T_HA + 0.2, off=(110, -110))
    if T_CR - 0.7 < t < S4 + 2.0:
        bang(d, e, MSTART + V(0, 2.8, 0), t, T_CR - 0.7, off=(120, -10))
        tag(d, e, MSTART + V(0, 0.2, 1.0), "BUZ ÇATLIYOR", t, T_CR - 0.6, off=(-240, 140), col=RED, size=46)
    if T_W - 0.1 < t < T_W + 5.0: tag(d, e, SNOW_P + V(0, 2.3, 0), "KARDAN ADAM HAZIR!", t, T_W + 0.1, off=(-230, -150), col=(80, 240, 160), size=50)
# ---------------- render ----------------
def render(t):
    eye, tgt, fov = cam_at(t)
    if "--dbg" in sys.argv: print("cam", round(t, 2), np.round(eye, 2), np.round(tgt, 2), round(fov, 1))
    eng.shadow_begin((6.0, 1.0, 0.0), 15.5); world(t)
    eng.begin(eye, tgt, fov, "#cfe3f2"); world(t)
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
def sfx_gush(dur=2.0, g=1.0):
    n = int(dur * SR); r = np.random.default_rng(12); x = r.standard_normal(n)
    lp = np.convolve(x, np.ones(9) / 9, mode="same")
    return (lp * 1.1 * np.minimum(1, np.arange(n) / SR * 6) * np.minimum(1, (dur - np.arange(n) / SR) * 3) * 0.6 * g).astype(np.float32)
def sfx_zap(dur=0.8):
    n = int(dur * SR); t_ = np.arange(n) / SR; r = np.random.default_rng(9); x = r.standard_normal(n)
    return (x * np.exp(-t_ * 4) * (0.6 + 0.4 * np.sin(2 * np.pi * 60 * t_)) * 0.7).astype(np.float32)
for c in CL: put(voice, c["audio"], c["start"])
for t0 in (S1 + D1 * 0.5, S2, S3, S4, S5): put(fx, sfx_whoosh(0.6, 0.5), t0 - 0.3, 0.5)
put(fx, sfx_whoosh(3.0, 0.7), T_R0, 0.5)
put(fx, sfx_noise(0.9, 6, 0.3, 1.0, 5), T_FH, 1.0); put(fx, sfx_clank(0.4), T_FH + 0.05, 0.5)
put(fx, sfx_noise(0.5, 6, 0.15, 1.0, 3), T_LAND, 0.8)
put(fx, sfx_whoosh(1.8, 0.8), T_HA - 1.8, 0.6)
for k_ in range(3): put(fx, sfx_clank(0.3), T_CR - 0.9 + 0.35 * k_, 0.5)
put(fx, sfx_splash(0.9), T_CR + 0.3, 0.9); put(fx, sfx_boing(0.5), T_CR, 0.6)
put(fx, sfx_pop(0.3), T_W, 0.9)
put(fx, sfx_ding(1320, 0.8), S5 + 0.4, 0.7); put(fx, sfx_tada(), S5 + 2.2, 0.6)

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
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=open("/tmp/uzun12/ffmpeg.err", "w"))
for k in range(NFR):
    fr = render(k / FPS)
    p.stdin.write(np.asarray(fr).tobytes())
    if k % 60 == 0: print("kare", k, "/", NFR, flush=True)
p.stdin.close(); p.wait()
print("video:", vid, round(vid.stat().st_size / 1e6, 1), "MB")


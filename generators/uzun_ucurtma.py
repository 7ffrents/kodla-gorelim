"""UZUN BOLUM 9 (yatay 1920x1080, ~45 sn, 3B, komedi, zincirleme): "Ucurtma agaca takildi: nasil indirirsin?"
Zincir: at agaca carpar, agac sallanir, ucurtma golete ucar -> robot ipten ceker, ucurtma yine agacin tepesine takilir -> sonuc: ruzgar donunce ucurtma kendiliginden iner.
Gercek modeller (calisma aninda indirilir, depoda YOK): Horse (three.js, mirada), RobotExpressive (Tomas Laulhe CC0), erkek karakter man3d.Man (CC0).
Kullanim: python uzun_ucurtma.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Kisim: uzun_top.py uretici dosyasindan turetilmistir."""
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
TMP = Path("/tmp/uzun9_tts"); TMP.mkdir(exist_ok=True)
MDL = Path("/tmp/mdl"); MDL.mkdir(exist_ok=True)
W, H, FPS, SR = 1920, 1080, 30, 44100
RW, RH = (960, 540) if PREV else (1920, 1080)
UZUN_NO = 9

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
    ("fahrettin", "Uçurtma ağacın tepesine takıldı. Ağaca tırmanmak mı? Asla. O zaman atı koşturup ağaca çarptırırsın.",
     "_Uçurtma_ *ağaca* takıldı. Ağaca tırmanmak mı? *Asla.* O zaman _atı_ koşturup ağaca çarptırırsın."),
    ("fahrettin", "Ama at ağaca çarpar, ağaç sallanır. Uçurtma kurtulur ama rüzgârla gölete uçar.",
     "Ama _at_ ağaca *çarpar,* ağaç sallanır. Uçurtma kurtulur ama rüzgârla *gölete* uçar."),
    ("fahrettin", "O zaman robotu gönderirsin. Ama robot ipi çok sert çeker, uçurtma fırlar ve yine ağacın tepesine takılır.",
     "O zaman _robotu_ gönderirsin. Ama robot ipi *çok sert* çeker, uçurtma fırlar ve *yine* ağacın tepesine takılır."),
    ("fahrettin", "Artık at da işe yaramadı, robot da. Uçurtma hâlâ ağaçta.",
     "Artık *at* da işe yaramadı, *robot* da. Uçurtma *hâlâ* ağaçta."),
    ("fahrettin", "Tebrikler! Beklemeyi icat ettin. Meğer rüzgâr dönünce uçurtma kendiliğinden inecekmiş. Sen olsan ne icat ederdin? Yorumlara yaz.",
     "Tebrikler! _Beklemeyi_ icat ettin. Meğer *rüzgâr* dönünce uçurtma kendiliğinden inecekmiş. Sen olsan ne icat ederdin? Yorumlara yaz."),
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
    t_cur += len(a) / SR + (2.3 if i < 4 else 0.0)
S1, S2, S3, S4, S5 = [c["start"] for c in CL]
D1, D2, D3, D4, D5 = [c["dur"] for c in CL]
TOTAL = S5 + D5 + 4.6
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
def hexlerp(a, b, k):
    k = max(0.0, min(1.0, k))
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]; cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(round(ca[i] + (cb[i] - ca[i]) * k)) for i in range(3))
GC = V(3.6, 0.0, 0.0)          # bahce merkezi
BPOS = V(8.0, 0.14, 0.9)       # hortumun patlayacagi nokta
NOZ = V(5.7, 0.3, 0.5)         # hortum agzi
HOSE = [V(11.4, 0.14, 0.3), V(10.0, 0.14, 1.5), BPOS, V(6.4, 0.14, 0.2), V(5.7, 0.14, 0.5)]
_rf = np.random.default_rng(21)
FLOWERS = [(GC[0] + _rf.uniform(-1.8, 1.8), GC[2] + _rf.uniform(-1.1, 1.1), ["#ff4fa3", "#ffd23f", "#ff7a3d", "#c77dff", "#ffffff"][i % 5]) for i in range(26)]

def world_static(e, t):
    e.draw("rbox", T(5, -0.3, 0) @ S(70, 0.6, 46), "#6fb446", mat=1, spec=0.05)
    rr = np.random.default_rng(3)
    for i in range(40):
        x = rr.uniform(-14, 9); z = rr.uniform(-6, 9)
        if 1.0 < x < 6.4 and abs(z) < 1.8: continue
        e.draw("sphere", T(x, 0.06, z) @ S(0.11, 0.07, 0.11), ["#ffd166", "#ffffff", "#ef476f"][i % 3], cast=False)
    # golet
    e.draw("cyl", T(14.6, 0.03, 0) @ S(8.4, 0.05, 10.5), "#3aa3e0", spec=0.6, cast=False, emissive=0.25)
    for k in range(3):
        r = 1.0 + ((t * 0.6 + k / 3.0) % 1.0) * 3.0
        e.draw("cyl", T(15.8, 0.07, 1.5 * (k - 1) + 1.5) @ S(r, 0.01, r * 0.8), "#bfe6ff", cast=False, emissive=0.3)
    for (px_, pz_) in ((12.5, -3.8), (17.0, 3.0), (18.2, -2.0), (16.5, -3.0)):
        e.draw("cyl", T(px_, 0.08, pz_) @ S(0.9, 0.03, 0.9), "#3f9a34", cast=False)
    # pompa (hortumun golet ucu)
    e.draw("rbox", T(11.7, 0.35, 0.3) @ S(0.8, 0.7, 0.8), "#d1495b", spec=0.3)
    e.draw("cyl", T(11.7, 0.85, 0.3) @ S(0.3, 0.3, 0.3), "#c0c7d1", spec=0.6)
    # agaclar
    for (tx, tz, ts) in ((-9.0, -6.5, 1.4), (-4.0, -8.5, 1.5), (1.5, -7.5, 1.3), (6.0, -8.5, 1.6), (12.0, -8.0, 1.4), (-8.5, 7.0, 1.3), (20.0, -4.0, 1.5), (19.0, 6.0, 1.3), (-13.0, 0.0, 1.6)):
        e.draw("cyl", T(tx, 1.2 * ts, tz) @ S(0.55 * ts, 2.4 * ts, 0.55 * ts), "#7b5a3a")
        e.draw("sphere", T(tx, 3.2 * ts, tz) @ S(3.0 * ts, 2.6 * ts, 3.0 * ts), "#2f8f4a")
        e.draw("sphere", T(tx + 0.6 * ts, 4.0 * ts, tz - 0.3 * ts) @ S(2.0 * ts, 1.8 * ts, 2.0 * ts), "#3aa856")
    # kulube
    e.draw("rbox", T(-6.0, 1.1, -5.4) @ S(3.2, 2.2, 2.4), "#c9553d", mat=2, spec=0.05)
    e.draw("rbox", T(-6.0, 0.9, -4.17) @ S(1.2, 1.8, 0.08), "#f3e4c4")
    # cit
    for x in [xx for xx in np.arange(-12, 8, 1.0) if not (1 <= xx <= 5)]:
        e.draw("rbox", T(x, 0.6, -3.6) @ S(0.12, 1.2, 0.26), "#fffaf0", spec=0.1)
    for yy in (0.4, 0.9):
        e.draw("rbox", T(-6.0, yy, -3.6) @ S(12.0, 0.1, 0.06), "#e6dfd0", cast=False)
        e.draw("rbox", T(6.75, yy, -3.6) @ S(2.5, 0.1, 0.06), "#e6dfd0", cast=False)
    # dag ve bulut
    for (mx, mw, mh, c) in ((-6, 14, 6.0, "#8fb3c9"), (10, 16, 7.5, "#7ea3bd"), (26, 12, 5.0, "#8fb3c9"), (-22, 12, 5.5, "#7ea3bd")):
        e.draw("sphere", T(mx, 0, -26) @ S(mw, mh * 2, 7), c, mat=2, cast=False)
    for (cx, cy_, cz) in ((14, 9.5, -14), (-14, 11, -18)):
        for j in range(3):
            e.draw("sphere", T(cx + 1.4 * j, cy_ + 0.2 * (j % 2), cz) @ S(2.4, 1.1, 1.3), "#ffffff", cast=False, emissive=0.5)

# ---------------- olay zamanlari ----------------
KT = V(3.0, 0.0, -1.5); KTS = 1.5            # ucurtma agaci
T_F = S2 + 0.3                  # at agaca carpar
T_HA = T_F - 2.0                # at kosmaya baslar
T_K = T_F + 0.35                # ucurtma kurtulur
KF = 1.7
T_L1 = T_K + KF                 # golete duser
T_R0 = S3 + 0.1
T_RB = S3 + D3 * 0.33           # robot golet kenarinda
T_GR = T_RB + 0.3               # ucurtmayi alir
T_TH = S3 + D3 * 0.74           # firlatir
FL2 = 2.1
T_H2 = T_TH + FL2               # yine agaca takilir
T_SP = T_TH; T_STOP = T_H2 + 0.5; T_LAND = T_H2; T_HIT = T_H2
T_W = S5 + 0.4                  # ruzgar doner
T_DESC = 3.0                    # inis suresi
print("HA %.1f F %.1f K %.1f L1 %.1f | S3 %.1f RB %.1f GR %.1f TH %.1f H2 %.1f | S4 %.1f | S5 %.1f W %.1f TOTAL %.1f" % (T_HA, T_F, T_K, T_L1, S3, T_RB, T_GR, T_TH, T_H2, S4, S5, T_W, TOTAL))
assert T_L1 < S3 - 0.2 and T_H2 < S4 + 0.3 and T_HA > S1 + 0.5, "zamanlama"
PONDB = V(13.4, 0.14, 0.4)
KS1 = V(3.5, 5.2, 0.62); KS2 = V(2.3, 6.1, 0.15)
RP = V(12.2, 0, 0.7)
MANP = V(1.0, 0, 3.8)
HAND0 = V(1.45, 1.4, 3.3)
KEEP = V(1.9, 2.9, 3.0)

def hand_pos(t):
    p, d, m = robot_state(t)
    return V(p[0] - 0.75, 1.45, p[2] + 0.35)

def kite_pos(t):
    """(konum, donme, yatiklik 0..1)"""
    flut = 0.12 * math.sin(t * 5)
    if t < T_K: return KS1 + V(0.03 * math.sin(t * 3), 0.04 * math.sin(t * 4), 0), flut, 0.0
    if t < T_L1:
        k = seg(t, T_K, T_L1); return ballistic(KS1, PONDB + V(0, 0.2, 0), k, 3.0), k * 9, ease(seg(k, 0.7, 1.0))
    if t < T_GR: return PONDB + V(0, 0.03 * math.sin(t * 3), 0), 0.12 * math.sin(t * 2), 1.0
    if t < T_GR + 0.4:
        k = ease(seg(t, T_GR, T_GR + 0.4)); return lerp_v(PONDB, hand_pos(T_GR + 0.4), k), 0.0, 1.0 - k
    if t < T_TH: return hand_pos(t), 0.0, 0.0
    if t < T_H2:
        k = seg(t, T_TH, T_H2); return ballistic(hand_pos(T_TH), KS2, k, 3.4), k * 14, 0.0
    if t < T_W: return KS2 + V(0.02 * math.sin(t * 3), 0.04 * math.sin(t * 4), 0), flut, 0.0
    if t < T_W + T_DESC:
        P = [(T_W, KS2), (T_W + 0.9, V(3.9, 5.3, 2.6)), (T_W + 1.9, V(2.9, 3.9, 4.2)), (T_W + T_DESC, KEEP)]
        return path_at(P, t), 0.5 * math.sin((t - T_W) * 3.0) * (1 - seg(t, T_W, T_W + T_DESC)), 0.0
    return KEEP + V(0, 0.07 * math.sin(t * 3), 0), 0.1 * math.sin(t * 2.5), 0.0

def kite_draw(e, t):
    p, ang, flat = kite_pos(t)
    M = T(*p) @ Rz(ang) @ Rx(-1.5708 * flat)
    e.draw("rbox", M @ S(1.0, 1.45, 1.0) @ Rz(0.7854) @ S(0.82, 0.82, 0.05), "#ef476f", spec=0.2)
    e.draw("rbox", M @ T(0, 0.12, 0.03) @ S(1.0, 1.45, 1.0) @ Rz(0.7854) @ S(0.42, 0.42, 0.05), "#ffd166", spec=0.2)
    e.draw("rbox", M @ T(0, 0, 0.05) @ S(0.045, 1.6, 0.05), "#7a5a3a", cast=False)
    e.draw("rbox", M @ T(0, 0.15, 0.05) @ S(0.95, 0.045, 0.05), "#7a5a3a", cast=False)
    for i in range(7):
        e.draw("rbox", M @ T(0.14 * math.sin(i * 0.9 + t * 4), -0.9 - 0.22 * i, 0.0) @ Rz(0.5 * math.sin(i + t * 4)) @ S(0.2, 0.1, 0.04), ["#06d6a0", "#118ab2", "#ffd166"][i % 3], cast=False)
    # ip: elden ucurtmaya
    sag = 0.15
    if T_L1 + 0.4 < t < T_GR: sag = 0.9
    elif T_W < t: sag = 0.5
    elif T_K <= t < T_L1 + 0.4: sag = 0.4
    n = 12; pts = []
    for i in range(n + 1):
        u = i / n; q = lerp_v(HAND0, p, u); q = q - V(0, sag * 4 * u * (1 - u) * min(4.0, np.linalg.norm(p - HAND0) * 0.35), 0)
        pts.append(q)
    for a, b in zip(pts[:-1], pts[1:]): line(e, a, b, 0.018, "#f4f4f4")

def tree_sway(t):
    s = 0.0
    for t0, amp in ((T_F, 0.32), (T_H2, 0.12)):
        if t >= t0: s += amp * math.exp(-(t - t0) * 2.0) * math.sin((t - t0) * 17)
    return s
def tree_draw(e, t):
    tx, tz = KT[0], KT[2]; ts = KTS; sw = tree_sway(t)
    e.draw("cyl", T(tx, 1.2 * ts, tz) @ S(0.55 * ts, 2.4 * ts, 0.55 * ts), "#7b5a3a")
    e.draw("sphere", T(tx + sw, 3.2 * ts, tz) @ S(3.0 * ts, 2.6 * ts, 3.0 * ts), "#2f8f4a")
    e.draw("sphere", T(tx + 0.6 * ts + sw * 1.3, 4.0 * ts, tz - 0.3 * ts) @ S(2.0 * ts, 1.8 * ts, 2.0 * ts), "#3aa856")
    e.draw("sphere", T(tx - 0.9 * ts + sw * 1.1, 3.4 * ts, tz + 0.4 * ts) @ S(1.6 * ts, 1.4 * ts, 1.6 * ts), "#3aa856")
    for t0 in (T_F, T_H2):
        if t0 <= t < t0 + 1.8:
            r = np.random.default_rng(int(t0 * 10) % 97)
            for i in range(14):
                dt = t - t0 - 0.05 * i
                if dt < 0: continue
                x = tx + r.uniform(-2.2, 2.2) + 0.5 * math.sin(dt * 3 + i); z = tz + r.uniform(-1.5, 2.0)
                y = 6.5 - 2.2 * dt - r.uniform(0, 1.0)
                if y < 0.08: continue
                e.draw("box", T(x, y, z) @ Rx(dt * 5 + i) @ Rz(dt * 4) @ S(0.2, 0.03, 0.14), "#5fcf6a", cast=False)

WIND_SPEED = 3.0
def windX(t): return WIND_SPEED * (min(t, T_W) - max(0.0, t - T_W))
def wind_draw(e, t):
    # ruzgar gulu (bayrak): ruzgar +x yonune eser, T_W'de doner
    pole = V(6.2, 0, 1.6)
    e.draw("cyl", T(pole[0], 1.7, pole[2]) @ S(0.09, 3.4, 0.09), "#d9d2c4")
    k = ease(seg(t, T_W - 0.2, T_W + 0.7)); ang = lerp(0.0, math.pi, k)
    for i in range(4):
        wob = 0.18 * math.sin(t * 9 + i * 0.9) * (1.0 - 0.7 * k * 0)
        e.draw("rbox", T(pole[0], 3.05 - 0.04 * i * 0, pole[2]) @ Ry(ang + wob * 0.0) @ T(0.18 + 0.32 * i, -0.03 * i * i * 0.5, 0.12 * math.sin(t * 8 + i)) @ S(0.34, 0.42 - 0.06 * i, 0.04), ["#ff4fa3", "#ffffff"][i % 2], cast=False)
    # ucusan yapraklar
    r = np.random.default_rng(31); X = windX(t)
    for i in range(16):
        x0 = r.uniform(-4, 14); y0 = r.uniform(1.0, 5.2); z0 = r.uniform(-1.5, 5.0)
        x = ((x0 + X * (0.6 + 0.4 * (i % 3)) + 6) % 20) - 6
        y = y0 + 0.25 * math.sin(t * 2 + i)
        e.draw("box", T(x, y, z0) @ Rx(t * 3 + i) @ Rz(t * 2.3) @ S(0.16, 0.03, 0.11), "#7ed957" if i % 2 else "#d6e25a", cast=False)

def robot_state(t):
    if t < T_R0: return V(14.5, 0, 7.0), V(-1, 0, -0.5), "off"
    if t < T_RB:
        P = [(T_R0, V(14.5, 0, 7.0)), (lerp(T_R0, T_RB, 0.55), V(13.6, 0, 3.4)), (T_RB, RP)]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(-1, 0, -0.4)), "walk"
    if t < T_TH: return RP, V(-1, 0, -0.1), "plug"
    if t < T_STOP: return RP, V(-1, 0, -0.1), "blow"
    return RP, V(-1, 0, -0.1), "dizzy"
def robot_draw(e, t):
    p, d, mode = robot_state(t)
    if mode == "off": return
    bob = wob = 0.0; lean = 0.0
    if mode == "walk": bob = 0.1 * abs(math.sin(t * 11)); wob = 0.07 * math.sin(t * 11)
    if mode == "plug": wob = 0.03 * math.sin(t * 6); lean = 0.0
    if mode == "blow": lean = -0.5 * math.sin(math.pi * seg(t, T_TH - 0.1, T_TH + 0.5)); wob = 0.05 * math.sin(t * 20)
    if mode == "dizzy": wob = 0.12 * math.sin(t * 3)
    e.draw_mesh("robot", T(p[0], p[1] + bob, p[2]) @ fac_z(d[0], d[2]) @ Rz(wob) @ Rx(lean), spec=0.2, tint=(1.6, 1.6, 1.6))

HORSE_P = [(T_HA, V(11.5, 0, 6.5)), (T_F, V(3.4, 0, 0.9)), (T_F + 0.5, V(4.2, 0, 2.2)), (T_F + 1.6, V(-2.5, 0, -0.2)), (T_F + 2.8, V(-12.0, 0, -2.5))]
def horse_state(t):
    if t < T_HA or t > T_F + 2.8: return V(15, 0, 9), V(-1, 0, 0), "gone"
    p = path_at(HORSE_P, t); q = path_at(HORSE_P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
    return p, (d / n if n > 0.01 else V(0, 0, -1)), "run"
def horse_draw(e, t):
    p, d, mode = horse_state(t)
    if mode == "gone": return
    bob = 0.18 * abs(math.sin(t * 12))
    e.draw_mesh("horse", T(p[0], bob, p[2]) @ fac_z(d[0], d[2]), spec=0.1)

def man_pose(t): return MANP, V(2.0, 0, -5.3), "stand"
def man_draw(e, t):
    p, d, mode = man_pose(t)
    MAN.stand(); MAN.arms_down()
    if t < T_K: MAN.pose_arms(left=(0.4, 0.3, 0.2), right=(-0.4, 0.3, 0.2)); MAN.look(0.2 * math.sin(t * 3), 0.0)
    elif t < T_H2: MAN.pose_arms(left=(0.4, 0.9, 0.2), right=(-0.4, 0.9, 0.2)); MAN.look(0.2 * math.sin(t * 6), 0.0)
    elif t < T_W: MAN.pose_arms(left=(0.5, 1.3, 0.2), right=(-0.5, 1.3, 0.2)); MAN.look(0.25 * math.sin(t * 14), 0.0)
    else: MAN.pose_arms(left=(0.5, 1.3, 0.3), right=(-0.5, 1.3, 0.3)); MAN.look(0.2 * math.sin(t * 3), 0.0)
    MAN.push()
    expr = 0.5 if (S1 <= t <= S1 + 3 or S3 <= t <= S3 + 3 or T_H2 <= t <= T_H2 + 2.5 or t >= S5) else 0.15
    MAN.draw(T(*p) @ fac_z(d[0], d[2]), expr=expr, eyes=1.2 if t > S3 else 1.0)

def sparkles(e, t, t0, pos, n=26, dur=1.4, rad=3.0):
    if t < t0 or t > t0 + dur: return
    k = (t - t0) / dur; r = np.random.default_rng(5)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); b = r.uniform(0.3, 1.3)
        p = V(pos[0] + math.cos(a) * rad * k * b, pos[1] + 0.5 + 2.5 * k * r.uniform(0.3, 1.0) - 2.0 * k * k, pos[2] + math.sin(a) * rad * k * b)
        e.draw("sphere", T(*p) @ S(0.24 * (1 - k) + 0.04), ["#ffe066", "#7ff7ff", "#ff7bd5", "#9bf6a2"][i % 4], 1.0, cast=False)

def world(t):
    world_static(eng, t); tree_draw(eng, t); wind_draw(eng, t)
    e_ = eng
    e_.draw("rbox", T(*ROOF0) @ S(3.6, 0.7, 2.8), "#7a2f22", spec=0.1)
    horse_draw(eng, t); robot_draw(eng, t); man_draw(eng, t); kite_draw(eng, t)
    sparkles(eng, t, T_K, KS1, n=16, dur=0.9, rad=1.6)
    sparkles(eng, t, T_L1, PONDB, n=24, dur=1.2, rad=1.6)
    sparkles(eng, t, T_H2, KS2, n=22, dur=1.0, rad=2.0)
    if T_W + T_DESC - 0.3 < t < T_W + T_DESC + 1.8: sparkles(eng, t, T_W + T_DESC - 0.3, KEEP - V(0, 0.8, 0), n=22, dur=1.6, rad=1.8)

ROOF0 = V(-6.0, 2.5, -5.4)
# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
WPS = [
    K(0.0, (9.5, 3.4, 10.5), (2.6, 3.4, -0.5), 54),
    K(S1 + D1 * 0.45, (6.0, 4.2, 6.5), (3.4, 5.0, -0.5), 46),
    K(T_HA + 0.2, (5.0, 2.6, 7.5), (7.0, 1.2, 3.0), 52),
    K(T_F - 0.2, (4.2, 2.2, 6.2), (3.2, 1.8, 0.0), 50),
    K(T_K + 0.5, (8.5, 3.8, 6.5), (4.5, 4.4, -0.5), 54),
    K(T_L1 - 0.2, (9.5, 2.8, 5.5), (12.5, 1.0, 0.3), 54),
    K(S3 - 0.1, (9.0, 2.8, 6.5), (12.5, 0.9, 0.5), 52),
    K(T_RB, (8.8, 2.4, 4.0), (12.0, 1.2, 0.7), 50),
    K(T_TH, (9.2, 2.6, 3.4), (11.0, 2.0, 0.4), 48),
    K(T_TH + 1.0, (7.5, 4.6, 5.5), (4.5, 5.8, 0.0), 56),
    K(T_H2 - 0.1, (6.0, 5.4, 3.2), (3.0, 6.5, 0.0), 46),
    K(T_H2 + 1.0, (6.5, 5.8, 4.4), (3.0, 6.4, -0.5), 54),
    K(S4, (0.5, 4.6, 3.5), (3.0, 6.3, -0.5), 52),
    K(T_W - 0.2, (9.0, 3.2, 8.5), (3.8, 4.4, 1.0), 56),
    K(T_W + 1.6, (6.5, 3.4, 8.0), (3.2, 3.6, 3.0), 52),
    K(T_W + T_DESC, (4.8, 2.6, 8.4), (1.8, 2.4, 3.2), 46),
    K(TOTAL + 0.5, (4.2, 2.4, 7.4), (1.8, 2.4, 3.2), 44),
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
    (0.0, "SORUN: UÇURTMA AĞAÇTA", "tırmanmak yok"),
    (S1 + D1 * 0.5, "ÇÖZÜM 1: AT", "ağacı sarssın"),
    (S2, "SORUN: UÇURTMA GÖLETTE", "ağaç sallandı, uçurtma uçtu"),
    (S3, "ÇÖZÜM 2: ROBOT", "ipten çeksin"),
    (S4, "SORUN: YİNE AĞAÇTA", "ne at işe yaradı, ne robot"),
    (S5, "SONUÇ: BEKLEMEK", "rüzgâr dönünce kendi indi"),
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
        center(d, 392, "YARIN 12:00 · UZUN BÖLÜM 10", fnt(54), (56, 189, 248), stroke=4, sfill=(10, 12, 28))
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
def kite_status(t):
    if t < T_K: return "AĞAÇTA", (255, 190, 70)
    if t < T_L1: return "HAVADA", (110, 190, 255)
    if t < T_GR + 0.3: return "GÖLETTE", (110, 190, 255)
    if t < T_H2: return "HAVADA", (110, 190, 255)
    if t < T_W: return "YİNE AĞAÇTA", (255, 90, 90)
    if t < T_W + T_DESC: return "İNİYOR", (74, 222, 128)
    return "ELİNDE!", (74, 222, 128)
def overlays(d, t, e):
    st, col = kite_status(t)
    d.rounded_rectangle((W - 600, 22, W - 30, 92), 20, fill=(20, 24, 44), outline=col, width=4)
    center(d, 34, f"UÇURTMA: {st}", fnt(36), col, x0=W - 600, x1=W - 30, stroke=2)
    kp, _, _ = kite_pos(t)
    if 0.8 < t < T_K: tag(d, e, kp + V(0, 0.6, 0), "UÇURTMA", t, 1.0, off=(-150, -150), col=(255, 190, 70), size=46)
    hp, hd, hm = horse_state(t)
    if hm != "gone" and T_HA < t < T_F + 0.8: tag(d, e, V(hp[0], 3.0, hp[2]), "AT", t, T_HA + 0.2, off=(110, -110))
    if T_F < t < S3:
        bang(d, e, V(3.0, 3.2, 0.9), t, T_F, off=(-140, -10))
        tag(d, e, V(3.4, 1.0, 0.9), "AĞAÇ SALLANDI", t, T_F + 0.2, off=(-230, 130), col=RED)
    if T_L1 < t < S3 + 2.5: tag(d, e, PONDB + V(0, 0.4, 0), "GÖLET", t, T_L1 + 0.2, off=(-150, -150), col=(110, 190, 255), size=44)
    rp, rd, rm = robot_state(t)
    if rm != "off" and T_R0 < t < T_TH + 0.8: tag(d, e, V(rp[0], 3.0, rp[2]), "ROBOT", t, T_R0 + 0.3, off=(120, -90))
    if T_H2 - 0.1 < t < S4 + 2.0:
        bang(d, e, KS2 + V(0, 0.9, 0), t, T_H2, off=(110, -10))
        tag(d, e, KS2 + V(0, -0.4, 0.4), "YİNE TAKILDI", t, T_H2 + 0.2, off=(-190, 150), col=RED, size=46)
    if T_W < t < T_W + 3.0: tag(d, e, V(6.2, 3.2, 1.6), "RÜZGÂR DÖNDÜ", t, T_W + 0.1, off=(0, -120), col=(110, 190, 255), size=46)
    if T_W + T_DESC < t < T_W + T_DESC + 3.2: tag(d, e, KEEP + V(0, 0.5, 0), "İNDİ!", t, T_W + T_DESC, off=(210, -90), col=(80, 240, 160), size=50)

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
def sfx_gush(dur=2.0, g=1.0):
    n = int(dur * SR); r = np.random.default_rng(12); x = r.standard_normal(n)
    lp = np.convolve(x, np.ones(9) / 9, mode="same")
    return (lp * 1.1 * np.minimum(1, np.arange(n) / SR * 6) * np.minimum(1, (dur - np.arange(n) / SR) * 3) * 0.6 * g).astype(np.float32)
def sfx_zap(dur=0.8):
    n = int(dur * SR); t_ = np.arange(n) / SR; r = np.random.default_rng(9); x = r.standard_normal(n)
    return (x * np.exp(-t_ * 4) * (0.6 + 0.4 * np.sin(2 * np.pi * 60 * t_)) * 0.7).astype(np.float32)
for c in CL: put(voice, c["audio"], c["start"])
for t0 in (S1 + D1 * 0.5, S2, S3, S4, S5): put(fx, sfx_whoosh(0.6, 0.5), t0 - 0.3, 0.5)
put(fx, sfx_whoosh(1.8, 0.8), T_HA, 0.6)
put(fx, sfx_noise(0.5, 6, 0.15, 1.0, 3), T_F, 0.9); put(fx, sfx_clank(0.4), T_F + 0.1, 0.4)
put(fx, sfx_boing(0.5), T_K, 0.7)
put(fx, sfx_splash(0.9), T_L1, 0.8)
put(fx, sfx_boing(0.5), T_R0, 0.5)
put(fx, sfx_whoosh(FL2, 1.0), T_TH, 0.7)
put(fx, sfx_noise(0.6, 6, 0.2, 1.0, 5), T_H2, 0.9); put(fx, sfx_clank(0.4), T_H2 + 0.05, 0.5)
put(fx, sfx_pop(0.3), S5 + 0.5, 0.9)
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
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=open("/tmp/uzun9/ffmpeg.err", "w"))
for k in range(NFR):
    fr = render(k / FPS)
    p.stdin.write(np.asarray(fr).tobytes())
    if k % 60 == 0: print("kare", k, "/", NFR, flush=True)
p.stdin.close(); p.wait()
print("video:", vid, round(vid.stat().st_size / 1e6, 1), "MB")

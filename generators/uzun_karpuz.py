"""UZUN BOLUM 10 (yatay 1920x1080, ~45 sn, 3B, komedi, zincirleme): "Karpuz golun ortasinda: nasil alirsin?"
Zincir: at ipten cekince karpuz sudan firlar, kulubenin catisina konar -> robot catiya ziplar, cati coker, karpuz yuvarlanip golete geri gider -> sonuc: ipin ucu basindan beri elindeymis, ipi cekmek yeterdi.
Gercek modeller (calisma aninda indirilir, depoda YOK): Horse (three.js, mirada), RobotExpressive (Tomas Laulhe CC0), erkek karakter man3d.Man (CC0).
Kullanim: python uzun_karpuz.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Kisim: uzun_ucurtma.py uretici dosyasindan turetilmistir."""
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
TMP = Path("/tmp/uzun10_tts"); TMP.mkdir(exist_ok=True)
MDL = Path("/tmp/mdl"); MDL.mkdir(exist_ok=True)
W, H, FPS, SR = 1920, 1080, 30, 44100
RW, RH = (960, 540) if PREV else (1920, 1080)
UZUN_NO = 10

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
    ("fahrettin", "Karpuz gölün ortasında yüzüyor. Yüzmek mi? Asla. O zaman atı koşturup karpuzu ipten çektirirsin.",
     "_Karpuz_ gölün *ortasında* yüzüyor. Yüzmek mi? *Asla.* O zaman _atı_ koşturup karpuzu ipten çektirirsin."),
    ("fahrettin", "Ama at çok hızlı koşar, karpuz sudan fırlar ve kulübenin çatısına konar.",
     "Ama _at_ *çok hızlı* koşar, karpuz sudan fırlar ve *kulübenin* çatısına konar."),
    ("fahrettin", "O zaman robotu gönderirsin. Ama robot çatıya zıplar, çatı çöker ve karpuz yuvarlanıp gölete geri gider.",
     "O zaman _robotu_ gönderirsin. Ama robot çatıya *zıplar,* çatı *çöker* ve karpuz yuvarlanıp *gölete* geri gider."),
    ("fahrettin", "Artık at da işe yaramadı, robot da. Çatı yok, karpuz yine gölette.",
     "Artık *at* da işe yaramadı, *robot* da. Çatı *yok,* karpuz *yine* gölette."),
    ("fahrettin", "Tebrikler! İpi çekmeyi icat ettin. Meğer ipin ucu baştan beri elindeymiş. Sen olsan ne icat ederdin? Yorumlara yaz.",
     "Tebrikler! _İpi_ çekmeyi icat ettin. Meğer *ipin ucu* baştan beri elindeymiş. Sen olsan ne icat ederdin? Yorumlara yaz."),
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
KT = V(3.0, 0.0, -1.5); KTS = 1.5            # dekor agac
T_F = S2 + 0.3                  # ip gerilir, karpuz sudan firlar
T_HA = T_F - 2.2                # at kosmaya baslar
T_L1 = T_F + 2.2                # catiya konar
T_C = S4 - 5.2                  # cati coker
T_RB = T_C - 0.9                # robot zipliyor
T_R0 = S3 + 0.1
T_TG = T_C + 1.05               # karpuz yere iner, yuvarlanmaya baslar
T_W = S5 + 0.4                  # ipi ceker
T_DESC = 3.0
M0 = V(13.4, 0.32, 0.45)        # karpuz gole yuzuyor
MSTART = V(12.3, 0.32, 0.45)    # at ceker, karpuz biraz yaklasir
RTOP = V(-6.2, 3.45, -5.4)      # catinin ustu
MANP = V(6.9, 0, 3.6)
HAND0 = V(7.4, 1.4, 3.3)
KEEP = V(8.2, 0.55, 3.3)
ROLL = [(T_TG, V(-3.4, 0.55, -4.9)), (T_TG + 1.0, V(2.4, 0.55, -4.4)), (T_TG + 1.5, V(4.6, 0.55, -3.3)), (T_TG + 2.2, V(5.0, 0.55, 0.6)),
        (T_TG + 2.7, V(5.5, 0.55, 2.3)), (T_TG + 3.2, V(8.2, 0.55, 1.8)), (T_TG + 3.6, V(10.6, 0.5, 1.9)), (T_TG + 4.0, V(12.2, 0.4, 1.8)), (T_TG + 4.45, M0)]
T_L2 = ROLL[-1][0]
PULL = [(T_W, M0), (T_W + 0.7, V(12.0, 0.5, 1.0)), (T_W + T_DESC, KEEP)]
print("HA %.1f F %.1f L1 %.1f | S3 %.1f R0 %.1f RB %.1f C %.1f TG %.1f L2 %.1f | S4 %.1f | S5 %.1f W %.1f TOTAL %.1f" % (T_HA, T_F, T_L1, S3, T_R0, T_RB, T_C, T_TG, T_L2, S4, S5, T_W, TOTAL))
assert T_HA > S1 + 0.5 and T_L1 < S3 - 0.1 and T_RB - T_R0 > 2.0 and T_L2 < S4 + 0.6, "zamanlama"
PONDB = M0

def _roll_table(P, t0, t1, n=500):
    ts = np.linspace(t0, t1, n); pts = [path_at(P, t) for t in ts]; s = [0.0]
    for i in range(1, n): s.append(s[-1] + float(np.linalg.norm((pts[i] - pts[i - 1]) * V(1, 0, 1))))
    return ts, np.array(s)
RT1 = _roll_table(ROLL, T_TG, T_L2)
RT2 = _roll_table(PULL, T_W, T_W + T_DESC)
def melon_state(t):
    """(konum, yon vektoru, yuvarlanma acisi, ekstra donme (havada))"""
    fwd = V(0, 0, 1)
    if t < T_F:
        k = ease(seg(t, T_HA + 0.4, T_F))
        return lerp_v(M0, MSTART, k) + V(0, 0.04 * math.sin(t * 3), 0), fwd, 0.0, 0.0
    if t < T_L1:
        k = seg(t, T_F, T_L1); return ballistic(MSTART, RTOP, k, 6.5), fwd, 0.0, k * 11
    if t < T_C + 0.15: return RTOP, fwd, 0.0, 0.0
    if t < T_TG:
        k = seg(t, T_C + 0.15, T_TG); return ballistic(RTOP, ROLL[0][1], ease(k * 0.8 + 0.2 * k * k), 0.3), fwd, 0.0, k * 3
    if t < T_L2:
        p = path_at(ROLL, t); q = path_at(ROLL, t + 0.05); d = q - p; d = V(d[0], 0, d[2])
        n = np.linalg.norm(d); d = d / n if n > 1e-4 else fwd
        return p, d, float(np.interp(t, RT1[0], RT1[1])) / 0.55, 0.0
    if t < T_W: return M0 + V(0, 0.04 * math.sin(t * 3), 0), fwd, 0.0, 0.0
    if t < T_W + T_DESC:
        p = path_at(PULL, t); q = path_at(PULL, t + 0.05); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d); d = d / n if n > 1e-4 else fwd
        return p, d, float(np.interp(t, RT2[0], RT2[1])) / 0.55, 0.0
    return KEEP, fwd, float(RT2[1][-1]) / 0.55, 0.0
def kite_pos(t): return melon_state(t)[0], 0.0, 0.0

def kite_draw(e, t):
    p, d, ang, spin = melon_state(t)
    M = T(*p) @ fac_z(d[0], d[2]) @ Rx(ang) @ Rz(spin) @ Rx(spin * 0.7)
    e.draw("sphere", M @ S(1.1, 1.0, 1.0), "#34a853", spec=0.35)
    for a in (0.0, 0.5, 1.0, 1.5, 2.1, 2.6):
        e.draw("sphere", M @ Ry(a) @ S(1.11, 1.01, 0.12), "#1b6b2c", spec=0.2, cast=False)
    e.draw("sphere", M @ T(0, 0.5, 0) @ S(0.16, 0.1, 0.16), "#5a3d1f", cast=False)
    # elin ipi (beyaz): elden karpuza
    n = 14; pts = []
    pull = T_W + 0.6 < t < T_W + T_DESC + 0.2
    far = np.linalg.norm(p - HAND0)
    sag = 0.04 if pull else (0.3 if (t < T_F or T_L2 <= t < T_W) else 0.9)
    for i in range(n + 1):
        u = i / n; q = lerp_v(HAND0, p, u); q = q - V(0, sag * 4 * u * (1 - u) * min(4.0, far * 0.35), 0)
        q[1] = max(q[1], 0.07); pts.append(q)
    for a, b in zip(pts[:-1], pts[1:]): line(e, a, b, 0.02, "#f4f4f4")
    # atin ipi (kahverengi): attan karpuza
    if T_HA < t < T_F + 1.4:
        hp, hd, hm = horse_state(t)
        if hm != "gone":
            a0 = V(hp[0] - hd[0] * 0.9, 1.1, hp[2] - hd[2] * 0.9)
            hn = 12; hp_ = []
            for i in range(hn + 1):
                u = i / hn; q = lerp_v(a0, p, u) - V(0, 0.35 * 4 * u * (1 - u), 0); q[1] = max(q[1], 0.1); hp_.append(q)
            for a, b in zip(hp_[:-1], hp_[1:]): line(e, a, b, 0.045, "#a67c3d")

def tree_draw(e, t):
    tx, tz = KT[0], KT[2]; ts = KTS
    e.draw("cyl", T(tx, 1.2 * ts, tz) @ S(0.55 * ts, 2.4 * ts, 0.55 * ts), "#7b5a3a")
    e.draw("sphere", T(tx, 3.2 * ts, tz) @ S(3.0 * ts, 2.6 * ts, 3.0 * ts), "#2f8f4a")
    e.draw("sphere", T(tx + 0.6 * ts, 4.0 * ts, tz - 0.3 * ts) @ S(2.0 * ts, 1.8 * ts, 2.0 * ts), "#3aa856")
    e.draw("sphere", T(tx - 0.9 * ts, 3.4 * ts, tz + 0.4 * ts) @ S(1.6 * ts, 1.4 * ts, 1.6 * ts), "#3aa856")

def roof_state(t):
    k = ease(seg(t, T_C, T_C + 0.7))
    shake = 0.04 * math.sin(t * 40) * seg(t, T_RB + 0.6, T_C) if t < T_C else 0.0
    return 0.95 * k, 0.4 * k + shake
def wind_draw(e, t): pass

def robot_state(t):
    RW0 = V(-5.3, 0, -2.6); LAND = V(-6.0, 2.85, -5.4); GR = V(-3.0, 0, -2.4)
    if t < T_R0: return V(3.0, 0, 6.8), V(-1, 0, -0.5), "off"
    if t < T_RB:
        P = [(T_R0, V(3.0, 0, 6.8)), (lerp(T_R0, T_RB, 0.5), V(-1.0, 0, 1.0)), (T_RB, RW0)]
        p = path_at(P, t); q = path_at(P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
        return p, (d / n if n > 0.01 else V(-1, 0, -0.5)), "walk"
    if t < T_C:
        k = seg(t, T_RB, T_C); return ballistic(RW0, LAND, k, 1.9), V(-0.2, 0, -1.0), "jump"
    if t < T_C + 0.7:
        dr, _ = roof_state(t); return V(LAND[0], LAND[1] - dr, LAND[2]), V(-0.2, 0, -1.0), "ride"
    if t < T_C + 1.6:
        k = seg(t, T_C + 0.7, T_C + 1.6); return ballistic(V(LAND[0], LAND[1] - 0.95, LAND[2]), GR, k, 1.0), V(0.5, 0, 1.0), "jump"
    return GR, V(0.5, 0, 1.0), "dizzy"
def robot_draw(e, t):
    p, d, mode = robot_state(t)
    if mode == "off": return
    bob = wob = 0.0; lean = 0.0
    if mode == "walk": bob = 0.1 * abs(math.sin(t * 11)); wob = 0.07 * math.sin(t * 11)
    if mode == "jump": lean = -0.3; wob = 0.1 * math.sin(t * 9)
    if mode == "ride": wob = 0.25 * math.sin(t * 15)
    if mode == "dizzy": wob = 0.12 * math.sin(t * 3)
    e.draw_mesh("robot", T(p[0], p[1] + bob, p[2]) @ fac_z(d[0], d[2]) @ Rz(wob) @ Rx(lean), spec=0.2, tint=(1.6, 1.6, 1.6))

HORSE_P = [(T_HA, V(11.8, 0, 3.4)), (T_F, V(6.0, 0, 1.0)), (T_F + 1.2, V(-1.0, 0, -0.6)), (T_F + 2.6, V(-12.0, 0, -2.5))]
def horse_state(t):
    if t < T_HA or t > T_F + 2.6: return V(15, 0, 9), V(-1, 0, 0), "gone"
    p = path_at(HORSE_P, t); q = path_at(HORSE_P, t + 0.2); d = q - p; d = V(d[0], 0, d[2]); n = np.linalg.norm(d)
    return p, (d / n if n > 0.01 else V(0, 0, -1)), "run"
def horse_draw(e, t):
    p, d, mode = horse_state(t)
    if mode == "gone": return
    bob = 0.18 * abs(math.sin(t * 12))
    e.draw_mesh("horse", T(p[0], bob, p[2]) @ fac_z(d[0], d[2]), spec=0.1)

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

def world(t):
    world_static(eng, t); tree_draw(eng, t)
    e_ = eng
    rd, rt = roof_state(t)
    e_.draw("rbox", T(ROOF0[0], ROOF0[1] - rd, ROOF0[2]) @ Rz(rt) @ S(3.6, 0.7, 2.8), "#7a2f22", spec=0.1)
    horse_draw(eng, t); robot_draw(eng, t); man_draw(eng, t); kite_draw(eng, t)
    sparkles(eng, t, T_F, MSTART, n=18, dur=0.9, rad=1.6)
    sparkles(eng, t, T_L1, RTOP, n=22, dur=1.1, rad=1.8)
    sparkles(eng, t, T_C, V(-6.0, 2.0, -5.4), n=26, dur=1.2, rad=2.6)
    sparkles(eng, t, T_L2, M0, n=22, dur=1.0, rad=1.8)
    if T_W + T_DESC - 0.3 < t < T_W + T_DESC + 1.8: sparkles(eng, t, T_W + T_DESC - 0.3, KEEP - V(0, 0.3, 0), n=22, dur=1.6, rad=1.8)

ROOF0 = V(-6.0, 2.5, -5.4)
# ---------------- kamera ----------------
def K(t, eye, tgt, fov): return (t, V(*eye), V(*tgt), float(fov))
WPS = [
    K(0.0, (5.0, 3.0, 9.8), (10.5, 0.9, 1.4), 56),
    K(S1 + D1 * 0.45, (8.0, 2.4, 6.6), (12.4, 0.8, 0.6), 48),
    K(T_HA + 0.2, (8.6, 2.5, 7.2), (9.8, 1.2, 2.4), 52),
    K(T_F - 0.2, (9.0, 2.6, 5.4), (10.5, 1.0, 1.2), 52),
    K(T_F + 0.5, (6.4, 4.2, 6.8), (3.0, 4.5, -1.5), 60),
    K(T_L1 - 0.4, (-0.8, 4.4, 2.6), (-6.0, 3.6, -5.2), 56),
    K(S3 - 0.1, (-0.4, 3.8, 1.8), (-6.0, 3.0, -5.2), 52),
    K(T_RB - 0.2, (-1.0, 2.4, 0.4), (-5.3, 1.4, -3.2), 52),
    K(T_C + 0.1, (-1.8, 4.0, -0.6), (-5.9, 2.6, -5.2), 50),
    K(T_TG + 0.6, (-0.4, 3.0, 0.2), (0.5, 0.8, -4.4), 54),
    K(T_TG + 2.2, (2.5, 3.4, 6.2), (5.2, 0.8, 1.0), 54),
    K(T_L2 - 0.6, (8.8, 2.6, 6.2), (11.8, 0.7, 1.4), 52),
    K(S4 + 0.3, (8.4, 3.0, 6.6), (11.6, 0.8, 1.0), 50),
    K(T_W - 0.2, (9.5, 2.8, 7.6), (10.6, 1.0, 2.0), 56),
    K(T_W + 1.6, (5.2, 2.4, 8.0), (8.4, 1.0, 2.6), 52),
    K(T_W + T_DESC, (5.2, 2.2, 7.4), (7.6, 1.3, 3.3), 46),
    K(TOTAL + 0.5, (5.0, 2.0, 6.8), (7.5, 1.3, 3.3), 44),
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
    (0.0, "SORUN: KARPUZ GÖLDE", "yüzmek yok"),
    (S1 + D1 * 0.5, "ÇÖZÜM 1: AT", "ipten çektirelim"),
    (S2, "SORUN: KARPUZ ÇATIDA", "at çok hızlı koştu"),
    (S3, "ÇÖZÜM 2: ROBOT", "çatıdan indirsin"),
    (S4, "SORUN: YİNE GÖLETTE", "ne at işe yaradı, ne robot"),
    (S5, "SONUÇ: İPİ ÇEKMEK", "ipin ucu elindeymiş"),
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
        center(d, 392, "YARIN 12:00 · UZUN BÖLÜM 11", fnt(54), (56, 189, 248), stroke=4, sfill=(10, 12, 28))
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
    if t < T_F: return "GÖLDE", (110, 190, 255)
    if t < T_L1: return "HAVADA", (110, 190, 255)
    if t < T_C + 0.15: return "ÇATIDA", (255, 190, 70)
    if t < T_TG: return "DÜŞÜYOR", (255, 90, 90)
    if t < T_L2: return "YUVARLANIYOR", (255, 90, 90)
    if t < T_W: return "YİNE GÖLDE", (255, 90, 90)
    if t < T_W + T_DESC: return "GELİYOR", (74, 222, 128)
    return "ELİNDE!", (74, 222, 128)
def overlays(d, t, e):
    st, col = kite_status(t)
    d.rounded_rectangle((W - 640, 22, W - 30, 92), 20, fill=(20, 24, 44), outline=col, width=4)
    center(d, 34, f"KARPUZ: {st}", fnt(36), col, x0=W - 640, x1=W - 30, stroke=2)
    kp, _, _ = kite_pos(t)
    if 0.8 < t < T_F: tag(d, e, kp + V(0, 0.7, 0), "KARPUZ", t, 1.0, off=(-150, -150), col=(110, 230, 120), size=46)
    hp, hd, hm = horse_state(t)
    if hm != "gone" and T_HA < t < T_F + 0.8: tag(d, e, V(hp[0], 3.0, hp[2]), "AT", t, T_HA + 0.2, off=(110, -110))
    if T_L1 < t < T_C:
        bang(d, e, RTOP + V(0, 0.8, 0), t, T_L1, off=(-130, -10))
        tag(d, e, RTOP + V(0, -0.3, 0.4), "KARPUZ ÇATIDA", t, T_L1 + 0.2, off=(-230, 150), col=RED, size=44)
    rp, rd, rm = robot_state(t)
    if rm != "off" and T_R0 < t < T_C + 0.5: tag(d, e, V(rp[0], rp[1] + 3.0, rp[2]), "ROBOT", t, T_R0 + 0.3, off=(120, -90))
    if T_C < t < S4 - 0.6:
        bang(d, e, V(-6.0, 3.3, -5.4), t, T_C, off=(130, -10))
        tag(d, e, V(-6.0, 1.6, -4.2), "ÇATI ÇÖKTÜ", t, T_C + 0.2, off=(190, 150), col=RED, size=46)
    if T_L2 < t < T_W: tag(d, e, M0 + V(0, 0.5, 0), "YİNE GÖLETTE", t, T_L2 + 0.1, off=(-150, -150), col=(110, 190, 255), size=44)
    if T_W - 0.1 < t < T_W + 2.6: tag(d, e, HAND0 + V(0, 0.2, 0), "İP ELİNDEYDİ", t, T_W + 0.1, off=(-60, -170), col=(80, 240, 160), size=48)
    if T_W + T_DESC < t < T_W + T_DESC + 3.2: tag(d, e, KEEP + V(0, 0.6, 0), "GELDİ!", t, T_W + T_DESC, off=(200, -100), col=(80, 240, 160), size=50)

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
put(fx, sfx_boing(0.5), T_F, 0.7); put(fx, sfx_splash(0.9), T_F, 0.8)
put(fx, sfx_noise(0.5, 6, 0.15, 1.0, 3), T_L1, 0.9); put(fx, sfx_clank(0.4), T_L1 + 0.1, 0.4)
put(fx, sfx_boing(0.5), T_RB, 0.5)
put(fx, sfx_noise(0.9, 6, 0.3, 1.0, 5), T_C, 1.0); put(fx, sfx_clank(0.4), T_C + 0.05, 0.5)
put(fx, sfx_whoosh(3.0, 0.8), T_TG + 0.5, 0.5)
put(fx, sfx_splash(0.9), T_L2 - 0.2, 0.8)
put(fx, sfx_whoosh(2.0, 0.8), T_W, 0.6)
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
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=open("/tmp/uzun10/ffmpeg.err", "w"))
for k in range(NFR):
    fr = render(k / FPS)
    p.stdin.write(np.asarray(fr).tobytes())
    if k % 60 == 0: print("kare", k, "/", NFR, flush=True)
p.stdin.close(); p.wait()
print("video:", vid, round(vid.stat().st_size / 1e6, 1), "MB")

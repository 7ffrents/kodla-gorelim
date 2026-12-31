"""Thunderbolt 1003T "nasil yaparsin" videosu (dikey 1080x1920, 24 fps). Metin: Muhammed'in yazdigi, AYNEN (thunderbolt_units.py).
Yok: ust bar, baslik bandi, sayac. Var: yalniz alttaki kucuk kelime kelime altyazi.
Kullanim:
  python thunderbolt_video.py plan                      # sure/zaman cizelgesi yazdir
  python thunderbolt_video.py still BIRIM_ADI SANIYE out.png [yariCozunurluk]   # tek kare
  python thunderbolt_video.py part K N OUT.mp4          # kareleri N parcaya bol, K. parcayi render et (sessiz)
  python thunderbolt_video.py audio OUT.wav             # ses kanali
"""
import sys, os, glob, math, wave, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine3d import Engine, T, S as Sc, Rx, Ry, Rz, post
from thunderbolt_units import UNITS

W, H, FPS = 1080, 1920, 24
THB = "/tmp/thb"
GAP, LEAD, TAIL = 0.18, 0.04, 0.12
SYNTH_DUR = {"vu2": 3.9}
POLE = 4.6


def cl(x, a=0.0, b=1.0): return max(a, min(b, x))
def sm(x): x = cl(x); return x * x * (3 - 2 * x)
def lerp(a, b, t): return a + (b - a) * t
def v3(a, b, t): return tuple(lerp(a[i], b[i], t) for i in range(3))
def orb(c, r, h, a0, a1, u):
    a = lerp(a0, a1, u); return (c[0] + r * math.sin(a), c[1] + h, c[2] + r * math.cos(a))
def heading(dx, dz): return math.atan2(dx, dz)


# ---------------------------------------------------------------- zaman cizelgesi
def read_wav(path):
    with wave.open(path, "rb") as w:
        n = w.getnframes(); sr = w.getframerate(); ch = w.getnchannels()
        x = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1: x = x.reshape(-1, ch).mean(1)
    return x, sr


def trim(x, sr):
    """Bastaki/sondaki sessizligi ve sondaki dusuk uğultuyu kirp (50 ms RMS penceresi)."""
    w = int(0.05 * sr); n = len(x) // w
    if n < 4: return x
    rms = np.sqrt((x[:n * w].reshape(n, w) ** 2).mean(1)); ref = np.percentile(rms, 95)
    idx = np.where(rms > 0.12 * ref)[0]
    if len(idx) == 0: return x
    s0 = max(0, idx[0] * w - int(LEAD * sr)); s1 = min(len(x), (idx[-1] + 1) * w + int(TAIL * sr))
    return x[s0:s1]


def build_plan(units=None, thb=None):
    plan = []; t = 0.0
    units = units or UNITS; thb = thb or THB
    for i, (key, tts, cap) in enumerate(units):
        if tts is None:
            dur = SYNTH_DUR.get(key, 3.0); wav = None
        else:
            fs = glob.glob(f"{thb}/u*_{key}.wav")
            if not fs:
                if not os.environ.get("ALLOW_MISSING"): raise SystemExit(f"ses yok: {key}")
                dur, wav = 3.0, None
            else:
                x, sr = read_wav(sorted(fs)[0]); x = x if os.path.exists(f"{thb}/edges.json") else trim(x, sr); dur = len(x) / sr; wav = x
        plan.append(dict(i=i, key=key, cap=cap, t0=t, dur=dur, wav=wav))
        t += dur + GAP
    total = t + 1.6
    return plan, total


def unit_at(plan, t):
    for p in reversed(plan):
        if t >= p["t0"] - 1e-9: return p
    return plan[0]


# ---------------------------------------------------------------- dunya
class G: pass
g = G()

HOUSES = [(-10, -8), (9, -11), (-15, 2), (14, 0), (-9, 10), (10, 9), (0, -16), (-3, 16)]
WALLS = ["#e8d9b8", "#d8c3a5", "#c9d6c0", "#e6c9c9", "#d9d9c4", "#cdd7e6", "#efe2c4", "#d6c5b5"]
ROOFS = ["#b5502e", "#8c3b2a", "#a04a3a", "#6f4e37", "#9a4b32", "#7a3b2e", "#b0603a", "#8f4a3a"]
TREES = [(-5, -4, 4.0), (6, -5, 3.4), (-12, 6, 3.8), (12, 5, 4.4), (-6, 13, 3.6), (4, 13, 3.9), (-17, -6, 4.2), (17, -7, 3.7), (3, -13, 3.5), (-14, 14, 3.9)]


def hpose(i):
    x, z = HOUSES[i]; return T(x, 0, z) @ Ry(math.atan2(-x, -z))


def ground(E, col="#6f9a4a"):
    E.draw("cyl", T(0, -0.15, 0) @ Sc(160, 0.3, 160), col, mat=7, spec=0.05)
    E.draw("cyl", T(0, 0.01, 0) @ Sc(7.5, 0.04, 7.5), "#b8ad98", spec=0.05, cast=False)   # meydan


def house(E, M, wall, roof):
    E.draw("rbox", M @ T(0, 1.1, 0) @ Sc(4.0, 2.2, 3.4), wall, spec=0.05)
    E.draw("rbox", M @ T(0, 2.2, 0) @ Rz(math.pi / 4) @ Sc(1.3, 1.3, 3.3), wall, spec=0.05)
    for sg in (1, -1):
        E.draw("box", M @ T(-sg * 1.0, 2.87, 0) @ Rz(sg * 0.5) @ Sc(2.7, 0.16, 3.9), roof, mat=8, spec=0.1)
    for sx in (-1, 1):
        E.draw("box", M @ T(sx * 1.25, 1.4, 1.72) @ Sc(0.75, 0.75, 0.08), "#2a3b52", spec=0.4)
        E.draw("box", M @ T(sx * 1.25, 1.4, 1.74) @ Sc(0.85, 0.07, 0.06), "#f4f1ea", cast=False)
    E.draw("box", M @ T(0, 0.8, 1.72) @ Sc(0.85, 1.6, 0.08), "#6b4a2f", spec=0.1)
    E.draw("box", M @ T(1.2, 3.3, -0.9) @ Sc(0.45, 1.3, 0.45), "#8a5a44")


def rubble(E, M, seed, wall, roof):
    r = np.random.RandomState(seed)
    E.draw("box", M @ T(0, 0.06, 0) @ Sc(4.3, 0.12, 3.7), "#8a8a84")
    for i in range(14):
        x, z, y = r.uniform(-2.6, 2.6), r.uniform(-2.3, 2.3), r.uniform(0.1, 0.35)
        col = [wall, roof, "#7b5a3a", "#9c9a94"][i % 4]
        sz = r.uniform(0.3, 1.1, 3) * np.array([1.0, 0.5, 1.0])
        E.draw("box", M @ T(x, y, z) @ Ry(r.uniform(0, 6.28)) @ Rz(r.uniform(-.5, .5)) @ Rx(r.uniform(-.5, .5)) @ Sc(*sz), col, mat=8 if col == roof else 0)
    E.draw("box", M @ T(-1.7, 0.7, -1.5) @ Ry(0.2) @ Rz(0.12) @ Sc(1.6, 1.4, 0.2), wall)


def tree(E, x, z, h):
    E.draw("cyl", T(x, h * 0.2, z) @ Sc(0.35, h * 0.4, 0.35), "#6b4a2f")
    E.draw("sphere", T(x, h * 0.62, z) @ Sc(h * 0.62, h * 0.55, h * 0.62), "#3f7d3a", spec=0.05)
    E.draw("sphere", T(x + 0.3, h * 0.88, z - 0.2) @ Sc(h * 0.42, h * 0.4, h * 0.42), "#4b8f43", spec=0.05)


def trees(E):
    for x, z, h in TREES: tree(E, x, z, h)


def tornado(E, pos, t, k=1.0, alpha=0.45):
    for i in range(18):
        y = i * 1.9 * k; r = (0.9 + i * 0.55) * k
        wob = math.sin(t * 2.0 + i * 0.5) * 0.35 * k * (i / 6.0); a = t * 3 + i * 0.7
        E.draw("torus", T(pos[0] + wob * math.cos(a), y, pos[2] + wob * math.sin(a)) @ Sc(r * 2.0, 0.9 * k, r * 2.0),
               "#6b6f73" if i % 2 else "#85817a", alpha=alpha, depth_write=False, cast=False)
    for j in range(14):
        a = t * 2.6 + j * 0.9; yy = (j * 2.3 + t * 3) % (17 * 1.9 * k); rr = (0.9 + yy / 1.9 * 0.55) * k * 1.1
        E.draw("box", T(pos[0] + rr * math.cos(a), yy, pos[2] + rr * math.sin(a)) @ Ry(a) @ Rz(a * 2) @ Sc(0.5 * k, 0.15 * k, 0.9 * k), ["#7b5a3a", "#a04a3a", "#d8c3a5"][j % 3], cast=False)


def village(E, mode, tl=0.0, tor=None):
    """mode: intact | ruin | storm (evler tek tek savrulur)."""
    ground(E); trees(E)
    for i in range(len(HOUSES)):
        M = hpose(i)
        if mode == "intact":
            house(E, M, WALLS[i], ROOFS[i])
        elif mode == "ruin":
            rubble(E, M, i, WALLS[i], ROOFS[i])
        else:
            d = 0.25 + 0.17 * i; p = sm((tl - d) / 1.25)
            if p <= 0: house(E, M, WALLS[i], ROOFS[i])
            else:
                rubble(E, M, i, WALLS[i], ROOFS[i])
                if p < 1:
                    x, z = HOUSES[i]; tx, tz = tor
                    a = p * 5.0 + i
                    pos = (lerp(x, tx + 2.5 * math.cos(a), p), 1.2 + 9.0 * math.sin(p * math.pi) + 6 * p, lerp(z, tz + 2.5 * math.sin(a), p))
                    house(E, T(*pos) @ Ry(p * 7 + i) @ Rz(p * 2.5) @ Rx(p * 1.8), WALLS[i], ROOFS[i])


def pole(E, h):
    E.draw("cyl", T(0, 0.2, 0) @ Sc(1.7, 0.4, 1.7), "#8d8d88", spec=0.1)
    E.draw("cyl", T(0, 0.4 + (h - 0.4) / 2, 0) @ Sc(0.30, h - 0.4, 0.30), "#9a948a", spec=0.2)
    E.draw("cyl", T(0, 0.5, 0) @ Sc(0.5, 0.2, 0.5), "#7d7a74", spec=0.1)


def stage_floor(E, col="#c9d3dc"):
    E.draw("cyl", T(0, -0.1, 0) @ Sc(20, 0.2, 20), col, spec=0.25)


def rings(E, Mouth, t, n=5, speed=1.6, base=0.9, grow=5.0, dist=4.0, col="#ffd27a", alpha=0.6):
    for k in range(n):
        ph = ((t * speed) + k / n) % 1.0; sc = base + ph * grow
        E.draw("torus", Mouth @ T(0, 0, ph * dist) @ Rx(math.pi / 2) @ Sc(sc, sc, sc * 0.6), col, emissive=1.0, alpha=min(1.0, alpha * 1.15) * (1 - ph * ph), depth_write=False, cast=False)


# ---------------------------------------------------------------- siren (hikaye) montaji
def story(S, h, head, stage, motor_slide=0.0, drum_scale=1.0, horn_slide=0.0, light=None, ctrl_top=False, jitter=0.0):
    """stage: 0 yalniz direk+rotator, 1 tepsi, 2 +tambur+motor, 3 +korna. Doner D (tambur matrisi) veya None."""
    E = S.E; sr = g.siren
    M = T(jitter, h, 0)
    E.draw_mesh("siren_rot", M, spec=0.25)
    Hm = M @ T(0, 0.34, 0) @ Ry(head)
    if stage >= 1:
        E.draw("cyl", Hm @ T(0, 0.045, 0) @ Sc(2.6, 0.09, 2.6), "#c7ccd1", spec=0.5)
        for k in range(4):
            E.draw("box", Hm @ Ry(k * math.pi / 2 + 0.4) @ T(0, 0.095, 0) @ Sc(2.4, 0.02, 0.16), "#e0723a", cast=False)
    if motor_slide < 1.0 or stage >= 1:
        ms = 1.0 if stage >= 1 and motor_slide <= 0 else motor_slide
    D = None
    if stage >= 2:
        D = Hm @ T(0, 0.48, 0) @ Sc(drum_scale)
        E.draw_mesh("siren_drum", D, spec=0.45); E.draw_mesh("siren_motor", D, spec=0.2)
        sr.drum_detail(D, None)
        if stage >= 3:
            E.draw_mesh("siren_horn", D @ T(0, 0, horn_slide), spec=0.55)
        if light is not None:
            for sgn, c in ((-1, "#ff2a2a"), (1, "#2a6bff")):
                on = 1.0 if light == sgn else 0.12
                E.draw("sphere", D @ T(sgn * 0.14, 0.43, 0.30) @ Sc(0.16), c, emissive=on, cast=False)
    return D


def motor_side(S, h, head, slide):
    """Tepsiyi donduren motor (rotator yaninda, yandan kayarak girer)."""
    E = S.E
    M = T(0, h, 0)
    if slide < 1.0 or True:
        E.draw_mesh("siren_motor", M @ T(0.45 + (1 - slide) * 3.5, 0.17, 0) @ Ry(-math.pi / 2) @ T(0, 0, 0.12), spec=0.2)
        if slide > 0.95:
            E.draw("cyl", M @ T(0.4, 0.17, 0) @ Rz(math.pi / 2) @ Sc(0.10, 0.3, 0.10), "#8a8f94", spec=0.5)


# ---------------------------------------------------------------- kesit makine (tambur ici)
def cut_machine(S, Mm, plates=1.0, inner=1.0, shaft=0.0, motor=0.0, spin=0.0, alpha=0.26, shell=True):
    E = S.E
    for k in range(6):
        pk = sm(plates * 1.6 - k * 0.12); r = lerp(1.4, 0.335, pk)
        a = k * math.pi / 3 + 0.2
        E.draw("box", Mm @ T(0, 0, 0.24) @ Rz(a) @ T(r, 0, 0) @ Sc(0.07, 0.19, 0.56), "#c1403a", spec=0.2)
    Mi = Mm @ T(0, 0, 0.24 + lerp(2.6, 0.0, sm(inner)))
    E.draw("cyl", Mi @ Rx(math.pi / 2) @ Sc(0.56, 0.62, 0.56), "#b7bec5", spec=0.5)
    for k in range(10):
        E.draw("box", Mi @ Rz(spin + k * 2 * math.pi / 10) @ T(0.28, 0, 0) @ Sc(0.09, 0.13, 0.34), "#f2dfa4", spec=0.1)
    if shaft > 0:
        L = 0.85 * sm(shaft)
        E.draw("cyl", Mm @ T(0, 0, -0.07 - L / 2) @ Rx(math.pi / 2) @ Sc(0.07, L, 0.07), "#d0d4d8", spec=0.7)
    if motor > 0:
        E.draw_mesh("siren_motor", Mm @ T(0, 0, -(1 - sm(motor)) * 2.8), spec=0.2)
    for z in (0.60, -0.12):
        E.draw("torus", Mm @ T(0, 0, z) @ Rx(math.pi / 2) @ Sc(0.80, 0.5, 0.80), "#9aa5ad", spec=0.4)
    if shell:
        E.draw("cyl", Mm @ T(0, 0, 0.24) @ Rx(math.pi / 2) @ Sc(0.78, 0.72, 0.78), "#d6e6ff", alpha=alpha + 0.12, depth_write=False, cast=False)


# ---------------------------------------------------------------- insanlar
def mk_men(E):
    from man3d import Man
    g.hero = Man(E, "hero")
    g.kids = [Man(E, f"kid{i}", height=1.2, sweater=a, pants=b) for i, (a, b) in enumerate((("#2a9d8f", "#264653"), ("#e9c46a", "#6d597a"), ("#f4a261", "#355070")))]
    g.adults = [Man(E, f"ad{i}", height=1.72, sweater=a, pants=b) for i, (a, b) in enumerate((("#8ecae6", "#023047"), ("#b5838d", "#4a4e69"), ("#90be6d", "#3d405b")))]


def to_char(pos, yaw, target):
    d = np.asarray(target, float) - np.asarray(pos, float)
    c, s = math.cos(-yaw), math.sin(-yaw)
    return np.array([c * d[0] + s * d[2], d[1], -s * d[0] + c * d[2]])


def pose(m, look=(0, 0), L=None, R=None, walk=None):
    if walk is not None: m.walk(walk)
    else:
        m.stand()
        if L is None and R is None: m.arms_down()
    m.look(*look)
    if L is not None or R is not None: m.pose_arms(left=L, right=R)
    m.push()


def draw_man(m, pos, yaw, expr=0.4, eyes=1.0, look=(0, 0), lift=0.0):
    m.draw(T(pos[0], pos[1] + lift, pos[2]) @ Ry(yaw), expr=expr, eyes=eyes, look=look)


ARMS_UP = ((0.25, 0.52, 0.12), (-0.25, 0.52, 0.12))
ARMS_FWD = ((0.12, -0.02, 0.52), (-0.12, -0.02, 0.52))
ARMS_HOLD = ((0.20, -0.30, 0.46), (-0.20, -0.30, 0.46))
CHIN = ((0.0, -0.58, 0.04), (-0.10, 0.20, 0.36))
SHRUG = ((0.34, -0.2, 0.16), (-0.34, -0.2, 0.16))
FIST_R = (None, (-0.1, 0.5, 0.22))
SCRATCH = (None, (-0.12, 0.40, 0.14))


# ---------------------------------------------------------------- sahneler
class Sc_:   # sahne durumu
    pass


def cam(S, eye, tgt, fov=62, bg="#9cc3e6", ctr=(0, 2, 0), ext=14.0):
    S.cam_ = (eye, tgt, fov, bg); S.ctr = ctr; S.ext = ext


SKY_DAY, SKY_GREY, SKY_STORM = "#9cc3e6", "#8d9aa8", "#4a525e"
STAGE_BG = "#6f8196"


def U_firtina(S):
    tl, d = S.tl, S.d
    tor = (lerp(-3, 3, S.u), -34 + 28 * sm(S.u * 1.1))
    cam(S, v3((1.0, 3.0, 7.0), (-1.0, 4.5, 2.0), sm(S.u)), (0, 3.5, -12), 72, SKY_STORM, ctr=(0, 2, -4), ext=26)
    if S.pose: return
    village(S.E, "storm", tl, tor); tornado(S.E, (tor[0], 0, tor[1]), tl, 1.3)


def U_sorun1(S):
    tl = S.tl
    cam(S, orb((0, 0, 0), 5.5 - 1.2 * S.u, 1.7, 0.2, -0.5, S.u), (0, 1.2, 0), 58, SKY_GREY, ctr=(0, 1, 0), ext=9)
    if S.pose: pose(g.hero, look=(0, -0.2), L=SHRUG[0], R=SHRUG[1]); return
    village(S.E, "ruin"); draw_man(g.hero, (0, 0, 0), 0.2 + math.pi * 0 + 0.0, expr=-0.5)


def U_sorun2(S):
    tl = S.tl
    cam(S, v3((3, 2.0, 6), (5, 11, 13), sm(S.u)), (0, 2.0, -4), 64, SKY_GREY, ctr=(0, 1, -2), ext=18)
    if S.pose: pose(g.hero, look=(-0.5, 0.05), L=None, R=CHIN[1]); return
    village(S.E, "ruin"); draw_man(g.hero, (0, 0, 0.5), math.pi * 0.85, expr=-0.3, look=(0, 0))
    tornado(S.E, (-30 + tl * 0.6, 0, -60), tl, 1.4, 0.30)


def U_direk1(S):
    cam(S, orb((0, 0, 0), 7.5, 3.2, -0.6, 0.4, S.u), (0, 2.4, 0), 64, SKY_GREY, ctr=(0, 2, 0), ext=10)
    if S.pose: pose(g.hero, L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    village(S.E, "ruin"); pole(S.E, 0.4 + (POLE - 0.4) * sm(S.u * 1.15))
    draw_man(g.hero, (1.6, 0, 0.6), -math.pi * 0.75, expr=0.2)


def U_direk2(S):
    cam(S, orb((0, 0, 0), 8.5, 2.2 + 4.0 * S.u, 0.5, -1.6, S.u), (0, 2.8, 0), 66, SKY_GREY, ctr=(0, 2, 0), ext=10)
    if S.pose: pose(g.hero, L=ARMS_UP[0], R=ARMS_UP[1]); return
    village(S.E, "ruin"); pole(S.E, POLE); draw_man(g.hero, (1.9, 0, 1.2), -math.pi * 0.6, expr=0.9, lift=0.18 * abs(math.sin(S.tl * 7)))


def U_direk3(S):
    cam(S, v3((2.2, 1.0, 4.0), (6.0, 3.2, 10.0), sm(S.u)), (0, 2.6 + 1.2 * S.u, 0), 66, SKY_GREY, ctr=(0, 2, 0), ext=10)
    if S.pose: pose(g.hero, look=(0.3, 0.5), L=None, R=CHIN[1]); return
    village(S.E, "ruin"); pole(S.E, POLE); draw_man(g.hero, (1.4, 0, 1.8), -math.pi * 0.85, expr=-0.2)


def _pole_top_cam(S, r=6.5, a0=0.2, a1=1.4, hh=1.0):
    return orb((0, POLE, 0), r, hh, a0, a1, S.u), (0, POLE + 0.3, 0)


def U_tepsi1(S):
    eye, tgt = _pole_top_cam(S, 6.0, 0.3, 1.2, 1.4)
    cam(S, eye, tgt, 60, SKY_GREY, ctr=(0, POLE, 0), ext=6)
    if S.pose: return
    village(S.E, "ruin"); pole(S.E, POLE)
    drop = 1.0 - sm(S.u * 1.3)
    E = S.E; M = T(0, POLE + drop * 9.0, 0)
    E.draw_mesh("siren_rot", T(0, POLE, 0), spec=0.25)
    E.draw("cyl", M @ T(0, 0.38, 0) @ Rz(drop * 0.5) @ Sc(2.6, 0.09, 2.6), "#c7ccd1", spec=0.5)


def U_tepsi2(S):
    eye, tgt = _pole_top_cam(S, 6.0, 1.2, 2.2, 1.2)
    cam(S, eye, tgt, 60, SKY_GREY, ctr=(0, POLE, 0), ext=6)
    if S.pose: return
    village(S.E, "ruin"); pole(S.E, POLE)
    story(S, POLE, 0.0, 1)
    motor_side(S, POLE, 0, sm(S.u * 1.4))


def U_tepsi3(S):
    eye, tgt = _pole_top_cam(S, 6.5 - 1.0 * S.u, 2.2, 3.6, 1.3)
    cam(S, eye, tgt, 60, SKY_GREY, ctr=(0, POLE, 0), ext=6)
    if S.pose: return
    village(S.E, "ruin"); pole(S.E, POLE)
    story(S, POLE, S.tl * 2.4, 1, jitter=0.003 * math.sin(S.tl * 80)); motor_side(S, POLE, 0, 1.0)


def _stage(S):
    stage_floor(S.E)


def U_silin1(S):
    Mm = T(0, 1.3, 0) @ Ry(0.5)
    cam(S, orb((0, 1.3, 0), 2.9, 0.5, 0.2, 1.2, S.u), (0, 1.3, 0.1), 50, STAGE_BG, ctr=(0, 1, 0), ext=4)
    if S.pose: return
    stage_floor(S.E)
    cut_machine(S, Mm, plates=S.u, inner=0.0, motor=0.0)


def U_silin2(S):
    Mm = T(0, 1.3, 0) @ Ry(0.5)
    cam(S, orb((0, 1.3, 0), 3.0, 0.7, 1.2, 2.1, S.u), (0, 1.3, 0.1), 50, STAGE_BG, ctr=(0, 1, 0), ext=4)
    if S.pose: return
    stage_floor(S.E); cut_machine(S, Mm, plates=1.0, inner=S.u * 1.2)


def U_silin3(S):
    Mm = T(0, 1.3, 0) @ Ry(0.5)
    cam(S, orb((0, 1.3, 0), 2.7, 0.5, 2.1, 3.0, S.u), (0, 1.3, 0.1), 50, STAGE_BG, ctr=(0, 1, 0), ext=4)
    if S.pose: return
    stage_floor(S.E)
    spin = S.tl * 9.0
    cut_machine(S, Mm, plates=1.0, inner=1.0, spin=spin)
    mouth = Mm @ T(0, 0, 0.6)
    k = 1.0 if S.u < 0.5 else max(0.12, 1.0 - (S.u - 0.5) * 2.2)    # "cok ses cikmiyor": halkalar sonuyor
    rings(S.E, mouth, S.tl, n=3, speed=1.2, base=0.25, grow=0.9 * k, dist=0.9, alpha=0.5 * k)


def U_mil(S):
    Mm = T(0, 1.3, 0) @ Ry(0.5)
    cam(S, orb((0, 1.3, 0), 3.2, 0.6, 3.0, 3.9, S.u), (0, 1.3, -0.3), 52, STAGE_BG, ctr=(0, 1, 0), ext=4)
    if S.pose: return
    stage_floor(S.E)
    cut_machine(S, Mm, plates=1.0, inner=1.0, shaft=sm(S.u * 2.0), motor=cl((S.u - 0.35) / 0.55), spin=S.tl * 6)


def U_el(S):
    # makine adamin elinde calisiyor
    base = np.array([0.0, 0, 0.0])
    cam(S, orb((0, 1.2, 0), 4.0, 0.7, 5.6, 4.8, S.u), (0, 1.15, 0.3), 52, STAGE_BG, ctr=(0, 1, 0.3), ext=5)
    hand = np.array([0.0, 1.05, 0.62])
    if S.pose:
        pose(g.hero, L=ARMS_HOLD[0], R=ARMS_HOLD[1]); return
    stage_floor(S.E)
    draw_man(g.hero, (0, 0, -0.2), 0.0, expr=0.7)
    Mm = T(0, 1.05, 0.62) @ Ry(math.pi / 2) @ Sc(0.8) @ T(0, 0, -0.25)
    cut_machine(S, Mm, plates=1.0, inner=1.0, shaft=1.0, motor=1.0, spin=S.tl * 11, alpha=0.22)
    if S.u > 0.55:
        pass
    rings(S.E, Mm @ T(0, 0, 0.6), S.tl, n=5, speed=1.6, base=0.4, grow=2.2, dist=2.0)


def U_yerles(S):
    # makine direk ustundeki tepsiye cikar
    p = sm(S.u * 1.1)
    cam(S, orb((0, 0, 0), 8.0 - 1.5 * p, lerp(2.0, POLE + 1.0, p), 0.2, 1.3, S.u), (0, lerp(1.4, POLE, p), 0), 62, SKY_GREY, ctr=(0, 3, 0), ext=9)
    if S.pose: pose(g.hero, look=(0, 0.5), L=ARMS_UP[0], R=ARMS_UP[1]); return
    village(S.E, "ruin"); pole(S.E, POLE); story(S, POLE, S.tl * 2.4, 1); motor_side(S, POLE, 0, 1.0)
    draw_man(g.hero, (1.8, 0, 0.8), -math.pi * 0.75, expr=0.6)
    y = lerp(1.2, POLE + 0.34 + 0.88, p); x = lerp(1.2, 0.0, p)
    Mm = T(x, y, lerp(0.8, 0.0, p)) @ Ry(lerp(0.5, S.tl * 2.4, p))
    cut_machine(S, Mm, plates=1.0, inner=1.0, shaft=1.0, motor=1.0, spin=S.tl * 11, alpha=0.3)


def U_basla(S):
    eye, tgt = _pole_top_cam(S, 6.0, 0.4, 2.0, 1.5)
    cam(S, eye, tgt, 58, SKY_GREY, ctr=(0, POLE, 0), ext=6)
    if S.pose: return
    village(S.E, "ruin"); pole(S.E, POLE)
    D = story(S, POLE, S.tl * 2.4, 2, jitter=0.004 * math.sin(S.tl * 90))
    motor_side(S, POLE, 0, 1.0)


def U_ugul(S):
    eye = orb((0, POLE, 0), 9.0 + 3.0 * S.u, 1.2 + 1.0 * S.u, 2.0, 3.2, S.u)
    cam(S, eye, (0, POLE - 0.2, 0), 58, SKY_GREY, ctr=(0, POLE, 0), ext=7)
    if S.pose: pose(g.hero, look=(0.1, 0.4), L=SHRUG[0], R=SHRUG[1]); return
    village(S.E, "ruin"); pole(S.E, POLE)
    D = story(S, POLE, S.tl * 2.4, 2, jitter=0.004 * math.sin(S.tl * 90)); motor_side(S, POLE, 0, 1.0)
    draw_man(g.hero, (2.2, 0, 2.5), -math.pi * 0.8, expr=-0.3)
    rings(S.E, D @ T(0, 0, 0.6), S.tl, n=3, speed=1.0, base=0.3, grow=0.8, dist=0.8, col="#c9d1ff", alpha=0.35)


def U_huni1(S):
    cam(S, orb((0, POLE, 0), 7.5, 1.5, 0.4, 1.6, S.u), (0, POLE + 0.9, 0.5), 58, SKY_GREY, ctr=(0, POLE, 0.5), ext=7)
    if S.pose: return
    village(S.E, "ruin"); pole(S.E, POLE)
    story(S, POLE, 0.6, 3, horn_slide=(1 - sm(S.u * 1.2)) * 6.0); motor_side(S, POLE, 0, 1.0)


def U_huni2(S):
    cam(S, orb((0, POLE, 0), 13.0, 2.0 - 1.0 * S.u, 0.35, 1.1, S.u), (0, POLE - 0.2, 2.5), 62, "#a8cdee", ctr=(0, POLE, 0.5), ext=8)
    head = 0.35 + S.tl * 0.55
    if S.pose: return
    village(S.E, "intact" if False else "ruin"); pole(S.E, POLE)
    D = story(S, POLE, head, 3, jitter=0.003 * math.sin(S.tl * 90)); motor_side(S, POLE, 0, 1.0)
    rings(S.E, D @ T(0, 0, 2.2), S.tl, n=6, speed=1.3, base=0.9, grow=7.0, dist=7.0)


def U_eksik(S):
    cam(S, orb((0, POLE, 0), 9.0, 1.0, 2.3, 3.4, S.u), (0, POLE, 0.6), 60, "#a8cdee", ctr=(0, POLE, 0.5), ext=8)
    if S.pose: pose(g.hero, look=(0.2, 0.5), L=None, R=SCRATCH[1]); return
    village(S.E, "ruin"); pole(S.E, POLE)
    D = story(S, POLE, 0.6 + S.tl * 1.4 + 1.0, 3); motor_side(S, POLE, 0, 1.0)
    rings(S.E, D @ T(0, 0, 2.2), S.tl, n=6, speed=1.3, base=0.9, grow=7.0, dist=7.0)
    draw_man(g.hero, (2.4, 0, 3.0), -math.pi * 0.8, expr=-0.4)


def _throat(S, Mm, openA, openB):
    """Huni dibi kesiti: yarisaydam boyun, iki motor (kirmizi ust, mavi alt), iki kapak."""
    E = S.E
    E.draw("cyl", Mm @ Rx(math.pi / 2) @ Sc(0.40, 0.34, 0.40), "#e3a912", alpha=0.32, depth_write=False, cast=False)
    for sgn, op, col in ((1, openA, "#e0463a"), (-1, openB, "#2f6fe0")):
        yo = sgn * lerp(0.0, 0.20, op)           # acik = disarda, kapali = merkezde
        E.draw("box", Mm @ T(0, yo * 1.0, 0) @ Sc(0.36, 0.10, 0.04), col, spec=0.3)
        E.draw("cyl", Mm @ T(0, sgn * (0.30 + 0.12), 0) @ Sc(0.03, 0.22, 0.03), "#cfd3d6", spec=0.7)
        E.draw("rbox", Mm @ T(0, sgn * 0.58, 0) @ Sc(0.34, 0.32, 0.34), col, spec=0.3)
        for k in range(5):
            E.draw("box", Mm @ T(0, sgn * 0.58, 0) @ Ry(0) @ T(0, 0, (k - 2) * 0.05) @ Sc(0.38, 0.30, 0.012), "#222222", cast=False)


def U_iki1(S):
    Mm = T(0, 1.4, 0) @ Ry(0.6)
    cam(S, orb((0, 1.4, 0), 2.9, 0.3, 0.2, 1.4, S.u), (0, 1.4, 0), 50, STAGE_BG, ctr=(0, 1.3, 0), ext=4)
    if S.pose: return
    stage_floor(S.E)
    E = S.E
    E.draw_mesh("siren_horn", Mm @ T(0, 0, 0.0) @ T(0, 0, 0.5), spec=0.55) if False else None
    sl = sm(S.u * 1.3)
    # motorlar yanlardan ve ustten/alttan kayarak huninin dibine oturur
    _throat(S, Mm, 1.0, 1.0)
    E.draw("cyl", Mm @ T(0, 0, -0.5) @ Rx(math.pi / 2) @ Sc(0.40, 0.7, 0.40), "#e3a912", spec=0.4)
    E.draw("cyl", Mm @ T(0, 0, 0.4) @ Rx(math.pi / 2) @ Sc(0.62, 0.5, 0.62), "#e3a912", spec=0.4)


def U_iki2(S):
    Mm = T(0, 1.4, 0) @ Ry(0.6)
    cam(S, orb((0, 1.4, 0), 2.6 - 0.4 * S.u, 0.2, 1.4, 2.2, S.u), (0, 1.4, 0), 50, STAGE_BG, ctr=(0, 1.3, 0), ext=4)
    if S.pose: return
    stage_floor(S.E)
    ph = (S.tl * 1.6) % 1.0
    a = sm(ph * 2.0) if ph < 0.5 else sm((1 - ph) * 2.0)
    _throat(S, Mm, 1.0 - a, a)
    S.E.draw("cyl", Mm @ T(0, 0, -0.5) @ Rx(math.pi / 2) @ Sc(0.40, 0.7, 0.40), "#e3a912", spec=0.4)
    S.E.draw("cyl", Mm @ T(0, 0, 0.4) @ Rx(math.pi / 2) @ Sc(0.62, 0.5, 0.62), "#e3a912", spec=0.4)


def U_vu2(S):
    # vuuu viii: iki ton, polis gibi; kirmizi/mavi isik
    cyc = 1.3
    ph = (S.tl % cyc) / cyc
    lo = ph < 0.5
    cam(S, orb((0, POLE, 0), 10.0, 1.4, 2.3 + S.u * 1.2, 3.5 + S.u * 1.2, S.u), (0, POLE, 0.6), 60, "#a8cdee", ctr=(0, POLE, 0.5), ext=8)
    if S.pose: return
    village(S.E, "ruin"); pole(S.E, POLE)
    D = story(S, POLE, 0.6 + S.tl * 1.4 + 2.0, 3, light=(-1 if lo else 1)); motor_side(S, POLE, 0, 1.0)
    rings(S.E, D @ T(0, 0, 2.2), S.tl, n=5, speed=1.6 if lo else 2.6, base=0.9 if lo else 0.5, grow=7.0 if lo else 4.0, dist=7.0,
          col="#ff9d6e" if lo else "#7fd0ff", alpha=0.55)


def U_vu_generic(S):
    cam(S, orb((0, POLE, 0), 10.0, 1.4, 3.4 + S.u * 0.5, 4.0 + S.u * 0.5, S.u), (0, POLE, 0.6), 60, "#a8cdee", ctr=(0, POLE, 0.5), ext=8)
    if S.pose: return
    village(S.E, "ruin"); pole(S.E, POLE)
    cyc = 1.3; ph = ((S.tl + 0.0) % cyc) / cyc; lo = ph < 0.5
    D = story(S, POLE, 0.6 + S.tl * 1.4 + 6.0, 3, light=(-1 if lo else 1)); motor_side(S, POLE, 0, 1.0)
    rings(S.E, D @ T(0, 0, 2.2), S.tl, n=5, speed=1.6 if lo else 2.6, base=0.9 if lo else 0.5, grow=7.0 if lo else 4.0, dist=7.0, col="#ff9d6e" if lo else "#7fd0ff")


def U_kutu1(S):
    Mm = T(0, 1.4, 0) @ Ry(0.6)
    cam(S, orb((0, 1.4, 0), 3.0, 0.3, 1.0, 2.2, S.u), (0, 1.4, 0), 50, STAGE_BG, ctr=(0, 1.3, 0), ext=4)
    if S.pose: return
    stage_floor(S.E); E = S.E
    _throat(S, Mm, 0.5, 0.5)
    E.draw("cyl", Mm @ T(0, 0, -0.5) @ Rx(math.pi / 2) @ Sc(0.40, 0.7, 0.40), "#e3a912", spec=0.4)
    E.draw("cyl", Mm @ T(0, 0, 0.4) @ Rx(math.pi / 2) @ Sc(0.62, 0.5, 0.62), "#e3a912", spec=0.4)
    # kutunun 6 yuzu icine kayar (dikdortgen kutu), son halde yari saydam gri
    faces = [((0, 0, 1), (1.0, 1.4, 0.04)), ((0, 0, -1), (1.0, 1.4, 0.04)), ((1, 0, 0), (0.04, 1.4, 1.0)),
             ((-1, 0, 0), (0.04, 1.4, 1.0)), ((0, 1, 0), (1.0, 0.04, 1.0)), ((0, -1, 0), (1.0, 0.04, 1.0))]
    for k, (n, sz) in enumerate(faces):
        p = sm(S.u * 1.8 - k * 0.12)
        off = lerp(3.0, 0.5 * (abs(n[0]) * 1.0 + abs(n[1]) * 1.4 + abs(n[2]) * 1.0) * 0 + 0.0, p)
        half = np.array([0.5, 0.7, 0.5]) * np.array(n)
        E.draw("rbox", Mm @ T(*(half + np.array(n) * (1 - p) * 3.0)) @ Sc(*sz), "#7e8a93", alpha=1.0, spec=0.3)


def U_kutu2(S):
    cam(S, orb((0, 0.5, 0), 6.5, 2.2, 0.2, 1.3, S.u), (0, 2.5, 0), 62, SKY_GREY, ctr=(0, 2, 0), ext=9)
    if S.pose: pose(g.hero, look=(0.2, 0.6), L=None, R=SCRATCH[1]); return
    village(S.E, "ruin"); pole(S.E, POLE); story(S, POLE, 0.8 + S.tl * 0.5, 3); motor_side(S, POLE, 0, 1.0)
    topbox(S.E, POLE)
    draw_man(g.hero, (1.6, 0, 1.6), -math.pi * 0.8, expr=-0.5)


def topbox(E, h):
    """Siren govdesindeki dikdortgen valf kutusu (tambur ustunde)."""
    E.draw("rbox", T(0, h + 0.34 + 0.48 + 0.50, 0.3) @ Sc(0.5, 0.3, 0.6), "#7e8a93", spec=0.3)


CBOX = (0.0, 1.3, 0.34)


def ctrl_box(E, lid=0.0, lock=0.0, key=0.0, press=None, placed=1.0):
    """Direk uzerindeki kontrol kutusu. lid: 0 kapali .. 1.9 acik; lock: kilit gorunurlugu."""
    c = np.array(CBOX) + np.array([0, 0, (1 - placed) * 3.0])
    M = T(*c)
    E.draw("rbox", M @ Sc(0.72, 0.92, 0.26), "#5f6b73", spec=0.3)
    E.draw("box", M @ T(0, 0, 0.10) @ Sc(0.62, 0.82, 0.06), "#222a30")
    for k, col in enumerate(("#e0372e", "#3fae4c", "#f0c020")):
        dz = -0.03 if (press is not None and press == k) else 0.0
        E.draw("cyl", M @ T(-0.18 + k * 0.18, 0.18, 0.16 + dz) @ Rx(math.pi / 2) @ Sc(0.13, 0.07, 0.13), col, spec=0.6)
    for k in range(3):
        E.draw("box", M @ T(-0.18 + k * 0.18, -0.12, 0.14) @ Sc(0.10, 0.03, 0.02), "#d7d7d7", cast=False)
    ang = lid
    E.draw("rbox", M @ T(-0.36, 0, 0.15) @ Ry(-ang) @ T(0.36, 0, 0) @ Sc(0.72, 0.92, 0.04), "#7e8a93", spec=0.35)
    # kablolar direge dogru
    E.draw("cyl", T(0, CBOX[1] + 1.5, 0.19) @ Sc(0.04, 3.0, 0.04), "#1a1d20", cast=False)
    if lock > 0:
        Lm = M @ T(-0.36, 0, 0.15) @ Ry(-ang) @ T(0.36, 0, 0)
        E.draw("rbox", Lm @ T(0.30, 0, 0.07) @ Sc(0.13, 0.11, 0.07), "#d4af37", spec=0.8)
        E.draw("torus", Lm @ T(0.30, 0.10, 0.07) @ Rx(math.pi / 2) @ Sc(0.10, 0.06, 0.10), "#cfd3d6", spec=0.8)


def U_kontrol1(S):
    cam(S, v3((3.0, 2.0, 4.0), (1.6, 1.8, 2.8), S.u), (0, 1.3, 0.2), 55, SKY_GREY, ctr=(0, 1.3, 0.5), ext=7)
    if S.pose: pose(g.hero, L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    village(S.E, "ruin"); pole(S.E, POLE); story(S, POLE, 1.0, 3); motor_side(S, POLE, 0, 1.0); topbox(S.E, POLE)
    ctrl_box(S.E, lid=1.9, placed=sm(S.u * 1.3))
    draw_man(g.hero, (-1.0, 0, 1.6), math.pi * 0.35, expr=0.4)


def U_kontrol2(S):
    walk = sm((S.u - 0.55) / 0.45)
    cam(S, v3((1.6, 1.6, 2.8), (3.5, 2.8, 7.5), sm(S.u)), (0, 1.3, 0.3), 56, SKY_GREY, ctr=(0, 1.5, 1.0), ext=8)
    if S.pose:
        if S.u < 0.55: pose(g.hero, L=(0.15, 0.0, 0.5), R=(-0.15, 0.1, 0.5))
        else: pose(g.hero, walk=S.tl * 8); return
    village(S.E, "ruin"); pole(S.E, POLE); story(S, POLE, 1.0, 3); motor_side(S, POLE, 0, 1.0); topbox(S.E, POLE)
    ctrl_box(S.E, lid=1.9)
    x = lerp(-0.9, -3.0, walk); z = lerp(1.5, 7.0, walk)
    draw_man(g.hero, (x, 0, z), heading(x + 0.9, z - 1.5) if walk > 0 else math.pi * 0.35, expr=0.5)


def U_cocuk(S):
    cam(S, orb((0, 1.3, 1.0), 5.0, 0.6, 0.2, -0.9, S.u), (0, 1.3, 0.4), 60, "#a8cdee", ctr=(0, 1.3, 1.0), ext=9)
    btn = [np.array([CBOX[0] - 0.18 + k * 0.18, CBOX[1] + 0.18, CBOX[2] + 0.2]) for k in range(3)]
    press = int(S.tl * 3.0) % 3
    if S.pose:
        for i, kd in enumerate(g.kids):
            pos = (-0.8 + i * 0.8, 0, 1.3); yaw = math.pi
            tgt = btn[i if i != press else press] + np.array([0, 0, 0.0 if i != press else -0.03])
            L = to_char(pos, yaw, tgt) - np.array([0.1, 1.05, 0]) if False else None
            kd.stand()
            kd.look(0.0, 0.2)
            c = to_char(pos, yaw, tgt)
            kd.reach("R" if (i % 2 == 0) else "L", c)
            kd.push()
        for i, a in enumerate(g.adults):
            ph = S.tl * 11 + i
            a.walk(ph); a.push()
        return
    village(S.E, "ruin"); pole(S.E, POLE); story(S, POLE, 1.0 + S.tl * 3, 3, light=(1 if int(S.tl * 6) % 2 else -1)); motor_side(S, POLE, 0, 1.0); topbox(S.E, POLE)
    ctrl_box(S.E, lid=1.9, press=press)
    for i, kd in enumerate(g.kids):
        draw_man(kd, (-0.8 + i * 0.8, 0, 1.3), math.pi, expr=0.9, lift=0.05 * abs(math.sin(S.tl * 9 + i)))
    for i, a in enumerate(g.adults):
        s = S.tl * 4.2 + 0.4 * i
        ang = 0.9 + i * 1.1
        px, pz = 2.0 + s * math.cos(ang) * 1.0, 2.5 + s * math.sin(ang) * 1.0
        pz = 3.0 + s * 1.6; px = (-3 + 3 * i) + s * (i - 1) * 0.9
        draw_man(a, (px, 0, pz), heading(px - (-3 + 3 * i), pz - 3.0) if s > 0.01 else 0, expr=-0.8)
    D = story(S, POLE, 0, 3) if False else None
    rings(S.E, T(0, POLE + 0.34 + 0.48 + 0.0, 0) @ Ry(1.0 + S.tl * 3) @ T(0, 0, 2.2), S.tl, n=5, speed=2.0, base=0.8, grow=6.0, dist=6.0)


def hall(E, M):
    E.draw("rbox", M @ T(0, 2.4, 0) @ Sc(11, 4.8, 5.5), "#e6dcc8", spec=0.05)
    E.draw("box", M @ T(0, 5.3, 0.0) @ Sc(12, 0.4, 6.2), "#8c3b2a", mat=8)
    for k in range(4):
        E.draw("cyl", M @ T(-3.9 + k * 2.6, 2.1, 3.1) @ Sc(0.5, 4.2, 0.5), "#f3eee4", spec=0.2)
    E.draw("box", M @ T(0, 1.2, 2.82) @ Sc(1.8, 2.4, 0.2), "#5a3a24")
    E.draw("cyl", M @ T(5.3, 4.0, 1.0) @ Sc(0.1, 8.0, 0.1), "#c9c9c9")
    E.draw("box", M @ T(6.2, 7.3, 1.0) @ Sc(1.8, 1.0, 0.05), "#d62839", emissive=0.25)


def U_sikayet(S):
    hp = T(0, 0, -9)
    cam(S, orb((0, 1.5, -3.5), 9.5, 1.2, 0.35, -0.35, S.u), (0, 2.4, -5.0), 62, SKY_DAY, ctr=(0, 1.5, -5), ext=14)
    crowd = [(-1.8, -3.0), (0.0, -3.4), (1.8, -3.0)]
    if S.pose:
        for i, a in enumerate(g.adults):
            a.stand(); a.look(0.3 * math.sin(S.tl * 6 + i), 0.1); a.pose_arms(left=None, right=(-0.1, 0.5 + 0.06 * math.sin(S.tl * 9 + i), 0.25)); a.push()
        pose(g.hero, L=ARMS_UP[0], R=ARMS_UP[1])
        return
    ground(S.E); trees(S.E); hall(S.E, hp)
    for i, a in enumerate(g.adults):
        x, z = crowd[i]; draw_man(a, (x, 0, z), math.pi + 0.0 * i, expr=-0.9, lift=0.06 * abs(math.sin(S.tl * 8 + i)))
    draw_man(g.hero, (-3.4, 0, -2.4), math.pi * 0.95, expr=-0.6)


def U_kapak(S):
    cam(S, v3((2.4, 2.0, 3.2), (1.4, 1.8, 2.2), S.u), (0, 1.65, 0.3), 52, SKY_DAY, ctr=(0, 1.6, 0.5), ext=6)
    if S.pose: pose(g.hero, L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    village(S.E, "ruin"); pole(S.E, POLE); story(S, POLE, 1.0, 3); motor_side(S, POLE, 0, 1.0); topbox(S.E, POLE)
    ctrl_box(S.E, lid=1.9 * (1 - sm(S.u * 1.2)))
    draw_man(g.hero, (-0.9, 0, 1.7), math.pi * 0.2, expr=0.5)


def U_kilit(S):
    cam(S, v3((1.4, 1.9, 2.4), (0.9, 1.75, 1.6), S.u), (0.15, 1.3, 0.3), 46, SKY_DAY, ctr=(0, 1.6, 0.5), ext=6)
    if S.pose: pose(g.hero, L=(0.05, 0.0, 0.5), R=(-0.1, 0.05, 0.5)); return
    village(S.E, "ruin"); pole(S.E, POLE); story(S, POLE, 1.0, 3); motor_side(S, POLE, 0, 1.0); topbox(S.E, POLE)
    ctrl_box(S.E, lid=0.0, lock=1.0)
    draw_man(g.hero, (-0.6, 0, 1.5), math.pi * 0.15, expr=0.7)
    # anahtar: kilide girer ve doner
    kp = np.array([CBOX[0] + 0.30, CBOX[1], CBOX[2] + 0.30]) + np.array([0, 0, 0.5 * (1 - sm(S.u * 2))])
    S.E.draw("cyl", T(*kp) @ Rx(math.pi / 2) @ Sc(0.03, 0.18, 0.03), "#e8e0b0", spec=0.8)
    S.E.draw("torus", T(kp[0], kp[1], kp[2] + 0.12) @ Ry(0) @ Rz(S.u * 6) @ Sc(0.08, 0.4, 0.08), "#e8e0b0", spec=0.8)


def U_gelir(S):
    tor = (lerp(-26, -10, S.u), lerp(-45, -30, S.u))
    cam(S, v3((2.5, 2.2, 8.0), (3.5, 3.0, 5.0), S.u), (-2, 4.0, -12), 66, SKY_STORM, ctr=(0, 2, -4), ext=22)
    if S.pose: return
    village(S.E, "intact"); pole(S.E, POLE); story(S, POLE, 1.0, 3); motor_side(S, POLE, 0, 1.0); topbox(S.E, POLE); ctrl_box(S.E, lid=0.0, lock=1.0)
    tornado(S.E, (tor[0], 0, tor[1]), S.tl, 1.6, 0.5)


def U_calar(S):
    tor = (-10 + S.u * 4, -30 + S.u * 6)
    cam(S, orb((0, 4.0, 0), 11.0 - 1.5 * S.u, 2.5 + 3.0 * S.u, 0.9, -0.2, S.u), (0, POLE - 0.8, 0.2), 66, SKY_STORM, ctr=(0, 3, 0), ext=16)
    doors = [hpose(1) @ T(0, 0, 1.9), hpose(3) @ T(0, 0, 1.9), hpose(5) @ T(0, 0, 1.9)]
    starts = [(-2.5, 0, 4.5), (2.5, 0, 5.0), (0.5, 0, 7.0)]
    if S.pose:
        for i, a in enumerate(g.adults): a.walk(S.tl * 11 + i); a.push()
        pose(g.hero, L=None, R=FIST_R[1]); return
    village(S.E, "intact"); pole(S.E, POLE)
    D = story(S, POLE, 0.4 + S.tl * 1.5, 3, light=(-1 if int(S.tl * 4) % 2 else 1)); motor_side(S, POLE, 0, 1.0); topbox(S.E, POLE); ctrl_box(S.E, lid=0.0, lock=1.0)
    tornado(S.E, (tor[0], 0, tor[1]), S.tl, 1.6, 0.5)
    rings(S.E, D @ T(0, 0, 2.2), S.tl, n=6, speed=1.4, base=0.9, grow=7.0, dist=7.0)
    for i, a in enumerate(g.adults):
        p = sm(S.u * 1.1); d = doors[i][:3, 3]
        s = np.array(starts[i]); pos = s * (1 - p) + d * p
        if p < 0.97: draw_man(a, pos, heading(*(d - s)[[0, 2]]), expr=-0.7)


def U_son(S):
    tl = S.tl
    cam(S, orb((0, 0, 0), lerp(10.0, 7.0, S.u), lerp(3.5, 7.5, S.u), 0.8 + S.u * 1.6, 2.4 + S.u * 1.6, 0.0 + 1.0 * 0 + 1.0 * 0), (0, lerp(2.2, POLE - 0.5, S.u), 0.0), 64, lerp(0.0, 1.0, S.u) and "#8fc3ef", ctr=(0, 2, 0), ext=11)
    S.cam_ = (orb((0, 0, 0), lerp(10.0, 7.5, S.u), lerp(3.0, 7.0, S.u), lerp(0.6, 2.4, S.u), lerp(0.6, 2.4, S.u), 0.0), (0, lerp(2.4, POLE - 0.6, S.u), 0.0), 64, "#8fc3ef")
    if S.pose: pose(g.hero, L=ARMS_UP[0], R=ARMS_UP[1]); return
    village(S.E, "intact"); pole(S.E, POLE)
    D = story(S, POLE, 0.4 + tl * 1.5, 3, light=(-1 if int(tl * 4) % 2 else 1)); motor_side(S, POLE, 0, 1.0); topbox(S.E, POLE); ctrl_box(S.E, lid=0.0, lock=1.0)
    rings(S.E, D @ T(0, 0, 2.2), tl, n=6, speed=1.3, base=0.9, grow=7.0, dist=7.0)
    draw_man(g.hero, (1.8, 0, 1.6), -math.pi * 0.65, expr=1.0, lift=0.25 * abs(math.sin(tl * 6)))


UNIT_FN = {
    "firtina": U_firtina, "sorun1": U_sorun1, "sorun2": U_sorun2, "direk1": U_direk1, "direk2": U_direk2, "direk3": U_direk3,
    "tepsi1": U_tepsi1, "tepsi2": U_tepsi2, "tepsi3": U_tepsi3, "silin1": U_silin1, "silin2": U_silin2, "silin3": U_silin3,
    "mil": U_mil, "el": U_el, "yerles": U_yerles, "basla": U_basla, "ugul": U_ugul, "huni1": U_huni1, "huni2": U_huni2,
    "eksik": U_eksik, "iki1": U_iki1, "iki2": U_iki2, "vu1": U_vu_generic, "vu2": U_vu2, "vu2b": U_vu_generic, "vu3": U_vu_generic,
    "kutu1": U_kutu1, "kutu2": U_kutu2, "kontrol1": U_kontrol1, "kontrol2": U_kontrol2, "cocuk": U_cocuk, "sikayet": U_sikayet,
    "kapak": U_kapak, "kilit": U_kilit, "gelir": U_gelir, "calar": U_calar, "son": U_son,
}


# ---------------------------------------------------------------- altyazi (yalniz altta, kucuk)
_font = None
def caption(img, p, tl):
    global _font
    from PIL import Image, ImageDraw, ImageFont
    if _font is None: _font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 50)
    words = p["cap"].split()
    wts = np.array([len(w) + 2.0 for w in words]); wts /= wts.sum()
    edges = np.concatenate([[0], np.cumsum(wts)]) * p["dur"]
    if p.get("edges") is not None: edges = np.array(list(p["edges"]) + [p["dur"]]); edges[0] = 0
    cur = min(len(words) - 1, max(0, int(np.searchsorted(edges, tl, side="right") - 1)))
    c0 = (cur // 3) * 3; chunk = words[c0:c0 + 3]
    im = Image.fromarray(img); dr = ImageDraw.Draw(im)
    widths = [dr.textlength(w + " ", font=_font) for w in chunk]
    x = (W - sum(widths) + dr.textlength(" ", font=_font)) / 2; y = 1560
    for k, w in enumerate(chunk):
        col = (45, 224, 208) if c0 + k == cur else (255, 255, 255)
        dr.text((x, y), w, font=_font, fill=col, stroke_width=6, stroke_fill=(10, 14, 20))
        x += widths[k]
    return np.asarray(im)


# ---------------------------------------------------------------- render
def make_engine(half=False):
    w, h = (W // 2, H // 2) if half else (W, H)
    E = Engine(w, h, samples=4, shadow_res=2048)
    g.E = E; g.siren = __import__("siren3d").Siren(E); mk_men(E)
    return E


def render_frame(E, plan, t, total, fns=None):
    fns = fns or UNIT_FN
    p = unit_at(plan, t); tl = t - p["t0"]
    d = p["dur"] + GAP + p.get("hold", 0.0)
    S = Sc_(); S.E = E; S.tl = max(0.0, tl); S.d = d; S.u = cl(S.tl / max(d, 1e-3)); S.pose = True; S.cam_ = None
    fns[p["key"]](S)
    eye, tgt, fov, bg = S.cam_
    S.pose = False
    E.shadow_begin(S.ctr, S.ext); fns[p["key"]](S)
    E.begin(eye, tgt, fov, bg); fns[p["key"]](S)
    img = post(E.end())
    fl = getattr(S, "flash", 0.0)
    if fl > 0.01: img = np.clip(img.astype(np.float32) * (1 + 0.55 * fl) + 70 * fl, 0, 255).astype(np.uint8)
    if tl < p["dur"] and tl >= 0: img = caption(img, p, tl)
    return img


def main():
    cmd = sys.argv[1]
    plan, total = build_plan()
    if cmd == "plan":
        for p in plan: print(f'{p["i"]:2d} {p["key"]:9s} {p["t0"]:7.2f} {p["dur"]:5.2f}')
        print("toplam", round(total, 1), "sn", int(total * FPS), "kare"); return
    if cmd == "still":
        key, sec, out = sys.argv[2], float(sys.argv[3]), sys.argv[4]; half = len(sys.argv) > 5
        E = make_engine(half)
        p = next(q for q in plan if q["key"] == key)
        from PIL import Image
        Image.fromarray(render_frame(E, plan, p["t0"] + sec, total)).save(out); print("ok", out); return
    if cmd == "part":
        k, n, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        nf = int(total * FPS); a = nf * k // n; b = nf * (k + 1) // n
        E = make_engine()
        pr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                               "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        for i in range(a, b):
            pr.stdin.write(np.ascontiguousarray(render_frame(E, plan, i / FPS, total)).tobytes())
            if (i - a) % 50 == 0: print(f"part{k} kare {i - a}/{b - a}", flush=True)
        pr.stdin.close(); pr.wait(); print("part bitti", out); return
    if cmd == "audio":
        make_audio(plan, total, sys.argv[2]); return


# ---------------------------------------------------------------- ses
def noise_lp(n, k, seed):
    x = np.random.RandomState(seed).randn(n).astype(np.float32)
    y = np.zeros_like(x); a = k
    for i in range(1, n): y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y / (np.abs(y).max() + 1e-9)


def make_audio(plan, total, out):
    SR = 44100; n = int(total * SR); voice = np.zeros(n, np.float32); sfx = np.zeros(n, np.float32)
    T0 = {p["key"]: p for p in plan}
    def seg(a, b): return int(a * SR), min(n, int(b * SR))
    def add(arr, a, gain):
        i0 = int(a * SR); i1 = min(n, i0 + len(arr))
        if i1 > i0: sfx[i0:i1] += arr[:i1 - i0] * gain
    def span(k0, k1):
        a = T0[k0]["t0"]; b = T0[k1]["t0"] + T0[k1]["dur"] + GAP
        return a, b
    def fade(x, f=0.3):
        m = int(f * SR); e = np.ones(len(x), np.float32); m = min(m, len(x) // 2)
        e[:m] = np.linspace(0, 1, m); e[-m:] = np.linspace(1, 0, m); return x * e
    for p in plan:
        if p["wav"] is not None:
            x = p["wav"]; i0 = int(p["t0"] * SR); voice[i0:i0 + len(x)] += x[:max(0, n - i0)]
    def wind(k0, k1, gain):
        a, b = span(k0, k1); L = int((b - a) * SR); w = noise_lp(L, 0.02, 3) * (0.7 + 0.3 * np.sin(np.arange(L) / SR * 1.7))
        add(fade(w), a, gain)
    def hum(k0, k1, f0, gain, mod=0.0):
        a, b = span(k0, k1); L = int((b - a) * SR); t = np.arange(L) / SR
        ph = 2 * np.pi * f0 * t
        x = np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph + 1) + 0.15 * (np.random.RandomState(5).randn(L) * 0.2)
        add(fade(x.astype(np.float32), 0.2), a, gain)
    def wail(k0, k1, gain, period=4.0):
        a, b = span(k0, k1); L = int((b - a) * SR); t = np.arange(L) / SR
        f = 420 + 360 * (0.5 - 0.5 * np.cos(2 * np.pi * t / period)); ph = 2 * np.pi * np.cumsum(f) / SR
        x = np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph) + 0.15 * np.sin(5 * ph)
        add(fade(x.astype(np.float32), 0.25), a, gain)
    def hilo(a, dur, gain):
        L = int(dur * SR); t = np.arange(L) / SR; cyc = 1.3
        ph_ = (t % cyc) / cyc; f = np.where(ph_ < 0.5, 440.0, 660.0)
        ph = 2 * np.pi * np.cumsum(f) / SR
        env = np.where(ph_ < 0.5, 1.0, 0.85) * np.minimum(1, (np.minimum(ph_ % 0.5, 0.5 - ph_ % 0.5)) / 0.03)
        x = (np.sin(ph) + 0.6 * np.sin(2 * ph) + 0.35 * np.sin(3 * ph) + 0.2 * np.sin(5 * ph)) * env
        add(fade(x.astype(np.float32), 0.05), a, gain)
    wind("firtina", "sorun2", 0.55)
    wind("gelir", "gelir", 0.6)
    hum("tepsi2", "tepsi3", 70, 0.10); hum("silin3", "silin3", 150, 0.05); hum("mil", "el", 110, 0.08)
    hum("yerles", "ugul", 62, 0.11)
    wail("huni2", "eksik", 0.07)
    a = T0["vu2"]["t0"]; hilo(a, T0["vu2"]["dur"], 0.16)
    hilo(T0["iki2"]["t0"], T0["iki2"]["dur"], 0.05)
    hilo(T0["vu3"]["t0"], T0["vu3"]["dur"], 0.05)
    a, b = span("cocuk", "cocuk"); hilo(a, b - a, 0.07)
    for k in range(int((b - a) * 3)):
        i = int((a + k / 3.0) * SR); sfx[i:i + 900] += np.random.RandomState(k).randn(900).astype(np.float32) * np.linspace(1, 0, 900) * 0.12
    wail("calar", "son", 0.08)
    pk = np.abs(voice).max() + 1e-9; voice = voice / pk * 0.85
    mix = voice + sfx / (np.abs(sfx).max() + 1e-9) * 0.30
    mix = np.clip(mix, -1, 1)
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype("<i2").tobytes())
    print("ses ok", out)


if __name__ == "__main__":
    main()

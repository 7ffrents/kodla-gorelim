"""Kar kuremek "nasil icat edersin" videosu (dikey 1080x1920, 24 fps) - Thunderbolt tasarimi: ayni koy, ayni 3D motor, alt kelime altyazi, ust bar yok.
Kar yollari kapatir -> levha -> kar onunde dag olur -> levha agirlasir -> egik levha (kar yana kayar) -> yanlarda yigilan kar kapiyi kapatir -> kardan adam.
Kullanim:
  python kar_video.py plan | still BIRIM SANIYE out.png [half] | part K N OUT.mp4 | audio OUT.wav
Sesler: $KR_DIR/uNN_<anahtar>.wav (tools/tts.py Chatterbox).
"""
import sys, os, math, subprocess, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thunderbolt_video as TB
from thunderbolt_video import (T, Sc, Rx, Ry, Rz, sm, cl, lerp, v3, orb, cam, pose, draw_man, heading, ARMS_UP, ARMS_FWD, SHRUG, CHIN, ARMS_HOLD,
                               HOUSES, WALLS, ROOFS, TREES, hpose, house, g, SKY_GREY, W, H, FPS)
from degirmen_video import mixc, hen
from engine3d import Engine, post
from kar_units import UNITS

KR = os.environ.get("KR_DIR", "/tmp/kr")
TB.THB = KR
SNOW = "#c9d7e6"
SKY = "#b4c6d8"
# ---- yol: (-8.66,-6.9) kapisindan (8.73,7.85) kapisina dogru duz yol
A_ = np.array([-8.66, -6.9]); B_ = np.array([8.73, 7.85])
_d = (B_ - A_) / np.linalg.norm(B_ - A_)
DX, DZ = float(_d[0]), float(_d[1])
PHI = -math.atan2(DZ, DX)
UA, UB = -11.4, 11.4
U0 = -9.5           # levhanin baslangic noktasi
HW = 1.2            # yol yari genisligi
ROADM = T(0, 0, 0) @ Ry(PHI)


def B(u, y=0.0, v=0.0): return ROADM @ T(u, y, v)
def Wp(u, v=0.0, y=0.0): return (u * DX - v * DZ, y, u * DZ + v * DX)
def yaw_along(): return heading(DX, DZ)


# ------------------------------------------------------------------ kar dunyasi
def snow_ground(E, up=None):
    """Tum zemin kar (0.5 kalinlik). up: levha konumu (u); yol seridi levhanin gerisinde acik."""
    E.draw("cyl", T(0, -0.15, 0) @ Sc(160, 0.3, 160), "#6f9a4a", mat=7, spec=0.05, cast=False)
    for s in (1, -1):
        E.draw("rbox", B(0, 0.25, s * (HW + 30)), SNOW, spec=0.05) if False else None
        E.draw("rbox", B(0, 0.25, 0) @ T(0, 0, s * (HW + 30)) @ Sc(140, 0.5, 60), SNOW, spec=0.05)
    if up is None:
        E.draw("rbox", B(0, 0.25, 0) @ Sc(140, 0.5, 2 * HW), SNOW, spec=0.05)
    else:
        a, b = -70.0, U0 + 0.05
        E.draw("rbox", B((a + b) / 2, 0.25, 0) @ Sc(b - a, 0.5, 2 * HW), SNOW, spec=0.05)
        a, b = up, 70.0
        E.draw("rbox", B((a + b) / 2, 0.25, 0) @ Sc(b - a, 0.5, 2 * HW), SNOW, spec=0.05)
        L = up - U0
        if L > 0.05:
            E.draw("rbox", B((U0 + up) / 2, 0.02, 0) @ Sc(L, 0.05, 2 * HW), "#8d826f", spec=0.05, cast=False)


def snow_tree(E, x, z, h):
    E.draw("cyl", T(x, h * 0.2, z) @ Sc(0.35, h * 0.4, 0.35), "#6b4a2f")
    E.draw("sphere", T(x, h * 0.62, z) @ Sc(h * 0.62, h * 0.55, h * 0.62), "#4f7f58", spec=0.05)
    E.draw("sphere", T(x, h * 0.74, z) @ Sc(h * 0.6, h * 0.36, h * 0.6), SNOW, spec=0.05)
    E.draw("sphere", T(x + 0.3, h * 0.88, z - 0.2) @ Sc(h * 0.42, h * 0.4, h * 0.42), "#5a8f62", spec=0.05)
    E.draw("sphere", T(x + 0.3, h * 0.99, z - 0.2) @ Sc(h * 0.4, h * 0.2, h * 0.4), SNOW, spec=0.05)


def snow_house(E, i):
    M = hpose(i)
    house(E, M, WALLS[i], mixc(ROOFS[i], "#f4f8fc", 0.9))
    E.draw("rbox", M @ T(0, 0.55, 0) @ Sc(4.4, 1.1, 3.8), SNOW, spec=0.05, cast=False) if False else None
    E.draw("box", M @ T(1.2, 3.75, -0.9) @ Sc(0.55, 0.15, 0.55), SNOW, cast=False)


def village(E, up=None, eye=None, doors=0.0):
    snow_ground(E, up)
    for x, z, h in TREES:
        if eye is not None and math.hypot(x - eye[0], z - eye[2]) < 6.0: continue
        snow_tree(E, x, z, h)
    for i in range(len(HOUSES)): snow_house(E, i)
    if doors > 0.01:
        for i in (0, 5):
            M = hpose(i)
            E.draw("box", M @ T(0, 0.8, 1.77) @ Sc(0.7, 1.4, 0.05), "#ffd27a", emissive=0.9 * doors, cast=False)


def flakes(E, t, eye, n=110):
    r = np.random.RandomState(5)
    for k in range(n):
        x0 = r.uniform(-14, 14); z0 = r.uniform(-14, 14); sp = r.uniform(1.4, 2.4); ph = r.uniform(0, 10); sw = r.uniform(0.2, 0.7)
        y = 10.0 - ((t * sp + ph) % 10.0)
        x = eye[0] + x0 + sw * math.sin(t * 1.3 + k); z = eye[2] + z0 + sw * math.cos(t * 1.1 + k * 0.7)
        E.draw("sphere", T(x, y + 0.3, z) @ Sc(0.09), "#ffffff", emissive=0.6, alpha=0.9, depth_write=False, cast=False)


def mound(E, u, v, s, h=1.0, alpha=1.0):
    if s <= 0.01: return
    E.draw("sphere", B(u, 0.5 + 0.34 * h * s, v) @ Sc(1.9 * s, 1.0 * h * s, 1.55 * s), SNOW, spec=0.05)


def door_mound(E, s):
    if s <= 0.01: return
    E.draw("sphere", B(UB - 0.2, 0.5 + 0.7 * s, 0) @ Sc(2.6 * s, 2.0 * s, 3.2 * s), SNOW, spec=0.05)
    E.draw("sphere", B(UB - 0.6, 0.5 + 0.35 * s, 1.1) @ Sc(1.6 * s, 1.0 * s, 1.5 * s), SNOW, spec=0.05)


def front_pile(E, up, h, ang=0.0):
    if h <= 0.01: return
    E.draw("sphere", B(up + 0.8 + 0.5 * h, 0.5 + 0.35 * (0.6 + 2.4 * h), 0) @ Sc(1.8 + 0.8 * h, 0.6 + 2.4 * h, 2.5), SNOW, spec=0.05)
    E.draw("sphere", B(up + 0.5 + 0.4 * h, 0.5 + 0.3 * h, 0.9) @ Sc(1.0 + 0.6 * h, 0.5 + 1.2 * h, 1.2), SNOW, spec=0.05)
    E.draw("sphere", B(up + 0.5 + 0.4 * h, 0.5 + 0.3 * h, -0.9) @ Sc(1.0 + 0.6 * h, 0.5 + 1.2 * h, 1.2), SNOW, spec=0.05)


MK = list(range(12))
def UK(k): return -8.0 + 1.55 * k
def SIDE_V(): return (1.95, -1.95)
MAN_K = (1, 4, 7, 10)
HATS = ["top", "beanie", "bucket", "pot", "flower", "cone", "top", "beanie"]
SCARF = ["#e0453a", "#3b82d6", "#f2c230", "#45b36b", "#b05ad0", "#ff8a3a", "#e0453a", "#3b82d6"]


def side_mounds(E, up, manmix=0.0, only=None):
    """Levhanin gectigi yerde yanlara kar yigilir. manmix 0..1: kardan adam olacak yigin kardan adama, digerleri kaybolur."""
    for k in MK:
        gk = sm((up - UK(k) - 0.3) / 1.2)
        if gk <= 0.01: continue
        for si, v in enumerate(SIDE_V()):
            h = 0.9 + 0.3 * ((k * 7 + si * 3) % 3) / 2
            if k in MAN_K:
                idx = MAN_K.index(k) * 2 + si
                tm = sm((manmix * 1.5 - idx * 0.07))
                mound(E, UK(k), v, gk * (1 - tm), h)
                if tm > 0.01: snowman(E, UK(k), v, tm, idx)
            else:
                tm = sm(manmix * 1.4)
                mound(E, UK(k), v, gk * (1 - tm), h)


def snowman(E, u, v, s, style=0, hat_on=True, scale=1.0, yaw=None):
    if s <= 0.01: return
    sgn = -1.0 if v > 0 else 1.0   # yola bakar
    base = B(u, 0.5, v) @ Sc(s * scale)
    E.draw("sphere", base @ T(0, 0.38, 0) @ Sc(1.15, 0.95, 1.15), SNOW, spec=0.05)
    E.draw("sphere", base @ T(0, 1.2, 0) @ Sc(0.85, 0.8, 0.85), SNOW, spec=0.05)
    E.draw("sphere", base @ T(0, 1.85, 0) @ Sc(0.6, 0.58, 0.6), SNOW, spec=0.05)
    sc = SCARF[style % len(SCARF)]
    E.draw("cyl", base @ T(0, 1.55, 0) @ Sc(0.62, 0.13, 0.62), sc, spec=0.05, cast=False)
    E.draw("box", base @ T(0.25, 1.38, 0.0) @ Sc(0.12, 0.36, 0.2), sc, cast=False)
    for sx in (-1, 1):
        E.draw("sphere", base @ T(sx * 0.13, 1.93, sgn * 0.27) @ Sc(0.07), "#111111", spec=0.5, cast=False)
        E.draw("cyl", base @ T(sx * 0.55, 1.3, 0.0) @ Rz(-sx * 1.0) @ Sc(0.05, 0.75, 0.05), "#6b4a2f", cast=False)
    E.draw("cyl", base @ T(0, 1.85, sgn * 0.42) @ Rx(sgn * math.pi / 2) @ Sc(0.08, 0.32, 0.08), "#ff8a1a", spec=0.2, cast=False)
    for k in range(3):
        E.draw("sphere", base @ T(0, 1.42 - 0.0 * k + 0.0, 0) @ T(0, -0.28 * k - 0.05, sgn * 0.4) @ Sc(0.07), "#111111", spec=0.5, cast=False) if False else None
        E.draw("sphere", base @ T(0, 1.32 - 0.24 * k, sgn * 0.4) @ Sc(0.07), "#111111", spec=0.5, cast=False)
    if hat_on:
        ht = HATS[style % len(HATS)]
        top = base @ T(0, 2.15, 0)
        if ht == "top":
            E.draw("cyl", top @ Sc(0.75, 0.06, 0.75), "#1c1c22", spec=0.2); E.draw("cyl", top @ T(0, 0.28, 0) @ Sc(0.48, 0.5, 0.48), "#1c1c22", spec=0.2)
        elif ht == "beanie":
            E.draw("sphere", top @ T(0, 0.05, 0) @ Sc(0.66, 0.5, 0.66), "#d0392f", spec=0.05); E.draw("sphere", top @ T(0, 0.33, 0) @ Sc(0.18), "#ffffff", spec=0.05)
        elif ht == "bucket":
            E.draw("cyl", top @ T(0, 0.05, 0) @ Sc(0.72, 0.05, 0.72), "#3f6fb0", spec=0.1); E.draw("cyl", top @ T(0, 0.22, 0) @ Sc(0.5, 0.35, 0.5), "#3f6fb0", spec=0.1)
        elif ht == "pot":
            E.draw("cyl", top @ T(0, 0.17, 0) @ Sc(0.56, 0.35, 0.56), "#9aa3ab", spec=0.6); E.draw("sphere", top @ T(0, 0.37, 0) @ Sc(0.1), "#444444", spec=0.3)
        elif ht == "flower":
            E.draw("cyl", top @ T(0, 0.16, 0) @ Sc(0.42, 0.32, 0.36), "#c8632c", spec=0.1)
            E.draw("sphere", top @ T(0, 0.4, 0) @ Sc(0.3), "#ffd84a", emissive=0.3, cast=False)
        else:
            E.draw("cyl", top @ T(0, 0.3, 0) @ Sc(0.5, 0.6, 0.5), "#f28c28", spec=0.1); E.draw("cyl", top @ T(0, 0.55, 0) @ Sc(0.25, 0.3, 0.25), "#f28c28", spec=0.1)


# ------------------------------------------------------------------ levha
def plow(E, up, ang=0.0, plank=1.0, nails=0.0):
    """up: levha konumu (u). ang 0: duz levha, 0.8: V (egik). plank 0..1 birlesme."""
    k = cl(ang / 0.8)
    a = 0.8 * k; Lw = lerp(1.2, 1.55, k); tip = up + 0.0 + 0.55 * k
    sep = (1 - sm(plank)) * 2.6; lift = (1 - sm(plank)) * 1.4
    for s in (1, -1):
        w = np.array([-math.sin(a), s * math.cos(a)])
        c = np.array([tip, 0.0]) + w * Lw / 2
        psi = -a if s > 0 else a
        col = "#b98a54" if s > 0 else "#a67845"
        E.draw("rbox", B(c[0], 0.5 + 0.55 + lift, c[1] + s * sep) @ Ry(psi) @ Sc(0.18, 1.1, Lw), col, spec=0.1)
        for yy in (-0.3, 0.3):
            E.draw("box", B(c[0], 0.5 + 0.55 + lift + yy, c[1] + s * sep) @ Ry(psi) @ T(-0.1, 0, 0) @ Sc(0.04, 0.05, Lw * 0.98), "#6f4a2b", cast=False)
    if plank > 0.95:
        E.draw("rbox", B(up - 0.2 + 0.3 * k, 1.05, 0) @ Sc(0.25, 0.14, 0.5), "#6f4a2b")     # baglanti tahtasi
        E.draw("rbox", B(up - 1.0, 1.55, 0) @ Sc(2.0, 0.12, 0.12), "#6f4a2b")               # tutamak
        for sv in (-0.5, 0.5):
            E.draw("rbox", B(up - 0.5, 1.2, sv) @ Rz(0.0) @ Sc(1.0, 0.1, 0.1), "#6f4a2b", cast=False)
    for i in range(5):
        if nails * 1.25 - i * 0.18 > 0.0:
            E.draw("sphere", B(tip + 0.12, 0.85 + 0.1 * (i % 3), (i - 2) * 0.22) @ Sc(0.07), "#3a3a3a", spec=0.6, cast=False)


# ------------------------------------------------------------------ insanlar
def man_push(m, ph, expr=0.0):
    m.walk(ph, amp=0.35); m.pose_arms(left=ARMS_FWD[0], right=ARMS_FWD[1]); m.look(0, 0.0); m.push()


def hero_at(S, u, v=0.0, y=0.0, yaw=None, expr=0.4, lift=0.0):
    draw_man(g.hero, Wp(u, v, y), yaw_along() if yaw is None else yaw, expr=expr, lift=lift)


def world(S, up=None, ang=0.0, plank=1.0, plow_on=True, fp=0.0, side=None, manmix=0.0, door=0.0, doors=0.0, fall=True):
    E = S.E
    village(E, up, S.cam_[0] if S.cam_ else None, doors)
    if up is not None and plow_on: plow(E, up, ang, plank, 1.0)
    front_pile(E, up if up is not None else U0, fp) if fp > 0.01 else None
    if side is not None: side_mounds(E, side, manmix)
    door_mound(E, door)
    if fall and S.cam_: flakes(E, S.tl, S.cam_[0])


# ------------------------------------------------------------------ sahneler
def U_kar(S):
    u = S.u; tl = S.tl
    c = np.array([-2.0, 1.2, -1.0])
    cam(S, orb(c, lerp(13, 7.5, u), lerp(4.5, 2.4, u), 0.6, 1.5, u), (-2.5, 1.3, -0.5), 62, SKY, ctr=(-2, 1, 0), ext=20)
    if S.pose: pose(g.hero, look=(0.3, 0.1), L=SHRUG[0], R=SHRUG[1]); return
    village(S.E, None, S.cam_[0]); flakes(S.E, tl, S.cam_[0], 160)
    hero_at(S, -3.0, 1.0, -0.25, yaw=0.3 + 3 * u, expr=-0.3)
    hen(S.E, (2.5, 0.25, 4.5), yaw=1.5, s=1.2, peck=abs(math.sin(tl * 4)))


def U_sorun(S):
    u = S.u; tl = S.tl
    cam(S, v3(Wp(-12.5, -5.5, 2.4), Wp(-5.5, -3.8, 1.6), sm(u)), v3(Wp(-7.5, 0, 1.0), Wp(-4.5, 0, 1.3), sm(u)), 66, SKY, ctr=Wp(-6, 0, 1), ext=16)
    if S.pose:
        pose(g.hero, look=(0.2, 0.2), L=SHRUG[0], R=SHRUG[1]); pose(g.kids[0], look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1]); return
    village(S.E, None, S.cam_[0]); flakes(S.E, tl, S.cam_[0])
    b = abs(math.sin(tl * 3.2))
    hero_at(S, -6.5, 0.5, -0.3 + 0.1 * b, yaw=yaw_along() + 0.2, expr=-0.7)
    draw_man(g.kids[0], Wp(-8.8, -1.4, -0.35 + 0.15 * abs(math.sin(tl * 4 + 1))), yaw_along() + 0.6, expr=-0.5)


def U_levha(S):
    u = S.u; tl = S.tl
    p = sm(cl(u / 0.55)); nl = cl((u - 0.5) / 0.4)
    c = np.array(Wp(U0, 0, 0.9))
    cam(S, orb(c, lerp(10.0, 7.0, u), lerp(3.6, 2.2, u), 0.5, -0.6, u), (c[0], 1.0, c[2]), 58, SKY, ctr=tuple(c), ext=12)
    if S.pose: pose(g.hero, look=(0, 0.3), L=ARMS_HOLD[0], R=ARMS_HOLD[1]); return
    village(S.E, None, S.cam_[0]); flakes(S.E, tl, S.cam_[0], 90)
    plow(S.E, U0, 0.0, p, nl)
    hero_at(S, U0 - 1.8, 0.2, -0.2, yaw=yaw_along() + 0.1, expr=0.7, lift=0.12 * abs(math.sin(tl * 6)) * (u > 0.5))


def PU_it(u): return lerp(U0, -2.5, sm(cl(u * 1.05)))


def U_it(S):
    u = S.u; tl = S.tl
    up = PU_it(u); fp = sm(cl((up - U0) / 6.0))
    cc = np.array(Wp(up + 0.5, 0, 1.0))
    cam(S, orb(cc, lerp(7.5, 6.5, u), lerp(3.2, 2.2, u), -1.5, 0.1, u), tuple(cc), 64, SKY, ctr=Wp(up, 0, 1), ext=16)
    if S.pose: man_push(g.hero, tl * 6.0); return
    world(S, up, 0.0, 1.0, True, fp, None)
    hero_at(S, up - 1.75, 0.0, 0.0, expr=0.2, lift=0.0)


def U_agir(S):
    u = S.u; tl = S.tl
    up = -2.5 + 0.08 * math.sin(tl * 9) * (1 - u)
    c = np.array(Wp(-1.5, 0, 1.2))
    cam(S, orb(c, lerp(8.0, 5.0, u), lerp(1.4, 0.9, u), 0.5, -0.8, u), (c[0], 1.6, c[2]), 62, SKY, ctr=tuple(c), ext=13)
    if S.pose: man_push(g.hero, 0.6 + tl * 2.0); return
    world(S, up, 0.0, 1.0, True, 1.0 + 0.1 * u, None)
    hero_at(S, up - 1.75 - 0.05 * math.sin(tl * 9), 0.0, 0.0, expr=-0.9)
    for k in range(3):   # ter damlalari
        ph = (tl * 0.9 + k / 3) % 1.0
        S.E.draw("sphere", T(*Wp(up - 1.9, 0.25 + 0.1 * k, 1.75 - 0.5 * ph)) @ Sc(0.07, 0.11, 0.07), "#9fd8ff", emissive=0.3, cast=False)


def PU_egik(u): return lerp(-2.5, 3.5, sm(cl((u - 0.3) / 0.7)))


def U_egik(S):
    u = S.u; tl = S.tl
    up = PU_egik(u); k = sm(cl(u / 0.3) * 1.0); fp = 1.1 * (1 - sm(cl((u - 0.15) / 0.3)))
    eye = v3(Wp(-7.5, -8.0, 6.4), Wp(up - 4.0, -7.0, 4.4), sm(u))
    cam(S, eye, v3(Wp(-2.0, 0, 1.0), Wp(up + 0.3, 0, 0.6), sm(u)), 64, SKY, ctr=Wp(up - 1, 0, 1), ext=17)
    ph = tl * 6.0
    if S.pose: man_push(g.hero, ph); return
    world(S, up, 0.8 * k, 1.0, True, fp, up)
    hero_at(S, up - 1.75, 0.0, 0.0, expr=0.6, lift=0.0)


def PU_kapi(u): return lerp(3.5, 10.3, sm(cl(u * 1.05)))


def U_kapi(S):
    u = S.u; tl = S.tl
    up = PU_kapi(u); dm = sm(cl((up - 8.0) / 2.3))
    eye = v3(Wp(-0.5, -8.5, 4.6), Wp(6.2, -7.0, 3.2), sm(u))
    cam(S, eye, v3(Wp(up - 0.5, 0, 0.8), Wp(11.0, 0, 1.4), sm(u)), 66, SKY, ctr=Wp(up + 1, 0, 1), ext=18)
    if S.pose:
        if u < 0.85: man_push(g.hero, tl * 6.0)
        else: pose(g.hero, look=(0, 0.2), L=SHRUG[0], R=SHRUG[1])
        return
    world(S, up, 0.8, 1.0, True, 0.0, up, 0.0, dm)
    hero_at(S, up - 1.75, 0.0, 0.0, expr=0.4 if u < 0.85 else -0.7)


def U_adam(S):
    u = S.u; tl = S.tl
    eye = v3(Wp(-8.5, -5.2, 2.6), Wp(3.0, -5.0, 2.4), sm(u))
    cam(S, eye, v3(Wp(-4.0, 0.5, 1.4), Wp(7.0, 0.3, 1.4), sm(u)), 68, SKY, ctr=Wp(0, 0, 1), ext=24)
    if S.pose: pose(g.hero, look=(0, 0.2), L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    world(S, 10.3, 0.8, 1.0, False, 0.0, 10.3, sm(cl(u * 1.05)), 1.0 - sm(cl(u * 1.6)))
    hero_at(S, lerp(-5.5, 3.0, sm(u)), 0.0, 0.0, expr=0.9, lift=0.1 * abs(math.sin(tl * 6)))


def U_koy(S):
    u = S.u; tl = S.tl
    c = np.array(Wp(0.5, 0, 1.2))
    cam(S, orb(c, lerp(17, 11, u), lerp(7.5, 4.0, u), -0.2, 0.9, u), (c[0], 1.4, c[2]), 66, SKY, ctr=tuple(c), ext=22)
    allm = list(g.kids) + list(g.adults)
    if S.pose:
        pose(g.hero, look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1])
        for m in allm: pose(m, look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1])
        return
    world(S, 10.3, 0.8, 1.0, False, 0.0, 10.3, 1.0, 0.0, doors=sm(cl(u * 2)))
    extra_men(S)
    hero_at(S, 0.5, 0.0, 0.0, expr=1.0, lift=0.15 * abs(math.sin(tl * 6)))
    for k, m in enumerate(allm):
        draw_man(m, Wp(-6 + 3.3 * k, 0.4 * (-1) ** k, 0.0), yaw_along() + 1.2 * (-1) ** k, expr=0.9, lift=0.14 * abs(math.sin(tl * 7 + k * 1.3)))


EXTRA = [(-5.5, 5.0, 8), (-2.0, -5.5, 9), (4.0, 5.5, 10), (7.5, -5.5, 11), (0.0, 6.5, 12), (10.5, 3.0, 13)]
def extra_men(S, s=1.0):
    for (u, v, st) in EXTRA: snowman(S.E, u, v, s, st)


def U_son(S):
    u = S.u; tl = S.tl
    c = np.array(Wp(0.5, 0, 1.2))
    cam(S, orb(c, lerp(13, 19, u), lerp(3.2, 8.0, u), 1.0, 2.6, u), (c[0], 1.6, c[2]), 66, "#c8d8e6", ctr=tuple(c), ext=22)
    allm = list(g.kids) + list(g.adults)
    if S.pose:
        pose(g.hero, look=(0, 0.3), L=ARMS_UP[0], R=ARMS_UP[1])
        for m in allm: pose(m, look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1])
        return
    world(S, 10.3, 0.8, 1.0, False, 0.0, 10.3, 1.0, 0.0, doors=1.0)
    extra_men(S)
    hero_at(S, 0.5, 0.0, 0.0, expr=1.0, lift=0.4 * abs(math.sin(tl * 6)))
    for k, m in enumerate(allm):
        draw_man(m, Wp(-6 + 3.3 * k, 0.4 * (-1) ** k, 0.0), yaw_along() + 1.2 * (-1) ** k, expr=0.9, lift=0.3 * abs(math.sin(tl * 6 + k)))
    hen(S.E, Wp(UK(4), -1.95, 0.5 + 2.55 + 0.25), yaw=1.0, s=0.7, peck=abs(math.sin(tl * 4)))


FN = {"kar": U_kar, "sorun": U_sorun, "levha": U_levha, "it": U_it, "agir": U_agir, "egik": U_egik, "kapi": U_kapi,
      "adam": U_adam, "koy": U_koy, "son": U_son}


# ------------------------------------------------------------------ render
def make_engine(half=False):
    w, h = (W // 2, H // 2) if half else (W, H)
    E = Engine(w, h, samples=4, shadow_res=2048)
    g.E = E; TB.mk_men(E)
    return E


def frame(E, plan, t, total):
    return TB.render_frame(E, plan, t, total, FN)


# ------------------------------------------------------------------ ses
def make_audio(plan, total, out):
    SR = 44100; n = int(total * SR); voice = np.zeros(n, np.float32); sfx = np.zeros(n, np.float32)
    T0 = {p["key"]: p for p in plan}
    def add(arr, a, gain):
        i0 = max(0, int(a * SR)); i1 = min(n, i0 + len(arr))
        if i1 > i0: sfx[i0:i1] += arr[:i1 - i0] * gain
    for p in plan:
        if p["wav"] is not None:
            x = p["wav"]; i0 = int(p["t0"] * SR); voice[i0:i0 + len(x)] += x[:max(0, n - i0)]
    tt = np.arange(n) / SR
    w1 = TB.noise_lp(n, 0.02, 3).astype(np.float32) * (0.7 + 0.3 * np.sin(tt * 0.9))
    sfx += w1 * 0.55
    def span(k0, k1): return T0[k0]["t0"], T0[k1]["t0"] + T0[k1]["dur"] + TB.GAP
    def crunch(a, b, rate, gain):
        rs = np.random.RandomState(13)
        for k in range(int((b - a) * rate)):
            i = int((a + (k + rs.uniform(0, 0.5)) / rate) * SR); m = int(0.07 * SR)
            if i + m < n: sfx[i:i + m] += (rs.randn(m).astype(np.float32) * np.linspace(1, 0, m) ** 2) * gain
    def thump(a, gain):
        d = int(0.25 * SR); tq = np.arange(d) / SR; x = np.sin(2 * np.pi * (90 - 50 * tq / 0.25) * tq) * np.exp(-tq * 14); add(x.astype(np.float32), a, gain)
    def ding(a, f, gain):
        d = int(0.5 * SR); tq = np.arange(d) / SR; x = (np.sin(2 * np.pi * f * tq) + 0.3 * np.sin(2 * np.pi * f * 2 * tq)) * np.exp(-tq * 7); add(x.astype(np.float32), a, gain)
    for k0, k1, rate in (("levha", "levha", 5), ("it", "it", 3.2), ("egik", "kapi", 3.2), ("adam", "koy", 2.5)):
        a, b = span(k0, k1); crunch(a, b, rate, 0.3)
    thump(T0["agir"]["t0"] + 0.3, 0.7); thump(T0["levha"]["t0"] + 0.55 * T0["levha"]["dur"], 0.5)
    a = T0["son"]["t0"]
    for k, f in enumerate((523, 659, 784, 1047, 1319)): ding(a + 0.1 + k * 0.1, f, 0.22)
    pk = np.abs(voice).max() + 1e-9; voice = voice / pk * 0.85
    mix = voice + sfx / (np.abs(sfx).max() + 1e-9) * 0.3
    mix = np.clip(mix, -1, 1)
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((mix * 32767).astype("<i2").tobytes())
    print("ses ok", out)


def main():
    cmd = sys.argv[1]
    plan, total = TB.build_plan(UNITS, KR)
    if cmd == "plan":
        for p in plan: print(f'{p["i"]:2d} {p["key"]:9s} {p["t0"]:7.2f} {p["dur"]:5.2f}')
        print("toplam", round(total, 1), "sn", int(total * FPS), "kare"); return
    if cmd == "still":
        E = make_engine(len(sys.argv) > 5 and sys.argv[5] == "half")
        from PIL import Image
        # still BIRIM SN out [half]  |  still all SN out  (her birimden 1 kare)
        if sys.argv[2] == "all":
            for p in plan:
                sec = float(sys.argv[3]) * p["dur"]
                Image.fromarray(frame(E, plan, p["t0"] + sec, total)).save(f'{sys.argv[4]}_{p["i"]:02d}_{p["key"]}.png'); print("ok", p["key"], flush=True)
            return
        key, sec, out = sys.argv[2], float(sys.argv[3]), sys.argv[4]
        p = next(q for q in plan if q["key"] == key)
        Image.fromarray(frame(E, plan, p["t0"] + sec, total)).save(out); print("ok", out); return
    if cmd == "part":
        k, n, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        nf = int(total * FPS); a = nf * k // n; b = nf * (k + 1) // n
        E = make_engine()
        pr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        for i in range(a, b):
            pr.stdin.write(np.ascontiguousarray(frame(E, plan, i / FPS, total)).tobytes())
            if (i - a) % 50 == 0: print(f"part{k} kare {i - a}/{b - a}", flush=True)
        pr.stdin.close(); pr.wait(); print("part bitti", out); return
    if cmd == "audio":
        make_audio(plan, total, sys.argv[2]); return


if __name__ == "__main__":
    main()

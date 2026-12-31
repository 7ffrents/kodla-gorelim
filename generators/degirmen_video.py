"""Yel degirmeni "nasil icat edersin" videosu (dikey 1080x1920, 24 fps) - Thunderbolt tasarimi: ayni koy, ayni 3D motor, alt kelime altyazi, ust bar yok.
Ruzgar -> direk + 4 carsaf kanat -> donuyor ama bos -> degirmen tasi -> bugday -> un ruzgarla ucuyor -> cuval -> firin -> ekmek.
Kullanim:
  python degirmen_video.py plan | still BIRIM SANIYE out.png [half] | part K N OUT.mp4 | audio OUT.wav
Sesler: $DG_DIR/uNN_<anahtar>.wav (tools/tts.py Chatterbox).
"""
import sys, os, math, subprocess, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thunderbolt_video as TB
from thunderbolt_video import (T, Sc, Rx, Ry, Rz, sm, cl, lerp, v3, orb, cam, pose, draw_man, heading, ARMS_UP, ARMS_FWD, SHRUG, CHIN, ARMS_HOLD,
                               HOUSES, WALLS, ROOFS, TREES, hpose, ground, tree, house, g, SKY_DAY, SKY_GREY, W, H, FPS)
from engine3d import Engine, post
from degirmen_units import UNITS

DG = os.environ.get("DG_DIR", "/tmp/dg")
TB.THB = DG
WCX, WCZ = 1.0, 1.0                      # degirmen
HUB = np.array([WCX - 1.9, 7.4, WCZ])    # kanat ekseni (x yonunde, ruzgar -x'ten esiyor)
PL_Y = 1.7                               # tas platformu
OVX, OVZ = 8.8, 3.5                     # firin
WARM = "#f6c08f"
CLOTH = ["#e0453a", "#3b82d6", "#f2c230", "#45b36b"]


def mixc(a, b, f):
    f = cl(f); pa = [int(a[i:i + 2], 16) for i in (1, 3, 5)]; pb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(round(pa[i] + (pb[i] - pa[i]) * f)) for i in range(3))


def rot_y_to(v):
    v = np.asarray(v, float); v = v / (np.linalg.norm(v) + 1e-12)
    c = float(v[1]); R = np.eye(4)
    if c < -0.9999: R[:3, :3] = Rx(math.pi)[:3, :3]; return R
    ax = np.cross([0, 1, 0], v); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R[:3, :3] = np.eye(3) + K + K @ K / (1 + c)
    return R


def seg(E, a, b, w, col, emissive=0.0, alpha=1.0, spec=0.2, cast=True, depth_write=True):
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; L = float(np.linalg.norm(d))
    if L < 1e-5: return
    E.draw("cyl", T(*((a + b) / 2)) @ rot_y_to(d) @ Sc(w, L, w), col, emissive=emissive, alpha=alpha, spec=spec, cast=cast, depth_write=depth_write)


# ------------------------------------------------------------------ nesneler
def hen(E, p, yaw=0.0, s=1.5, col="#a8662f", peck=0.0, flap=0.0, white=0.0):
    c = mixc(col, "#fbfbf6", white)
    M = T(*p) @ Ry(yaw) @ Sc(s)
    E.draw("sphere", M @ T(0, 0.42, 0) @ Rx(-0.2) @ Sc(0.55, 0.5, 0.75), c, spec=0.2)
    E.draw("sphere", M @ T(0, 0.58, -0.4) @ Sc(0.3, 0.3, 0.4), c, spec=0.2)                       # kuyruk
    hx = M @ T(0, 0.78 - 0.3 * peck, 0.36 + 0.12 * peck)
    E.draw("sphere", hx @ Sc(0.3), c, spec=0.2)
    E.draw("box", hx @ T(0, -0.02, 0.2) @ Sc(0.1, 0.07, 0.14), "#ff9a1a", spec=0.2)
    E.draw("box", hx @ T(0, 0.17, 0.0) @ Sc(0.06, 0.12, 0.2), "#e0302a", spec=0.2)
    E.draw("box", hx @ T(0, -0.14, 0.14) @ Sc(0.05, 0.1, 0.05), "#e0302a", spec=0.2)
    for sx in (-1, 1):
        E.draw("sphere", hx @ T(sx * 0.12, 0.05, 0.11) @ Sc(0.05), "#111111", spec=0.8, cast=False)
        E.draw("sphere", M @ T(sx * 0.3, 0.45 + flap * 0.12, 0.0) @ Rz(sx * flap * 0.8) @ Sc(0.12, 0.28, 0.5), mixc(c, "#7a4a22", 0.35 * (1 - white)), spec=0.2)
        E.draw("box", M @ T(sx * 0.12, 0.1, 0.05) @ Sc(0.05, 0.22, 0.05), "#e0a020", spec=0.2)


def sheet(E, p, ang, col, s=1.0):
    E.draw("box", T(*p) @ Ry(ang) @ Rx(0.8 * math.sin(ang * 2.3)) @ Sc(1.7 * s, 0.05, 1.2 * s), col, spec=0.05, cast=False)


def hat(E, p, ang, col="#2a2a35"):
    M = T(*p) @ Rz(ang * 1.4) @ Rx(ang)
    E.draw("cyl", M @ Sc(0.9, 0.08, 0.9), col, spec=0.1, cast=False)
    E.draw("cyl", M @ T(0, 0.22, 0) @ Sc(0.5, 0.4, 0.5), col, spec=0.1, cast=False)


def flyers(E, t, amp=1.0):
    r = np.random.RandomState(21)
    for k in range(9):
        z0 = r.uniform(-12, 12); y0 = r.uniform(2.0, 7.0); ph = r.uniform(0, 6.3); sp = r.uniform(7, 11); off = r.uniform(0, 70)
        x = -30 + ((t * sp + off) % 64)
        y = y0 + 1.2 * math.sin(t * 1.6 + ph); z = z0 + 1.5 * math.sin(t * 1.1 + ph * 2)
        if k % 3 == 2: hat(E, (x, y, z), t * 4 + ph)
        else: sheet(E, (x, y, z), t * 3.3 + ph, ["#f4f1ea", "#9fd0f0", "#f0b8c8", "#f2e3a0"][k % 4])


def wind(E, t, ctr, n=46, alpha=0.5, speed=22.0):
    r = np.random.RandomState(8)
    for k in range(n):
        x0 = r.uniform(0, 70); y = r.uniform(0.6, 11); z = ctr[2] + r.uniform(-16, 16); L = r.uniform(1.8, 4.0)
        x = ctr[0] - 35 + ((x0 + t * speed) % 70)
        E.draw("rbox", T(x, y, z) @ Sc(L, 0.035, 0.035), "#ffffff", alpha=alpha, depth_write=False, cast=False)


def village(E, wh=0.0, eye=None):
    ground(E)
    for x, z, h in TREES:
        if eye is not None and math.hypot(x - eye[0], z - eye[2]) < 6.0: continue
        tree(E, x, z, h)
    for i in range(len(HOUSES)):
        house(E, hpose(i), mixc(WALLS[i], "#f7f7f2", wh), mixc(ROOFS[i], "#f1f1ec", wh * 0.9))


def frame_tower(E, grow=1.0, plat=True):
    """Ahsap iskele: 4 egik direk + capraz payanda + platform + gövde kafasi."""
    if grow <= 0.01: return
    top = 7.0 * grow
    for sx in (-1, 1):
        for sz in (-1, 1):
            xb, zb = WCX + sx * 1.7, WCZ + sz * 1.7
            xt, zt = WCX + sx * 0.95, WCZ + sz * 0.95
            seg(E, (xb, 0, zb), (lerp(xb, xt, grow), top, lerp(zb, zt, grow)), 0.22, "#8a5a34", spec=0.1)
    for yb in (1.0, 3.4, 5.4):
        if yb > top: continue
        f = yb / 7.0
        hw = lerp(1.7, 0.95, f)
        for (a, b) in (((-1, -1), (1, -1)), ((1, -1), (1, 1)), ((1, 1), (-1, 1)), ((-1, 1), (-1, -1))):
            seg(E, (WCX + a[0] * hw, yb, WCZ + a[1] * hw), (WCX + b[0] * hw, yb, WCZ + b[1] * hw), 0.12, "#6f4a2b", spec=0.1)
    if grow > 0.95:
        E.draw("rbox", T(WCX - 0.1, 7.45, WCZ) @ Sc(2.6, 1.3, 2.1), "#b07a42", spec=0.1)
        E.draw("rbox", T(WCX - 0.1, 8.25, WCZ) @ Sc(2.9, 0.35, 2.4), "#8c3b2a", mat=8, spec=0.1)
    if plat:
        E.draw("rbox", T(WCX, PL_Y, WCZ) @ Sc(3.2, 0.2, 3.2), "#a9774a", spec=0.1)


def blades(E, ang, grow=1.0, hub=None):
    if grow <= 0.01: return
    H0 = HUB if hub is None else hub
    E.draw("cyl", T(*(H0 + np.array([0.25, 0, 0]))) @ Rz(math.pi / 2) @ Sc(0.45, 2.4, 0.45), "#59606a", spec=0.5)
    E.draw("sphere", T(*(H0 + np.array([-0.15, 0, 0]))) @ Sc(0.8), "#59606a", spec=0.5)
    for k in range(4):
        a = ang + k * math.pi / 2
        M = T(*H0) @ Rx(a)
        L = 5.4 * grow
        E.draw("box", M @ T(0, L / 2, 0) @ Sc(0.16, L, 0.2), "#7a5636", spec=0.1)
        E.draw("box", M @ T(-0.08, L * 0.58, 0.8 * grow) @ Sc(0.05, L * 0.72, 1.5 * grow), CLOTH[k], spec=0.05, cast=True)
        E.draw("box", M @ T(-0.1, L * 0.58, 0.8 * grow) @ Sc(0.03, L * 0.72, 0.12 * grow), mixc(CLOTH[k], "#ffffff", 0.6), spec=0.05, cast=False)


def machine(E, stone_y=None, tl=0.0, spin=0.0, hopper=False, grain=0.0, shaft=True):
    """Tas platformda: alt tas sabit, ust tas doner; hunide bugday; mil."""
    cx, cz = WCX, WCZ
    if stone_y is None: return
    E.draw("cyl", T(cx, PL_Y + 0.28, cz) @ Sc(2.3, 0.35, 2.3), "#8e8f94", mat=0, spec=0.2)
    M = T(cx, stone_y, cz) @ Ry(spin)
    E.draw("cyl", M @ Sc(2.1, 0.4, 2.1), "#a5a6ab", spec=0.2)
    for k in range(6):
        E.draw("box", M @ Ry(k * math.pi / 3) @ T(0, 0.22, 0) @ Sc(1.9, 0.05, 0.16), "#4d4e54", spec=0.1, cast=False)
    if shaft:
        E.draw("cyl", T(cx, (stone_y + 7.4) / 2, cz) @ Sc(0.26, 7.4 - stone_y, 0.26), "#59606a", spec=0.5)
        for k in range(8):
            E.draw("box", T(cx, stone_y + 0.6 + k * 0.75, cz) @ Ry(spin) @ Sc(0.34, 0.07, 0.34), "#d9d9d9", cast=False)
        E.draw("cyl", T(cx, 7.4, cz) @ Sc(0.9, 0.22, 0.9), "#59606a", spec=0.5)
    if hopper:
        for sx in (-1, 1):
            for sz in (-1, 1):
                seg(E, (cx + sx * 0.7, PL_Y + 0.3, cz + sz * 0.7), (cx + sx * 0.5, 3.5, cz + sz * 0.5), 0.07, "#6f4a2b", spec=0.1)
        E.draw("rbox", T(cx + 0.55, 3.75, cz) @ Sc(1.3, 0.7, 1.3), "#b07a42", spec=0.1)
        E.draw("rbox", T(cx + 0.55, 4.05, cz) @ Sc(1.0, 0.1, 1.0), "#3a2a1a", spec=0.1, cast=False)


def outlet(E, flow=0.0):
    seg(E, (WCX + 0.9, 2.15, WCZ + 0.9), (WCX + 0.9, 1.55, WCZ + 2.1), 0.3, "#8a5a34", spec=0.1)


def sack(E, p, fill=1.0, col="#d9c08c", s=1.0):
    if fill <= 0.02: return
    E.draw("rbox", T(p[0], p[1] + 0.55 * s * fill, p[2]) @ Sc(1.0 * s, 1.1 * s * fill, 0.8 * s), col, spec=0.05)
    E.draw("sphere", T(p[0], p[1] + 1.1 * s * fill + 0.05, p[2]) @ Sc(0.4 * s, 0.25 * s, 0.35 * s), mixc(col, "#6b4a2f", 0.35), spec=0.05)
    E.draw("box", T(p[0], p[1] + 0.55 * s * fill, p[2] + 0.41 * s) @ Sc(0.4 * s, 0.1 * s, 0.02), "#7a5b34", cast=False)


def flour(E, t, src, n=46, drift=7.5, life=3.2, grow=1.0, fall_to=None):
    r = np.random.RandomState(4)
    for k in range(n):
        ph = (t / life + r.uniform(0, 1)) % 1.0; age = ph * life
        if fall_to is not None:
            f = min(1.0, age / 0.6)
            if age > 0.6: continue
            pos = np.array([src[0] + r.uniform(-0.1, 0.1), lerp(src[1], fall_to, f), src[2] + 0.5 * f + r.uniform(-0.1, 0.1)]); sz = 0.16
        else:
            pos = np.array([src[0] + drift * age + r.uniform(-0.2, 0.2), src[1] + 0.9 * age + 0.5 * math.sin(age * 3 + k) - 0.6 * age * age * 0.3,
                            src[2] + 0.6 * age * r.uniform(-1, 1) + 0.4 * math.sin(age * 2.5 + k)]); sz = (0.2 + 0.9 * ph) * grow
        E.draw("sphere", T(*pos) @ Sc(sz), "#fbfbf6", alpha=0.75 * (1 - 0.6 * ph), depth_write=False, cast=False, spec=0.0)


def oven(E, build=1.0, fire=0.0, t=0.0, smoke=0.0):
    if build <= 0.01: return
    b = sm(build)
    E.draw("rbox", T(OVX, 1.1 * b, OVZ) @ Sc(3.2, 2.2 * b, 2.6), "#a8553a", mat=5, spec=0.05)
    E.draw("rbox", T(OVX, 2.3 * b, OVZ) @ Sc(3.4, 0.25, 2.8), "#7b4a38", spec=0.05)
    if b > 0.9:
        E.draw("box", T(OVX - 1.62, 1.0, OVZ) @ Sc(0.1, 1.2, 1.5), "#14100c", cast=False)
        E.draw("cyl", T(OVX + 0.7, 3.2, OVZ) @ Sc(0.7, 1.9, 0.7), "#7a4a38", spec=0.05)
        if fire > 0.01:
            fl = 0.75 + 0.25 * math.sin(t * 17)
            E.draw("sphere", T(OVX - 1.5, 0.8 + 0.05 * math.sin(t * 13), OVZ) @ Sc(0.5 * fire, 0.7 * fire * fl, 0.9 * fire), "#ffb02e", emissive=1.0, cast=False)
            E.draw("sphere", T(OVX - 1.5, 0.75, OVZ) @ Sc(0.3 * fire, 0.45 * fire * fl, 0.55 * fire), "#fff0a0", emissive=1.0, cast=False)
            E.draw("sphere", T(OVX - 2.2, 0.9, OVZ) @ Sc(3.2 * fire, 2.2 * fire, 3.2 * fire), "#ff9a30", emissive=1.0, alpha=0.1, depth_write=False, cast=False)
    if smoke > 0:
        for k in range(10):
            ph = (t * 0.45 + k / 10.0) % 1.0
            E.draw("sphere", T(OVX + 0.7 + 3.0 * ph, 4.2 + 3.6 * ph, OVZ + 0.3 * math.sin(k + t)) @ Sc(0.5 + 1.1 * ph), "#d5d5d8", alpha=0.55 * (1 - ph) * smoke, depth_write=False, cast=False)


def table(E):
    for sz in (-1, 1):
        for sx in (-1, 1):
            E.draw("box", T(OVX - 3.0 + sx * 1.0, 0.45, OVZ + sz * 0.55) @ Sc(0.12, 0.9, 0.12), "#6f4a2b", spec=0.1)
    E.draw("box", T(OVX - 3.0, 0.93, OVZ) @ Sc(2.4, 0.1, 1.4), "#a9774a", spec=0.1)


def loaf(E, p, ang=0.0, s=1.0):
    M = T(*p) @ Ry(ang) @ Sc(s)
    E.draw("sphere", M @ Sc(0.85, 0.42, 0.45), "#d9a24a", spec=0.25)
    for k in (-1, 0, 1):
        E.draw("box", M @ T(k * 0.22, 0.17, 0) @ Rz(0.5) @ Sc(0.05, 0.03, 0.34), "#b57a2c", cast=False)


def aroma(E, t, c, a=1.0):
    for k in range(5):
        ph = (t * 0.5 + k / 5.0) % 1.0
        for j in range(5):
            y = c[1] + ph * 3.0 + j * 0.25
            E.draw("sphere", T(c[0] + 0.25 * math.sin(y * 3 + k * 2), y, c[2] + (k - 2) * 0.7) @ Sc(0.18), "#ffe38a", emissive=0.9, alpha=0.5 * (1 - ph) * a, depth_write=False, cast=False)


def world(S, wh=0.0, tower=0.0, sails=0.0, ang=0.0, stone=None, spin=0.0, hopper=False, ov=0.0, fire=0.0, smoke=0.0, plat=True):
    E = S.E; t = S.tl
    village(E, wh, S.cam_[0] if S.cam_ else None)
    frame_tower(E, tower, plat=plat and stone is not None)
    blades(E, ang, sails)
    machine(E, stone, t, spin, hopper, shaft=sails > 0.5 and stone is not None)
    if stone is not None: outlet(E)
    oven(E, ov, fire, t, smoke)


# ------------------------------------------------------------------ sahneler
def U_ruzgar(S):
    u = S.u; tl = S.tl
    cam(S, v3((-12.5, 3.6, 6.5), (-7.5, 2.3, 7.0), sm(u)), (-3.0, 1.8, 3.5), 66, "#a9bccd", ctr=(-2, 1, 4), ext=20)
    if S.pose: pose(g.hero, look=(0.3, 0.1), L=ARMS_UP[0], R=(0.2, 0.3, 0.1)); return
    village(S.E, 0.0, S.cam_[0]); flyers(S.E, tl + 3.0); wind(S.E, tl, (0, 0, 3))
    draw_man(g.hero, (-3.5, 0.0, 3.5), heading(1.0, -0.2), expr=-0.9, lift=0.0)
    hat(S.E, (-3.0 + 7.0 * max(0, tl - 0.5) ** 1.4, 2.3 + 1.5 * max(0, tl - 0.5), 3.4 - 0.6 * max(0, tl - 0.5)), tl * 6)
    hen(S.E, (-1.0 + 0.2 * math.sin(tl * 3), 0.0, 6.0), yaw=1.5, s=1.5, flap=0.6 + 0.4 * math.sin(tl * 14))


def U_sorun(S):
    u = S.u; tl = S.tl
    cam(S, v3((-7, 12.0, 20), (9, 7.5, 12), sm(u)), (-0.5, 1.6, 4.0), 64, "#a9bccd", ctr=(0, 1, 2), ext=22)
    if S.pose: pose(g.hero, look=(-0.3, 0.1), L=SHRUG[0], R=SHRUG[1]); return
    village(S.E, 0.0, S.cam_[0]); flyers(S.E, tl + 8.0); wind(S.E, tl + 2, (0, 0, 3), 60, 0.55)
    draw_man(g.hero, (-2.0, 0.0, 5.0), heading(1.0, -0.4), expr=-0.4)
    hen(S.E, (2.5, 0.0, 6.8), yaw=1.0, s=1.5, peck=abs(math.sin(tl * 4)))


def U_kanat(S):
    u = S.u; tl = S.tl
    tw = sm(cl(u * 1.5)); sl = sm(cl((u - 0.62) / 0.33))
    c = np.array([WCX - 0.5, 4.0, WCZ])
    cam(S, orb(c, lerp(17, 12.5, u), lerp(2.5, 4.0, u), -1.1, 0.15, u), (WCX - 0.8, lerp(3.0, 5.5, u), WCZ), 62, SKY_DAY, ctr=(WCX, 3, WCZ), ext=14)
    if S.pose: pose(g.hero, look=(0, 0.3), L=ARMS_UP[0], R=ARMS_UP[1]); return
    world(S, tower=tw, sails=sl, ang=0.6 + tl * 0.25)
    wind(S.E, tl, (0, 0, 1), 26, 0.35)
    draw_man(g.hero, (-5.0, 0.0, 4.2), heading(1.0, -0.6), expr=0.7, lift=0.14 * abs(math.sin(tl * 6)) * (u > 0.4))


def U_don(S):
    u = S.u; tl = S.tl
    cam(S, v3((-11, 2.5, 6.0), (-6.5, 4.5, 5.5), sm(u)), v3((HUB[0], 5.2, HUB[2]), (HUB[0] + 1, 3.6, HUB[2]), sm(u)), 66, SKY_DAY, ctr=(WCX - 2, 3, WCZ), ext=14)
    if S.pose: pose(g.hero, look=(0, 0.4), L=SHRUG[0], R=SHRUG[1]); return
    ang = 0.9 * tl ** 1.5 + 2.0 * tl * u
    world(S, tower=1.0, sails=1.0, ang=ang)
    wind(S.E, tl, (0, 0, 1), 34, 0.4)
    draw_man(g.hero, (-4.2, 0.0, 4.2), heading(0.9, -1.0), expr=-0.6)
    hen(S.E, (-2.0, 0.0, 6.2), yaw=0.6, s=1.5, peck=abs(math.sin(tl * 3)))


def U_tas(S):
    u = S.u; tl = S.tl
    c = np.array([WCX, 3.0, WCZ])
    cam(S, orb(c, lerp(9.0, 6.0, u), lerp(2.5, 1.5, u), -0.7, 0.45, u), (WCX, lerp(5.0, 2.3, u), WCZ), 60, SKY_DAY, ctr=(WCX, 3, WCZ), ext=12)
    if S.pose: pose(g.hero, look=(0, 0.3), L=ARMS_UP[0], R=ARMS_UP[1]); return
    fall = cl(u / 0.45)
    sy = lerp(9.0, 2.3, fall * fall)
    if fall >= 1: sy = 2.3 + 0.18 * abs(math.sin((u - 0.45) * 14)) * math.exp(-(u - 0.45) * 7)
    spin = 0.0 if u < 0.55 else (tl - 0.55 * S.d) * 5.0
    world(S, tower=1.0, sails=1.0, ang=1.0 + tl * 2.2, stone=sy, spin=spin)
    draw_man(g.hero, (-1.8, 0.0, 4.2), heading(2.0, -2.0), expr=0.8, lift=0.12 * abs(math.sin(tl * 6)) * (u > 0.45))


def U_bugday(S):
    u = S.u; tl = S.tl
    c = np.array([WCX, 2.8, WCZ])
    cam(S, orb(c, lerp(8.5, 5.5, u), lerp(2.8, 2.0, u), 0.2, 1.2, u), (WCX, 2.6, WCZ), 58, SKY_DAY, ctr=(WCX, 2.5, WCZ), ext=11)
    if S.pose: pose(g.hero, look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1]); return
    world(S, tower=1.0, sails=1.0, ang=2.0 + tl * 2.4, stone=2.3, spin=tl * 5.0, hopper=True)
    hp = np.array([WCX + 2.9, 0.0, WCZ + 2.2])
    draw_man(g.hero, tuple(hp), heading(WCX - hp[0], WCZ - hp[2]), expr=0.7)
    tip = sm(cl((u - 0.15) / 0.3))
    bpos = np.array([WCX + 1.9, 3.0, WCZ + 1.4])
    S.E.draw("cyl", T(*bpos) @ Rz(-0.9 * tip) @ Sc(0.6, 0.55, 0.6), "#b8bcc2", spec=0.5)
    r = np.random.RandomState(2)
    if u > 0.25:
        for k in range(26):
            ph = ((tl - 0.25 * S.d) * 1.4 + r.uniform(0, 1)) % 1.0
            x = lerp(bpos[0] - 0.2, WCX + 0.55, min(1.0, ph * 2.0)); y = lerp(bpos[1] + 0.1, 3.95, min(1.0, ph * 1.0)) - 1.2 * (1 - min(1.0, ph * 2)) ** 2 * 0
            y = bpos[1] - 0.3 - (bpos[1] - 4.0) * 0 - ph * 0.9
            S.E.draw("sphere", T(x + 0.1 * math.sin(k), max(3.95, y + 0.3), WCZ + 0.9 * (1 - min(1.0, ph * 2)) * 0.6 + r.uniform(-0.15, 0.15)) @ Sc(0.1, 0.07, 0.1), "#e0b63a", cast=False)
        for k in range(14):
            ph = ((tl * 1.7) + k / 14.0) % 1.0
            S.E.draw("sphere", T(WCX + 0.55 - 0.1 * math.sin(k), 3.7 - 1.3 * ph, WCZ + 0.1 * math.cos(k)) @ Sc(0.09, 0.06, 0.09), "#e0b63a", cast=False)


def U_un(S):
    u = S.u; tl = S.tl
    wh = sm(cl((u - 0.15) / 0.8)) * 0.9
    cam(S, v3((WCX - 4.5, 2.4, WCZ + 7.5), (-16, 13.0, 24), sm(u)), v3((WCX + 1, 2.0, WCZ + 1), (6, 2.5, -4), sm(u)), 64, SKY_DAY, ctr=(WCX + 4, 2, WCZ), ext=22)
    if S.pose: pose(g.hero, look=(0.2, 0.2), L=(0.2, 0.2, 0.3), R=ARMS_UP[1]); return
    world(S, wh=wh, tower=1.0, sails=1.0, ang=3.0 + tl * 2.6, stone=2.3, spin=tl * 5.0, hopper=True)
    flour(S.E, tl, (WCX + 0.9, 1.7, WCZ + 1.9), 60, 7.5, 3.0, 1.0)
    wind(S.E, tl, (0, 0, 1), 30, 0.35)
    draw_man(g.hero, (WCX - 2.0, 0.0, WCZ + 4.5), heading(1.0, -0.3), expr=-0.9)
    hen(S.E, (WCX + 3.0, 0.0, WCZ + 5.5), yaw=0.6, s=1.5, white=sm(cl((u - 0.3) / 0.5)), flap=0.5 + 0.5 * math.sin(tl * 12))


def U_cuval(S):
    u = S.u; tl = S.tl
    wh = 0.9 * (1 - sm(cl(u * 1.4)))
    c = np.array([WCX + 0.3, 1.3, WCZ + 2.3])
    cam(S, orb(c, lerp(8.0, 5.0, u), lerp(2.2, 1.2, u), 0.5, 1.2, u), (WCX, 1.6, WCZ + 1.6), 60, SKY_DAY, ctr=(WCX, 1.5, WCZ + 2), ext=11)
    if S.pose: pose(g.hero, look=(0, 0.3), L=ARMS_HOLD[0], R=ARMS_HOLD[1]); return
    world(S, wh=wh, tower=1.0, sails=1.0, ang=4.0 + tl * 2.6, stone=2.3, spin=tl * 5.0, hopper=True)
    fill = sm(cl((u - 0.3) / 0.6))
    sack(S.E, (WCX + 0.9, 0.0, WCZ + 2.7), max(0.05, fill))
    flour(S.E, tl, (WCX + 0.9, 1.6, WCZ + 2.0), 22, fall_to=0.9 + 0.5 * fill)
    draw_man(g.hero, (WCX - 2.6, 0.0, WCZ + 4.2), heading(2.0, -1.4), expr=0.8, lift=0.1 * abs(math.sin(tl * 6)))
    hen(S.E, (WCX + 3.2, 0.0, WCZ + 5.0), yaw=-0.5, s=1.5, white=1.0, peck=abs(math.sin(tl * 3)))


SACKS = [(WCX + 0.9, 0.0, WCZ + 2.7), (WCX + 2.1, 0.0, WCZ + 2.9), (WCX + 3.3, 0.0, WCZ + 2.7), (WCX + 1.5, 1.1, WCZ + 2.8), (WCX + 2.7, 1.1, WCZ + 2.8)]


def U_firin(S):
    u = S.u; tl = S.tl
    ob = sm(cl(u * 1.6)); fire = sm(cl((u - 0.5) / 0.3))
    c = np.array([OVX - 2.0, 1.5, OVZ])
    cam(S, orb(c, lerp(13.0, 7.5, u), lerp(3.5, 1.8, u), -1.0, -0.15, u), (OVX - 1.5, 1.4, OVZ), 62, SKY_DAY, ctr=(OVX - 2, 1.5, OVZ), ext=13)
    if S.pose: pose(g.hero, look=(0, 0.2), L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    world(S, tower=1.0, sails=1.0, ang=5.0 + tl * 2.6, stone=2.3, spin=tl * 5.0, hopper=True, ov=ob, fire=fire, smoke=fire)
    for p in SACKS: sack(S.E, p)
    table(S.E)
    draw_man(g.hero, (OVX - 4.2, 0.0, OVZ + 1.8), heading(1.0, -0.5), expr=0.8, lift=0.1 * abs(math.sin(tl * 6)) * (u > 0.5))
    hen(S.E, (OVX - 5.5, 0.0, OVZ - 1.5), yaw=1.5, s=1.5, white=1.0, peck=abs(math.sin(tl * 4)))


CROWD = [((OVX - 4.0, 0, OVZ - 2.4), 0), ((OVX - 2.6, 0, OVZ - 2.9), 1), ((OVX - 4.6, 0, OVZ + 2.7), 2), ((OVX - 3.0, 0, OVZ + 3.1), 3), ((OVX - 5.0, 0, OVZ - 1.0), 4)]


def U_ekmek(S):
    u = S.u; tl = S.tl
    cam(S, v3((OVX - 9.0, 2.2, OVZ + 8.5), (OVX - 3.5, 2.8, OVZ + 6.0), sm(u)), v3((OVX - 3.0, 1.5, OVZ), (OVX - 3.8, 1.3, OVZ), sm(u)), 64, SKY_DAY, ctr=(OVX - 3, 1.5, OVZ), ext=14)
    allm = list(g.kids) + list(g.adults)
    if S.pose:
        pose(g.hero, look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1])
        for k, ((p, i), m) in enumerate(zip(CROWD, allm)):
            pose(m, look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1])
        return
    world(S, tower=1.0, sails=1.0, ang=6.0 + tl * 2.6, stone=2.3, spin=tl * 5.0, hopper=True, ov=1.0, fire=1.0, smoke=1.0)
    for p in SACKS: sack(S.E, p)
    table(S.E)
    n = int(cl(u * 1.5) * 6) + 1
    for k in range(n):
        loaf(S.E, (OVX - 3.5 + 0.55 * (k % 3) , 1.17 + 0.0 * k + 0.35 * (k // 3), OVZ - 0.35 + 0.35 * (k // 3) * 0 + 0.0), 0.3 * k)
    aroma(S.E, tl, (OVX - 3.0, 1.5, OVZ), cl(u * 2))
    draw_man(g.hero, (OVX - 3.3, 0.0, OVZ + 1.7), heading(0.1, -1.0), expr=1.0, lift=0.15 * abs(math.sin(tl * 6)))
    for k, ((p, i), m) in enumerate(zip(CROWD, allm)):
        draw_man(m, p, heading(OVX - 3.0 - p[0], OVZ - p[2]), expr=0.9, lift=0.12 * abs(math.sin(tl * 7 + k * 1.3)))


def U_son(S):
    u = S.u; tl = S.tl
    c = np.array([2.5, 3.5, 2.0])
    cam(S, orb(c, lerp(21.0, 15.0, u), lerp(7.0, 4.0, u), -0.9, 0.6, u), (3.0, 3.4, 2.0), 64, WARM, ctr=(3, 2, 2), ext=24)
    allm = list(g.kids) + list(g.adults)
    if S.pose:
        pose(g.hero, look=(0, 0.3), L=ARMS_UP[0], R=ARMS_UP[1])
        for m in allm: pose(m, look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1])
        return
    world(S, tower=1.0, sails=1.0, ang=8.0 + tl * 2.4, stone=2.3, spin=tl * 5.0, hopper=True, ov=1.0, fire=1.0, smoke=1.0)
    for p in SACKS: sack(S.E, p)
    table(S.E)
    for k in range(6): loaf(S.E, (OVX - 3.5 + 0.55 * (k % 3), 1.17 + 0.35 * (k // 3), OVZ - 0.35), 0.3 * k)
    aroma(S.E, tl, (OVX - 3.0, 1.5, OVZ))
    draw_man(g.hero, (OVX - 3.3, 0.0, OVZ + 1.7), heading(0.1, -1.0), expr=1.0, lift=0.4 * abs(math.sin(tl * 6)))
    for k, ((p, i), m) in enumerate(zip(CROWD, allm)):
        draw_man(m, p, heading(OVX - 3.0 - p[0], OVZ - p[2]), expr=0.9, lift=0.25 * abs(math.sin(tl * 6 + k)))
    hen(S.E, (OVX - 5.0, 0.0, OVZ + 3.4), yaw=1.0, s=1.5, white=1.0, peck=abs(math.sin(tl * 4)))


FN = {"ruzgar": U_ruzgar, "sorun": U_sorun, "kanat": U_kanat, "don": U_don, "tas": U_tas, "bugday": U_bugday, "un": U_un, "cuval": U_cuval,
      "firin": U_firin, "ekmek": U_ekmek, "son": U_son}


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
    w1 = TB.noise_lp(n, 0.03, 3).astype(np.float32) * (0.75 + 0.25 * np.sin(tt * 1.3))
    t_end = T0["ekmek"]["t0"]
    env = np.where(tt < t_end, 1.0, np.clip(1 - (tt - t_end) / 3.0, 0.25, 1.0))
    sfx += w1 * env.astype(np.float32) * 0.6
    def span(k0, k1): return T0[k0]["t0"], T0[k1]["t0"] + T0[k1]["dur"] + TB.GAP
    def fade(x, f=0.25):
        m = min(int(f * SR), len(x) // 2); e = np.ones(len(x), np.float32); e[:m] = np.linspace(0, 1, m); e[-m:] = np.linspace(1, 0, m); return x * e
    def grind(k0, k1, gain):
        a, b = span(k0, k1); L = int((b - a) * SR); t = np.arange(L) / SR
        x = TB.noise_lp(L, 0.006, 11) * (0.6 + 0.4 * np.sin(2 * np.pi * 2.2 * t)) + 0.25 * np.sin(2 * np.pi * 55 * t)
        add(fade(x.astype(np.float32)), a, gain)
    def creak(k0, k1, gain):
        a, b = span(k0, k1); L = int((b - a) * SR); t = np.arange(L) / SR
        x = np.sin(2 * np.pi * np.cumsum(180 + 40 * np.sin(2 * np.pi * 1.5 * t)) / SR) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) ** 2
        add(fade(x.astype(np.float32)), a, gain)
    def thump(a, gain):
        d = int(0.25 * SR); tq = np.arange(d) / SR; x = np.sin(2 * np.pi * (90 - 50 * tq / 0.25) * tq) * np.exp(-tq * 14); add(x.astype(np.float32), a, gain)
    def crackle(k0, k1, gain):
        a, b = span(k0, k1); rs = np.random.RandomState(9)
        for k in range(int((b - a) * 14)):
            i = int((a + rs.uniform(0, b - a)) * SR); m = int(0.02 * SR)
            if i + m < n: sfx[i:i + m] += rs.randn(m).astype(np.float32) * np.linspace(1, 0, m) * gain
    def ding(a, f, gain):
        d = int(0.5 * SR); tq = np.arange(d) / SR; x = (np.sin(2 * np.pi * f * tq) + 0.3 * np.sin(2 * np.pi * f * 2 * tq)) * np.exp(-tq * 7); add(x.astype(np.float32), a, gain)
    creak("don", "don", 0.12); creak("un", "cuval", 0.08)
    thump(T0["tas"]["t0"] + 0.45 * (T0["tas"]["dur"] + TB.GAP), 0.9)
    grind("bugday", "cuval", 0.35)
    grind("firin", "ekmek", 0.2)
    crackle("firin", "ekmek", 0.5)
    a = T0["son"]["t0"]
    for k, f in enumerate((523, 659, 784, 1047, 1319)): ding(a + 0.1 + k * 0.1, f, 0.22)
    pk = np.abs(voice).max() + 1e-9; voice = voice / pk * 0.85
    mix = voice + sfx / (np.abs(sfx).max() + 1e-9) * 0.32
    mix = np.clip(mix, -1, 1)
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((mix * 32767).astype("<i2").tobytes())
    print("ses ok", out)


def main():
    cmd = sys.argv[1]
    plan, total = TB.build_plan(UNITS, DG)
    if cmd == "plan":
        for p in plan: print(f'{p["i"]:2d} {p["key"]:9s} {p["t0"]:7.2f} {p["dur"]:5.2f}')
        print("toplam", round(total, 1), "sn", int(total * FPS), "kare"); return
    if cmd == "still":
        key, sec, out = sys.argv[2], float(sys.argv[3]), sys.argv[4]; half = len(sys.argv) > 5
        E = make_engine(half)
        p = next(q for q in plan if q["key"] == key)
        from PIL import Image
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

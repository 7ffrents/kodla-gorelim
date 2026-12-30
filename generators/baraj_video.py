"""Baraj "nasil icat edersin" videosu (dikey 1080x1920, 24 fps) - Thunderbolt tasarimi: ayni koy, ayni 3D motor, alt kelime altyazi, ust bar yok.
Sel koyu basiyor -> tas duvar -> tasma -> yuksek duvar -> kuruyan dere + ordek -> kapak -> ordek firliyor -> cark -> lambalar.
Kullanim:
  python baraj_video.py plan | still BIRIM SANIYE out.png [half] | part K N OUT.mp4 | audio OUT.wav
Sesler: $BD_DIR/uNN_<anahtar>.wav (tools/tts.py Chatterbox).
"""
import sys, os, math, subprocess, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thunderbolt_video as TB
from thunderbolt_video import (T, Sc, Rx, Ry, Rz, sm, cl, lerp, v3, orb, cam, pose, draw_man, heading, ARMS_UP, ARMS_FWD, SHRUG, CHIN,
                               HOUSES, WALLS, ROOFS, TREES, hpose, ground, tree, house, Sc_, g, SKY_STORM, SKY_GREY, SKY_DAY, W, H, FPS)
from engine3d import Engine, post
from baraj_units import UNITS

BD = os.environ.get("BD_DIR", "/tmp/bd")
TB.THB = BD
RZ, DX = -3.0, -26.0
RIDGE_X0, RIDGE_X1 = -80.0, -20.0
FLOOD_X0, FLOOD_X1 = -16.0, 34.0
DUSK = "#4b5f94"; WARM = "#f6c08f"


def rot_y_to(v):
    v = np.asarray(v, float); v = v / (np.linalg.norm(v) + 1e-12)
    c = float(v[1]); R = np.eye(4)
    if c < -0.9999: R[:3, :3] = Rx(math.pi)[:3, :3]; return R
    ax = np.cross([0, 1, 0], v); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R[:3, :3] = np.eye(3) + K + K @ K / (1 + c)
    return R


def seg(E, a, b, w, col, emissive=0.0, alpha=1.0, spec=0.3, cast=True, depth_write=True):
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; L = float(np.linalg.norm(d))
    if L < 1e-5: return
    E.draw("cyl", T(*((a + b) / 2)) @ rot_y_to(d) @ Sc(w, L, w), col, emissive=emissive, alpha=alpha, spec=spec, cast=cast, depth_write=depth_write)


def travel(E, pts, p, n=4, size=0.26, col="#ffe45a"):
    lens = [np.linalg.norm(pts[k + 1] - pts[k]) for k in range(len(pts) - 1)]; tot = sum(lens)
    for j in range(n):
        q = p - j * 0.035
        if q < 0 or q > 1: continue
        s = q * tot; acc = 0.0; pos = pts[0]
        for k in range(len(lens)):
            if s <= acc + lens[k] or k == len(lens) - 1:
                f = cl((s - acc) / lens[k]); pos = pts[k] + (pts[k + 1] - pts[k]) * f; break
            acc += lens[k]
        E.draw("sphere", T(*pos) @ Sc(size * (1 - 0.18 * j)), col, emissive=1.0, cast=False)
        E.draw("sphere", T(*pos) @ Sc(size * 2.4 * (1 - 0.18 * j)), "#ffd23a", emissive=1.0, alpha=0.25, cast=False, depth_write=False)


# ------------------------------------------------------------------ nesneler
def duck(E, p, yaw=0.0, s=1.6, tilt=0.0, roll=0.0, wings=0.0, head=0.0):
    M = T(*p) @ Ry(yaw) @ Rx(tilt) @ Rz(roll) @ Sc(s)
    E.draw("sphere", M @ T(0, 0.32, 0) @ Sc(0.62, 0.5, 0.9), "#ffd23a", spec=0.3)
    E.draw("sphere", M @ T(0, 0.48, -0.46) @ Sc(0.26, 0.2, 0.32), "#ffd23a", spec=0.3)
    E.draw("sphere", M @ T(0, 0.8, 0.36) @ Rz(head) @ Sc(0.4), "#ffd23a", spec=0.3)
    E.draw("box", M @ T(0, 0.76, 0.62) @ Rz(head) @ Sc(0.2, 0.07, 0.22), "#ff8c1a", spec=0.2)
    for sx in (-1, 1):
        E.draw("sphere", M @ T(sx * 0.13, 0.86, 0.52) @ Sc(0.075), "#111111", spec=0.8, cast=False)
        E.draw("sphere", M @ T(sx * 0.3, 0.4 + wings * 0.15, -0.05) @ Rz(sx * wings * 0.9) @ Sc(0.14, 0.3, 0.55), "#f0b800", spec=0.2)


def fish(E, p, ang=0.0, lift=0.0, s=1.0, col="#ff7a2a"):
    M = T(p[0], p[1] + lift, p[2]) @ Ry(ang) @ Rz(0.3 * math.sin(lift * 9 + ang)) @ Sc(s)
    E.draw("sphere", M @ T(0, 0.1, 0) @ Sc(0.55, 0.18, 0.2), col, spec=0.5)
    E.draw("box", M @ T(-0.32, 0.1, 0) @ Rz(0.5) @ Sc(0.2, 0.2, 0.04), col, spec=0.3)


def rain(E, t, ctr, n=70):
    r = np.random.RandomState(8)
    for k in range(n):
        x = ctr[0] + r.uniform(-22, 22); z = ctr[2] + r.uniform(-22, 22); y0 = r.uniform(0, 16)
        y = (y0 - t * 24) % 16.0
        E.draw("rbox", T(x, y, z) @ Rz(0.12) @ Sc(0.035, 1.0, 0.035), "#cfe3f5", alpha=0.5, depth_write=False, cast=False)


def river(E, x0, x1, w, t, col="#3f86c4", foam=14, speed=4.0, seed=1, y=0.12):
    if w <= 0.05 or x1 <= x0: return
    E.draw("rbox", T((x0 + x1) / 2, (y - 0.1) / 2, RZ) @ Sc(x1 - x0, y + 0.1, w), col, alpha=0.88, depth_write=False, cast=False, spec=0.6)
    r = np.random.RandomState(seed); L = x1 - x0
    for k in range(foam):
        u0 = r.uniform(0, 1); z = RZ + r.uniform(-0.45, 0.45) * w
        x = x0 + ((u0 * L + t * speed) % L)
        E.draw("rbox", T(x, y + 0.02, z) @ Sc(1.3, 0.04, 0.12), "#eaf5ff", alpha=0.7, depth_write=False, cast=False)


def ripples(E, y, t, x0, x1, z0, z1, n=22, seed=3):
    r = np.random.RandomState(seed)
    for k in range(n):
        x = r.uniform(x0, x1); z = r.uniform(z0, z1)
        x = x0 + ((x - x0 + t * 0.7) % (x1 - x0))
        E.draw("sphere", T(x, y + 0.03, z) @ Sc(1.0, 0.04, 0.38), "#e8f4ff", alpha=0.5, depth_write=False, cast=False)


def ridges(E):
    for z0, z1 in ((-33.0, -9.0), (3.0, 27.0)):
        E.draw("rbox", T((RIDGE_X0 + RIDGE_X1) / 2, 4.0, (z0 + z1) / 2) @ Sc(RIDGE_X1 - RIDGE_X0, 9.0, z1 - z0), "#5f8f47", mat=7, spec=0.05)
    r = np.random.RandomState(12)
    for k in range(14):
        x = r.uniform(-76, -24); z = r.choice([-1, 1]) * 0 + (r.uniform(-30, -11) if k % 2 else r.uniform(5, 25))
        tree(E, x, z, r.uniform(4.0, 5.5))


def village_static(E, lit=0.0, eye=None):
    ground(E)
    for x, z, h in TREES:
        if abs(z - RZ) < 3.0: continue
        if eye is not None and math.hypot(x - eye[0], z - eye[2]) < 8.0: continue
        tree(E, x, z, h)
    for i in range(len(HOUSES)):
        house(E, hpose(i), WALLS[i], ROOFS[i])
        if lit > 0:
            for sx in (-1, 1):
                E.draw("box", hpose(i) @ T(sx * 1.25, 1.4, 1.78) @ Sc(0.7, 0.7, 0.04), "#ffd36b", emissive=lit, cast=False)
            E.draw("sphere", hpose(i) @ T(0, 1.4, 2.6) @ Sc(2.6, 1.6, 1.2), "#ffd27a", emissive=1.0, alpha=0.10 * lit, depth_write=False, cast=False)


def dam(E, hh, th=2.2, cracks=0.0, shake=0.0, over=0.0, gate=0.0, t=0.0):
    if hh <= 0.02: return
    jx = shake * 0.12 * math.sin(t * 55)
    c = (DX + jx, 0, -3.0)
    if th > 3.0:                                          # yamuk: alt genis, ust dar
        E.draw("rbox", T(c[0], hh * 0.3, c[2]) @ Sc(th, hh * 0.6, 14.0), "#b9b3a6", mat=5, spec=0.05)
        E.draw("rbox", T(c[0], hh * 0.8, c[2]) @ Sc(th * 0.7, hh * 0.4, 14.0), "#b9b3a6", mat=5, spec=0.05)
    else:
        E.draw("rbox", T(c[0], hh / 2, c[2]) @ Sc(th, hh, 14.0), "#b9b3a6", mat=5, spec=0.05)
    xf = DX + th / 2 + 0.05 + jx
    # kapak
    if gate >= 0:
        E.draw("box", T(xf, 0.95, -3.0) @ Sc(0.12, 1.7, 2.4), "#15181c", cast=False)
        sl = 1.7 * gate
        E.draw("box", T(xf + 0.08, 0.95 + sl, -3.0) @ Sc(0.16, 1.75, 2.5), "#7d8791", spec=0.7)
        for k in (-1, 1): E.draw("box", T(xf + 0.1, 1.0, -3.0 + k * 1.3) @ Sc(0.2, 2.4, 0.18), "#4d555d", spec=0.5)
        E.draw("box", T(xf + 0.12, 2.35, -3.0) @ Sc(0.22, 0.2, 2.8), "#4d555d", spec=0.5)
    if cracks > 0:
        polys = [[(-1.5, 1.0), (-2.2, 0.72), (-1.4, 0.5), (-2.0, 0.25), (-1.6, 0.02)], [(2.0, 1.0), (1.4, 0.8), (2.1, 0.55), (1.5, 0.3)],
                 [(0.2, 0.9), (0.6, 0.62), (0.0, 0.4)]]
        for pl in polys:
            n = max(1, int(round(cracks * (len(pl) - 1))))
            for a, b in zip(pl[:n], pl[1:n + 1]):
                seg(E, (xf + 0.02, a[1] * hh, -3.0 + a[0]), (xf + 0.02, b[1] * hh, -3.0 + b[0]), 0.1, "#1d1b19", cast=False)
    if over > 0:                                          # tasma: tepeden asagi su perdesi
        E.draw("rbox", T(c[0] + th / 2 + 0.35, hh / 2, -3.0) @ Sc(0.6, hh, 11.0 * min(1.0, over)), "#d6ecfa", alpha=0.8, depth_write=False, cast=False, spec=0.8)
        E.draw("rbox", T(c[0], hh + 0.08, -3.0) @ Sc(th, 0.18, 11.0 * min(1.0, over)), "#8fc3e8", alpha=0.85, depth_write=False, cast=False)
        rr = np.random.RandomState(4)
        for k in range(16):
            z = -3.0 + rr.uniform(-5, 5) * min(1.0, over); y = (hh - ((t * 5 + rr.uniform(0, hh)) % hh))
            E.draw("rbox", T(c[0] + th / 2 + 0.7, y, z) @ Sc(0.14, 0.7, 0.14), "#ffffff", alpha=0.8, depth_write=False, cast=False)
        E.draw("sphere", T(c[0] + th / 2 + 1.4, 0.5, -3.0) @ Sc(3.2, 1.0, 11.0 * min(1.0, over)), "#e8f4ff", alpha=0.5, depth_write=False, cast=False)


WX = DX + 1.9 + 2.3          # carkin x konumu (duvar kalinligi 3.8 icin gecerli)


def wheel(E, ang, grow=1.0, t=0.0):
    if grow <= 0.01: return
    R = 1.9; c = np.array([WX, 2.0 * grow, RZ]); s = grow
    for sz in (-1, 1):
        E.draw("box", T(WX, 1.0, RZ + sz * 1.7) @ Sc(0.3, 2.0, 0.3), "#7a5636", spec=0.1)
        E.draw("torus", T(*c + np.array([0, 0, sz * 1.15])) @ Rx(math.pi / 2) @ Sc(2 * R * s, 0.5, 2 * R * s), "#7a5636", spec=0.1)
    E.draw("cyl", T(*c) @ Rx(math.pi / 2) @ Sc(0.45 * s, 3.8, 0.45 * s), "#59606a", spec=0.6)
    for k in range(8):
        a = ang + k * math.pi / 4
        E.draw("box", T(*c) @ Rz(a) @ T(0, 0.5 * R * s, 0) @ Sc(0.14, R * s, 0.14), "#7a5636", spec=0.1)
        E.draw("box", T(*c) @ Rz(a) @ T(0, 0.92 * R * s, 0) @ Sc(0.12, 0.55 * s, 2.3), "#b07a42", spec=0.1)
    # dinamo
    E.draw("box", T(WX, 2.0, RZ + 2.3) @ Sc(1.0, 0.9, 0.9), "#2f6fb0", spec=0.6)
    E.draw("cyl", T(WX, 2.0, RZ + 1.95) @ Rx(math.pi / 2) @ Sc(0.3, 0.6, 0.3), "#cfd6dc", spec=0.8)


POLES = [(WX, RZ + 2.8), (-18.0, 5.5), (-9.0, 6.8), (0.0, 5.6), (8.0, 5.0)]
POLE_Y = 4.0


def wire_path():
    pts = [np.array([WX, 2.5, RZ + 2.3])]
    for (x, z) in POLES[1:]: pts.append(np.array([x, POLE_Y, z]))
    return pts


def poles(E, lit=0.0):
    for (x, z) in POLES[1:]:
        E.draw("cyl", T(x, POLE_Y / 2, z) @ Sc(0.22, POLE_Y, 0.22), "#6b4a2f", spec=0.1)
        E.draw("box", T(x, POLE_Y, z) @ Sc(0.18, 0.18, 1.2), "#4a3320")
        if lit > 0:
            E.draw("sphere", T(x, POLE_Y + 0.35, z) @ Sc(0.4), "#fff1b0", emissive=lit, cast=False)
            E.draw("sphere", T(x, POLE_Y + 0.35, z) @ Sc(1.6), "#ffe9a0", emissive=1.0, alpha=0.2 * lit, depth_write=False, cast=False)
    P = wire_path()
    for a, b in zip(P[:-1], P[1:]): seg(E, a, b, 0.07, "#222428", spec=0.4)


def world(S, fh=0.0, lh=0.0, hh=0.0, th=2.2, rw=3.0, ru=None, dry=0.0, rain_on=False, cracks=0.0, over=0.0, gate=-1.0,
          front=None, wheel_ang=None, wheel_grow=1.0, lit=0.0, shake=0.0, pole_on=False, bed_fish=False):
    E = S.E; t = S.tl
    village_static(E, lit, S.cam_[0] if S.cam_ else None); ridges(E)
    dam(E, hh, th, cracks, shake, over, gate, t)
    if wheel_ang is not None: wheel(E, wheel_ang, wheel_grow, t)
    if pole_on: poles(E, lit)
    xd = DX + th / 2
    if dry > 0:
        E.draw("box", T(0, 0.035, RZ) @ Sc(160, 0.07, 3.2), "#8b6f4e", spec=0.05, cast=False)
        rr = np.random.RandomState(6)
        for k in range(40):
            x = rr.uniform(xd, 40); z = RZ + rr.uniform(-1.5, 1.5)
            E.draw("box", T(x, 0.08, z) @ Ry(rr.uniform(0, 3)) @ Sc(rr.uniform(0.5, 1.4), 0.03, 0.05), "#4d3b28", cast=False)
    # akarsu
    if hh > 0.02:
        if front is None: river(E, xd, 70, rw, t)
        elif front > xd: river(E, xd, min(70, front), rw, t, speed=6.0)
        lake = lh > 0.05
        if lake:
            E.draw("rbox", T((-80 + DX - th / 2) / 2, (lh - 0.1) / 2, -3.0) @ Sc(DX - th / 2 + 80, lh + 0.1, 12.0), "#4a94d2", alpha=0.82, depth_write=False, cast=False, spec=0.6)
            ripples(E, lh, t, -78, DX - th / 2 - 0.5, -8.5, 2.5, 30, 5)
        else: river(E, -80, DX - th / 2, rw if ru is None else ru, t, seed=2)
    else:
        river(E, -80, 70, rw, t, speed=5.0 + rw)
    if fh > 0.03:
        cx = (FLOOD_X0 + FLOOD_X1) / 2
        E.draw("rbox", T(cx, (fh - 0.1) / 2, 0.0) @ Sc(FLOOD_X1 - FLOOD_X0, fh + 0.1, 40.0), "#4f9bd0", alpha=0.72, depth_write=False, cast=False, spec=0.6)
        ripples(E, fh, t, FLOOD_X0, FLOOD_X1, -19, 19, 34, 7)
    if rain_on: rain(E, t, S.ctr)


# ------------------------------------------------------------------ sahneler
def hero_to(x, z, tx, tz): return (x, 0.0, z), heading(tx - x, tz - z)


def U_sel(S):
    u = S.u; tl = S.tl
    cam(S, v3((15, 9.5, 24), (6.5, 5.2, 15), sm(u)), (0.5, 1.2, 0.5), 66, SKY_STORM, ctr=(0, 1, 0), ext=24)
    fh = 0.12 + 0.88 * sm(u * 1.1)
    bob = 0.06 * math.sin(tl * 2.4)
    hp_ = (2.0 + 0.4 * math.sin(tl * 0.8), fh + 0.45 + bob, 1.5)
    if S.pose: pose(g.hero, look=(0.2, 0.1), L=ARMS_UP[0], R=ARMS_UP[1]); return
    world(S, fh=fh, rw=6.5, rain_on=True)
    S.E.draw("box", T(hp_[0], fh + 0.12 + bob, hp_[2]) @ Ry(0.4) @ Sc(1.9, 0.3, 1.5), "#8a5a34", spec=0.1)
    draw_man(g.hero, hp_, 0.5 + 0.2 * math.sin(tl * 1.3), expr=-0.8, lift=0.0)
    duck(S.E, (-3.5, fh + 0.0 + 0.05 * math.sin(tl * 3), 4.5), yaw=1.0 + 0.3 * math.sin(tl), s=1.5)


def U_sorun(S):
    u = S.u
    cam(S, v3((-64, 7.5, -3.5), (-34, 4.2, -2.5), sm(u)), (-10, 1.5, -3), 64, SKY_STORM, ctr=(-35, 1, -3), ext=26)
    if S.pose: return
    world(S, fh=0.0, rw=9.0, rain_on=True)


def U_duvar1(S):
    u = S.u
    hh = 3.2 * sm(cl(u * 1.15))
    cam(S, orb((DX, 0, -3), 12.5, lerp(6.0, 3.6, u), 1.6, 2.4, u), (DX, 1.6, -3), 62, SKY_STORM, ctr=(DX + 4, 1, -3), ext=16)
    hp_, yaw = hero_to(-20.0, -6.4, DX, -3)
    if S.pose: pose(g.hero, look=(0, 0.1), L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    world(S, fh=0.0, hh=hh, th=2.2, rw=4.0, rain_on=True, gate=-1.0)
    draw_man(g.hero, hp_, yaw, expr=0.5, lift=0.1 * abs(math.sin(S.tl * 5)))


def U_duvar2(S):
    u = S.u
    lh = 0.3 + 2.4 * sm(u)
    cam(S, v3((DX - 19, 7.2, -0.5), (DX - 10, 5.2, -5.0), sm(u)), (DX, 2.0, -3), 62, SKY_GREY, ctr=(DX - 6, 1, -3), ext=16)
    if S.pose: return
    world(S, hh=3.2, th=2.2, lh=lh, rw=lerp(2.5, 0.2, u), rain_on=True, gate=-1.0)


def U_tasti(S):
    u = S.u; tl = S.tl
    lh = 3.0 + 0.5 * sm(u); over = cl((u - 0.3) / 0.15); cr = cl((u - 0.5) / 0.45)
    cam(S, v3((DX + 13, 6.8, -11.0), (DX + 11, 5.0, -4.5), sm(u)), (DX, 2.3, -3), 62, SKY_STORM, ctr=(DX + 3, 1.5, -3), ext=14)
    hp_, yaw = hero_to(-20.0, -6.4, DX, -3)
    if S.pose: pose(g.hero, look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1]); return
    world(S, hh=3.2, th=2.2, lh=lh, rw=0.6 + 2.0 * over, rain_on=True, cracks=cr, over=over, shake=cl((u - 0.8) * 5), gate=-1.0)
    draw_man(g.hero, hp_, yaw, expr=-1.0, lift=0.18 * abs(math.sin(tl * 7)))


def U_yuksek(S):
    u = S.u; e = sm(cl(u * 1.15))
    hh = lerp(3.2, 6.0, e); th = lerp(2.2, 3.8, e)
    cam(S, v3((DX + 13, 6.5, -11.0), (DX + 16, 10.0, -8.0), sm(u)), (DX, hh * 0.55, -3), 62, SKY_GREY, ctr=(DX + 3, 2.5, -3), ext=15)
    hp_, yaw = hero_to(-20.0, -6.4, DX, -3)
    if S.pose: pose(g.hero, look=(0, 0.3), L=ARMS_UP[0], R=ARMS_UP[1]); return
    world(S, hh=hh, th=th, lh=lerp(3.5, 4.4, e), rw=0.3, rain_on=u < 0.6, cracks=1 - e, gate=-1.0)
    draw_man(g.hero, hp_, yaw, expr=0.7, lift=0.14 * abs(math.sin(S.tl * 6)))


def U_tutar(S):
    u = S.u
    A = u < 0.45
    if A: cam(S, v3((DX - 18, 9.5, -1.0), (DX - 12, 8.0, -5.0), u / 0.45), (DX, 3.0, -3), 62, SKY_DAY, ctr=(DX - 6, 2, -3), ext=16)
    else: cam(S, v3((-24, 1.7, -5.5), (-14, 1.5, -4.8), (u - 0.45) / 0.55), (-4, 0.6, -3), 60, SKY_DAY, ctr=(-12, 0, -3), ext=14)
    hp_ = (-12.5, 0.0, -2.2)
    if S.pose: pose(g.hero, look=(0.1, 0.0), L=SHRUG[0], R=SHRUG[1]); return
    world(S, hh=6.0, th=3.8, lh=5.0, rw=0.0, dry=1.0, gate=-1.0)
    if not A:
        draw_man(g.hero, hp_, heading(-1, -0.3), expr=-0.4)
        for k, (fx, fz) in enumerate(((-18, -3.4), (-15.5, -2.6), (-9, -3.5), (-6, -2.5))):
            fish(S.E, (fx, 0.08, fz), ang=k * 1.7, lift=0.5 * abs(math.sin(S.tl * 6 + k * 1.3)), s=1.5)
        duck(S.E, (-10.0, 0.04, -3.6), yaw=0.2, s=1.5, head=0.4 * math.sin(S.tl * 3))


def U_ordek(S):
    u = S.u; tl = S.tl
    c = np.array([-10.0, 0.7, -3.4])
    cam(S, orb(c, lerp(5.2, 3.4, u), lerp(1.2, 0.6, u), -0.5 + u * 1.3, -0.5 + u * 1.3, 0.0), c, 58, SKY_DAY, ctr=tuple(c), ext=10)
    if S.pose: pose(g.hero, look=(-0.2, 0.0), L=SHRUG[0], R=SHRUG[1]); return
    world(S, hh=6.0, th=3.8, lh=5.0, rw=0.0, dry=1.0, gate=-1.0)
    draw_man(g.hero, (-12.8, 0.0, -1.2), heading(0.6, -1.0), expr=-0.4)
    duck(S.E, (-10.0, 0.04, -3.4), yaw=0.2 + 0.7 * math.sin(tl * 0.9), s=1.6, head=0.5 * math.sin(tl * 3.4), wings=0.3 * max(0, math.sin(tl * 5)))
    fish(S.E, (-9.0, 0.08, -4.2), ang=1.0, lift=0.4 * abs(math.sin(tl * 6)), s=1.5)


def U_kapak(S):
    u = S.u
    gt = sm(cl((u - 0.25) / 0.4))
    cam(S, v3((DX + 9.5, 1.6, 2.5), (DX + 7.0, 2.2, 0.0), sm(u)), (DX + 1.9, 1.2, -3), 58, SKY_DAY, ctr=(DX + 3, 1, -3), ext=10)
    hp_, yaw = hero_to(-21.3, -0.3, DX, -3)
    if S.pose: pose(g.hero, look=(0, 0.1), L=ARMS_UP[0], R=ARMS_UP[1]); return
    fr = DX + 1.9 + max(0.0, (u - 0.4)) * 60 if gt > 0.2 else None
    world(S, hh=6.0, th=3.8, lh=5.0, rw=1.8, dry=1.0, gate=gt, front=fr)
    draw_man(g.hero, hp_, yaw, expr=0.8, lift=0.12 * abs(math.sin(S.tl * 6)) if u > 0.3 else 0.0)


def duck_path(tl):
    """firlama: tl 0.9'da suyun darbesi, 1.0..2.3 sn ucus, sonra evin catisinda."""
    p0 = np.array([DX + 3.0, 0.5, -3.0]); p1 = np.array([-14.7, 3.75, 2.2])
    if tl < 0.9: return p0 + np.array([0, 0.02, 0]), 0.0, 0.0
    f = cl((tl - 0.9) / 1.4)
    pos = p0 + (p1 - p0) * f; pos[1] += 6.5 * math.sin(math.pi * f) ** 1.0 * (1 - 0.25 * f)
    return pos, f * 14.0, 1.0


def U_firla(S):
    u = S.u; tl = S.tl
    cam(S, v3((DX + 16, 9.0, 9.0), (DX + 13, 11.0, 6.0), sm(u)), v3((DX + 5, 1.5, -3), (-17, 3.0, 0.0), sm(cl(u * 1.2))), 64, SKY_DAY, ctr=(-20, 2, -2), ext=18)
    if S.pose: return
    jet = cl((tl - 0.3) / 0.5)
    world(S, hh=6.0, th=3.8, lh=5.0, rw=3.8, dry=1.0, gate=1.0, front=70)
    xf = DX + 1.9 + 0.1
    for k in range(18):                                   # guclu su demeti (parabol)
        s = k / 17.0 * jet; x = xf + 7.0 * s; y = 0.7 + 1.1 * math.sin(math.pi * s * 0.9) - 0.1
        S.E.draw("sphere", T(x, y, -3.0 + 0.2 * math.sin(tl * 20 + k)) @ Sc(0.75 - 0.3 * s), "#bfe3ff", alpha=0.85, depth_write=False, cast=False)
    pos, spin, air = duck_path(tl)
    if tl < 0.9: duck(S.E, tuple(pos), yaw=0.0, s=1.6, wings=0.0)
    elif tl < 2.3: duck(S.E, tuple(pos), yaw=spin * 0.4, s=1.6, tilt=spin, wings=1.0)
    else: duck(S.E, (-14.7, 3.75, 2.2), yaw=0.8, s=1.6, head=0.3 * math.sin(tl * 4))


def U_cark(S):
    u = S.u; tl = S.tl
    grow = sm(cl(u * 2.2)); ang = (tl ** 1.5) * 1.1 if True else 0
    c = np.array([WX, 1.8, RZ])
    cam(S, orb(c, 6.2, lerp(1.8, 3.2, u), 0.35, 0.95, u), c + np.array([0, -0.2, 0]), 62, SKY_DAY, ctr=tuple(c), ext=12)
    hp_, yaw = hero_to(WX + 3.2, -0.3, WX, RZ)
    if S.pose: pose(g.hero, look=(0, 0.1), L=ARMS_UP[0], R=ARMS_UP[1]) if u > 0.5 else pose(g.hero, look=(0, 0.1), L=CHIN[0], R=CHIN[1]); return
    world(S, hh=6.0, th=3.8, lh=5.0, rw=3.0, dry=1.0, gate=1.0, front=70, wheel_ang=-ang, wheel_grow=grow)
    for k in range(10):
        a = tl * 9 + k * 0.7
        S.E.draw("sphere", T(WX - 0.3 + 0.9 * math.cos(a), 0.4 + 0.7 * abs(math.sin(a * 1.3)), RZ + 1.4 * math.sin(a * 0.7 + k)) @ Sc(0.22), "#e8f4ff", alpha=0.8, depth_write=False, cast=False)
    draw_man(g.hero, hp_, yaw, expr=0.8 if u > 0.5 else 0.2, lift=0.15 * abs(math.sin(tl * 6)) if u > 0.5 else 0.0)


def U_lamba(S):
    u = S.u; tl = S.tl
    cam(S, v3((-17.5, 7.0, 3.5), (-6.0, 8.5, 13.0), sm(u)), v3((WX, 1.8, RZ + 0.5), (-2.0, 1.8, 2.0), sm(cl(u * 1.2))), 62, DUSK, ctr=(-12, 2, 3), ext=20)
    hp_ = (-4.5, 0.0, 7.8)
    if S.pose: pose(g.hero, look=(0, 0.2), L=ARMS_UP[0], R=ARMS_UP[1]); return
    lit = cl((u - 0.45) / 0.2)
    world(S, hh=6.0, th=3.8, lh=5.0, rw=3.0, dry=1.0, gate=1.0, front=70, wheel_ang=-(tl ** 1.5) * 1.6 - 5.0, lit=lit, pole_on=True)
    travel(S.E, wire_path(), cl(u * 1.25), 6, 0.3)
    draw_man(g.hero, hp_, heading(1.0, -0.3), expr=1.0, lift=0.25 * abs(math.sin(tl * 6)) * lit)


def U_son(S):
    u = S.u; tl = S.tl
    c = np.array([-14.0, 2.0, -2.0])
    cam(S, orb(c, lerp(17.0, 13.0, u), lerp(8.0, 5.5, u), 1.2, 2.3, u), (-12, 2.5, -2), 66, WARM, ctr=(-12, 2, -2), ext=20)
    if S.pose: pose(g.hero, look=(0, 0.3), L=ARMS_UP[0], R=ARMS_UP[1]); return
    world(S, hh=6.0, th=3.8, lh=5.0, rw=3.0, dry=1.0, gate=1.0, front=70, wheel_ang=-(tl ** 1.3) * 2.0 - 12.0, lit=1.0, pole_on=True)
    draw_man(g.hero, (-19.0, 0.0, 0.4), heading(1.0, -0.7), expr=1.0, lift=0.4 * abs(math.sin(tl * 6)))
    duck(S.E, (-14.7, 3.75, 2.2), yaw=0.8, s=1.6, head=0.3 * math.sin(tl * 4))
    travel(S.E, wire_path(), (tl * 0.5) % 1.0, 6, 0.3)


FN = {"sel": U_sel, "sorun": U_sorun, "duvar1": U_duvar1, "duvar2": U_duvar2, "tasti": U_tasti, "yuksek": U_yuksek, "tutar": U_tutar,
      "ordek": U_ordek, "kapak": U_kapak, "firla": U_firla, "cark": U_cark, "lamba": U_lamba, "son": U_son}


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
    rs = np.random.RandomState(5)
    def add(arr, a, gain):
        i0 = max(0, int(a * SR)); i1 = min(n, i0 + len(arr))
        if i1 > i0: sfx[i0:i1] += arr[:i1 - i0] * gain
    for p in plan:
        if p["wav"] is not None:
            x = p["wav"]; i0 = int(p["t0"] * SR); voice[i0:i0 + len(x)] += x[:max(0, n - i0)]
    # yagmur + akarsu yatagi (sel/duvar sahnelerinde guclu, sonra azalir)
    tt = np.arange(n) / SR
    bed = TB.noise_lp(n, 0.06, 3).astype(np.float32) * 0.5 + TB.noise_lp(n, 0.015, 9).astype(np.float32) * 0.6
    t_dry = T0["tutar"]["t0"]; t_end = T0["lamba"]["t0"]
    env = np.where(tt < t_dry, 1.0, np.clip(1 - (tt - t_dry) / 3.0, 0.25, 1.0)) * np.where(tt > t_end, np.clip(1 - (tt - t_end) / 2.0, 0.2, 1.0), 1.0)
    sfx += bed * env.astype(np.float32) * 0.22
    def crack(a, gain):
        for k in range(4):
            i = int((a + k * 0.16 + rs.uniform(0, 0.05)) * SR); m = int(0.06 * SR)
            if i + m < n: sfx[i:i + m] += (rs.randn(m).astype(np.float32) * np.exp(-np.arange(m) / (0.012 * SR))) * gain
    def rumble(a, dur, gain):
        d = int(dur * SR); x = TB.noise_lp(d, 0.008, int(a * 10) % 97 + 1) * np.minimum(1, np.minimum(np.arange(d) / (0.3 * SR), (d - np.arange(d)) / (0.5 * SR)))
        add(x.astype(np.float32), a, gain)
    def quack(a, gain):
        d = int(0.28 * SR); tq = np.arange(d) / SR; f = 520 - 260 * tq / 0.28
        x = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.4 + np.sin(2 * np.pi * np.cumsum(f * 2.0) / SR) * 0.3
        x *= np.sin(np.pi * tq / 0.28) ** 0.7 * (0.8 + 0.2 * np.sin(2 * np.pi * 40 * tq)); add(x.astype(np.float32), a, gain)
    def whoosh(a, dur, gain):
        d = int(dur * SR); x = TB.noise_lp(d, 0.03, 31) * np.sin(np.pi * np.arange(d) / d) ** 2; add(x.astype(np.float32), a, gain)
    def ding(a, f, gain):
        d = int(0.5 * SR); tq = np.arange(d) / SR; x = (np.sin(2 * np.pi * f * tq) + 0.3 * np.sin(2 * np.pi * f * 2 * tq)) * np.exp(-tq * 7); add(x.astype(np.float32), a, gain)
    a = T0["tasti"]["t0"]; rumble(a + 1.0, 3.0, 1.4); crack(a + 2.4, 0.5); crack(a + 3.3, 0.7)
    a = T0["duvar1"]["t0"]; rumble(a + 0.4, 2.6, 0.9)
    a = T0["yuksek"]["t0"]; rumble(a + 0.3, 2.8, 0.9)
    a = T0["ordek"]["t0"]; quack(a + 0.5, 0.5); quack(a + 1.6, 0.45)
    a = T0["kapak"]["t0"]; rumble(a + 1.0, 2.2, 1.0); whoosh(a + 1.2, 2.0, 0.6)
    a = T0["firla"]["t0"]; whoosh(a + 0.8, 1.2, 1.0); quack(a + 1.4, 0.5)
    a = T0["cark"]["t0"]
    for k in range(18): add((np.sign(np.sin(2 * np.pi * (180 + k * 6) * np.arange(int(0.03 * SR)) / SR)) * np.linspace(1, 0, int(0.03 * SR))).astype(np.float32), a + 1.2 + k * 0.17, 0.12)
    a = T0["lamba"]["t0"]
    for k, f in enumerate((523, 659, 784, 1047)): ding(a + 2.0 + k * 0.18, f, 0.28)
    a = T0["son"]["t0"]
    for k, f in enumerate((523, 659, 784, 1047, 1319)): ding(a + 0.1 + k * 0.1, f, 0.22)
    pk = np.abs(voice).max() + 1e-9; voice = voice / pk * 0.85
    mix = voice + sfx / (np.abs(sfx).max() + 1e-9) * 0.34
    mix = np.clip(mix, -1, 1)
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((mix * 32767).astype("<i2").tobytes())
    print("ses ok", out)


def main():
    cmd = sys.argv[1]
    plan, total = TB.build_plan(UNITS, BD)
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

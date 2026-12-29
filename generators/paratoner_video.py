"""Paratoner "nasil icat edersin" videosu (dikey 1080x1920, 24 fps) - Thunderbolt tasarimi: ayni koy, ayni 3D motor, alt kelime altyazi, ust bar yok.
Kullanim:
  python paratoner_video.py plan | still BIRIM SANIYE out.png [half] | part K N OUT.mp4 | audio OUT.wav
Sesler: /tmp/pt/uNN_<anahtar>.wav (tools/tts.py Chatterbox).
"""
import sys, os, math, subprocess, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thunderbolt_video as TB
from thunderbolt_video import (T, Sc, Rx, Ry, Rz, sm, cl, lerp, v3, orb, cam, pose, draw_man, ARMS_UP, ARMS_FWD, SHRUG, CHIN,
                               HOUSES, WALLS, ROOFS, hpose, ground, trees, house, Sc_, g, SKY_STORM, SKY_GREY, SKY_DAY, W, H, FPS)
from engine3d import Engine, post
from paratoner_units import UNITS

PT = os.environ.get("PT_DIR", "/tmp/pt")
TB.THB = PT
ROD_H = 3.4


# ------------------------------------------------------------------ yardimcilar
def hang(i): return math.atan2(-HOUSES[i][0], -HOUSES[i][1])
def hp(i, x, y, z): return (hpose(i) @ np.array([x, y, z, 1.0]))[:3]


def rot_y_to(v):
    v = np.asarray(v, float); v = v / (np.linalg.norm(v) + 1e-12)
    c = float(v[1])
    R = np.eye(4)
    if c < -0.9999: R[:3, :3] = Rx(math.pi)[:3, :3]; return R
    ax = np.cross([0, 1, 0], v); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    R[:3, :3] = np.eye(3) + K + K @ K / (1 + c)
    return R


def seg(E, a, b, w, col, emissive=0.0, alpha=1.0, spec=0.3, cast=True, depth_write=True):
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a; L = float(np.linalg.norm(d))
    if L < 1e-5: return
    M = T(*((a + b) / 2)) @ rot_y_to(d) @ Sc(w, L, w)
    E.draw("cyl", M, col, emissive=emissive, alpha=alpha, spec=spec, cast=cast, depth_write=depth_write)


def bolt(E, tip, seed, w=0.16, height=34.0):
    r = np.random.RandomState(seed)
    tip = np.asarray(tip, float)
    top = tip + np.array([r.uniform(-5, 5), height, r.uniform(-5, 5)])
    pts = [top]
    n = 11
    for k in range(1, n):
        f = k / n; p = top + (tip - top) * f
        j = (1 - f) * 2.6 + 0.4
        p = p + np.array([r.uniform(-j, j), 0, r.uniform(-j, j)])
        pts.append(p)
    pts.append(tip)
    for a, b in zip(pts[:-1], pts[1:]):
        seg(E, a, b, w * 4.0, "#8fb3ff", emissive=1.0, alpha=0.22, cast=False, depth_write=False)
        seg(E, a, b, w, "#ffffff", emissive=1.0, cast=False)
    for k in (3, 6):                                    # dallar
        a = pts[k]; b = a + np.array([r.uniform(-4, 4), -r.uniform(3, 6), r.uniform(-4, 4)])
        seg(E, a, b, w * 0.6, "#dfe9ff", emissive=1.0, cast=False)


def bolt_on(tl, t0): d = tl - t0; return 0.0 <= d < 0.34 and not (0.13 < d < 0.18)


def flash_amt(tl, times):
    f = 0.0
    for t0 in times:
        d = tl - t0
        if d >= 0: f = max(f, (1 - d / 0.45) if d < 0.45 else 0.0)
    return max(0.0, f)


def flames(E, M, spots, t, k=1.0, seed=0):
    for n, (x, y, z) in enumerate(spots):
        ph = t * 9.0 + n * 1.7 + seed
        h = k * (0.8 + 0.45 * abs(math.sin(ph)) + 0.25 * math.sin(ph * 2.3))
        w = 0.5 * k * (0.9 + 0.2 * math.sin(ph * 1.7))
        E.draw("sphere", M @ T(x, y + h * 0.5, z) @ Sc(w, h, w), "#ff5a00", emissive=1.0, cast=False)
        E.draw("sphere", M @ T(x, y + h * 0.38, z) @ Sc(w * 0.62, h * 0.7, w * 0.62), "#ffc83a", emissive=1.0, cast=False)
    for n in range(6):                                  # duman
        u = ((t * 0.45 + n / 6.0 + seed * 0.13) % 1.0)
        y = 3.0 + u * 7.0 * k; s = (0.7 + u * 2.2) * k
        E.draw("sphere", M @ T(math.sin(n * 2.1) * 0.8 + u * 1.2, y, math.cos(n * 1.3) * 0.7) @ Sc(s), "#3a3836", alpha=0.55 * (1 - u), depth_write=False, cast=False)


ROOF_FIRE = [(-1.0, 3.0, 0.9), (-0.4, 3.3, -0.6), (0.9, 3.2, 0.3), (-1.6, 2.6, -1.0), (1.3, 2.7, -0.9)]


def clouds(E, t=0.0):
    r = np.random.RandomState(4)
    for k in range(16):
        x, z = r.uniform(-60, 60, 2); y = r.uniform(34, 46); s = r.uniform(14, 24)
        E.draw("sphere", T(x + 3 * math.sin(t * 0.2 + k), y, z) @ Sc(s, s * 0.35, s), "#4d5560", cast=False)


# ------------------------------------------------------------------ dunya
def vill(E, burn=(), rods=None, wires=None, t=0.0, clouds_on=True, charred=()):
    rods = rods or {}; wires = wires or {}
    ground(E); trees(E)
    for i in range(len(HOUSES)):
        house(E, hpose(i), WALLS[i], ROOFS[i])
        if i in charred or i in burn:
            E.draw("box", hpose(i) @ T(-1.0, 3.0, 0.2) @ Rz(0.5) @ Sc(1.7, 0.2, 2.2), "#1b1613", cast=False)
        if i in burn: flames(E, hpose(i), ROOF_FIRE, t, 1.0, seed=i)
        if i in rods: rod(E, i, rods[i])
        if i in wires: wire(E, i, wires[i])
    if clouds_on: clouds(E, t)


def rod(E, i, frac=1.0, h=ROD_H):
    L = h * sm(frac)
    if frac <= 0: return
    a = hp(i, 0, 3.5, 0); b = hp(i, 0, 3.5 + L, 0)
    E.draw("box", hpose(i) @ T(0, 3.62, 0) @ Sc(0.42, 0.14, 0.42), "#6b7076", spec=0.5)
    seg(E, a, b, 0.11, "#c3c9cf", spec=0.9)
    E.draw("sphere", T(*b) @ Sc(0.17), "#e4e8ec", spec=0.9)


WIRE = [(0.0, 3.66, 0.0), (2.2, 2.55, 0.0), (2.33, 2.42, 0.0), (2.33, 0.08, 0.0), (3.3, 0.07, 0.0)]


def wire_pts(i): return [hp(i, *p) for p in WIRE]


def wire(E, i, frac=1.0, col="#c8793a"):
    P = wire_pts(i); lens = [np.linalg.norm(P[k + 1] - P[k]) for k in range(len(P) - 1)]; tot = sum(lens)
    need = tot * cl(frac); acc = 0.0
    for k in range(len(P) - 1):
        if acc >= need: break
        f = cl((need - acc) / lens[k]); b = P[k] + (P[k + 1] - P[k]) * f
        seg(E, P[k], b, 0.085, col, spec=0.7)
        E.draw("sphere", T(*b) @ Sc(0.10), col, spec=0.7)
        acc += lens[k]
    if frac > 0.5:
        for y in (1.9, 1.1, 0.35):
            E.draw("box", hpose(i) @ T(2.15, y, 0) @ Sc(0.32, 0.07, 0.07), "#2b2d30", cast=False)
    if frac >= 0.99:
        E.draw("box", hpose(i) @ T(3.3, 0.08, 0) @ Sc(0.35, 0.16, 0.35), "#555a60", spec=0.5)


def travel(E, pts, p, n=4, size=0.26, col="#ffe45a"):
    """pts boyunca p (0..1) konumunda parlayan kureler (akim)."""
    lens = [np.linalg.norm(pts[k + 1] - pts[k]) for k in range(len(pts) - 1)]; tot = sum(lens)
    for j in range(n):
        q = p - j * 0.035
        if q < 0 or q > 1: continue
        s = q * tot; acc = 0.0
        for k in range(len(lens)):
            if s <= acc + lens[k] or k == len(lens) - 1:
                f = cl((s - acc) / lens[k]); pos = pts[k] + (pts[k + 1] - pts[k]) * f; break
            acc += lens[k]
        E.draw("sphere", T(*pos) @ Sc(size * (1 - 0.18 * j)), col, emissive=1.0, cast=False)
        E.draw("sphere", T(*pos) @ Sc(size * 2.4 * (1 - 0.18 * j)), "#ffd23a", emissive=1.0, alpha=0.25, cast=False, depth_write=False)


def ring_ground(E, c, p, col="#ffe45a", n=3, rmax=5.0):
    for k in range(n):
        q = (p - k * 0.18)
        if q <= 0 or q >= 1: continue
        r = 0.3 + q * rmax
        E.draw("torus", T(c[0], 0.07, c[2]) @ Sc(r * 2, 0.5, r * 2), col, emissive=1.0, alpha=0.8 * (1 - q), depth_write=False, cast=False)


def xray_house(E, i, lamp=1.0, burst=0.0, t=0.0):
    M = hpose(i)
    E.draw("box", M @ T(0, 1.1, 0) @ Sc(4.0, 2.2, 3.4), "#cfd6dd", alpha=0.20, depth_write=False, cast=False)
    for sg in (1, -1):
        E.draw("box", M @ T(-sg * 1.0, 2.87, 0) @ Rz(sg * 0.5) @ Sc(2.7, 0.16, 3.9), "#b5502e", alpha=0.35, depth_write=False, cast=False)
    E.draw("box", M @ T(0, 0.05, 0) @ Sc(3.8, 0.1, 3.2), "#8b6a48")                       # zemin
    E.draw("box", M @ T(-1.2, 0.35, -0.9) @ Sc(1.2, 0.7, 0.8), "#6b4a6f")               # koltuk
    E.draw("box", M @ T(1.0, 0.45, -0.7) @ Sc(1.1, 0.9, 0.5), "#7a5a3a")                # dolap
    E.draw("box", M @ T(0.2, 0.3, 0.7) @ Sc(1.0, 0.1, 0.8), "#d9c9a0")                  # hali
    E.draw("cyl", M @ T(0, 1.05, 0) @ Sc(0.04, 1.9, 0.04), "#2a2c30")                   # lamba teli
    if burst < 0.02:
        E.draw("sphere", M @ T(0, 2.0, 0) @ Sc(0.42), "#fff1b0", emissive=lamp, cast=False)
        E.draw("sphere", M @ T(0, 2.0, 0) @ Sc(1.2), "#ffe9a0", emissive=1.0, alpha=0.22 * lamp, depth_write=False, cast=False)
    else:
        r = np.random.RandomState(9)
        for k in range(14):
            d = r.uniform(-1, 1, 3); d[1] = abs(d[1]) * 0.8 + 0.2; d /= np.linalg.norm(d)
            p = np.array([0, 2.0, 0]) + d * burst * 2.2 + np.array([0, -burst * burst * 1.2, 0])
            E.draw("box", M @ T(*p) @ Rx(k + burst * 6) @ Rz(k * 2 + burst * 5) @ Sc(0.10, 0.04, 0.09), "#dfe6ee", cast=False)
        E.draw("sphere", M @ T(0, 2.0, 0) @ Sc(max(0.02, 1.6 * (1 - burst))), "#fff6cc", emissive=1.0, alpha=0.5 * (1 - burst), depth_write=False, cast=False)


# ------------------------------------------------------------------ vuruslar (birim ici saniye)
STRIKES = {
    "firtina": [1.5], "sorun2": [1.3], "cubuk2": [0.6, 1.9], "icerde": [0.4], "tel3": [0.5], "yayilma": [0.3],
    "toprak2": [0.3], "komsu": [1.2], "gelir": [0.6, 1.5], "calar": [0.3, 1.0, 1.7, 2.4, 3.1],
}
CALAR_H = [0, 2, 4, 6, 3]


def setup(S, key):
    S.flash = flash_amt(S.tl, STRIKES.get(key, []))


def hero_at(i, lx, lz, off=0.0):
    p = hp(i, lx, 0, lz); return p, hang(i) + math.pi + off


def look_house(S, i, eye_l, tgt_l, fov, bg=SKY_STORM, ctr_l=(0, 2, 0), ext=14):
    cam(S, hp(i, *eye_l), hp(i, *tgt_l), fov, bg, ctr=tuple(hp(i, *ctr_l)), ext=ext)


# ------------------------------------------------------------------ sahneler
def U_firtina(S):
    setup(S, "firtina"); tl = S.tl
    look_house(S, 0, (lerp(7, 4, S.u), 4.5, lerp(15, 11, S.u)), (0, 3.2, 0), 66, ctr_l=(0, 2, 2), ext=16)
    if S.pose: return
    st = tl - 1.5
    vill(S.E, burn={0} if st > 0.3 else (), t=tl)
    if st > 0.3: S.E.draw("box", hpose(0) @ T(-1.0, 3.0, 0.2) @ Rz(0.5) @ Sc(1.7, 0.2, 2.2), "#1b1613", cast=False)
    if bolt_on(tl, 1.5): bolt(S.E, hp(0, 0, 3.6, 0), 11)


def U_sorun1(S):
    setup(S, "sorun1")
    p, yaw = hero_at(0, -2.6, 5.0, 0.35)
    cam(S, orb(p, 6.0 - 1.0 * S.u, 1.6, 0.3, -0.4, S.u) if False else v3(hp(0, 3.0, 1.8, 9.5), hp(0, 1.0, 1.8, 8.5), S.u), hp(0, 0.0, 2.2, 1.0), 60, SKY_GREY, ctr=tuple(hp(0, -1, 1, 3)), ext=11)
    if S.pose: pose(TB.g.hero, look=(0, -0.2), L=SHRUG[0], R=SHRUG[1]); return
    vill(S.E, burn={0}, t=S.tl, clouds_on=False)
    S.E.draw("box", hpose(0) @ T(-1.0, 3.0, 0.2) @ Rz(0.5) @ Sc(1.7, 0.2, 2.2), "#1b1613", cast=False)
    draw_man(g.hero, p, yaw, expr=-0.5)


def U_sorun2(S):
    setup(S, "sorun2")
    look_house(S, 0, (lerp(-6, -3, S.u), 5.0, lerp(11, 9, S.u)), (0, 3.4, 0), 56, ctr_l=(0, 3, 0), ext=12)
    if S.pose: return
    vill(S.E, t=S.tl)
    if bolt_on(S.tl, 1.3): bolt(S.E, hp(0, 0, 3.6, 0), 12)
    # yildirimin yolu: cati tepesinde parlayan halka
    if S.tl > 1.3: S.E.draw("torus", hpose(0) @ T(0, 3.62, 0) @ Sc(1.6 + 3 * (S.tl - 1.3), 0.5, 1.6 + 3 * (S.tl - 1.3)), "#ffe45a", emissive=1.0, alpha=max(0.0, 0.8 - (S.tl - 1.3)), depth_write=False, cast=False)


def U_cubuk1(S):
    setup(S, "cubuk1")
    p, yaw = hero_at(0, -1.6, 4.2, 0.4)
    look_house(S, 0, (lerp(-3.5, -1.5, S.u), 1.6, lerp(8.5, 7.0, S.u)), (0, 4.2, 0), 62, SKY_GREY, ctr_l=(0, 3, 1), ext=10)
    if S.pose: pose(TB.g.hero, look=(0.1, 0.5), L=ARMS_UP[0], R=ARMS_UP[1]); return
    vill(S.E, rods={0: sm(S.u * 1.15)}, t=S.tl, clouds_on=False); draw_man(g.hero, p, yaw, expr=0.7, lift=0.08 * abs(math.sin(S.tl * 6)))


def U_cubuk2(S):
    setup(S, "cubuk2")
    look_house(S, 0, (lerp(5, 1, S.u), 1.2, lerp(9, 8, S.u)), (0, 4.6, 0), 66, ctr_l=(0, 3, 1), ext=12)
    if S.pose: return
    vill(S.E, rods={0: 1.0}, t=S.tl)
    tip = hp(0, 0, 3.5 + ROD_H, 0)
    for t0, sd in ((0.6, 21), (1.9, 22)):
        if bolt_on(S.tl, t0): bolt(S.E, tip, sd)
        if 0 <= S.tl - t0 < 0.25: S.E.draw("sphere", T(*tip) @ Sc(1.3 * (1 - (S.tl - t0) * 3)), "#ffffff", emissive=1.0, alpha=0.7, depth_write=False, cast=False)


def U_icerde(S):
    setup(S, "icerde"); tl = S.tl
    look_house(S, 0, (lerp(6, 2.5, S.u), lerp(5.5, 3.2, S.u), 8.0), (0, 2.4, 0), 64, SKY_STORM, ctr_l=(0, 2, 0), ext=10)
    if S.pose: return
    ground(S.E); trees(S.E); clouds(S.E, tl)
    for i in range(1, len(HOUSES)): house(S.E, hpose(i), WALLS[i], ROOFS[i])
    burst = cl((tl - 2.6) / 0.9)
    xray_house(S.E, 0, lamp=1.0, burst=burst, t=tl)
    rod(S.E, 0, 1.0)
    tip = hp(0, 0, 3.5 + ROD_H, 0)
    if bolt_on(tl, 0.4): bolt(S.E, tip, 31)
    path = [tip, hp(0, 0, 3.55, 0), hp(0, 0.4, 3.3, 0), hp(0, 0.2, 2.0, 0), hp(0, 0, 2.0, 0)]
    p = cl((tl - 0.55) / 1.9)
    if 0 < p < 1: travel(S.E, path, p, 5, 0.28)


def U_tel1(S):
    setup(S, "tel1")
    look_house(S, 0, (lerp(2.0, 0.8, S.u), 4.6, lerp(3.2, 2.2, S.u)), (0.2, 3.7, 0), 50, SKY_GREY, ctr_l=(0, 3.5, 0), ext=6)
    if S.pose: return
    vill(S.E, rods={0: 1.0}, wires={0: 0.22 * sm(S.u * 1.2)}, t=S.tl, clouds_on=False)


def U_tel2(S):
    setup(S, "tel2")
    # kamera teli asagi takip eder
    y = lerp(3.8, 0.9, S.u)
    look_house(S, 0, (lerp(5.5, 5.0, S.u), y + 0.6, 4.5), (2.2, y - 0.3, 0), 52, SKY_GREY, ctr_l=(2, 1.8, 0), ext=6)
    if S.pose: return
    vill(S.E, rods={0: 1.0}, wires={0: lerp(0.2, 1.0, sm(S.u * 1.1))}, t=S.tl, clouds_on=False)


def U_tel3(S):
    setup(S, "tel3")
    look_house(S, 0, (lerp(7, 5, S.u), lerp(4.0, 2.0, S.u), lerp(9, 6, S.u)), (1.2, 2.0, 0), 58, SKY_STORM, ctr_l=(1, 2, 0), ext=9)
    if S.pose: return
    vill(S.E, rods={0: 1.0}, wires={0: 1.0}, t=S.tl)
    tip = hp(0, 0, 3.5 + ROD_H, 0)
    if bolt_on(S.tl, 0.5): bolt(S.E, tip, 41)
    p = cl((S.tl - 0.6) / 1.5)
    if 0 < p < 1: travel(S.E, wire_pts(0), p, 5, 0.3)
    if S.tl > 2.1:
        E = S.E; c = hp(0, 3.3, 0.0, 0)
        E.draw("sphere", T(c[0], 0.2, c[2]) @ Sc(0.5 + 0.1 * math.sin(S.tl * 25)), "#fff4a0", emissive=1.0, cast=False)


def U_yayilma(S):
    setup(S, "yayilma"); tl = S.tl
    c = hp(0, 3.3, 0, 0)
    pn, yn = hero_at(0, 5.0, 0.0, 0.0)
    pn = hp(0, 5.4, 0, 1.2); yn = hang(0) + math.pi / 2 + 0.2
    cam(S, hp(0, 9.5, 2.6, 6.5), hp(0, 4.2, 1.0, 0.4), 60, SKY_STORM, ctr=tuple(hp(0, 4, 0, 0)), ext=9)
    zap = tl > 0.45
    if S.pose:
        pose(TB.g.adults[0], L=ARMS_UP[0] if zap else None, R=ARMS_UP[1] if zap else None) if zap else TB.g.adults[0].stand()
        TB.g.adults[0].arms_down() if not zap else None
        TB.g.adults[0].push(); return
    vill(S.E, rods={0: 1.0}, wires={0: 1.0}, t=tl)
    tip = hp(0, 0, 3.5 + ROD_H, 0)
    if bolt_on(tl, 0.3): bolt(S.E, tip, 51)
    ring_ground(S.E, c, cl((tl - 0.45) / 1.6), n=3, rmax=7.0)
    lift = 0.7 * abs(math.sin((tl - 0.5) * 7)) * cl((tl - 0.45) * 3) * (1.0 if tl < 3.6 else 0.0)
    draw_man(g.adults[0], pn, yn, expr=-0.9 if zap else 0.2, lift=lift)
    if zap:
        for k in range(6):
            a = tl * 14 + k * 1.05
            S.E.draw("sphere", T(pn[0] + 0.55 * math.cos(a), pn[1] + 0.9 + 0.8 * math.sin(a * 1.3 + k), pn[2] + 0.55 * math.sin(a)) @ Sc(0.14), "#ffe45a", emissive=1.0, cast=False)


def section(E, rod_depth=0.0, t=0.0, current=-1.0, ring=0.0, wire_on=True):
    """Toprak kesiti: ust cim, alt toprak, ev duvarinin kosesi, tel ve topraklama cubugu."""
    E.draw("box", T(0, -4.0, 0) @ Sc(12, 8.0, 2.0), "#6b4a2f", spec=0.05)
    E.draw("box", T(0, 0.12, 0) @ Sc(12, 0.24, 2.0), "#5f9a3f", spec=0.05)
    r = np.random.RandomState(3)
    for k in range(22):
        x = r.uniform(-5.4, 5.4); y = -r.uniform(0.6, 7.4)
        E.draw("sphere", T(x, y, 1.02) @ Sc(r.uniform(0.18, 0.5), r.uniform(0.14, 0.34), 0.06), ["#8a6a4a", "#59402a", "#9c8a72"][k % 3], cast=False)
    E.draw("box", T(-5.2, 4.0, 0) @ Sc(1.0, 8.0, 2.0), "#e6d9b8", spec=0.05)             # ev duvari (sol)
    E.draw("box", T(-5.2, 0.0, 1.05) @ Sc(1.0, 0.02, 0.02), "#00000000", cast=False) if False else None
    top = np.array([-4.55, 4.0, 1.12]); bot = np.array([-4.55, 0.1, 1.12]); gnd = np.array([-1.5, 0.12, 1.12]); rtop = np.array([-1.5, 0.12, 1.12])
    if wire_on:
        seg(E, top, bot, 0.18, "#c8793a", spec=0.7); seg(E, bot, gnd, 0.18, "#c8793a", spec=0.7)
        E.draw("sphere", T(*bot) @ Sc(0.2), "#c8793a", spec=0.7)
    if rod_depth > 0:
        d = 7.0 * rod_depth
        seg(E, rtop + np.array([0, 0.6, 0]), rtop + np.array([0, -d, 0]), 0.22, "#d0d4d8", spec=0.9)
        E.draw("sphere", T(rtop[0], rtop[1] - d, rtop[2]) @ Sc(0.22), "#d0d4d8", spec=0.9)
        E.draw("box", T(rtop[0], rtop[1] + 0.62, rtop[2]) @ Sc(0.5, 0.2, 0.3), "#555a60", spec=0.5)
    if current >= 0:
        pts = [top, bot, gnd, np.array([-1.5, -0.3, 1.12]), np.array([-1.5, -6.9, 1.12])]
        travel(E, pts, current, 5, 0.38)
    if ring > 0:
        for k in range(4):
            q = ring - k * 0.14
            if 0 < q < 1:
                rr = 0.5 + q * 3.4
                E.draw("torus", T(-1.5, -6.6, 1.1) @ Rx(math.pi / 2) @ Sc(rr * 2, 0.5, rr * 2), "#ffd23a", emissive=1.0, alpha=0.8 * (1 - q), depth_write=False, cast=False)


def U_toprak1(S):
    setup(S, "toprak1")
    cam(S, v3((-1.5, 2.2, 13), (-1.5, -2.5, 12), sm(S.u)), (-2.0, -1.5, 0), 55, "#9cc3e6", ctr=(-1, -2, 0), ext=11)
    if S.pose: return
    section(S.E, rod_depth=sm(S.u * 1.1), t=S.tl)


def U_toprak2(S):
    setup(S, "toprak2")
    cam(S, v3((-0.5, 1.0, 12.5), (-1.5, -3.8, 11.0), sm(S.u)), (-1.5, -2.5, 0), 55, "#9cc3e6", ctr=(-1, -2, 0), ext=11)
    if S.pose: return
    cur = cl((S.tl - 0.35) / 1.5)
    section(S.E, rod_depth=1.0, t=S.tl, current=cur if cur < 1 else -1, ring=cl((S.tl - 1.7) / 1.6))
    if S.tl < 0.5: S.E.draw("sphere", T(-4.55, 6.5, 1.2) @ Sc(0.9), "#ffffff", emissive=1.0, cast=False)


def U_komsu(S):
    setup(S, "komsu"); tl = S.tl
    cam(S, v3(hp(0, 6, 6, 14), hp(1, -6, 6.5, 14), sm(S.u * 1.1)), v3(hp(0, 0, 3, 0), hp(1, 0, 3, 0), sm(S.u * 1.1)), 62, SKY_STORM, ctr=(0, 2, -8), ext=22)
    if S.pose: return
    burning = {1} if tl > 1.4 else set()
    vill(S.E, burn=burning, rods={0: 1.0}, wires={0: 1.0}, t=tl)
    if 1 in burning: S.E.draw("box", hpose(1) @ T(-1.0, 3.0, 0.2) @ Rz(0.5) @ Sc(1.7, 0.2, 2.2), "#1b1613", cast=False)
    if bolt_on(tl, 1.2) or (tl < 1.7 and bolt_on(tl, 1.4)): bolt(S.E, hp(1, 0, 3.6, 0), 61)


def U_herkes(S):
    cam(S, orb((0, 0, -2), 24 - 5 * S.u, lerp(9, 14, S.u), 0.4, 2.6, S.u), (0, 2.5, -2), 68, SKY_GREY, ctr=(0, 2, -2), ext=26)
    if S.pose: return
    rods = {}; wires = {}
    for i in range(len(HOUSES)):
        f = cl((S.u * 1.5 - i * 0.12) / 0.5)
        if f > 0: rods[i] = f; wires[i] = cl(f * 1.4 - 0.2)
    vill(S.E, rods=rods, wires=wires, t=S.tl, clouds_on=False)


def U_gelir(S):
    setup(S, "gelir")
    cam(S, orb((0, 0, 0), 22 - 3 * S.u, lerp(6, 9, S.u), 1.2, 2.0, S.u), (0, 6, 0), 70, SKY_STORM, ctr=(0, 2, 0), ext=22)
    if S.pose: return
    vill(S.E, rods={i: 1.0 for i in range(len(HOUSES))}, wires={i: 1.0 for i in range(len(HOUSES))}, t=S.tl)
    for t0, i in ((0.6, 4), (1.5, 6)):
        if bolt_on(S.tl, t0): bolt(S.E, hp(i, 0, 3.5 + ROD_H, 0), 70 + i)


def U_calar(S):
    setup(S, "calar"); tl = S.tl
    cam(S, orb((0, 0, 0), 17.0, lerp(3.5, 6.5, S.u), 0.2 + S.u * 2.2, 0.2 + S.u * 2.2, 0.0), (0, 3.5, 0), 70, SKY_STORM, ctr=(0, 2, 0), ext=20)
    p, yaw = hero_at(2, 1.0, 3.6, 0.3)
    if S.pose: pose(TB.g.hero, L=ARMS_UP[0], R=ARMS_UP[1]); return
    vill(S.E, rods={i: 1.0 for i in range(len(HOUSES))}, wires={i: 1.0 for i in range(len(HOUSES))}, t=tl)
    for k, t0 in enumerate(STRIKES["calar"]):
        i = CALAR_H[k]
        if bolt_on(tl, t0): bolt(S.E, hp(i, 0, 3.5 + ROD_H, 0), 80 + k)
        if 0 <= tl - t0 < 0.25: S.E.draw("sphere", T(*hp(i, 0, 3.5 + ROD_H, 0)) @ Sc(1.6 * (1 - (tl - t0) * 3.5)), "#ffffff", emissive=1.0, alpha=0.7, depth_write=False, cast=False)
    draw_man(g.hero, p, yaw, expr=1.0, lift=0.25 * abs(math.sin(tl * 6)))


def U_son(S):
    cam(S, orb((0, 0, 0), lerp(15.0, 9.0, S.u), lerp(5.5, 9.0, S.u), 0.8 + S.u * 1.5, 0.8 + S.u * 1.5, 0.0), (0, lerp(2.5, 5.0, S.u), 0), 66, "#8fc3ef", ctr=(0, 2, 0), ext=14)
    p, yaw = hero_at(2, 1.0, 3.6, 0.3)
    if S.pose: pose(TB.g.hero, L=ARMS_UP[0], R=ARMS_UP[1]); return
    S.flash = 0.0
    ground(S.E); trees(S.E)
    for i in range(len(HOUSES)):
        house(S.E, hpose(i), WALLS[i], ROOFS[i]); rod(S.E, i, 1.0); wire(S.E, i, 1.0)
    draw_man(g.hero, p, yaw, expr=1.0, lift=0.3 * abs(math.sin(S.tl * 6)))


FN = {"firtina": U_firtina, "sorun1": U_sorun1, "sorun2": U_sorun2, "cubuk1": U_cubuk1, "cubuk2": U_cubuk2, "icerde": U_icerde,
      "tel1": U_tel1, "tel2": U_tel2, "tel3": U_tel3, "yayilma": U_yayilma, "toprak1": U_toprak1, "toprak2": U_toprak2,
      "komsu": U_komsu, "herkes": U_herkes, "gelir": U_gelir, "calar": U_calar, "son": U_son}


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
    # ruzgar yatagi
    L = n; w = TB.noise_lp(L, 0.015, 3) * (0.6 + 0.4 * np.sin(np.arange(L) / SR * 0.9)); sfx += w.astype(np.float32) * 0.22
    def thunder(a, gain):
        d = int(2.6 * SR); x = TB.noise_lp(d, 0.012, int(a * 100) % 99 + 1) * np.exp(-np.arange(d) / SR * 1.5)
        add(x.astype(np.float32), a + 0.05, gain)
        c = int(0.35 * SR); y = rs.randn(c).astype(np.float32) * np.exp(-np.arange(c) / SR * 14)      # catirti
        y = np.diff(y, prepend=0); add(y, a, gain * 1.2)
    def crackle(a, dur, gain):
        for k in range(int(dur * 25)):
            i = int((a + rs.uniform(0, dur)) * SR); m = int(0.012 * SR)
            if i + m < n: sfx[i:i + m] += rs.randn(m).astype(np.float32) * np.linspace(1, 0, m) * gain
    def buzz(a, dur, f, gain):
        d = int(dur * SR); t = np.arange(d) / SR
        x = (np.sign(np.sin(2 * np.pi * f * t)) * 0.5 + np.sin(2 * np.pi * f * 2.01 * t) * 0.3) * (0.7 + 0.3 * np.sin(t * 40))
        e = np.minimum(1, np.minimum(t / 0.1, (dur - t) / 0.2)); add((x * e).astype(np.float32), a, gain)
    for key, ts in STRIKES.items():
        for t0 in ts:
            a = T0[key]["t0"] + t0; thunder(a, 0.9); crackle(a, 0.3, 0.5)
    a = T0["icerde"]["t0"] + 0.5; buzz(a, 2.1, 120, 0.10); crackle(a, 2.3, 0.25)
    a = T0["icerde"]["t0"] + 2.6; thunder(a, 0.6)
    a = T0["tel3"]["t0"] + 0.6; crackle(a, 1.5, 0.3)
    a = T0["yayilma"]["t0"] + 0.4; crackle(a, 2.2, 0.35)
    a = T0["toprak2"]["t0"] + 0.4; buzz(a, 1.6, 80, 0.10)
    pk = np.abs(voice).max() + 1e-9; voice = voice / pk * 0.85
    mix = voice + sfx / (np.abs(sfx).max() + 1e-9) * 0.34
    mix = np.clip(mix, -1, 1)
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((mix * 32767).astype("<i2").tobytes())
    print("ses ok", out)


def main():
    cmd = sys.argv[1]
    plan, total = TB.build_plan(UNITS, PT)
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

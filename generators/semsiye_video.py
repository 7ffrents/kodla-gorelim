"""Semsiye "nasil icat edersin" videosu (dikey 1080x1920, 24 fps) - Thunderbolt tasarimi: ayni koy, ayni 3D motor, alt kelime altyazi, ust bar yok.
Yagmur yagiyor -> yaprak -> ruzgar ucurur -> sopaya bagla -> duz yaprakta su birikip bosalir -> kubbe -> kucuk kalinca omuza akar -> genis + tel = semsiye.
Kullanim:
  python semsiye_video.py plan | still BIRIM SANIYE out.png [half] | still all ORAN onek | part K N OUT.mp4 | audio OUT.wav
Sesler: $SM_DIR/uNN_<anahtar>.wav (+ edges.json). tools/tts.py Chatterbox.
"""
import sys, os, math, subprocess, wave, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thunderbolt_video as TB
from thunderbolt_video import (T, Sc, Rx, Ry, Rz, sm, cl, lerp, v3, orb, cam, pose, draw_man, heading, ARMS_UP, ARMS_FWD, SHRUG, CHIN, ARMS_HOLD,
                               HOUSES, WALLS, ROOFS, TREES, hpose, house, g, W, H, FPS)
from degirmen_video import mixc, hen
from engine3d import Engine, post, srgb
from semsiye_units import UNITS
import moderngl

SM = os.environ.get("SM_DIR", "/tmp/sm/final")
TB.THB = SM
SKY_RAIN = "#79879a"
SKY_CLEAR = "#9cc3e6"
GROUND = "#4f7a3d"
HOLD = dict(yagmur=.1, islak=.2, yaprak=.1, ruzgar=.2, sopa=.1, birik=.3, kubbe=.1, dar=.2, genis=.3, koy=.3, son=.9)
DUR = {}
EDG = {}


# ------------------------------------------------------------------ sentezlenen sahne parcasi: semsiye/kubbe kumasi
def canopy_mesh(panels=8, nr=14, rim_sag=0.07):
    """Birim yaricapli, birim yuksekli kubbe (yari cap 1, yukseklik 1). Cift yuzlu; panel numarasi cift/tek ayri liste."""
    out = {0: [], 1: []}
    nth = panels * 6
    def pt(s, th):
        sc = 1.0 - rim_sag * (0.5 - 0.5 * math.cos(panels * th)) * s ** 4
        r = s * sc
        y = (1.0 - s ** 2.2) ** 0.62 - 0.05 * s ** 2 * (0.5 - 0.5 * math.cos(panels * th))
        return np.array([r * math.cos(th), y, r * math.sin(th)])
    for j in range(nth):
        th0 = 2 * math.pi * j / nth; th1 = 2 * math.pi * (j + 1) / nth
        pan = int(j // 6) % 2
        for i in range(nr):
            s0, s1 = i / nr, (i + 1) / nr
            a, b, c, d = pt(s0, th0), pt(s0, th1), pt(s1, th1), pt(s1, th0)
            for tri in ((a, c, b), (a, d, c)):
                P = np.array(tri); n = np.cross(P[1] - P[0], P[2] - P[0]); ln = np.linalg.norm(n)
                if ln < 1e-12: continue
                n = n / ln
                if n[1] < 0 and False: pass
                out[pan].append((P, n))
    return out


class Canopy:
    """Kubbe kumasi: dis yuz + ic yuz. Yuzey normali cizimde yumusak (kose normali analitik)."""
    def __init__(self, E, panels=8):
        self.E = E; self.vaos = {}
        for pan in (0, 1):
            buf = []
            for th_sign in (1, -1):
                pass
            V = []; Nn = []
            for (P, n) in canopy_mesh(panels)[pan]:
                # yumusak normal: pozisyondan (kubbe yaklasik kure): n_smooth = normalize(p.x, k*(y+.05), p.z)
                for q in P:
                    v = np.array([q[0], 0.55 * q[1] + 0.02, q[2]]); v /= (np.linalg.norm(v) + 1e-9)
                    V.append(q); Nn.append(v)
            V = np.array(V); Nn = np.array(Nn)
            # disa bakan: dogru sargi icin yuz normalini kontrol et
            F = V.reshape(-1, 3, 3); fn = np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0]); mean_n = Nn.reshape(-1, 3, 3).mean(1)
            flip = (fn * mean_n).sum(1) < 0
            F2 = F.copy(); F2[flip] = F[flip][:, [0, 2, 1], :]; N2 = Nn.reshape(-1, 3, 3).copy(); N2[flip] = N2[flip][:, [0, 2, 1], :]
            outer = np.concatenate([F2.reshape(-1, 3), N2.reshape(-1, 3)], 1)
            inner_F = F2[:, [0, 2, 1], :] * np.array([0.965, 0.93, 0.965]); inner_N = -N2[:, [0, 2, 1], :]
            inner = np.concatenate([inner_F.reshape(-1, 3), inner_N.reshape(-1, 3)], 1)
            data = np.concatenate([outer, inner], 0).astype("f4")
            b = E.ctx.buffer(data.tobytes())
            self.vaos[pan] = (E.ctx.vertex_array(E.prog, [(b, "3f 3f", "in_pos", "in_norm")]), E.ctx.vertex_array(E.sprog, [(b, "3f 12x", "in_pos")]))

    def draw(self, M, ca, cb, radius=1.0, height=0.5, alpha=1.0, spec=0.25, mat=0, cast=True):
        E = self.E; Mx = np.asarray(M, float) @ Sc(radius, height, radius)
        if E.mode == "shadow":
            if not cast: return
            E.sprog["mvp"].write(np.ascontiguousarray((E.LVP @ Mx).T, dtype="f4").tobytes())
            for k in (0, 1): self.vaos[k][1].render()
            return
        p = E.prog
        p["mvp"].write(np.ascontiguousarray((E.VP @ Mx).T, dtype="f4").tobytes()); p["model"].write(np.ascontiguousarray(Mx.T, dtype="f4").tobytes())
        nm = np.linalg.inv(Mx[:3, :3]).T; p["nmat"].write(np.ascontiguousarray(nm.T, dtype="f4").tobytes())
        p["emissive"].value = 0.0; p["alpha"].value = float(alpha); p["mat"].value = int(mat); p["spec"].value = float(spec)
        E.ctx.front_face = "ccw"
        for k, col in ((0, ca), (1, cb)):
            p["color"].value = tuple(srgb(col)); self.vaos[k][0].render()
        E.ctx.front_face = "cw"


# ------------------------------------------------------------------ dunya
def ground_wet(E):
    E.draw("cyl", T(0, -0.15, 0) @ Sc(160, 0.3, 160), GROUND, mat=7, spec=0.25, cast=False)
    E.draw("cyl", T(0, 0.01, 0) @ Sc(7.5, 0.04, 7.5), "#8d8a84", spec=0.35, cast=False)


PUDDLES = [(2.5, 2.0, 1.3), (-3.2, 1.0, 1.0), (1.0, -3.5, 1.5), (-1.5, 4.2, 1.1), (5.0, -1.0, 0.9), (-5.2, -2.5, 1.2), (4.2, 4.6, 1.0)]


def puddles(E, t, wet=1.0):
    if wet <= 0.02: return
    for k, (x, z, r) in enumerate(PUDDLES):
        E.draw("cyl", T(x, 0.035, z) @ Sc(r * 2 * wet, 0.01, r * 1.7 * wet), "#7fa6c8", alpha=0.55, emissive=0.15, spec=0.9, depth_write=False, cast=False)
        for q in range(2):
            ph = (t * 0.9 + k * 0.37 + q * 0.5) % 1.0
            rr = r * 0.9 * ph * wet
            E.draw("torus", T(x + 0.3 * (q - 0.5), 0.05, z) @ Sc(rr * 2 + 0.01, 0.2, rr * 2 + 0.01), "#dfeeff", alpha=0.5 * (1 - ph) * wet, emissive=0.3, depth_write=False, cast=False)


def village(E, eye, wet=1.0, lit=1.0):
    ground_wet(E)
    for x, z, h in TREES:
        if eye is not None and math.hypot(x - eye[0], z - eye[2]) < 5.5: continue
        E.draw("cyl", T(x, h * 0.2, z) @ Sc(0.35, h * 0.4, 0.35), "#5a3f28")
        E.draw("sphere", T(x, h * 0.62, z) @ Sc(h * 0.62, h * 0.55, h * 0.62), "#2f6a33", spec=0.2)
        E.draw("sphere", T(x + 0.3, h * 0.88, z - 0.2) @ Sc(h * 0.42, h * 0.4, h * 0.42), "#3a7a3b", spec=0.2)
    for i in range(len(HOUSES)):
        M = hpose(i)
        house(E, M, mixc(WALLS[i], "#8a94a0", 0.25 * wet), mixc(ROOFS[i], "#3a3f48", 0.25 * wet))
        for sx in (-1, 1):
            E.draw("box", M @ T(sx * 1.25, 1.4, 1.79) @ Sc(0.62, 0.62, 0.02), "#ffd27a", emissive=0.85 * lit, cast=False)


def rain(E, t, eye, n=200, slant=0.08, alpha=0.5, wet=1.0):
    if n <= 0: return
    r = np.random.RandomState(3)
    for k in range(n):
        x0 = r.uniform(-11, 11); z0 = r.uniform(-11, 11); sp = r.uniform(14, 19); ph = r.uniform(0, 10)
        y = 11.0 - ((t * sp + ph * 3) % 11.0)
        x = eye[0] + x0 + slant * (11 - y) * 2.0; z = eye[2] + z0
        E.draw("cyl", T(x, y, z) @ Rz(slant * 1.2) @ Sc(0.022, 0.7, 0.022), "#e3effb", emissive=0.5, alpha=min(1.0, alpha + 0.2), depth_write=False, cast=False)


def drops(E, pos, t, n=5, spread=0.1, fall=1.2, speed=1.6, col="#8cc4f2", size=0.045, seed=1):
    r = np.random.RandomState(seed)
    for k in range(n):
        ph = (t * speed + r.uniform(0, 1)) % 1.0
        dx, dz = r.uniform(-spread, spread, 2)
        E.draw("sphere", T(pos[0] + dx, pos[1] - fall * ph * ph, pos[2] + dz) @ Sc(size, size * 1.6, size), col, alpha=0.9, emissive=0.25, cast=False)


# ------------------------------------------------------------------ parcalar
def leaf(E, M, s=1.0, wet=0.0, droop=0.0, col="#3f9a3e"):
    """Koca yaprak: uzun elips + orta damar + yan damarlar. Yerel: uzun eksen z, ust yuz +y."""
    c = mixc(col, "#2a6e33", wet * 0.3)
    E.draw("sphere", M @ Sc(0.95 * s, 0.05 * s, 1.5 * s), c, spec=0.3)
    E.draw("box", M @ T(0, 0.028 * s, 0) @ Sc(0.05 * s, 0.02 * s, 2.6 * s), "#c9e49a", cast=False)
    for q in range(-3, 4):
        if q == 0: continue
        for sx in (-1, 1):
            E.draw("box", M @ T(sx * 0.27 * s, 0.028 * s, q * 0.36 * s) @ Ry(-sx * 0.9) @ Sc(0.03 * s, 0.015 * s, 0.7 * s), "#9fcf70", cast=False)
    E.draw("sphere", M @ T(0, 0.0, -1.5 * s) @ Sc(0.14 * s, 0.05 * s, 0.35 * s), c, spec=0.3)


def stick(E, base, top, r=0.035, col="#7a5530"):
    base = np.asarray(base, float); top = np.asarray(top, float); d = top - base; L = np.linalg.norm(d)
    if L < 1e-6: return
    y = d / L; ref = np.array([1.0, 0, 0]) if abs(y[0]) < 0.9 else np.array([0, 0, 1.0])
    x = np.cross(ref, y); x /= np.linalg.norm(x); z = np.cross(x, y)
    R = np.eye(4); R[:3, 0] = x; R[:3, 1] = y; R[:3, 2] = z
    E.draw("cyl", T(*((base + top) / 2)) @ R @ Sc(2 * r, L, 2 * r), col, spec=0.2)


def hand_world(m, pos, yaw, tgt, side="R"):
    """Eli tutan elin dunya konumu: pose_arms hedefi (yukari kol eklemine gore) + karakter donusu."""
    b = m.rc.wpos("upper_arm." + side) + np.asarray(tgt, float)
    return (T(pos[0], pos[1], pos[2]) @ Ry(yaw) @ np.array([b[0], b[1], b[2], 1.0]))[:3]


UMB = {}


def pole_pts(hp, yaw=0.0, up=0.9, dn=0.35, lean=0.24):
    """Sopa eldeki noktadan basin ustune dogru hafif egik: (alt uc, ust uc)."""
    c, sn = math.cos(yaw), math.sin(yaw)
    d = np.array([lean * c + 0.0 * sn, up, -lean * sn])
    top = np.asarray(hp, float) + d
    return np.asarray(hp, float) - d / np.linalg.norm(d) * dn, top


def umbrella(E, hp, yaw, r=1.0, ca="#e0453a", cb="#f2c230", openness=1.0, lean_extra=(0.0, 0.0), h=0.42):
    """hp: elin dunya konumu. Sap hafif egik, kubbe basin tam ustunde."""
    cp = UMB["c"]
    base, top = pole_pts(hp, yaw, up=0.9, dn=0.3)
    top = top + np.array([lean_extra[0], 0.0, lean_extra[1]])
    stick(E, base, top, 0.022, "#3a3a44")
    op = cl(openness)
    R_ = max(0.05, r * (0.22 + 0.78 * op)); Hh = h * r * (1.6 - 0.6 * op)
    cp.draw(T(*top) @ T(0, -0.04, 0), ca, cb, radius=R_, height=Hh, spec=0.3)
    for k in range(8):
        th = k * math.pi / 4
        p1 = top + np.array([R_ * 0.98 * math.cos(th), -0.05, R_ * 0.98 * math.sin(th)])
        stick(E, top + np.array([0, -0.04, 0]), p1, 0.008, "#b5bac2")
    E.draw("sphere", T(*top) @ T(0, Hh - 0.02, 0) @ Sc(0.05), "#c9c9d0", spec=0.6, cast=False)


def hand_up(m, pos, yaw, y=0.5, x=-0.06, z=0.14):
    return hand_world(m, pos, yaw, (x, y, z), "R")


# ------------------------------------------------------------------ sahneler
def base_world(S, wet=1.0, n_rain=200, sky=None, slant=0.08, lit=1.0):
    E = S.E; eye = S.cam_[0]
    village(E, eye, wet, lit); puddles(E, S.tl, wet)
    rain(E, S.tl, eye, n_rain, slant)


HERO0 = np.array([0.0, 0.0, 0.0])
A_UP = ((-0.04, 0.50, 0.18))   # sag el (R) sopayi tutar: basin ustunde
def arm_hold(): return (None, A_UP)


def U_yagmur(S):
    u = S.u; tl = S.tl
    c = np.array([0.0, 1.3, 0.0])
    cam(S, orb(c, lerp(11, 6.5, sm(u)), lerp(4.2, 2.0, sm(u)), -0.6, 0.9, u), (0, 1.3, 0), 64, SKY_RAIN, ctr=(0, 1, 0), ext=20)
    runners = [(g.kids[0], (-6, 3.5), (6, -2.0), 0.0), (g.adults[0], (6, 6), (-6, -3), 0.3), (g.kids[1], (-5, -5), (5, 5), 0.6)]
    if S.pose:
        pose(g.hero, look=(0.3, -0.1), L=SHRUG[0], R=SHRUG[1])
        for m, *_ in runners: pose(m, walk=tl * 9.0, L=ARMS_UP[0], R=ARMS_UP[1])
        return
    base_world(S, 1.0, 260)
    draw_man(g.hero, (0, 0, 0), 0.4 + 2 * u, expr=-0.3)
    for m, a, b, off in runners:
        f = (tl * 0.22 + off) % 1.0
        x = lerp(a[0], b[0], f); z = lerp(a[1], b[1], f)
        draw_man(m, (x, 0.05 * abs(math.sin(tl * 9 + off * 7)), z), heading(b[0] - a[0], b[1] - a[1]), expr=-0.5)
    hf = (tl * 0.3) % 1.0
    hen(S.E, (lerp(5, -6, hf), 0.0, lerp(-5, 4, hf)), yaw=heading(-11, 9), s=1.2, flap=abs(math.sin(tl * 16)))


def U_islak(S):
    u = S.u; tl = S.tl
    c = np.array([0.0, 1.35, 0.0])
    cam(S, orb(c, lerp(6.0, 3.6, sm(u)), lerp(1.7, 1.2, u), 0.75, 0.15, u), (0, lerp(1.2, 1.5, u), 0), 58, SKY_RAIN, ctr=(0, 1, 0), ext=10)
    if S.pose:
        pose(g.hero, look=(0.0, 0.25), L=SHRUG[0], R=SHRUG[1]); return
    base_world(S, 1.0, 200)
    draw_man(g.hero, (0, 0, 0), 0.0, expr=-0.95, lift=0.0)
    # sac/beresinden, omuzlardan damlalar + islak yama
    for k, (dx, dy) in enumerate(((0.0, 1.78), (-0.22, 1.42), (0.22, 1.42), (0.0, 1.0))):
        drops(S.E, (dx, dy, 0.08), tl + k * 0.31, n=4, spread=0.05, fall=0.9, speed=1.7, seed=k + 1)
    for sx in (-1, 1): S.E.draw("sphere", T(sx * 0.2, 1.43, 0.0) @ Sc(0.16, 0.05, 0.14), "#1f3a6a", alpha=0.35, cast=False, depth_write=False)


def U_yaprak(S):
    u = S.u; tl = S.tl
    c = np.array([0.0, 1.5, 0.0])
    cam(S, orb(c, lerp(8.0, 5.2, sm(u)), lerp(2.0, 2.6, u), 0.9, -0.2, u), (0, 1.9, 0), 60, SKY_RAIN, ctr=(0, 1.2, 0), ext=12)
    k = sm(cl(u / 0.55))
    Lh = tuple(lerp(ARMS_HOLD[0][i], ARMS_UP[0][i], k) for i in range(3)); Rh = tuple(lerp(ARMS_HOLD[1][i], ARMS_UP[1][i], k) for i in range(3))
    if S.pose:
        pose(g.hero, look=(0, 0.3 * k), L=Lh, R=Rh); return
    base_world(S, 1.0, 200)
    draw_man(g.hero, (0, 0, 0), 0.0, expr=0.4 + 0.4 * k)
    hp = hand_world(g.hero, (0, 0, 0), 0.0, Rh, "R")
    hl = hand_world(g.hero, (0, 0, 0), 0.0, Lh, "L")
    mid = (hp + hl) / 2
    pos = v3((1.6, 0.25, 1.4), (mid[0], mid[1] + 0.08, mid[2]), k)
    M = T(*pos) @ Ry(lerp(0.4, 0.0, k)) @ Rx(lerp(-0.2, 0.05, k)) @ Rz(0.04 * math.sin(tl * 9) * k)
    leaf(S.E, M, 0.7, wet=k)
    if k > 0.5:
        drops(S.E, (0, pos[1] - 0.1, 0.0), tl, n=5, spread=0.5, fall=0.15, speed=2.5, size=0.03, seed=7)


def U_ruzgar(S):
    u = S.u; tl = S.tl
    c = np.array([0.0, 1.6, 0.0])
    lp = np.array([lerp(0.0, -9.0, u ** 1.6), 2.1 + 2.0 * math.sin(u * 3.0) * u + 1.4 * u, lerp(0.0, -3.5, u ** 1.6)])
    cam(S, v3((5.5, 3.0, 5.0), (3.0, 3.2, 3.5), sm(u)), v3((0, 1.9, 0), (lp[0] * 0.55, lp[1] * 0.8, lp[2] * 0.55), sm(u)), 64, SKY_RAIN, ctr=(-2, 1.2, 0), ext=14)
    reach = sm(cl(u * 2.2))
    R_ = tuple(lerp(ARMS_UP[1][i], (-0.35, 0.62, -0.1)[i], reach) for i in range(3)); L_ = tuple(lerp(ARMS_UP[0][i], (0.55, 0.5, -0.05)[i], reach) for i in range(3))
    if S.pose:
        pose(g.hero, look=(-0.4 * reach, 0.2), L=L_, R=R_); return
    base_world(S, 1.0, 230, slant=0.3)
    draw_man(g.hero, (0, 0, 0), 0.0 + 0.6 * reach, expr=-0.8, lift=0.0)
    leaf(S.E, T(*lp) @ Ry(u * 14) @ Rz(1.2 * math.sin(u * 18)) @ Rx(0.9 * math.sin(u * 13)), 0.7, wet=1.0)
    hf = cl(u * 1.2)
    hen(S.E, (lerp(2.5, -7.0, hf), 0.0, lerp(2.5, -2.0, hf)), yaw=heading(-1, -0.2), s=1.3, flap=abs(math.sin(tl * 18)))


def U_sopa(S):
    u = S.u; tl = S.tl
    c = np.array([0.0, 1.6, 0.0])
    cam(S, orb(c, lerp(7.0, 4.8, sm(u)), lerp(0.9, 2.6, sm(u)), 0.6, -0.7, u), (0, 2.0, 0), 62, SKY_RAIN, ctr=(0, 1.2, 0), ext=12)
    Rh = (-0.04, 0.50, 0.18)
    if S.pose:
        pose(g.hero, look=(0, 0.25), L=ARMS_HOLD[0], R=Rh); return
    base_world(S, 1.0, 230, slant=0.3)
    draw_man(g.hero, (0, 0, 0), 0.0, expr=0.7, lift=0.0)
    hp = hand_world(g.hero, (0, 0, 0), 0.0, Rh, "R")
    sway = 0.07 * math.sin(tl * 11)
    base, top = pole_pts(hp); top = top + np.array([sway, 0.0, sway * 0.5])
    stick(S.E, base, top, 0.03)
    tie = sm(cl(u / 0.4))
    lp = top + np.array([0, 0.02, 0])
    if tie < 1.0:
        lp = v3((top[0] + 1.3, top[1] - 0.2, top[2] + 0.6), lp, tie)
    leaf(S.E, T(*lp) @ Ry(lerp(0.6, 0.0, tie) + 0.0) @ Rz(0.05 * math.sin(tl * 10)), 0.6, wet=1.0)
    if tie > 0.7:
        S.E.draw("torus", T(*top) @ Sc(0.25, 0.3, 0.25), "#8a5a2b", spec=0.2, cast=False)
        S.E.draw("sphere", T(*top) @ T(0, 0.04, 0) @ Sc(0.09), "#8a5a2b", spec=0.2, cast=False)


def U_birik(S):
    u = S.u; tl = S.tl
    c = np.array([0.0, 1.6, 0.0])
    cam(S, v3((3.0, 4.8, 3.6), (1.8, 1.8, 3.0), sm(u)), v3((0, 2.6, 0), (0, 1.5, 0), sm(u)), 64, SKY_RAIN, ctr=(0, 1.2, 0), ext=12)
    Rh = (-0.04, 0.50, 0.18)
    dump = sm(cl((u - 0.55) / 0.12)); done = cl((u - 0.66) / 0.05)
    if S.pose:
        pose(g.hero, look=(0, 0.25), L=ARMS_HOLD[0], R=Rh); return
    base_world(S, 1.0, 230)
    hp = hand_world(g.hero, (0, 0, 0), 0.0, Rh, "R")
    base_, top = pole_pts(hp)
    lift = 0.12 * abs(math.sin(tl * 24)) * done
    draw_man(g.hero, (0, 0, 0), 0.0, expr=0.5 - 1.5 * cl(u * 2 - 0.9), lift=lift)
    tilt = 0.5 * dump * (1 - done * 0.5)
    shake = 0.03 * math.sin(tl * 12) * u
    stick(S.E, base_, top, 0.03)
    M = T(*top) @ T(0.0, 0.02, 0.0) @ Rz(shake + tilt * 0.3) @ Rx(-tilt)
    leaf(S.E, M, 0.6, wet=1.0)
    pool = sm(cl(u / 0.5))
    if pool > 0.02 and done < 0.95:
        hgt = 0.02 + 0.16 * pool
        S.E.draw("cyl", M @ T(0, 0.04 + hgt / 2, 0.0) @ Sc(0.85 * pool + 0.05, hgt, 1.3 * pool + 0.05), "#79b6ee", alpha=0.78, emissive=0.15, spec=0.9, depth_write=False, cast=False)
    if dump > 0.02:
        a = (1 - done)
        S.E.draw("cyl", T(top[0], (top[1] + 1.55) / 2, top[2] + 0.1) @ Sc(0.55 * a + 0.02, top[1] - 1.55, 0.55 * a + 0.02), "#79b6ee", alpha=0.7 * a, emissive=0.2, spec=0.9, depth_write=False, cast=False)
        drops(S.E, (top[0], top[1] - 0.3, top[2]), tl, n=16, spread=0.35, fall=1.5, speed=2.6, size=0.06, seed=9)
        r = np.random.RandomState(4)
        for k in range(14):
            th = r.uniform(0, 6.28); ph = (dump * 1.2 + r.uniform(0, 0.3)) % 1.0
            S.E.draw("sphere", T(math.cos(th) * 0.7 * ph, 1.55 + 0.5 * math.sin(ph * 3.14) - 0.4 * ph, math.sin(th) * 0.7 * ph) @ Sc(0.05), "#a9d4f7", alpha=0.85, emissive=0.3, cast=False)


DOME_R = 0.34


def U_kubbe(S):
    u = S.u; tl = S.tl
    c = np.array([0.0, 1.8, 0.0])
    cam(S, orb(c, lerp(7.5, 3.6, sm(u)), lerp(2.2, 2.8, u), -0.8, 0.5, u), (0, 2.1, 0), 58, SKY_RAIN, ctr=(0, 1.2, 0), ext=12)
    Rh = (-0.04, 0.50, 0.18)
    if S.pose:
        pose(g.hero, look=(0, 0.3), L=ARMS_HOLD[0], R=Rh); return
    base_world(S, 1.0, 230)
    hp = hand_world(g.hero, (0, 0, 0), 0.0, Rh, "R")
    base_, top = pole_pts(hp)
    draw_man(g.hero, (0, 0, 0), 0.0, expr=0.8, lift=0.0)
    stick(S.E, base_, top, 0.03)
    k = sm(cl(u / 0.45))   # yaprak kabarir ve kenarlari icine cekilir
    rad = lerp(0.95, DOME_R, k); hh = lerp(0.02, 0.22, k)
    UMB["c"].draw(T(*top) @ T(0, 0.0, 0), "#3f9a3e", "#3a8f3a", radius=rad, height=hh, spec=0.3)
    S.E.draw("sphere", T(*top) @ T(0, hh + 0.01, 0) @ Sc(0.05), "#8a5a2b", spec=0.2, cast=False)
    # damlalar kubbenin yuzeyinden kenara kayar
    if k > 0.5:
        r = np.random.RandomState(8)
        for q in range(10):
            th = r.uniform(0, 6.28); ph = (tl * 1.3 + r.uniform(0, 1)) % 1.0
            rr = rad * (0.15 + 0.85 * ph)
            yy = hh * (1 - ph ** 2.2) ** 0.62 + 0.02
            S.E.draw("sphere", T(top[0] + rr * math.cos(th), top[1] + yy, top[2] + rr * math.sin(th)) @ Sc(0.03), "#a9d4f7", alpha=0.9, emissive=0.3, cast=False)
            if ph > 0.92: drops(S.E, (top[0] + rad * math.cos(th), top[1] + 0.02, top[2] + rad * math.sin(th)), tl + q, 1, 0.0, 1.0, 1.5, size=0.03)


def U_dar(S):
    u = S.u; tl = S.tl
    c = np.array([0.0, 1.6, 0.0])
    cam(S, orb(c, lerp(5.2, 3.0, sm(u)), lerp(0.7, 1.6, u), lerp(0.3, 1.2, u), 0.2, 1.0), (0, 1.7, 0), 56, SKY_RAIN, ctr=(0, 1.2, 0), ext=10)
    Rh = (-0.04, 0.50, 0.18)
    if S.pose:
        pose(g.hero, look=(0, 0.3), L=SHRUG[0] if u > 0.4 else ARMS_HOLD[0], R=Rh); return
    base_world(S, 1.0, 230)
    hp = hand_world(g.hero, (0, 0, 0), 0.0, Rh, "R")
    base_, top = pole_pts(hp)
    draw_man(g.hero, (0, 0, 0), 0.0, expr=-0.3 - 0.7 * sm(u * 2), lift=0.0)
    stick(S.E, base_, top, 0.03)
    UMB["c"].draw(T(*top), "#3f9a3e", "#3a8f3a", radius=DOME_R, height=0.22, spec=0.3)
    S.E.draw("sphere", T(*top) @ T(0, 0.23, 0) @ Sc(0.05), "#8a5a2b", spec=0.2, cast=False)
    # kenardan omuzlara akan su
    for q in range(8):
        th = q * 0.785 + 0.3
        px, pz = top[0] + DOME_R * math.cos(th), top[2] + DOME_R * math.sin(th)
        drops(S.E, (px, top[1] + 0.0, pz), tl + q * 0.17, n=2, spread=0.0, fall=top[1] - 1.5, speed=1.4, size=0.035, seed=q + 20)
    wet = sm(u * 1.5)
    for sx in (-1, 1):
        S.E.draw("sphere", T(sx * 0.2, 1.44, 0.0) @ Sc(0.19, 0.06, 0.16), "#1f3a6a", alpha=0.45 * wet, cast=False, depth_write=False)
        for q in range(3):
            drops(S.E, (sx * 0.22, 1.42 - 0.12 * q, 0.03 * q), tl + q * 0.4, n=2, spread=0.03, fall=0.6, speed=1.6, size=0.03, seed=q + 40 + sx)


def U_genis(S):
    u = S.u; tl = S.tl
    c = np.array([0.0, 2.0, 0.0])
    cam(S, orb(c, lerp(8.0, 5.0, sm(u)), lerp(0.6, 1.6, sm(u)), lerp(-0.9, 0.4, u), 0.9, u), (0, 2.2, 0), 62, SKY_RAIN, ctr=(0, 1.2, 0), ext=12)
    Rh = (-0.04, 0.50, 0.18)
    if S.pose:
        pose(g.hero, look=(0, 0.3), L=ARMS_HOLD[0], R=Rh); return
    base_world(S, 1.0, 230)
    hp = hand_world(g.hero, (0, 0, 0), 0.0, Rh, "R")
    op = sm(cl(u / 0.55)); col = sm(cl((u - 0.4) / 0.25))
    draw_man(g.hero, (0, 0, 0), 0.0, expr=0.3 + 0.7 * op, lift=0.12 * abs(math.sin(tl * 7)) * (u > 0.7))
    ca = mixc("#3f9a3e", "#e0453a", col); cb = mixc("#3a8f3a", "#f2c230", col)
    base_, top = pole_pts(hp)
    stick(S.E, base_, top, 0.03 - 0.008 * op, mixc("#7a5530", "#3a3a44", op))
    rad = lerp(DOME_R, 1.15, op)
    UMB["c"].draw(T(*top), ca, cb, radius=rad, height=lerp(0.22, 0.5, op), spec=0.35)
    if op > 0.02:
        for k in range(8):
            th = k * math.pi / 4
            p1 = np.array([top[0] + rad * 0.98 * math.cos(th), top[1] - 0.05, top[2] + rad * 0.98 * math.sin(th)])
            stick(S.E, top + np.array([0, -0.04, 0]), p1, 0.008, "#b5bac2")
    S.E.draw("sphere", T(*top) @ T(0, lerp(0.23, 0.5, op), 0) @ Sc(0.05), "#c9c9d0", spec=0.6, cast=False)
    # tepeye dusen damlalar siçrayip kenarlara akar
    r = np.random.RandomState(12)
    for q in range(16):
        th = r.uniform(0, 6.28); ph = (tl * 1.5 + r.uniform(0, 1)) % 1.0; rr = rad * (0.2 + 0.8 * ph)
        S.E.draw("sphere", T(top[0] + rr * math.cos(th), top[1] + lerp(0.22, 0.5, op) * (1 - ph ** 2.2) ** 0.62 + 0.03, top[2] + rr * math.sin(th)) @ Sc(0.03), "#cfe6fb", alpha=0.85, emissive=0.3, cast=False)


PEOPLE = [("hero", (0.0, 0.0), 0.0, "#e0453a", "#f2c230"), ("kid0", (-3.2, 2.2), 0.6, "#3b82d6", "#ffffff"), ("kid1", (3.4, 2.0), -0.6, "#45b36b", "#f2c230"),
          ("kid2", (-2.4, -3.0), 1.4, "#b05ad0", "#ff8a3a"), ("ad0", (2.6, -2.8), -1.2, "#ff8a3a", "#3b82d6"), ("ad1", (-5.3, -0.5), 1.0, "#f2c230", "#e0453a"), ("ad2", (5.4, -0.4), -1.0, "#1f9aa6", "#ffffff")]


def _people():
    m = {"hero": g.hero}
    for i, k in enumerate(g.kids): m[f"kid{i}"] = k
    for i, a in enumerate(g.adults): m[f"ad{i}"] = a
    return m


def U_koy(S, clearing=0.0, lift_all=0.0):
    u = S.u; tl = S.tl
    c = np.array([0.0, 1.5, 0.0])
    cam(S, orb(c, lerp(15, 9.5, sm(u)), lerp(7.0, 2.6, sm(u)), 0.3 + 1.5 * u, 0.0, 0.0), (0, 1.2, 0), 66, SKY_RAIN if clearing < 0.5 else SKY_CLEAR, ctr=(0, 1, 0), ext=18)
    M = _people(); Rh = (-0.04, 0.50, 0.18)
    if S.pose:
        for k, m in M.items(): pose(m, look=(0, 0.2), L=None, R=Rh)
        return
    base_world(S, 1.0 - 0.6 * clearing, int(230 * (1 - clearing)))
    for k, (name, (x, z), yaw, ca, cb) in enumerate(PEOPLE):
        m = M[name]; lf = 0.2 * abs(math.sin(tl * 7 + k)) * lift_all
        draw_man(m, (x, lf, z), yaw, expr=0.9, lift=0.0)
        hp = hand_world(m, (x, lf, z), yaw, Rh, "R")
        sc = 0.8 if name.startswith("kid") else 1.0
        umbrella(S.E, hp, yaw, r=1.05 * sc, ca=ca, cb=cb)
    hen(S.E, (1.2, 0.0, 1.0), yaw=2.4, s=1.2, peck=abs(math.sin(tl * 5)))
    stick(S.E, (1.2, 0.0, 1.0), (1.2, 1.15, 1.0), 0.02, "#3a3a44")
    UMB["c"].draw(T(1.2, 1.15, 1.0), "#ff5fa2", "#ffffff", radius=0.55, height=0.3, spec=0.35)


def U_son(S):
    u = S.u; tl = S.tl
    clearing = sm(cl(u * 1.6))
    # gokyuzu acilir, yagmur diner; kamera ust sonra yakin
    c = np.array([0.0, 1.8, 0.0])
    bg = mixc(SKY_RAIN, SKY_CLEAR, clearing)
    cam(S, orb(c, lerp(10, 15, sm(u)), lerp(2.2, 6.0, sm(u)), 0.0, 0.7, u), (0, 2.2, 0), 66, bg, ctr=(0, 1, 0), ext=18)
    M = _people(); Rh = (-0.04, 0.50, 0.18)
    if S.pose:
        for k, m in M.items(): pose(m, look=(0, 0.2), L=ARMS_UP[0], R=Rh)
        return
    E = S.E
    village(E, S.cam_[0], 1.0 - 0.7 * clearing, 1.0 - 0.6 * clearing); puddles(E, tl, 1.0 - 0.6 * clearing)
    rain(E, tl, S.cam_[0], int(200 * (1 - clearing)), 0.08)
    for k, (name, (x, z), yaw, ca, cb) in enumerate(PEOPLE):
        m = M[name]; lf = 0.35 * abs(math.sin(tl * 6 + k * 0.9))
        draw_man(m, (x, lf, z), yaw + 0.5 * math.sin(tl * 2 + k), expr=1.0)
        hp = hand_world(m, (x, lf, z), yaw + 0.5 * math.sin(tl * 2 + k), Rh, "R")
        sc = 0.8 if name.startswith("kid") else 1.0
        umbrella(E, hp, yaw + 0.5 * math.sin(tl * 2 + k), r=1.05 * sc, ca=ca, cb=cb, lean_extra=(0.1 * math.sin(tl * 5 + k), 0.0))
    hen(E, (1.2, 0.0, 1.0), yaw=2.4 + 0.4 * math.sin(tl * 3), s=1.2, flap=abs(math.sin(tl * 14)) * 0.5)
    stick(E, (1.2, 0.0, 1.0), (1.2, 1.15, 1.0), 0.02, "#3a3a44")
    UMB["c"].draw(T(1.2, 1.15, 1.0), "#ff5fa2", "#ffffff", radius=0.55, height=0.3, spec=0.35)
    # gokkusagi: dik halkalar, alt yari zeminin altinda
    if clearing > 0.05:
        cols = ("#ff4d4d", "#ff9a3d", "#ffe14d", "#5fd36a", "#4da6ff", "#8c5cff")
        for i, col in enumerate(cols):
            Rr = 40 - i * 1.0
            for q in range(56):
                a = math.pi * (q + 0.5) / 56
                E.draw("box", T(Rr * math.cos(a) * 0.8, Rr * math.sin(a) * 0.8 - 1.0, -34) @ Rz(a + math.pi / 2) @ Sc(2.3, 1.05, 0.3), col, alpha=0.8 * clearing, emissive=0.7, depth_write=False, cast=False, mat=1)



FN = {"yagmur": U_yagmur, "islak": U_islak, "yaprak": U_yaprak, "ruzgar": U_ruzgar, "sopa": U_sopa, "birik": U_birik, "kubbe": U_kubbe,
      "dar": U_dar, "genis": U_genis, "koy": U_koy, "son": U_son}


# ------------------------------------------------------------------ render
def make_engine(half=False):
    w, h = (W // 2, H // 2) if half else (W, H)
    E = Engine(w, h, samples=4, shadow_res=2048)
    g.E = E; TB.mk_men(E); UMB["c"] = Canopy(E)
    return E


def get_plan():
    plan, total = TB.build_plan(UNITS, SM); total += .4
    for p in plan: DUR[p["key"]] = p["dur"]
    sh = 0.0
    for p in plan: p["t0"] += sh; p["hold"] = HOLD.get(p["key"], 0.0); sh += p["hold"]
    total += sh
    f = SM + "/edges.json"
    if os.path.exists(f):
        EDG.update(json.load(open(f)))
        for p in plan: p["edges"] = EDG[p["key"]]
    return plan, total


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
    # yagmur: yuksek frekansli gurultu, son birimde sonuyor
    rn = np.random.RandomState(1).randn(n).astype(np.float32)
    hp = rn - np.convolve(rn, np.ones(24) / 24, "same")
    fade = np.ones(n, np.float32); a = T0["son"]["t0"]
    fade[tt > a] = np.clip(1 - (tt[tt > a] - a) / 2.0, 0, 1)
    sfx += hp * 0.22 * fade * (0.8 + 0.2 * np.sin(tt * 2.1))
    sfx += TB.noise_lp(n, 0.01, 5) * 0.18 * fade
    def whoosh(a, b, gain):
        i0, i1 = int(a * SR), min(n, int(b * SR)); m = i1 - i0
        if m <= 0: return
        env = np.sin(np.linspace(0, math.pi, m)) ** 2
        sfx[i0:i1] += TB.noise_lp(m, 0.05, 8) * env * gain
    def splash(a, gain):
        d = int(0.7 * SR); r = np.random.RandomState(6).randn(d).astype(np.float32) * np.exp(-np.arange(d) / SR * 5)
        tq = np.arange(d) / SR; low = np.sin(2 * np.pi * (110 - 60 * tq) * tq) * np.exp(-tq * 9)
        add((r * 0.8 + low * 1.2).astype(np.float32), a, gain)
    def pop(a, gain):
        d = int(0.3 * SR); tq = np.arange(d) / SR; f = 240 + 1200 * tq / 0.3
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tq * 12); add(x.astype(np.float32), a, gain)
    def ding(a, f, gain):
        d = int(0.5 * SR); tq = np.arange(d) / SR; x = (np.sin(2 * np.pi * f * tq) + 0.3 * np.sin(2 * np.pi * f * 2 * tq)) * np.exp(-tq * 7); add(x.astype(np.float32), a, gain)
    def thunder(a, gain):
        d = int(2.2 * SR); x = TB.noise_lp(d, 0.004, 3) * np.exp(-np.arange(d) / SR * 1.6); add(x, a, gain)
    thunder(T0["yagmur"]["t0"] + 0.3, 1.2)
    whoosh(T0["ruzgar"]["t0"], T0["ruzgar"]["t0"] + T0["ruzgar"]["dur"], 0.5)
    splash(T0["birik"]["t0"] + 0.62 * (T0["birik"]["dur"] + 0.2), 0.7)
    pop(T0["genis"]["t0"] + 0.3 * T0["genis"]["dur"], 0.5)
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
    plan, total = get_plan()
    if cmd == "plan":
        for p in plan: print(f'{p["i"]:2d} {p["key"]:9s} {p["t0"]:7.2f} {p["dur"]:5.2f}')
        print("toplam", round(total, 1), "sn", int(total * FPS), "kare"); return
    if cmd == "still":
        half = "half" in sys.argv[5:]
        E = make_engine(half)
        from PIL import Image
        if sys.argv[2] == "all":   # still all ORAN ONEK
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

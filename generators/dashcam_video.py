#!/usr/bin/env python3
"""16 km dunya, hortum dashcam videosu (1280x720, 24 fps). Komutlar:
  plan | still KARE out.png | part K N out.mp4 | audio out.wav"""
import sys, os, math, json, subprocess
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine_night import Engine, T, S, Rx, Ry, Rz
import world16 as WL
from world16 import World, BLK, SM
import dash2d as D

FPS = 24; W, H = 1280, 720; FOV = 58.0
S_EDGE = 8000.0; S_TZ = 10000.0; S_SIGHT = 11900.0; GAP0 = 650.0; V_TOR = 45.0; X_T = 12.0
S_INT = 7190.0            # sicrama arabasinin gectigi kavsak
LANE = 5.3
T_GO = 13.2


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0); return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ zaman cizelgesi
class TL:
    pass


def build_timeline():
    tl = TL()
    dt = 1.0 / FPS
    t = 0.0; s = SM - 11.25; v = 9.0
    rows = []; phase = "go"
    tl.t_sight = None; tl.t_lift = None; tl.t_edge = None; tl.t_tz = None; tl.t_c = None; tl.t_crash0 = None
    brake_t0 = None
    while True:
        if t < 2.5: v = 9.0 * (1 - t / 2.5) ** 1.0
        elif t < T_GO: v = 0.0
        else:
            if phase == "go":
                if s < 7800: vt = 33.0
                elif s < S_EDGE: vt = 36.0
                elif s < S_TZ: vt = 62.0
                else: vt = 66.0
                a = np.clip((vt - v) * 0.9, -9.0, 5.8 * (1 - v / 85.0))
                v += a * dt
                if s >= S_SIGHT: phase = "brake"; tl.t_sight = t; brake_t0 = t
            elif phase == "brake":
                u = t - brake_t0
                if u < 2.4: v = max(v - 9.5 * dt, 30.0)
                else: v = max(v - 2.5 * dt, 34.0)
        s += v * dt
        if tl.t_edge is None and s >= S_EDGE - 15: tl.t_edge = t
        if tl.t_tz is None and s >= S_TZ: tl.t_tz = t
        if tl.t_c is None and s >= S_INT - 14.0: tl.t_c = t
        if tl.t_crash0 is None and s >= 8330.0: tl.t_crash0 = t
        rows.append((t, s, v))
        if tl.t_sight is not None:
            sT = (rows[[r[0] for r in rows].index(tl.t_sight)][1] + GAP0) - V_TOR * (t - tl.t_sight)
            if sT - s < 48.0 and t > tl.t_sight + 2.0:
                tl.t_lift = t; break
        t += dt
        if t > 400: raise SystemExit("zaman cizelgesi kacti")
    tl.rows = np.array(rows)
    tl.s_sight_car = tl.rows[int(round(tl.t_sight * FPS)), 1]
    tl.Sx = tl.s_sight_car + GAP0
    tl.T_IMP = tl.t_lift + 11.8
    tl.t_end = tl.T_IMP + 6.4
    tl.N = int(tl.t_end * FPS) + 1
    # ucus sonrasi icin ground devam
    tl.i_lift = len(rows) - 1
    tl.s_lift = tl.rows[-1, 1]; tl.v_lift = tl.rows[-1, 2]
    # kapi slamlari ve motor
    tl.slams = [8.20, 8.95, 9.75, 10.40]
    tl.t_start_engine = 11.4
    tl.t_splash = tl.t_c + 0.62          # kamera onunden gecerken su tokadi
    tl.t_honk = tl.t_c + 0.55
    tl.t_wipe = tl.t_c + 1.05
    # lights on
    tl.t_lights = tl.t_edge + 0.4
    # yildirimlar
    fl = []
    rs = np.random.RandomState(21)
    fl += [(22.0, 0.25), (29.5, 0.3), (36.0, 0.4)]
    tt = tl.t_tz - 6.0
    while tt < tl.t_lift + 9.0:
        k = (tt - tl.t_tz) / max(1.0, tl.t_lift - tl.t_tz)
        fl.append((tt, float(np.clip(0.45 + 0.55 * k, 0.4, 1.0))))
        tt += rs.uniform(1.3, 3.3) * (1.0 - 0.5 * np.clip(k, 0, 1))
    tl.flashes = fl
    # crash araba
    tl.t_k = tl.t_crash0
    return tl


TLN = None


def tl_at(i):
    """kare i icin arac durumu: s,v (yer fazi)"""
    t = i / FPS
    n = len(TLN.rows)
    if i < n: return TLN.rows[i]
    r = TLN.rows[-1]
    return np.array([t, r[1] + r[2] * (t - r[0]), r[2]])


def flash_val(t):
    f = 0.0
    for (t0, a) in TLN.flashes:
        u = t - t0
        if u < 0 or u > 0.6: continue
        p = 0.0
        if u < 0.07: p = 1.0
        elif 0.12 < u < 0.26: p = 0.8 * (1 - (u - 0.12) / 0.14)
        elif 0.26 < u < 0.5: p = 0.25 * (1 - (u - 0.26) / 0.24)
        f = max(f, p * a)
    return f


def shake(t, f1=37.1, f2=53.3, f3=91.7):
    return np.sin(t * f1) * 0.5 + np.sin(t * f2 + 1.3) * 0.3 + np.sin(t * f3 + 2.1) * 0.2


def impulse(t, t0, amp, f=5.0, d=6.0):
    u = t - t0
    if u < 0: return 0.0
    return amp * math.exp(-u * d) * math.sin(2 * math.pi * f * u)


# ------------------------------------------------------------------ arac durumu (yer)
def ground_state(t):
    """(s, x, yaw, pitch, roll, v, ybump) arac-yerel poz"""
    i = min(int(round(t * FPS)), 10 ** 7)
    s, v = tl_at(i)[1], tl_at(i)[2]
    x = LANE; yaw = 0.0; pitch = 0.0; roll = 0.0; yb = 0.0
    # sicrama arabasindan kacis
    x += -1.1 * math.exp(-((t - (TLN.t_c + 0.8)) / 0.5) ** 2)
    yaw += -0.025 * math.exp(-((t - (TLN.t_c + 0.8)) / 0.45) ** 2)
    # durus sirasi on dalis
    if t < 2.6: pitch += -0.014 * math.sin(math.pi * min(1.0, t / 2.6)) * 0.0 - 0.012 * smooth(1.6, 2.5, t)
    if 2.4 < t < 3.4: pitch += 0.015 * math.exp(-(t - 2.5) * 5) * math.sin((t - 2.5) * 20)
    # kapi slamlari
    for k, ts in enumerate(TLN.slams):
        pitch += impulse(t, ts, 0.012, 6.0, 7.0); roll += impulse(t, ts, (0.016 if k % 2 == 0 else -0.016), 5.0, 6.0)
        yb += impulse(t, ts, 0.03, 7.0, 8.0)
    # motor calistirma
    eng = smooth(TLN.t_start_engine, TLN.t_start_engine + 0.6, t) * (1 - smooth(T_GO, T_GO + 3, t))
    pitch += 0.0025 * shake(t, 71.0, 47.0, 113.0) * eng; yaw += 0.0018 * shake(t, 59.0, 83.0, 31.0) * eng
    # hizin yol titremesi
    amp = 0.0012 + 0.0009 * min(1.0, v / 30.0)
    # hortum uğultusu
    rum = smooth(S_TZ - 100, S_TZ + 2200, s) * 0.012 + smooth(S_SIGHT - 250, S_SIGHT + 120, s) * 0.012
    amp += rum
    if TLN.t_sight is not None and t > TLN.t_sight:
        u = t - TLN.t_sight
        amp += 0.012 * smooth(0, 1.5, u)
        # frende dalis + kayma: arac onden kayiyor
        pitch += -0.075 * math.exp(-((u - 0.6) / 0.9) ** 2)
        yaw += -0.55 * smooth(0.4, 3.2, u) + 0.35 * smooth(3.2, 5.8, u)
        x += -3.0 * smooth(0.5, 5.0, u)
        roll += 0.07 * math.sin(u * 2.2)
    pitch += amp * shake(t, 41.0, 67.0, 97.0) * 1.0
    yaw += amp * shake(t, 33.0, 57.0, 101.0) * 0.8
    roll += amp * shake(t, 29.0, 61.0, 83.0) * 1.2
    yb += amp * 3.0 * shake(t, 47.0, 71.0, 107.0)
    return s, x, yaw, pitch, roll, v, yb


def car_matrix(s, x, yaw, pitch, roll, yb=0.0):
    return T(x, yb, -s) @ Ry(-yaw) @ Rz(roll) @ Rx(pitch)


def tornado_s(t):
    return TLN.Sx - V_TOR * (t - TLN.t_sight)


def cam_from_pose(pos, fwd, up):
    return pos, pos + fwd * 50.0, up


def normalize(v):
    return v / (np.linalg.norm(v) + 1e-9)


def rot_about(v, axis, ang):
    axis = normalize(axis); c, s_ = math.cos(ang), math.sin(ang)
    return v * c + np.cross(axis, v) * s_ + axis * np.dot(axis, v) * (1 - c)


# ------------------------------------------------------------------ ucus (hortum)
def flight_pose(t):
    """t >= t_lift: (pos, fwd, up, y, phase) ; hortum ekseni etrafinda."""
    tau = t - TLN.t_lift
    sl = TLN.s_lift
    g = ground_state(TLN.t_lift)
    # baslangic yer pozisyonu: arac ileri kayar
    pos_g = np.array([g[1], 1.28 + 0.0, -(sl + TLN.v_lift * tau * 0.9)])
    axis = np.array([X_T, 0.0, -tornado_s(t)])
    rel0 = np.array([g[1] - X_T, 0.0, -(sl) + tornado_s(TLN.t_lift)])
    r0 = max(35.0, math.hypot(rel0[0], rel0[2])); th0 = math.atan2(rel0[2], rel0[0])
    if tau < 6.2 or True:
        a1 = smooth(1.0, 6.5, tau)
        y = 1.3 + 40.0 * smooth(0, 1.4, tau) + 1650.0 * a1 ** 1.35
        Rf = np.interp(y, [0, 40, 150, 320, 560, 880, 1230, 1560, 1820, 1950], [105, 112, 125, 160, 215, 310, 520, 860, 1350, 2000])
        r = r0 + (Rf * 1.10 + 70.0 - r0) * smooth(0.0, 2.6, tau)
        th = th0 + 0.9 * tau + 0.11 * tau * tau
        orb = axis + np.array([r * math.cos(th), y, r * math.sin(th)])
        tang = np.array([-math.sin(th), 0.0, math.cos(th)])
        inward = -np.array([math.cos(th), 0.0, math.sin(th)])
        fwd_o = normalize(tang * 0.75 + inward * 0.55 + np.array([0, -0.10 * smooth(0.3, 2.5, tau) + 0.25 * smooth(3.5, 6.0, tau), 0]))
        up_o = np.array([0, 1.0, 0])
        roll = 0.3 * smooth(0, 1.2, tau) + 0.9 * tau * smooth(0.5, 2.0, tau) + 0.35 * math.sin(tau * 2.3)
        up_o = rot_about(up_o - fwd_o * np.dot(up_o, fwd_o), fwd_o, roll)
        w = smooth(0.0, 1.3, tau)
        pos_o = orb
        if tau < 6.8:
            pos = pos_g * (1 - w) + pos_o * w
            ga = ground_state(TLN.t_lift)
            fwd_g = np.array([math.sin(ga[2]), 0.1, -math.cos(ga[2])])
            fwd = normalize(fwd_g * (1 - w) + fwd_o * w); up = normalize(up_o * w + np.array([0, 1.0, 0]) * (1 - w))
            return pos, fwd, up, y, 0
    return None


def fall_pose(t):
    tau = t - TLN.t_lift
    t0 = 6.8; u = np.clip((tau - t0) / (11.8 - t0), 0.0, 1.0)
    st = flight_end_state()
    y = st["y"] * (1 - u ** 2.0) + 1.2 * 0 + 1.4
    # yatay: hortumdan uzaklasip tarlaya
    P_I = np.array([-34.0, 1.4, -(tornado_s(TLN.t_lift + 11.8) - 70.0)])
    pos_xz = st["pos"][[0, 2]] * (1 - smooth(0, 1, u ** 0.8)) + P_I[[0, 2]] * smooth(0, 1, u ** 0.8)
    pos = np.array([pos_xz[0], y, pos_xz[1]])
    # bakis: asagi, hiz yonu + saldiri acisi
    d = np.array([P_I[0] - pos[0], -1.0 * max(1.0, st["y"]) * 0 - (y - 1.4) * 0.0 - 0.9 - 0.9 * u, P_I[2] - pos[2]])
    fwd = normalize(np.array([d[0] * 0.25, -0.35 - 0.95 * smooth(0.0, 0.85, u), d[2] * 0.25 - 0.55]))
    roll = 2.0 + 5.0 * (1 - u) * 0.0 + 3.6 * u * (1 - u) + 9.0 * (tau - t0) * (1 - u) ** 0.5 * 0.35
    up = rot_about(np.array([0, 1.0, 0]) - fwd * fwd[1], fwd, roll)
    return pos, fwd, normalize(up), y


_fe = None


def flight_end_state():
    global _fe
    if _fe is None:
        p, f, u, y, _ = flight_pose(TLN.t_lift + 6.79)
        _fe = dict(pos=p, y=y, fwd=f, up=u)
    return _fe


def impact_pose(t):
    """carpma sonrasi: tarlada yan yatmis kamera"""
    tau = t - TLN.T_IMP
    P_I = np.array([-34.0, 1.4, -(tornado_s(TLN.T_IMP) - 70.0)])
    fwd = normalize(np.array([0.35, -0.12, -1.0])); up = normalize(rot_about(np.array([0, 1.0, 0]), fwd, 0.78))
    k = 0.02 * math.exp(-tau * 7.0) * math.sin(tau * 55.0)
    pos = P_I + np.array([0.0, 0.6 + k * 3.0, 0.0])
    fwd = normalize(fwd + np.array([k, k * 0.6, 0]))
    return pos, fwd, up


def camera_for(t):
    """(eye, tgt, up, mode, extras)"""
    if t < TLN.t_lift:
        s, x, yaw, pitch, roll, v, yb = ground_state(t)
        Mc = car_matrix(s, x, yaw, pitch, roll, yb)
        eye = (Mc @ np.array([0, 1.30, -0.35, 1.0]))[:3]
        fwd = (Mc[:3, :3] @ np.array([0, 0, -1.0]))
        up = (Mc[:3, :3] @ np.array([0, 1.0, 0]))
        return eye, eye + fwd * 50, up, "ground", dict(M=Mc, s=s, x=x, v=v)
    tau = t - TLN.t_lift
    if t < TLN.t_lift + 6.8:
        pos, fwd, up, y, _ = flight_pose(t)
        return pos, pos + fwd * 50, up, "fly", dict(y=y)
    if t < TLN.T_IMP:
        pos, fwd, up, y = fall_pose(t)
        return pos, pos + fwd * 50, up, "fall", dict(y=y)
    pos, fwd, up = impact_pose(t)
    return pos, pos + fwd * 50, up, "post", dict(y=pos[1])


# ------------------------------------------------------------------ olay nesneleri
def oncoming_cars():
    rs = np.random.RandomState(77)
    cars = []
    for k in range(70):
        s0 = rs.uniform(6600, 8600)
        cars.append(dict(s0=s0, x=rs.choice([-1.9, -5.3]), v=rs.uniform(9, 17) if s0 < 8000 else rs.uniform(24, 34), col=WL.CARCOL[rs.randint(8)], head=True))
    for k in range(14):
        s0 = rs.uniform(8200, 14500)
        cars.append(dict(s0=s0, x=rs.choice([-1.9, -5.3]), v=rs.uniform(26, 36), col=WL.CARCOL[rs.randint(8)], head=True))
    return cars


def crash_car_state(t):
    """(vis, M, extra): sol seritte arac, kayip direge carpar"""
    tk = TLN.t_k
    g_k = tl_at(int(round(tk * FPS)))
    sc0 = g_k[1] + 42.0
    vc = max(40.0, g_k[2] - 6.0)
    if t < tk - 6 or t > tk + 14: return None
    u = t - tk
    s = sc0 + vc * min(u, 1.55) + (vc * 0.3 * (u - 1.55) if u > 1.55 else 0.0) * 0
    if u < 0:
        return dict(s=sc0 + vc * u, x=1.9, yaw=0.0, roll=0.0, lights=True, hit=False, u=u)
    xc = 1.9 - 0.8 * u - 6.0 * u * u
    yaw = 3.2 * u * u * 1.1 + 0.9 * u
    imp = 1.45
    if u >= imp:
        xc = 1.9 - 0.8 * imp - 6.0 * imp * imp
        yaw = 3.2 * imp * imp * 1.1 + 0.9 * imp + 0.4 * (1 - math.exp(-(u - imp) * 3))
        s = sc0 + vc * imp
        return dict(s=s, x=max(xc, -11.6), yaw=yaw, roll=2.2 * smooth(imp, imp + 0.7, u), lights=(int(u * 6) % 2 == 0 or u < imp + 1.2), hit=True, u=u, uh=u - imp)
    return dict(s=sc0 + vc * u, x=xc, yaw=yaw, roll=0.0, lights=True, hit=False, u=u)


def splash_car_state(t):
    tc = TLN.t_c + 0.0
    xc = LANE - 26.0 * (t - tc)
    if abs(xc - LANE) > 60: return None
    g = tl_at(int(round(tc * FPS)))
    return dict(s=S_INT - 0.0 + 4.0, x=xc, yaw=math.pi / 2)   # kavsakta, sola gidiyor


def person_paths():
    door = (11.4, SM + 11.0)
    P = []
    P.append([(6.8, door, 11.4 - 11.4), ])
    return P


PEOPLE = [
    dict(t0=6.8, t1=8.05, wp=[(11.4, SM + 11.0), (7.0, SM - 0.9)], col="#c0392b", pants="#2c3e50"),
    dict(t0=7.25, t1=8.80, wp=[(11.4, SM + 11.0), (7.0, SM - 2.2)], col="#2e86c1", pants="#1b2631"),
    dict(t0=7.65, t1=9.60, wp=[(11.4, SM + 11.0), (6.2, SM + 4.8), (4.8, SM + 4.2), (3.0, SM - 1.6)], col="#27ae60", pants="#34495e"),
    dict(t0=8.10, t1=10.20, wp=[(11.4, SM + 11.0), (6.0, SM + 5.8), (5.0, SM + 4.8), (7.0, SM - 3.0)], col="#f4d03f", pants="#273746"),
]


def person_at(p, t):
    if t < p["t0"] or t > p["t1"]: return None
    u = (t - p["t0"]) / (p["t1"] - p["t0"])
    wp = p["wp"]; segs = len(wp) - 1
    lens = [math.hypot(wp[i + 1][0] - wp[i][0], wp[i + 1][1] - wp[i][1]) for i in range(segs)]
    tot = sum(lens); d = u * tot; acc = 0
    for i in range(segs):
        if d <= acc + lens[i] or i == segs - 1:
            w = (d - acc) / lens[i] if lens[i] > 0 else 1
            w = min(1.0, max(0.0, w))
            x = wp[i][0] + (wp[i + 1][0] - wp[i][0]) * w; s_ = wp[i][1] + (wp[i + 1][1] - wp[i][1]) * w
            dx = wp[i + 1][0] - wp[i][0]; dz = -(wp[i + 1][1] - wp[i][1])
            return x, s_, math.atan2(dx, dz)
        acc += lens[i]
    return None


# ------------------------------------------------------------------ debris / simsek
class Debris:
    def __init__(self, n=140, seed=9):
        r = np.random.RandomState(seed)
        self.n = n
        self.d0 = r.uniform(0, 420, n); self.ox = r.uniform(-45, 45, n); self.oy = r.uniform(0.4, 38, n)
        self.vx = r.uniform(-30, 30, n); self.vy = r.uniform(-4, 10, n); self.sp = r.uniform(-9, 9, (n, 3))
        self.sz = r.uniform(0.3, 2.2, (n, 3)); self.kind = r.randint(0, 3, n)
        self.col = [["#3a342c", "#5b5348", "#8a8478", "#c9c5b8", "#2a2d33"][k] for k in r.randint(0, 5, n)]
        self.per = r.uniform(1.5, 4.0, n)


def draw_debris(eng, DB, t, cam_pos, fwd_xz, speed, inten):
    n = int(DB.n * inten)
    side = np.array([-fwd_xz[1], fwd_xz[0]])
    for k in range(n):
        ph = (t / DB.per[k] + DB.d0[k] / 420.0) % 1.0
        d = ((DB.d0[k] - (speed + 22.0) * t) % 420.0) + 8.0
        lat = DB.ox[k] + DB.vx[k] * ph * 0.8
        hh = DB.oy[k] + DB.vy[k] * ph * 0.6
        px = cam_pos[0] + fwd_xz[0] * d + side[0] * lat
        pz = cam_pos[2] + fwd_xz[1] * d + side[1] * lat
        M = T(px, max(0.2, hh), pz) @ Rx(DB.sp[k, 0] * t) @ Ry(DB.sp[k, 1] * t) @ Rz(DB.sp[k, 2] * t)
        sz = DB.sz[k]
        shape = "box" if DB.kind[k] != 2 else "cyl"
        eng.draw(shape, M @ S(sz[0] * (3.0 if DB.kind[k] == 0 else 1.0), sz[1] * (0.18 if DB.kind[k] == 0 else 1.0), sz[2] * (1.4 if DB.kind[k] == 0 else 1.0)), DB.col[k], spec=0.2)


def draw_bolt(eng, seed, base, flash):
    r = np.random.RandomState(seed)
    pts = [np.array([base[0], 1900.0, base[2]])]
    for k in range(16):
        p = pts[-1] + np.array([r.randn() * 55.0, -1900.0 / 16, r.randn() * 20.0]); pts.append(p)
    pts[-1][1] = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        m = (a + b) / 2; dvec = b - a; L = np.linalg.norm(dvec)
        fwd = dvec / L
        # kutuyu a->b'ye hizala
        z = np.array([0, 0, 1.0]); ax = np.cross(z, fwd); an = np.linalg.norm(ax)
        R = np.eye(4)
        if an > 1e-6:
            ax /= an; ang = math.acos(np.clip(np.dot(z, fwd), -1, 1))
            c, s_ = math.cos(ang), math.sin(ang); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R[:3, :3] = np.eye(3) + s_ * K + (1 - c) * K @ K
        eng.draw("box", T(*m) @ R @ S(5.0, 5.0, L), "#dce8ff", emissive=1.0, fm=0.6, fk=1 / 1800.0)


# ------------------------------------------------------------------ sahne
class Scene:
    def __init__(self):
        global TLN
        self.eng = Engine(W, H, samples=2)
        self.world = World(self.eng)
        self.traffic = oncoming_cars()
        self.DB = Debris()
        self.men = None
        self.cars = None
        self.rain = D.Rain()
        # on cam
        n = TLN.N
        theta = np.zeros(n); rr = np.zeros(n)
        for i in range(n):
            t = i / FPS
            rest = 3.08; top = 0.62
            if t < TLN.t_wipe: th = rest
            else:
                per = 0.82; u = ((t - TLN.t_wipe) / per) % 1.0
                th = rest + (top - rest) * (0.5 - 0.5 * math.cos(2 * math.pi * u))
            theta[i] = th
            v = tl_at(i)[2] if i < len(TLN.rows) else 30.0
            rr[i] = 3.0 + 0.12 * v + (6.0 if t > TLN.t_lift else 0.0)
            if t >= TLN.T_IMP: rr[i] = 0
        self.theta = theta
        self.ws = D.Windshield(n, FPS, theta, rr, [(TLN.t_splash, 260)])
        # filmi baslangicta da bir miktar damlayla doldur
        self.blur_cache = None

    def ensure_men(self):
        if self.men is None:
            import models_ext as ME
            ME.fetch_models()
            self.men = ME.PeopleLib(self.eng)
        return self.men

    def ensure_cars(self):
        if self.cars is None:
            import models_ext as ME
            ME.fetch_models()
            self.cars = ME.CarLib(self.eng)
        return self.cars

    # --- isiklar
    def lights(self, cam_s, t, extra):
        pos = []; cols = []
        b0 = int((cam_s - 40) // BLK)
        L = []
        for b in range(b0, b0 + 6):
            self.world.block(b)
            for l in self.world.lamps.get(b, []):
                L.append(l)
        mk = [l for l in L if len(l) == 4 and l[3] == 'market' and abs(l[2] - cam_s) < 70]
        for l in mk:
            pos.append((l[0], l[1], -l[2], 38.0)); cols.append((1.7, 1.6, 1.35))
        lamps = [l for l in L if len(l) == 3 and cam_s - 15 < l[2] < cam_s + 140]
        lamps.sort(key=lambda l: l[2] - cam_s)
        for l in lamps:
            if len(pos) >= 7: break
            pos.append((l[0], l[1] - 0.3, -l[2], 36.0)); cols.append((2.4, 1.7, 0.95))
        for e in extra:
            if len(pos) < 8: pos.append(e[0]); cols.append(e[1])
        return pos[:8], cols[:8]

    def draw_scene(self, refl, t, cam, mode, ex, flashv, fwd_xz):
        eng = self.eng; wd = self.world; wd.t = t
        eye = cam[0]
        cam_s = -eye[2]
        wd.cam_s = cam_s; wd.people = self.ensure_men()
        eng.draw_mesh("dome", T(eye[0], eye[1], eye[2]), mat=10, cull=False, ccw=True, fm=1.0, fk=0.0)
        hi = abs(eye[1]) > 60
        if not refl:
            eng.draw("box", T(eye[0], -0.35, eye[2]) @ S(1500, 0.2, 1500), "#1c1e1a", mat=14, p1=0.0)
            eng.draw("box", T(0, -0.1, eye[2]) @ S(14.4, 0.2, 1500), "#34363a", mat=9, p1=1.0, spec=0.0)
        # bloklar
        rng_b = (int((cam_s - 160) // BLK), int((cam_s + 640) // BLK) + 1) if not hi else (int((cam_s - 500) // BLK), int((cam_s + 700) // BLK) + 1)
        for b in range(rng_b[0], rng_b[1]):
            wd.draw_objs(wd.block(b), 0, 0)
        # trafik
        CL = self.ensure_cars()
        for ci, c in enumerate(self.traffic):
            s_c = c["s0"] - c["v"] * t
            if abs(s_c - cam_s) > 380: continue
            M = T(c["x"], 0, -s_c) @ Ry(math.pi)
            mdl = ("ferrari", "CarConcept", "CesiumMilkTruck", "CarConcept", "ferrari")[ci % 5]
            lod = "hi" if abs(s_c - cam_s) < 70 else "lo"
            CL.draw(M, mdl, c["col"], head=True, tail=False, lod=lod)
        # dinamik olaylar
        sc = splash_car_state(t)
        if sc is not None and t < TLN.t_c + 2.6:
            M = T(sc["x"], 0, -sc["s"]) @ Ry(math.pi / 2)
            CL.draw(M, "CarConcept", "#e6e6e6", head=True, tail=True)
        cc = crash_car_state(t)
        if cc is not None:
            M = T(cc["x"], 0, -cc["s"]) @ Ry(-cc["yaw"]) @ Rz(cc["roll"])
            CL.draw(M, "ferrari", "#b7242a", head=cc["lights"], tail=True, brake=True)
            # direk
            ps = TLN.rows[min(len(TLN.rows) - 1, int(round(TLN.t_k * FPS)))][1] + 42.0
            vc = max(40.0, tl_at(int(round(TLN.t_k * FPS)))[2] - 6.0)
            s_imp = ps + vc * 1.45
            tilt = 0.0
            if cc.get("hit"): tilt = 0.5 * smooth(0, 0.8, cc["uh"])
            eng.draw("cyl", T(-12.0, 5.5, -s_imp) @ Rz(tilt) @ S(0.35, 11.0, 0.35), "#3a2f26")
        # insanlar
        if mode == "ground" and t < 11.0:
            PL = self.ensure_men()
            for k, p in enumerate(PEOPLE):
                st = person_at(p, t)
                if st is None: continue
                x, s_, yaw = st
                M = T(x, 0, -s_) @ Ry(yaw)
                PL.draw(k, M, t - p["t0"], anim="run", rate=1.4)
        # hortum
        sT = tornado_s(t)
        near = abs(sT - cam_s) < 900
        if sT - cam_s > 4600 and mode == 'ground': return_tornado = False
        else: return_tornado = True
        pf = 0.5 if not near else 1.0
        inside = (mode in ("fly", "fall"))
        Mt = T(X_T, 0, -sT)
        fm = 0.62
        if return_tornado:
            eng.draw_mesh("funnel", Mt, mat=11, p1=0.28 + 0.5 * flashv, cull=False, fm=fm, fk=1 / 1100.0)
            eng.draw_mesh("skirt", Mt, mat=11, p1=0.35, cull=False, fm=fm, fk=1 / 1100.0)
            eng.draw_mesh("wallcloud", Mt, mat=11, p1=0.22 + 0.4 * flashv, cull=False, fm=fm, fk=1 / 1500.0)
        # savrulan enkaz
        s_here = cam_s
        inten = float(smooth(S_TZ + 300, S_SIGHT + 200, s_here)) if mode == "ground" else 1.0
        if mode == "ground" and t > TLN.t_sight: inten = 1.0
        if inten > 0.02 and mode != "post":
            v = ex.get("v", 40.0)
            draw_debris(eng, self.DB, t, eye, fwd_xz, v, inten)
        # simsek hatti
        if flashv > 0.5:
            r = np.random.RandomState(int(t * 3))
            if r.rand() < 0.8:
                bx = eye[0] + r.uniform(-500, 500); bz = eye[2] - r.uniform(700, 1700)
                draw_bolt(eng, int(t * 3), (bx, 0, bz), flashv)
        # hood
        if mode == "ground" and not refl:
            M = ex["M"]
            eng.draw("rbox", M @ T(0, 0.77, -1.4) @ S(1.7, 0.16, 1.8), "#050607", spec=0.0)
    
    def render(self, i, post=True):
        eng = self.eng
        t = i / FPS
        TLN_ = TLN
        eye, tgt, up, mode, ex = camera_for(t)
        fwd = normalize(tgt - eye)
        fwd_xz = normalize(np.array([fwd[0], fwd[2]]) + 1e-6)
        cam = (eye, tgt, up)
        # ortam
        fl = flash_val(t)
        s_here = -eye[2]
        eng.U["tm"] = t; eng.U["flash"] = fl
        eng.U["expo"] = 2.0 + 0.6 * (1 if mode == "ground" and t < TLN.t_edge else 0)
        in_city = s_here < S_EDGE + 100
        tz = float(smooth(S_TZ, S_SIGHT, s_here)) if mode == "ground" else 1.0
        eng.U["glow"] = (0.22, 0.12, 0.06) if (in_city and mode == "ground") else (0.0, 0.0, 0.0)
        eng.U["skyHor"] = (0.05 + 0.04 * tz, 0.058 + 0.045 * tz, 0.075 + 0.05 * tz)
        eng.U["skyZen"] = (0.011, 0.013, 0.019)
        eng.U["fogc"] = (0.02 + 0.015 * tz, 0.024 + 0.017 * tz, 0.033 + 0.02 * tz)
        eng.U["fogk"] = 1 / 170.0 if in_city else 1 / 230.0
        eng.U["fogmax"] = 0.985
        y = ex.get("y", eye[1])
        if mode in ("fly", "fall"):
            eng.U["flash"] = max(fl, 0.20 + 0.06 * math.sin(t * 9.0))
        if mode == "post":
            eng.U["flash"] = max(fl, 0.12)
        if mode in ("fly", "fall"):
            cloud = float(smooth(1250, 1550, y))
            eng.U["fogc"] = (0.02 + 0.07 * cloud, 0.024 + 0.075 * cloud, 0.033 + 0.09 * cloud)
            eng.U["fogk"] = (1 / 230.0) * (1 - cloud) + (1 / 45.0) * cloud
            eng.U["skyHor"] = (0.07 + 0.07 * cloud,) * 3
        # farlar
        on = 1.0 if (mode == "ground" and t >= TLN.t_lights) else 0.0
        if mode in ("fly", "fall"): on = 1.0
        if on > 0 and mode == "ground" and t < TLN.t_lights + 0.25: on = 0.4 + 0.6 * ((i % 2))
        eng.U["hlOn"] = on
        if mode == "ground":
            Mc = ex["M"]
            hp = (Mc @ np.array([0, 0.75, -2.2, 1.0]))[:3]
            hd = (Mc[:3, :3] @ normalize(np.array([0, -0.045, -1.0])))
            eng.U["hlPos"] = tuple(hp); eng.U["hlDir"] = tuple(hd)
        else:
            eng.U["hlPos"] = tuple(eye); eng.U["hlDir"] = tuple(fwd)
        # nokta isiklar
        extra = []
        cc = crash_car_state(t)
        if cc is not None and cc.get("hit") and cc["uh"] < 1.0:
            extra.append(((-11.0, 3.0, -(cc["s"] + 0.0), 45.0), (5.0 * (1 - cc["uh"]), 3.5 * (1 - cc["uh"]), 1.8 * (1 - cc["uh"]))))
        for c in self.traffic:
            s_c = c["s0"] - c["v"] * t
            if 6 < (s_here - s_c) * -1 < 90 and len(extra) < 2:
                extra.append(((c["x"], 1.0, -s_c, 45.0), (1.7, 1.6, 1.35)))
        pos, cols = self.lights(s_here, t, extra)
        eng.set_lights(pos, cols)
        # gecis: yer fazi sirasinda arabanin on isiklari yolun yansimasi icin
        eng.begin_reflect(eye, tgt, FOV, up=up)
        self.draw_scene(True, t, cam, mode, ex, fl, fwd_xz)
        eng.begin(eye, tgt, FOV, up=up)
        self.draw_scene(False, t, cam, mode, ex, fl, fwd_xz)
        img = eng.end().copy()
        return img, dict(mode=mode, fl=fl, ex=ex, t=t, eye=eye)

    # --- 2B
    def finish(self, img, i, info):
        t = info["t"]; mode = info["mode"]
        if t >= TLN.T_IMP + 2.15:
            if t < TLN.T_IMP + 2.8:
                out = np.zeros_like(img); out[:] = (6, 6, 8)
                return out
            return D.nosignal(i)
        v = info["ex"].get("v", 40.0) if mode == "ground" else 40.0
        # yagmur cizgileri
        f_px = (H / 2) / math.tan(math.radians(FOV / 2))
        lay = self.rain.layer(t, v if mode == "ground" else 20.0, f_px, gain=0.3 if info["fl"] < 0.1 else 0.5)
        lay3 = cv2.cvtColor(lay, cv2.COLOR_GRAY2RGB)
        img = np.clip(img.astype(np.int16) + (lay3.astype(np.int16) * 0.5).astype(np.int16), 0, 255).astype(np.uint8)
        # hasar: cam kenarlari koyu
        img = self.ws.apply(img, i, self.theta[i]) if mode != "post" or t < TLN.T_IMP + 0.3 else img
        if mode == "ground" or mode in ("fly", "fall"):
            img = D.draw_wipers(img, self.theta[i])
        # torpido/ayna
        if mode in ("ground", "fly", "fall"):
            img = self.dash_frame(img)
        # flas
        flick = 1.0 + 0.5 * info["fl"]
        img = D.barrel(img, 0.11)
        img = D.dash_post(img, t, bloom=0.55, flick=flick, grain=6.0, seed=i)
        # carpma: beyaz parlama ve glitch
        if t >= TLN.T_IMP:
            u = t - TLN.T_IMP
            if u < 0.12: img = np.clip(img.astype(np.int16) + int(255 * (1 - u / 0.12)), 0, 255).astype(np.uint8)
            amt = float(np.clip(u / 2.0, 0, 1)) ** 0.7
            if (i % 5) in (3, 4) and u > 0.8:
                pass
            img = D.glitch(img, amt, i)
            if u > 1.0 and (i // 3) % 2 == 0 and u > 1.3:
                img = np.clip(img * 0.5, 0, 255).astype(np.uint8)
        return img

    def dash_frame(self, img):
        # alt: torpido silueti, ust ayna
        ov = img.copy()
        pts = np.array([[0, H], [0, int(H * 0.9)], [int(W * 0.2), int(H * 0.935)], [int(W * 0.5), int(H * 0.945)], [int(W * 0.8), int(H * 0.935)], [W, int(H * 0.9)], [W, H]], np.int32)
        cv2.fillPoly(ov, [pts], (5, 5, 7))
        img = cv2.addWeighted(ov, 0.92, img, 0.08, 0)
        # ust ayna (orta)
        cv2.rectangle(img, (int(W * 0.44), 0), (int(W * 0.56), int(H * 0.05)), (6, 6, 8), -1)
        return img


def init():
    global TLN
    TLN = build_timeline()


def cmd_plan():
    init()
    tl = TLN
    print("t_sight %.1f  t_lift %.1f  T_IMP %.1f  t_end %.1f  N %d" % (tl.t_sight, tl.t_lift, tl.T_IMP, tl.t_end, tl.N))
    print("t_edge %.1f t_tz %.1f t_c %.1f t_crash0 %.1f" % (tl.t_edge, tl.t_tz, tl.t_c, tl.t_crash0))
    for tt in (0, 2.5, 8, 13.2, 16, 20, 25, 30, 35, 40, 50, 60, 70, 80, tl.t_sight):
        i = int(tt * FPS)
        if i < len(tl.rows): print("  t=%.1f s=%.0f v=%.1f" % (tt, tl.rows[i][1], tl.rows[i][2]))


def cmd_still(i, out, half=False):
    init()
    sc = Scene()
    img, info = sc.render(i)
    img = sc.finish(img, i, info)
    from PIL import Image
    Image.fromarray(img).save(out)


def cmd_part(k, n, out):
    init()
    sc = Scene()
    N = TLN.N
    a = N * k // n; b = N * (k + 1) // n
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
    for i in range(a, b):
        img, info = sc.render(i)
        img = sc.finish(img, i, info)
        p.stdin.write(np.ascontiguousarray(img).tobytes())
        if (i - a) % 50 == 0: print("part", k, i, "/", b, flush=True)
    p.stdin.close(); p.wait()


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "plan": cmd_plan()
    elif c == "still": cmd_still(int(sys.argv[2]), sys.argv[3])
    elif c == "part": cmd_part(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])

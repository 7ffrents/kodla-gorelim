"""Motoru sifirdan nasil icat edersin (dikey 1080x1920, 24 fps) - Thunderbolt tasarimi, kesit motor modelleri motor3d.py.
  python motor_video.py plan | sheet OUT.png [birim...] | part K N OUT.mp4 | audio OUT.wav      sesler: /tmp/mt/uNN_<anahtar>.wav"""
import sys, os, math, subprocess, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thunderbolt_video as TB
from thunderbolt_video import (T, Sc, Rx, Ry, Rz, sm, cl, lerp, v3, orb, cam, pose, draw_man, ARMS_UP, ARMS_FWD, SHRUG, CHIN, SCRATCH, HOUSES, WALLS, ROOFS, hpose,
                               house, g, SKY_DAY, W, H, FPS, GAP)
from engine3d import Engine
import motor3d as M3
from motor3d import Kit, Z4, PH4, VX, VY, DECK, hill
from motor_units import UNITS

MT = os.environ.get("MT_DIR", "/tmp/mt/final")
HP, HY = (-1.2, 0, -1.5), .62
I4 = np.eye(4); PI = math.pi
SKY = "#9cc9ee"
K = None
EM = T(0, 1.48, 0) @ Sc(0.5)                 # tek silindir motorun tezgah ustundeki yeri
CAP = {k: c for k, _, c in UNITS}; DUR = {}; EDG = {}
HOLD = dict(yokus=.5, guc=.3, piston=.1, ucus=.7, yarim=.35, duman=.4, buji=.5, dort=.4, yumurta=.6, su=.6, titre=.7, dortlu=.9, cik=1.3, son=.7)   # sozden sonra goruntu/ses devam etsin


def at(key, word, nth=0):
    """'word' ile baslayan kelimenin soylendigi an (sn)."""
    ws = CAP[key].split(); w = np.array([len(q) + 2.0 for q in ws]); e = np.concatenate([[0], np.cumsum(w / w.sum())]) * DUR.get(key, 3.0)
    ix = [i for i, q in enumerate(ws) if q.lower().startswith(word.lower())]
    return float(EDG[key][ix[nth]] if key in EDG else e[ix[nth]])


def pw(t, *kv):
    """parcali dogrusal: (t0,v0),(t1,v1)..."""
    return float(np.interp(t, [a for a, _ in kv], [b for _, b in kv]))


def mixc(a, b, t):
    a, b = (np.array([int(q[i:i + 2], 16) for i in (1, 3, 5)], float) for q in (a, b)); c = a + (b - a) * cl(t)
    return "#%02x%02x%02x" % tuple(int(q) for q in c)


# ------------------------------------------------------------------ dunya
def tree_at(x, y, z, h, i): K.draw(f"tree{i % 3}", T(x, y, z) @ Ry(i * 1.3) @ Sc(h / 2.7))
def sky(E, t):
    for i, (x, y, z, s) in enumerate([(-26, 21, -46, 3.6), (8, 27, -56, 4.6), (36, 20, -44, 3.4), (-52, 26, -20, 4.4), (58, 27, -14, 4.8), (-30, 24, 44, 4.2), (24, 25, 50, 4.0)]):
        K.draw("cloud", T(x + t * .35, y, z) @ Ry(i) @ Sc(s, s * .75, s), emissive=.35, cast=False)
def vill(E, t=0.0, skip=()):
    TB.ground(E); sky(E, t)
    for i, (x, z, h) in enumerate(TB.TREES):
        if i not in skip: tree_at(x, 0, z, h * 1.05, i)
    for i in range(len(HOUSES)): house(E, hpose(i), WALLS[i], ROOFS[i])
HT = [(20, -7, 4.4), (27, -5.5, 3.9), (33, -8, 4.6), (39, -5.2, 4.0), (45, -7.5, 4.8), (52, -6, 4.2), (30, -15, 5), (42, -16, 5), (24, 6.5, 3.8), (37, 14, 4.6), (48, 12, 4.4), (22, -18, 5), (56, -14, 5)]
def hillw(E, t=0.0, front=True):
    E.draw("cyl", T(0, -0.15, 0) @ Sc(160, 0.3, 160), "#6f9a4a", mat=7, spec=0.05); K.draw("hill", I4); K.draw("road", I4)
    for i, (x, z, h) in enumerate(HT):
        if z < 0 or front: tree_at(x, float(hill(x, z)) - .05, z, h, i)
    for x in np.arange(19, 50, 2.4):
        a = math.atan2(float(hill(x + 2.4, -2.3) - hill(x, -2.3)), 2.4); K.draw("fence", T(x, float(hill(x, -2.3)), -2.3) @ Rz(a))
    for i in (0, 1, 3, 5): house(E, T(*[(4, 0, -13), (12, 0, -17), (0, 0, 0), (-3, 0, -5), (0, 0, 0), (6, 0, -25)][i]) @ Ry([.5, .1, 0, 1.0, 0, .2][i]), WALLS[i], ROOFS[i])
    sky(E, t)
    for i, (x, y, z, s) in enumerate([(30, 25, -48, 4.0), (52, 31, -52, 4.8), (12, 24, -50, 3.6), (75, 33, -40, 4.6)]): K.draw("cloud", T(x + t * .3, y, z) @ Ry(i + 3) @ Sc(s, s * .7, s), emissive=.35, cast=False)


# ------------------------------------------------------------------ parcaciklar
def fire(Mx, t, k=1.0, h=1.0, n=22, r=.30, seed=0):
    rs = np.random.RandomState(seed)
    K.soft("sphere", Mx @ T(0, .16 * k, 0) @ Sc(r * 3.6 * k), "#ff9a2a", .22)
    for i in range(n):
        sp, ph, a, rr = rs.uniform(.9, 1.7), rs.uniform(), rs.uniform(0, 6.28), rs.uniform(0, 1) ** .5
        u = (t * sp + ph) % 1.0; x = rr * r * (1 - .75 * u) * math.cos(a) + .05 * math.sin(t * 9 + i); z = rr * r * (1 - .75 * u) * math.sin(a); s = (.34 * (1 - u) ** .8 + .03) * k
        c = "#fff2b0" if u < .16 else mixc("#ffc531", "#ff3a08", (u - .16) / .6)
        K.soft("sphere", Mx @ T(x * k, u * h * k, z * k) @ Sc(s, s * 1.75, s), c, .82 * (1 - u) + .08)


def smoke(Mx, t, n=8, h=2.0, s0=.15, s1=.7, col="#6b6a68", al=.5, sp=.5, drift=.3, seed=0):
    for i in range(n):
        u = (t * sp + i / n) % 1.0; a = i * 2.4 + seed
        K.soft("sphere", Mx @ T(drift * u + .10 * math.sin(a) * (1 + u), u * h, .10 * math.cos(a) * (1 + u)) @ Sc(lerp(s0, s1, u)), col, al * (1 - u) ** 1.2 * min(1, u * 8), .25)


def boom(Mx, d, k=1.0):
    """d: patlamadan beri sn."""
    if not 0 <= d < .45: return
    u = d / .45
    K.soft("sphere", Mx @ Sc((.5 + 2.6 * u) * k), "#fff3c0", .85 * (1 - u) ** 1.5); K.soft("sphere", Mx @ Sc((.8 + 4.2 * u) * k), "#ff9a2a", .45 * (1 - u) ** 1.5)


def arrow(pos, d, s=1.0, col="#20dcc8", al=1.0):
    from paratoner_video import rot_y_to
    K.draw("arrow", T(*pos) @ rot_y_to(d) @ Sc(s), color=col, emissive=.35, alpha=al, cast=False)


# ------------------------------------------------------------------ silindir ici gaz
_rs = np.random.RandomState(7); PTS = np.stack([_rs.uniform(-1, 1, 60), _rs.uniform(0, 1, 60), _rs.uniform(-1, 1, 60)], 1); PTS = PTS[np.hypot(PTS[:, 0], PTS[:, 2]) < .85][:26]
def gas(Mx, cyc, top=DECK + .05, n=26, mode=None):
    """cyc 0-720: emme, sikistirma, is, egzoz. mode='duman': hep duman."""
    c = cyc % 720; y = Kit.py(math.radians(c)) + .40; h = max(.04, top - y); k = c / 180.0
    if mode == "duman": col, al, em, pc, ps = "#56524e", .72, .15, "#8a8580", .20
    elif k < 1: col, al, em, pc, ps = "#6fd0ff", .20, .5, "#38b6ff", .055
    elif k < 2: col, al, em, pc, ps = mixc("#6fd0ff", "#9a6bff", k - 1), .20 + .35 * (k - 1), .6, "#3f8cff", .055
    elif k < 3:
        q = k - 2; col, al, em, pc, ps = mixc("#ffe27a", "#e0561a", min(1, q * 1.5)), .88 - .45 * q, 1.0, mixc("#fff6cf", "#ff7a1a", q * 1.4), .20
    else: col, al, em, pc, ps = "#6b6560", .45, .15, "#8d8781", .13
    K.soft("cyl", Mx @ T(0, y + h / 2, 0) @ Sc(1.26, h, 1.26), col, al, em)
    for i, (x, v, z) in enumerate(PTS[:n]):
        K.soft("sphere", Mx @ T(x * .55, y + .04 + (h - .08) * ((v + .04 * math.sin(cyc * .05 + i)) % 1.0), z * .30 + .12) @ Sc(ps), pc, .9 if ps < .1 else .55, em if em > .5 else .8 if ps < .1 else .3)


def port_flow(Mx, cyc, t, force=None):
    c = cyc % 720
    if (c < 185 if force is None else force == "in"):
        P = np.vstack([[(-2.3, DECK + 1.25, 0), (-1.95, DECK + .98, 0)], M3.bez((-1.75, DECK + .75, 0), (-1.55, DECK + .46, 0), (-1.35, DECK + .44, 0), (-.9, DECK + .42, 0)), M3.port(-1)[::-1][3:]])
        for i in range(20):
            u = (t * .9 + i / 20) % 1.0; q = _along(P, u); f = i % 4 == 0
            K.soft("sphere", Mx @ T(q[0], q[1] + .05 * math.sin(i * 2.1), .07 * math.cos(i * 1.7)) @ Sc(.10 if f else .075), "#ffa51f" if f else "#38b6ff", .95, .85)
    if (c > 535 if force is None else force == "out"):
        P = np.vstack([M3.port(1), M3.bez((1.12, DECK + .42, 0), (1.35, DECK + .44, 0), (1.62, DECK + .42, 0), (1.62, DECK + .95, 0)), [(1.62, DECK + 2.3, 0)]])
        for i in range(16):
            u = (t * .9 + i / 16) % 1.0; q = _along(P, u); K.soft("sphere", Mx @ T(q[0], q[1], .05 * math.cos(i * 1.7)) @ Sc(.17), "#77716c", .75, .3)
def _along(P, u):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return [np.interp(u * d[-1], d, P[:, j]) for j in range(3)]


# ------------------------------------------------------------------ montajlar
def single(Mx, cyc, head=True, cap0=False, fly=1.0, plug=True, hot=0.0, jacket=0.0, frame=True, moving=True, gasm=True, t=0.0, barrel=True, flow=True):
    th = math.radians(cyc)
    if frame:
        for k in ("frame", "base", "posts", "basebolts"): K.draw(k, Mx)
    hc, he = (mixc("#8f99a3", "#ff4a1a", hot), .62 * hot) if hot > 0 else (None, 0.0)
    if barrel: K.draw("barrel", Mx, color=hc, emissive=he, only=0); K.draw("bolts", Mx)
    if cap0: K.draw("cap0", Mx)
    if head:
        K.draw("head", Mx, color=hc, emissive=he, only=0); K.draw("intake", Mx); K.draw("exhaust", Mx); K.valves(Mx, cyc % 720)
        if flow: port_flow(Mx, cyc, t)
    if plug: K.draw("plug_metal", Mx @ T(0, DECK - .07, 0)); K.draw("plug_cer", Mx @ T(0, DECK - .07, 0))
    if fly > 0: K.draw("fly", Mx @ T(0, 0, -1.25) @ Rz(-th)); K.draw("flymark", Mx @ T(0, 0, -1.25) @ Rz(-th))
    if moving: K.moving(Mx, th)
    if jacket > 0:
        for k in ("jacket", "hoses", "radfins", "radtank"): K.draw(k, Mx)
        q = sm(jacket); K.draw("water", Mx @ T(0, 1.13, 0) @ Sc(1, max(.02, q), 1) @ T(0, -1.13, 0), alpha=.55, emissive=.25)
    if gasm: gas(Mx, cyc)
    if head and plug:
        d = ((cyc - 352) % 720) / 720
        if d < .035: spark(Mx, cyc)


def spark(Mx, s=0):
    r = np.random.RandomState(int(s * 7) % 9999); c = Mx @ T(0, DECK - .07, 0)
    K.soft("sphere", c @ Sc(.55), "#9fd4ff", .5); K.soft("sphere", c @ Sc(.22), "#ffffff", 1.0)
    for i in range(7): a = r.uniform(0, 6.28); K.soft("box", c @ Rz(a) @ T(.16, 0, .05) @ Sc(r.uniform(.2, .4), .022, .022), "#e8f6ff", 1.0)


def inline4(Mx, cyc, pist=(1, 1, 1, 1), head=1.0, gasm=True):
    th = math.radians(cyc)
    K.draw("blk4", Mx); K.draw("case4", Mx); K.draw("crank4", Mx @ Rz(-th)); K.draw("fly", Mx @ T(0, 0, -3.6) @ Rz(-th)); K.draw("flymark", Mx @ T(0, 0, -3.6) @ Rz(-th)); K.draw("pulley", Mx @ T(0, 0, 3.6) @ Rz(-th))
    K.draw("oil4", Mx, alpha=.75, emissive=.2)
    for i, (z, ph) in enumerate(zip(Z4, PH4)):
        c = cyc + ph; B = Mx @ T(0, 0, z); p = pist[i]
        if p > 0:
            D = B @ T(0, 3.4 * (1 - sm(p)), 0); K.slider(D, math.radians(c))
        if head > 0:
            U = T(0, 3.2 * (1 - sm(head)), 0) ; K.valves(U @ B if False else B @ U, c % 720, zdir=True)
            for k in ("plug_metal", "plug_cer"): K.draw(k, B @ U @ T(0, DECK - .07, 0))
            if gasm and head >= 1:
                gas(B, c, n=9)
                if ((c - 352) % 720) < 26: spark(B, c)
    if head > 0:
        U = T(0, 3.2 * (1 - sm(head)), 0); K.draw("head4", Mx @ U); K.draw("shaft", Mx @ U @ T(0, VY + .16, 0) @ Sc(1, 1, 6.4))
    K.draw("water4", Mx, alpha=.5, emissive=.25)


PUMP = [(-1.36 + i * .68, 1.075 + q * .48, s * .37) for q in (0, 1) for i in range(3) for s in (-1, 1)] + [(-1.02, 1.95, 0), (-.34, 1.95, 0)]
ENGY = 1.13
def cart(C, roll=0.0, engine=None, cyc=0.0, pump=None, t=0.0, lift=0.0):
    """C: araba matrisi (ileri +x). roll: teker donusu. engine: None|'tek'|'dort'."""
    K.draw("cart", C)
    for x in (-1.2, 1.25):
        K.draw("axle", C @ T(x, .55, 0))
        for s in (-1, 1): K.draw("wheel", C @ T(x, .55, s * .98) @ Rz(-roll + x))
    for i, (x, y, z) in enumerate(PUMP):
        dy = pump(i) if pump else 0.0
        if dy is None: continue
        K.draw("pumpkin", C @ T(x, y + dy, z) @ Ry(i * 1.9) @ Rx(dy * 1.5) @ Sc(.62))
    if engine == "dort":
        B = C @ T(1.17, 1.105 + lift, 0) @ Sc(.24); th = math.radians(cyc)
        for k in ("blkfull", "headfull", "cover", "headers", "carb"): K.draw(k, B)
        K.draw("fly", B @ T(0, 0, -3.6) @ Rz(-th)); K.draw("pulley", B @ T(0, 0, 3.6) @ Rz(-th)); K.draw("fan", B @ T(0, 1.75, 3.45) @ Rz(-th * 1.3))
        if lift <= 0: smoke(B @ T(2.2, -1.0, -3.9), t, 7, 2.6, .5, 2.4, "#cfcac4", .5, 1.6, -5.0)
    if engine == "tek": single(C @ T(.87, .83 + 1.4 * .24, 0) @ Sc(.24), cyc, jacket=1.0, t=t)


def on_hill(x, z=0.0, up=0.0):
    a = math.atan2(float(hill(x + 1.2) - hill(x - 1.2)), 2.4); return T(x, (float(hill(x + 1.2)) + float(hill(x - 1.2))) / 2 + .03 + up, z) @ Rz(a)


# ------------------------------------------------------------------ krank acilari (goruntu + ses ayni kaynaktan)
def run(t, t0, c0, rate): return c0 + max(0.0, t - t0) * rate
def c_yarim(t): a = at("yarim", "inince"); u = cl((t - a) / .75); return 360 + 180 * (1 - (1 - u) ** 2.2) - (14 * math.sin((t - a - .75) * 9) * math.exp(-(t - a - .75) * 2.5) if u >= 1 else 0)
def c_volan(t): a = at("volan", "O", 1); d = max(0, t - a); return 180 + (330 * d if d > .8 else 330 * d * d / 1.6 + 330 * d * .5 * (d / .8))
def c_supap(t): a, b, e = at("supap", "Birinden"), at("supap", "ötekinden"), DUR["supap"] + GAP; return pw(t, (0, 700), (a - .15, 720), (b - .5, 900), (b, 1262), (e, 1435))
def c_buji(t): a = at("buji", "kıvılcım"); return pw(t, (0, 250), (.6, 300), (a - .7, 318), (a, 352), (a + .22, 366), (a + .75, 530), (a + 1.6, 720))
def c_dort(t): a, b, c, d, e = at("dort", "emiyor"), at("dort", "sıkış"), at("dort", "patl"), at("dort", "dışarı"), DUR["dort"] + GAP; return pw(t, (0, -30), (a, 5), (b, 185), (c, 356), (d, 540), (e, 725))
def c_yumurta(t): return 100 + 1150 * t
def c_su(t): return 100 + 900 * t
def c_titre(t): return 200 + 900 * t
def c_dortlu(t): a = at("dortlu", "Sırayla") - .5; return run(t, a, 0, 520)
def c_cik(t): return 900 * t
def c_son(t): return 900 * t
CYC = {"yarim": c_yarim, "volan": c_volan, "supap": c_supap, "buji": c_buji, "dort": c_dort, "yumurta": c_yumurta, "su": c_su, "titre": c_titre, "dortlu": c_dortlu, "cik": c_cik, "son": c_son}
N4 = {"dortlu", "cik", "son"}


# ------------------------------------------------------------------ sahneler
def roll_x(t):
    a = at("yokus", "çıkamadı"); return 32.5 + 1.6 * (1 - math.exp(-t * 1.6)) if t < a else 32.5 + 1.6 * (1 - math.exp(-a * 1.6)) - 3.6 * (t - a) ** 2


def U_yokus(S):
    t = S.tl; x = roll_x(t); y = float(hill(x)); a = at("yokus", "çıkamadı")
    cam(S, (x - lerp(2.4, 3.4, S.u), y + lerp(2.0, 2.8, S.u), 9.6), (x + lerp(.9, .2, S.u), y + 1.2, 0), 58, SKY, ctr=(x, y, 0), ext=9)
    hx = roll_x(min(t, a)) + 2.75 - max(0, t - a - .25) * 3.2; hy = float(hill(hx, .3))
    if S.pose:
        if t < a: pose(g.hero, L=ARMS_FWD[0], R=ARMS_FWD[1])
        else: g.hero.walk(t * 13); g.hero.pose_arms(left=ARMS_UP[0], right=ARMS_FWD[1]); g.hero.push()
        return
    hillw(S.E, t, front=False)
    fall = {13: 0.10, 12: .35, 11: .6}
    cart(on_hill(x), roll=(x - 30) / .55, t=t, pump=lambda i: None if i in fall and t > a + fall[i] else .05 * abs(math.sin(t * 22 + i)) * (t > a))
    for i, d in fall.items():
        q = t - a - d
        if q > 0:
            px = roll_x(a + d) + 1.2 - q * 2.2 + i * .25 - 1.2; pz = .9 + .5 * q + (i - 12) * .55; K.draw("pumpkin", T(px, float(hill(px, pz)) + .22 + 1.0 * abs(math.cos(q * 5.5)) * math.exp(-q * 1.2), pz) @ Rz(q * 6) @ Rx(q * 2) @ Sc(.62))
    draw_man(g.hero, (hx, hy + .03, .3), -PI / 2 if t < a + .1 else -PI / 2, expr=-.2 if t < a else -.95)
    if t > a:
        for s in (-1, 1): smoke(on_hill(x) @ T(1.3, .05, s * .98), t, 5, .7, .15, .6, "#c9ad84", .5, 1.8, 1.0)


def U_guc(S):
    t = S.tl; x0 = 20.8
    cam(S, orb((x0 + .3, .8, 0), 7.2 - .8 * S.u, 1.7, -.55, -.1, S.u), (x0 + .6, 1.35, 0), 58, SKY, ctr=(x0, 1, 0), ext=8)
    if S.pose: pose(g.hero, look=(-.3, .15), L=None, R=CHIN[1]); return
    hillw(S.E, t, front=False); C = on_hill(x0); cart(C, t=t, pump=lambda i: None if i > 4 else 0)
    for i, (px, pz) in enumerate([(22.9, 1.7), (18.9, 2.2), (23.8, .3)]): K.draw("pumpkin", T(px, float(hill(px, pz)) + .21, pz) @ Ry(i * 2) @ Rz(.5) @ Sc(.62))
    draw_man(g.hero, (x0 + .5, 0, 2.15), .15, expr=.0)
    u = (t * 1.3) % 1.0; p = C @ np.array([-3.6 + .7 * sm(u), 1.0, 0, 1]); arrow(p[:3], (1, 0, 0), 1.25)


def bench(E, t): vill(E, t); K.draw("bench", I4)


def U_benzin(S):
    t = S.tl; a = at("benzin", "Ama")
    cam(S, orb((0, 0, 0), lerp(3.9, 3.3, S.u), lerp(1.9, 2.5, S.u), -.45, .35, S.u), (0, 1.35, 0), 56, SKY, ctr=(0, 1.2, 0), ext=5)
    if S.pose: pose(g.hero, look=(0, 0), L=ARMS_UP[0] if t > a else None, R=ARMS_UP[1] if t > a else None); return
    bench(S.E, t); B = T(0, .80, .1); K.draw("bowl", B); S.E.draw("cyl", B @ T(0, .12, 0) @ Sc(.62, .02, .62), "#e8a21c", spec=.9, cast=False)
    K.draw("can", T(1.25, .80, -.35) @ Ry(-.5))
    big = sm((t - .15) * 3); fire(B @ T(0, .16, 0), t, .9 + .5 * big, .9 + .5 * big, r=.30)
    draw_man(g.hero, HP, HY, expr=-.6 if t > a else .6, lift=.05 * abs(math.sin(t * 9)) * (t > a))
    if t > a:
        for k in range(9):
            an = k * PI / 8 - .0; q = ((t - a) * 1.5 + k * .13) % 1.0; d = np.array([math.cos(an), .25 + .9 * math.sin(an), .35 * math.sin(k * 2.0)]); d /= np.linalg.norm(d)
            arrow(np.array([0, 1.1, .1]) + d * (.45 + .75 * q), d, .55, "#ff7a1a", 1.0 if q < .75 else max(.05, (1 - q) * 4))


CM = lambda y=2.28: T(0, y, 0) @ Rz(PI) @ Sc(.5)       # ters silindir: agzi yukarida
def U_silindir(S):
    t = S.tl; p = sm((t - .4) / 1.5)
    cam(S, orb((0, 0, 0), lerp(4.4, 3.6, S.u), lerp(2.0, 2.6, S.u), .5, -.25, S.u), (0, lerp(1.9, 1.5, p), 0), 54, SKY, ctr=(0, 1.2, 0), ext=5)
    if S.pose: pose(g.hero, look=(0, .1), L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    bench(S.E, t); Mx = CM(2.28 + 2.4 * (1 - p)); K.draw("barrel", Mx); K.draw("cap0", Mx)
    fire(T(0, 1.0, 0), t, .9, lerp(.9, 1.35, p), r=.22); draw_man(g.hero, HP, HY, expr=.4)


def U_piston(S):
    t = S.tl; p = sm((t - .25) / 1.5); y = lerp(3.4, 1.62, p)
    cam(S, orb((0, 0, 0), lerp(3.8, 3.2, S.u), lerp(3.0, 2.3, S.u), -.35, .3, S.u), (0, lerp(2.2, 1.55, p), 0), 54, SKY, ctr=(0, 1.2, 0), ext=5)
    if S.pose: pose(g.hero, look=(0, .1), L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    bench(S.E, t); K.draw("barrel", CM()); K.draw("cap0", CM()); K.piston(T(0, y, 0) @ Rz(PI) @ Sc(.5), pin=False); fire(T(0, .98, 0), t, .75, .55, n=16, r=.22)
    draw_man(g.hero, HP, HY, expr=.7)


def U_ucus(S):
    t = S.tl; a = at("ucus", "Ama"); f = .35
    if t < a + .1:
        d = max(0, t - f); y = 1.62 + 1.2 * d + 5.2 * d * d; yy = y + .25 * 0
        cam(S, orb((0, 0, 0), 4.0 + .3 * d, 1.5 + .72 * (y - 1.62), .35, -.1, cl(t / a)), (0, lerp(1.7, y, sm(d * 1.3)), 0), 58, SKY, ctr=(0, min(y, 5), 0), ext=6)
        S.flash = .5 * max(0, 1 - d / .25) if t > f else 0
        if S.pose: pose(g.hero, look=(0, .5), L=ARMS_UP[0], R=ARMS_UP[1]); return
        bench(S.E, t); K.draw("barrel", CM()); K.draw("cap0", CM()); K.piston(T(0, y, 0) @ Rz(PI) @ Rx(d * .6) @ Sc(.5), pin=False)
        for i in range(14): K.draw("cloud", T((-1) ** i * (2.6 + (i * 7 % 5) * .5), 6 + i * 2.1, -4.5 - i % 3) @ Ry(i) @ Sc(.75), emissive=.35, cast=False)
        if t < f: fire(T(0, .98, 0), t, .75, .6, n=16, r=.22)
        else: boom(T(0, 1.3, 0), t - f, .8); fire(T(0, 1.0, 0), t, 1.1, 1.8, r=.22); smoke(T(0, 1.7, 0), t, 10, max(.5, y - 2.0), .35, 1.0, "#d8d2ca", .65, .9, .2); fire(T(0, y - .15, 0) @ Rz(PI), t, .8, 1.1, n=16, r=.2)
        draw_man(g.hero, HP, HY, expr=.9, lift=.2 * abs(math.sin(t * 8)) * (t > f))
    else:
        u = (t - a - .1) / max(.1, S.d - a - .1)
        cam(S, (lerp(-1.2, 1.2, u), 60.4, 6.2), (0, 60.0, 0), 55, "#04060f", ctr=(0, 60, 0), ext=5)
        if S.pose: return
        E = S.E; r = np.random.RandomState(2)
        for i in range(130):
            q = np.array([r.uniform(-60, 60), r.uniform(0, 125), -r.uniform(55, 75)]); E.draw("sphere", T(*q) @ Sc(r.uniform(.12, .42) * (.8 + .3 * math.sin(t * 5 + i))), "#ffffff", emissive=1.0, cast=False)
        E.draw("sphere", T(-6, 38, -34) @ Ry(t * .12) @ Rz(.4) @ Sc(40), "#ffffff", mat=26, cast=False, spec=.4); K.soft("sphere", T(-6, 38, -34) @ Sc(42), "#5aa8ff", .16, .8)
        E.draw("sphere", T(11, 71, -30) @ Sc(5.5), "#cfccc4", cast=False, spec=0)
        K.piston(T(lerp(-1.5, .9, u), lerp(58.3, 61.2, u), lerp(1.2, -.5, u)) @ Ry(t * 1.1) @ Rz(PI + .5 + t * 1.6) @ Sc(1.15), pin=False)


def U_krank(S):
    t = S.tl; a = at("krank", "pistonu"); p = sm((t - .2) / max(.5, a - .3)); q = sm((t - a) / 1.4)
    cam(S, orb((0, 0, 0), lerp(4.9, 4.0, S.u), lerp(2.2, 2.5, S.u), -.55, .30, S.u), (0, lerp(1.7, 1.95, p), 0), 54, SKY, ctr=(0, 1.6, 0), ext=5)
    if S.pose: pose(g.hero, look=(0, .1), L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    bench(S.E, t); Mx = T(0, lerp(1.33, 2.43, p) + .5 * math.sin(p * PI), 0) @ Rz(PI * (1 - p)) @ Sc(.5) @ T(0, -1.9, 0)
    K.draw("barrel", Mx); K.draw("cap0", Mx); fz = sm((t - .5) / max(.4, a - .7))
    Fm = EM @ T(0, 0, -5.0 * (1 - fz))
    for k in ("frame", "base", "posts", "basebolts"): K.draw(k, Fm)
    if q > 0: K.moving(EM @ T(0, 0, 3.6 * (1 - q)), .5)
    draw_man(g.hero, HP, HY, expr=.5)


def eng_cam(S, r0, r1, h0, h1, a0, a1, ty0, ty1, fov=50, ext=4.5, tx=0.0): cam(S, orb((tx, 0, 0), lerp(r0, r1, S.u), lerp(h0, h1, S.u), a0, a1, S.u), (tx, lerp(ty0, ty1, S.u), 0), fov, SKY, ctr=(0, 1.9, 0), ext=ext)
def fl(S, cyc, k=.18): d = ((cyc - 360) % 720) / 720; S.flash = max(getattr(S, "flash", 0), k * max(0, 1 - d / .12))


def U_yarim(S):
    t = S.tl; c = c_yarim(t); b = at("yarim", "Ama"); a = at("yarim", "inince")
    eng_cam(S, 4.2, 3.6, 2.3, 2.7, .35, -.35, 1.95, 1.95, 54)
    if t > a: fl(S, c, .25)
    if S.pose: pose(g.hero, look=(0, .05), L=ARMS_UP[0] if t < b else SHRUG[0], R=ARMS_UP[1] if t < b else SHRUG[1]); return
    bench(S.E, t); single(EM, c, head=False, cap0=True, fly=0, plug=False, gasm=False)
    gas(EM, 359 if t < a else min(c, 538))
    draw_man(g.hero, HP, HY, expr=.9 if t < b else -.6, lift=.12 * abs(math.sin(t * 8)) * (t < b))


def U_volan(S):
    t = S.tl; c = c_volan(t); p = sm((t - .5) / 1.4)
    cam(S, orb((0, 0, 0), lerp(4.6, 4.3, S.u), 2.5, lerp(-.4, .3, S.u), lerp(1.15, 1.45, S.u), sm(S.u * 1.6)), (0, 1.75, -.2), 52, SKY, ctr=(0, 1.8, 0), ext=5)
    fl(S, c)
    if S.pose: pose(g.hero, look=(0, .1), L=ARMS_FWD[0], R=ARMS_FWD[1]); return
    bench(S.E, t); single(EM, c, head=False, cap0=True, fly=0, plug=False); th = math.radians(c); F = EM @ T(0, 0, -1.25 - 5.5 * (1 - p)) @ Rz(-th)
    K.draw("fly", F); K.draw("flymark", F); draw_man(g.hero, (-2.2, 0, -.6), 1.1, expr=.8)


def U_duman(S):
    t = S.tl; b = at("duman", "Yeni"); c = 180 + 30 * math.sin(t * 5) * math.exp(-t)
    eng_cam(S, 3.2, 2.7, 2.7, 3.1, -.35, .30, 2.45, 2.65, 52)
    if S.pose: pose(g.hero, look=(0, .05), L=SHRUG[0], R=SHRUG[1]); return
    bench(S.E, t); single(EM, c, head=False, cap0=True, plug=False, gasm=False); gas(EM, c, mode="duman"); draw_man(g.hero, HP, HY, expr=-.8)
    smoke(EM @ T(.3, 1.0, .4), t, 7, 1.0, .3, 1.0, "#77716c", .45, .5, 1.0); smoke(EM @ T(-.3, 1.0, .4), t + .3, 7, 1.0, .3, 1.0, "#77716c", .45, .5, -1.0)
    if t > b - .2:
        for i in range(7):                            # benzin damlalari kapaga carpip sekiyor
            u = ((t - b) * 1.3 + i / 7) % 1.0; x = (i - 3) * .17; y = 4.5 - 3.0 * u * u if u < .72 else 3.02 + 1.6 * (u - .72) * (1 - (u - .72) * 2.4); xx = x * (1 + max(0, u - .72) * 7)
            s = .15; S.E.draw("sphere", EM @ T(xx, max(3.05, y), .2) @ Sc(s, s * 1.3, s), "#ffa51f", spec=.9, emissive=.35)


def U_supap(S):
    t = S.tl; c = c_supap(t); a, b = at("supap", "Birinden"), at("supap", "ötekinden"); p = sm((t - .2) / .9); q = sm((t - .8) / max(.5, a - 1.1))
    eng_cam(S, 3.9, 3.4, 3.0, 2.9, .35, -.12, 2.5, 2.75, 56, tx=0.0)
    if S.pose: return
    bench(S.E, t); fl(S, c, .0); U = EM @ T(0, 3.4 * (1 - q), 0); single(EM, c, head=False, cap0=False, plug=False, gasm=q >= 1)
    if p < 1: K.draw("cap0", EM @ T(5.5 * p, 1.2 * math.sin(p * PI), 1.5 * p) @ Rz(-p * 1.5)); smoke(EM @ T(0, 1.8, 0), t, 8, 2.6, .6, 1.4, "#77716c", .6 * (1 - p), .8, .4)
    if q > 0:
        for k in ("head", "intake", "exhaust"): K.draw(k, U)
        K.valves(U, c % 720)
        if q >= 1: port_flow(EM, c, t)


def U_buji(S):
    t = S.tl; c = c_buji(t); a, b = at("buji", "O"), at("buji", "kıvılcım"); p = sm((t - a - .1) / 1.2)
    eng_cam(S, 3.5, 2.8, 3.2, 3.1, -.30, .22, 2.85, 2.75, 50)
    S.flash = .45 * max(0, 1 - (t - b - .1) / .3) if t > b + .1 else 0
    if S.pose: pose(g.hero, look=(0, .05), L=SHRUG[0], R=SHRUG[1]); return
    bench(S.E, t); single(EM, c, plug=False, t=t); P = EM @ T(0, DECK - .07 + 2.6 * (1 - p), 0) @ Ry((1 - p) * 12)
    if t > a: K.draw("plug_metal", P); K.draw("plug_cer", P)
    if b - .15 < t < b + .12: spark(EM, t * 30)
    boom(EM @ T(0, DECK - .2, .2), t - b - .1, .55); draw_man(g.hero, HP, HY, expr=-.4 if t < a else .8)


def U_dort(S):
    t = S.tl; c = c_dort(t); eng_cam(S, 4.1, 3.9, 2.8, 3.0, -.22, .22, 2.35, 2.4, 56); fl(S, c, .3)
    if S.pose: return
    bench(S.E, t); single(EM, c, t=t); d = (c - 360) / 400; boom(EM @ T(0, DECK - .25, .2), d if c > 360 else -1, .5)


def pan(t, y=4.52):
    P = EM @ T(0, y, 0)
    for x, z in ((-.78, -.45), (.78, -.45), (-.78, .0), (.78, .0)): K.draw("shaft", EM @ T(x, 3.91 + y - 4.52, z - .02) @ Rx(PI / 2) @ Sc(.7, .7, 1.22))
    K.draw("pan", P @ Ry(-.5) @ Sc(1.55)); K.draw("egg", P @ T(-.38, .075, .1) @ Ry(.4) @ Sc(1.0, 1.0 + .25 * math.sin(t * 17), 1.0)); K.draw("egg", P @ T(.52, .075, -.1) @ Ry(2.4) @ Sc(.85, .85 + .22 * math.sin(t * 19 + 1), .85))
    smoke(P @ T(0, .2, 0), t, 9, 2.0, .3, 1.1, "#f3efe8", .35, .6, .2)


def U_yumurta(S):
    t = S.tl; b = at("yumurta", "üstünde"); p = sm((t - b + .5) / .9)
    cam(S, orb((0, 0, 0), lerp(4.3, 3.1, p), lerp(2.4, 5.1, p), -.3, .45, S.u), (0, lerp(2.35, 3.45, p), 0), 54, SKY, ctr=(0, 2.4, 0), ext=5)
    if S.pose: pose(g.hero, look=(0, .3), L=None, R=ARMS_FWD[1]); return
    bench(S.E, t); single(EM, c_yumurta(t), hot=sm(t / 1.3) * (.85 + .15 * math.sin(t * 6)), t=t)
    if t > b - .75: pan(t, 4.52 + 2.6 * (1 - sm((t - b + .75) / .55)))
    draw_man(g.hero, HP, HY, expr=.8 if t > b else -.6)


def U_su(S):
    t = S.tl; b = at("su", "su"); p = sm((t - .2) / 1.3); q = cl((t - 1.4) / 1.2)
    eng_cam(S, 5.5, 5.9, 2.5, 2.8, -.25, .28, 2.1, 2.05, 56, tx=.62)
    if S.pose: pose(g.hero, look=(0, .1), L=ARMS_UP[0], R=ARMS_UP[1]); return
    bench(S.E, t); single(EM, c_su(t), hot=.9 * (1 - q), t=t)
    J = EM @ T(4.5 * (1 - p), 0, 0)
    for k in ("jacket", "hoses", "radfins", "radtank"): K.draw(k, J)
    if q > 0:
        K.draw("water", EM @ T(0, 1.13, 0) @ Sc(1, max(.03, sm(q)), 1) @ T(0, -1.13, 0), alpha=.6, emissive=.3)
        for i in range(26):
            u = (t * .5 + i / 26) % 1.0; s = -1 if i % 2 else 1; K.soft("sphere", EM @ T(s * .915, 1.2 + 1.15 * u * sm(q), .03) @ Sc(.10), "#dff4ff", .9, .9)
        smoke(EM @ T(0, 2.9, .3), t, 9, 1.8, .4, 1.3, "#ffffff", .5 * (1 - q * .7), .8, .2)
    draw_man(g.hero, (-2.2, 0, -.9), .95, expr=.8)


def hop(t):
    c = c_titre(t) - 360; k = math.floor(c / 720); d = (c - k * 720) / 900.0; return (d, k) if k >= 0 else (9, -1)
def U_titre(S):
    t = S.tl; d, k = hop(t); T1 = .8; u = d / .62; h = .75 * max(0, 4 * u * (1 - u)) if 0 <= u < 1 else 0
    cam(S, orb((0, 0, 0), lerp(7.6, 6.9, S.u), 2.4, .65, .1, S.u), (.05, 1.7 + h * .3, 0), 56, SKY, ctr=(0, 1.4, 0), ext=6)
    if S.pose: seat(); return
    vill(S.E, t); s = 1 if k % 2 else -1; ph = max(0, 4 * u * (1.25 - u)) * .5 if 0 <= u < 1.25 else 0
    C = T(-.1, h, 0) @ Rz(.16 * s * math.sin(min(1, max(0, u)) * PI)) @ Rx(.05 * s * math.sin(min(1, max(0, u)) * PI))
    cart(C, engine="tek", cyc=c_titre(t), t=t, pump=lambda i: None if i >= 6 else ph * (.35 + .5 * ((i * 37) % 10) / 10))
    boom(C @ T(.87, 1.8, .2), d, .35); hero_on(C @ T(0, ph * 1.25, 0), t, -.9)
    if d > .55:
        for x in (-1.2, 1.25): smoke(T(x, .05, 1.0), d - .55, 4, .5, .15, .6, "#c9bfa8", .5, 2.0, .3)


M4 = T(0, 1.42, 0) @ Ry(-PI / 2) @ Sc(.5)
def U_dortlu(S):
    t = S.tl; a = at("dortlu", "Sırayla") - .5; c = c_dortlu(t)
    cam(S, v3((-1.6, 3.0, 4.9), (1.4, 2.7, 4.4), sm(S.u)), v3((-.25, 2.2, 0), (.2, 2.1, 0), sm(S.u)), 62, SKY, ctr=(0, 1.9, 0), ext=5)
    if S.pose: return
    bench(S.E, t); T_ = max(.8, a - .6); pist = [cl((t - .1 - i * T_ * .18) / (T_ * .42)) for i in range(4)]; hd = cl((t - T_ * .85) / .7)
    for z in (-2.6, 2.6): S.E.draw("rbox", T(-z * .5, .825, 0) @ Sc(.22, .07, .9), "#33383e")
    inline4(M4, c, pist, hd)


def seat(): g.hero.sit(1.02, -.05); g.hero.look(0, .1); g.hero.pose_arms(left=ARMS_UP[0], right=ARMS_UP[1]); g.hero.push()
def hero_on(C, t, ex=1.0): g.hero.draw(C @ T(-.66, .72 + .03 * math.sin(t * 20), 0) @ Ry(PI / 2), expr=ex, eyes=1.0)
def x_cik(t):
    a = at("cik", "dolu") - .1; d = max(0, t - a); return 20.8 + 1.5 * d + 3.3 * d * d


def U_cik(S):
    t = S.tl; a = at("cik", "dolu") - .1; x = x_cik(t); tk = 44.0
    if x < tk: C = on_hill(x); y = C[1, 3]
    else:
        q = (x - tk) / 14.0; y = float(hill(tk)) + .03 + 2.6 * 4 * q * (1 - q) * .8; C = T(x, y, 0) @ Rz(lerp(.45, -.25, cl(q * 1.3)))
    if t < a: cam(S, orb((20.8, .8, 0), 6.2, 1.8, .7, .25, t / a), (21.2, 1.7, 0), 56, SKY, ctr=(21, 1, 0), ext=7)
    else:
        u = cl((t - a) / max(.1, S.d - a)); e0 = np.array(orb((20.8, .8, 0), 6.2, 1.8, .7, .25, 1.0)); e1 = np.array([x + lerp(1.0, 4.0, u), 0, 7.8]); e1[1] = max(y + lerp(1.9, .5, u), float(hill(e1[0], e1[2])) + 1.3); w = sm(u * 2.2)
        cam(S, tuple(e0 * (1 - w) + e1 * w), (x + .3, y + 1.5, 0), 58, SKY, ctr=(x, y, 0), ext=9)
    if S.pose: seat(); return
    hillw(S.E, t, front=False); p = sm(t / max(.5, a - .25)); cart(C, roll=(x - 20) / .55, engine="dort", cyc=c_cik(t), t=t, lift=2.6 * (1 - p), pump=lambda i: None if i >= 6 else 0)
    hero_on(C, t)
    if a < t and x < tk:
        for s in (-1, 1): smoke(C @ T(-1.5, .05, s * .98), t, 8, .9, .25, 1.1, "#c9ad84", .6, 2.2, -2.2)


def U_son(S):
    t = S.tl; an = .4 + t * .85; r = 4.7; C = T(r * math.sin(an), .03, r * math.cos(an)) @ Ry(an)
    ca = an + lerp(-.35, .30, S.u); cam(S, (11.2 * math.sin(ca), lerp(4.6, 6.4, S.u), 11.2 * math.cos(ca)), (1.6 * math.sin(an), 1.35, 1.6 * math.cos(an)), 56, "#8fc7f2", ctr=(0, 1.4, 0), ext=18)
    men = g.adults + g.kids
    if S.pose:
        seat()
        for i, m in enumerate(men): pose(m, L=ARMS_UP[0], R=ARMS_UP[1])
        return
    vill(S.E, t, skip=(0, 1)); cart(C, roll=t * .85 * r / .55, engine="dort", cyc=c_son(t), t=t, pump=lambda i: None if i >= 6 else 0); hero_on(C, t)
    for i, m in enumerate(men):
        b = i * PI / 3 + .3; q = (1.25 * math.sin(b), 0, 1.25 * math.cos(b)); f = math.atan2(C[0, 3] - q[0], C[2, 3] - q[2]); draw_man(m, q, f, expr=1.0, lift=.28 * abs(math.sin(t * 6.5 + i)))


FN = {k: globals()["U_" + k] for k, _, _ in UNITS}
def wrap(f):
    def h(S):
        K.tr = []
        if S.E.mode == "main" and not S.pose: S.E.prog["fogd"].value = 34.0
        f(S)
        if not S.pose:
            if S.E.mode == "shadow": K.tr = []
            else: K.flush()
    return h
FNW = {k: wrap(f) for k, f in FN.items()}


# ------------------------------------------------------------------ render
def make_engine(half=False):
    global K
    E = Engine(W // 2 if half else W, H // 2 if half else H, samples=4, shadow_res=2048 if half else 3072); g.E = E; TB.mk_men(E); K = Kit(E); return E


def get_plan():
    plan, total = TB.build_plan(UNITS, MT); total += .4
    for p in plan: DUR[p["key"]] = p["dur"]
    sh = 0.0
    for p in plan: p["t0"] += sh; p["hold"] = HOLD.get(p["key"], 0.0); sh += p["hold"]
    total += sh
    f = MT + "/edges.json"
    if os.path.exists(f):
        import json; EDG.update(json.load(open(f)))
        for p in plan: p["edges"] = EDG[p["key"]]
    return plan, total


# ------------------------------------------------------------------ ses
def make_audio(plan, total, out):
    SR = 44100; n = int(total * SR); voice = np.zeros(n, np.float32); fx = np.zeros(n, np.float32); T0 = {p["key"]: p["t0"] for p in plan}; rs = np.random.RandomState(5)
    def add(x, a, k):
        i = int(a * SR)
        if i < 0 or i >= n: return
        m = min(len(x), n - i); fx[i:i + m] += (x[:m] * k).astype(np.float32)
    def tt(d): return np.arange(int(d * SR)) / SR
    lp = lambda d, k, s=1: TB.noise_lp(int(d * SR), k, s)
    def env(x, f=.08):
        m = min(int(f * SR), len(x) // 2); e = np.ones(len(x)); e[:m] = np.linspace(0, 1, m); e[-m:] = np.linspace(1, 0, m); return x * e
    q = tt(.34); thump = np.sin(2 * PI * (48 * q + 34 * (1 - np.exp(-q * 22)) / 22 * 2.2)) * np.exp(-q * 13) + .55 * lp(.34, .10, 4) * np.exp(-q * 20)
    q = tt(1.8); big = np.sin(2 * PI * (34 * q + 60 * (1 - np.exp(-q * 9)) / 9)) * np.exp(-q * 3.6) + .9 * lp(1.8, .07, 6) * np.exp(-q * 3.2) + .4 * rs.randn(len(q)) * np.exp(-q * 30)
    def clank(a, k=.22, f=1.0):
        q = tt(.5); x = sum(w * np.sin(2 * PI * fr * f * q + w) * np.exp(-q * dc) for fr, w, dc in ((523, .7, 14), (1310, .6, 18), (2210, .45, 24), (3470, .3, 34))) + .5 * rs.randn(len(q)) * np.exp(-q * 90); add(x, a, k)
    def whoosh(a, d, k, up=True):
        x = lp(d, .16, 9); q = tt(d) / d; add(x * np.sin(PI * q) ** 1.5 * (.4 + .6 * (q if up else 1 - q)), a, k)
    def crackle(a, d, k):
        add(env(lp(d, .05, 12)) * (.7 + .3 * np.sin(tt(d) * 23)), a, k * 1.4)
        for _ in range(int(d * 22)): m = int(rs.uniform(.003, .012) * SR); add(rs.randn(m) * np.linspace(1, 0, m), a + rs.uniform(0, d), k * rs.uniform(.3, 1))
    def hiss(a, d, k): x = rs.randn(int(d * SR)); x = np.diff(x, prepend=0); add(env(x, .2) * (.7 + .3 * lp(d, .002, 3)), a, k)
    for p in plan:
        if p["wav"] is not None: i = int(p["t0"] * SR); x = p["wav"][:max(0, n - i)]; voice[i:i + len(x)] += x
    D = lambda k: DUR[k] + GAP + HOLD.get(k, 0.0)
    add(env(lp(total, .012, 2), 1.0), 0, .10)
    a = at("yokus", "çıkamadı"); r = lp(D("yokus") - a, .03, 8); add(env(r) * np.linspace(.3, 1, len(r)) * (.6 + .4 * np.sign(np.sin(tt(D("yokus") - a)[:len(r)] * 60))), T0["yokus"] + a, .7)
    for i in range(7): add(thump, T0["yokus"] + a + .25 + i * .27 + rs.uniform(-.05, .05), .3)
    crackle(T0["benzin"], D("benzin") + D("silindir") + D("piston") + .3, .22); whoosh(T0["benzin"] + .1, .8, .5)
    clank(T0["silindir"] + 1.85, .30, .55); clank(T0["piston"] + 1.65, .26, .8)
    add(big, T0["ucus"] + .35, 1.0); whoosh(T0["ucus"] + .4, 2.2, .8)
    a = T0["ucus"] + at("ucus", "Ama"); d = D("ucus") - at("ucus", "Ama"); q = tt(d); add(env((np.sin(2 * PI * 220 * q) + np.sin(2 * PI * 331 * q + 2 * np.sin(q * 3)) + .6 * np.sin(2 * PI * 523 * q)) * .3, .5), a, .16)
    whoosh(T0["krank"] + .3, 1.0, .4); clank(T0["krank"] + at("krank", "pistonu") - .1, .28, .6); clank(T0["krank"] + at("krank", "pistonu") + 1.3, .28, .9)
    clank(T0["volan"] + 1.8, .34, .45); hiss(T0["duman"], D("duman"), .05)
    clank(T0["supap"] + at("supap", "Birinden") - .35, .3, .6); whoosh(T0["supap"] + .2, .9, .35); hiss(T0["supap"] + at("supap", "Birinden"), 1.6, .07); whoosh(T0["supap"] + at("supap", "ötekinden"), 1.4, .45, False)
    clank(T0["buji"] + at("buji", "O") + 1.2, .24, 1.6); b = T0["buji"] + at("buji", "kıvılcım")
    for i in range(6): m = int(.02 * SR); add(np.sign(np.sin(tt(.02) * 2 * PI * 1900)) * rs.uniform(.4, 1), b - .1 + i * .035, .22)
    hiss(T0["yumurta"] + at("yumurta", "üstünde") - .2, D("yumurta") - at("yumurta", "üstünde") + .8, .14); clank(T0["su"] + 1.45, .3, .6); clank(T0["yumurta"] + at("yumurta", "üstünde") - .2, .3, .75)
    q = tt(D("su") - 1.4); add(env(np.sin(2 * PI * (330 * q + 5 * np.sin(q * 31))) * (np.sin(q * 41) > .2) * .3 + .8 * lp(D("su") - 1.4, .2, 21)), T0["su"] + 1.4, .22)
    T_ = at("dortlu", "Sırayla") - .5 - .6
    for i in range(4): clank(T0["dortlu"] + .1 + i * T_ * .18 + T_ * .38, .22, .8 + .12 * i)
    clank(T0["dortlu"] + T_ * .85 + .65, .32, .5); clank(T0["cik"] + at("cik", "dolu") - .4, .34, .5)
    # patlamalar: krank acisindan
    for k, f in CYC.items():
        per = 180 if k in N4 else 720; off = 0 if k in N4 else 360; t = np.arange(0, D(k), .002); s0 = max(0, at("dortlu", "Sırayla") - .45) if k == "dortlu" else 0
        c = np.array([math.floor((f(x) - off) / per) for x in t]); g_ = {"cik": .55, "son": .42, "dortlu": .55, "yumurta": .6, "su": .5, "titre": 1.0, "volan": .8, "supap": 0}.get(k, .95)
        for i in np.flatnonzero(np.diff(c) > 0):
            if t[i] >= s0: add(big if k in ("buji", "yarim", "dort") else thump, T0[k] + t[i], g_ * (.75 if k in ("buji", "yarim", "dort") else 1.0))
        if k == "yarim": add(big, T0[k] + at("yarim", "inince"), .8)
    a = T0["cik"] + at("cik", "dolu"); d = D("cik") - at("cik", "dolu"); whoosh(a, d, .7)
    pk = np.abs(voice).max() + 1e-9; v = voice / pk * .86
    e = np.convolve(np.abs(v), np.ones(4410) / 4410, "same"); duck = 1 - .45 * np.clip(e / .08, 0, 1)
    fx = np.tanh(fx * .9); mix = np.clip(v + fx * .42 * duck, -1, 1)
    with wave.open(out, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((mix * 32767).astype("<i2").tobytes())
    print("ses ok", out)


def main():
    cmd = sys.argv[1]; plan, total = get_plan()
    if cmd == "plan":
        for p in plan: print(f'{p["i"]:2d} {p["key"]:9s} {p["t0"]:7.2f} {p["dur"]:5.2f}')
        print("toplam", round(total, 1), "sn", int(total * FPS), "kare"); return
    if cmd == "sheet":
        from PIL import Image
        E = make_engine(True); keys = sys.argv[3:] or [p["key"] for p in plan]; rows = []
        for k in keys:
            p = next(q for q in plan if q["key"] == k); rows.append(np.hstack([np.asarray(Image.fromarray(TB.render_frame(E, plan, p["t0"] + f * p["dur"], total, FNW)).resize((360, 640))) for f in (.12, .5, .92)]))
        rows += [np.zeros_like(rows[0])] * (len(rows) % 2); im = np.vstack([np.hstack(rows[i:i + 2]) for i in range(0, len(rows), 2)]); Image.fromarray(im).save(sys.argv[2]); return
    if cmd == "part":
        k, n, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; nf = int(total * FPS); a = nf * k // n; b = nf * (k + 1) // n; E = make_engine()
        pr = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        for i in range(a, b):
            pr.stdin.write(np.ascontiguousarray(TB.render_frame(E, plan, i / FPS, total, FNW)).tobytes())
            if (i - a) % 50 == 0: print(f"part{k} kare {i - a}/{b - a}", flush=True)
        pr.stdin.close(); pr.wait(); print("part bitti", out); return
    if cmd == "audio": make_audio(plan, total, sys.argv[2])


if __name__ == "__main__": main()

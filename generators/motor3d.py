"""Motor videosu icin ayrintili 3B parcalar (manifold3d ile gercek kati cikarma: kesit motor, piston, krank, supap, 4 silindir, araba, kabak...).
Motor yerel eksenleri: krank ekseni z, silindir ekseni y; krank merkezi (0,0,0). Kesit duzlemi tek silindirde z=0, dort silindirde x=0."""
import math, os, pickle, hashlib
import numpy as np
import manifold3d as m3
import moderngl
from engine3d import T, S as Sc, Rx, Ry, Rz, srgb

M, C = m3.Manifold, m3.CrossSection
R, L = 0.5, 1.6                      # krank yaricapi, biyel boyu
BORE, DECK, VX, VY = 0.64, 2.62, 0.34, 3.80   # silindir ici, blok ustu, supap x, supap ust ucu
RED, STEEL, IRON, COPPER = "#d8402f", "#cfd5db", "#7d868f", "#c8793a"
N = 96


# ------------------------------------------------------------------ kati yardimcilari
def ext(cs, h, z=0.0): return M.extrude(cs, h).translate([0, 0, z - h / 2])
def poly(p): 
    a = np.asarray(p, float); x, y = a[:, 0], a[:, 1]
    if np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)) < 0: a = a[::-1]
    return C([a])
def lathe(p, n=N): return M.revolve(poly(p), n).rotate([-90, 0, 0])          # (r, y) profili, eksen y
def cylz(r, h, z=0.0, n=64): return ext(C.circle(r, n), h, z)
def cyly(r, h, y=0.0, n=64): return lathe([(0, y - h / 2), (r, y - h / 2), (r, y + h / 2), (0, y + h / 2)], n)
def box(sx, sy, sz, c=(0, 0, 0)): return M.cube([sx, sy, sz], True).translate(list(c))
def rbox(sx, sy, sz, r, c=(0, 0, 0), n=24):
    s = M.sphere(r, n)
    return M.batch_hull([s.translate([a * (sx / 2 - r), b * (sy / 2 - r), d * (sz / 2 - r)]) for a in (-1, 1) for b in (-1, 1) for d in (-1, 1)]).translate(list(c))
def tube(pts, r, n=24):
    """noktalar boyunca dolu boru (kure zarflari); r sayi ya da liste."""
    rr = r if hasattr(r, "__len__") else [r] * len(pts)
    sp = [M.sphere(rr[i], n).translate([float(q) for q in pts[i]]) for i in range(len(pts))]
    return M.batch_boolean([M.batch_hull([sp[i], sp[i + 1]]) for i in range(len(pts) - 1)], m3.OpType.Add)
def bez(p0, p1, p2, p3, n=14):
    t = np.linspace(0, 1, n)[:, None]; p0, p1, p2, p3 = (np.asarray(q, float) for q in (p0, p1, p2, p3))
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3
def union(a): return M.batch_boolean(list(a), m3.OpType.Add)
def hexbolt(r, h): return union([ext(C.circle(r, 6), h * 0.7, 0).rotate([-90, 0, 0]).translate([0, h * 0.35, 0]), cyly(r * 0.55, h * 0.5, h * 0.85, 20)])


def tri(man):
    me = man.to_mesh(); return np.asarray(me.vert_properties, float)[:, :3], np.asarray(me.tri_verts, int)


def soup(V, F, angle=35.0):
    """Kose normalli ucgen corbasi: keskin kenar keskin, yuvarlak yer yumusak."""
    P = V[F]; fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); ar = np.linalg.norm(fn, axis=1); ok = ar > 1e-12
    F, P, fn, ar = F[ok], P[ok], fn[ok], ar[ok]; un = fn / ar[:, None]
    key = np.round(V * 1e5).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = np.asarray(inv).reshape(-1); G = inv[F]
    corner_v = G.reshape(-1); corner_f = np.repeat(np.arange(len(F)), 3)
    o = np.argsort(corner_v, kind="stable"); sv = corner_v[o]; sf = corner_f[o]
    st = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]]); en = np.r_[st[1:], len(sv)]
    out = np.zeros((len(sv), 3)); ca = math.cos(math.radians(angle))
    # kose acisi agirligi: uzun ince ucgenlerde golgelenme bozulmasin
    e = [P[:, (k + 1) % 3] - P[:, k] for k in range(3)]; ln = [np.linalg.norm(q, axis=1) + 1e-15 for q in e]
    ang = np.stack([np.arccos(np.clip(-(e[k] * e[(k + 2) % 3]).sum(1) / (ln[k] * ln[(k + 2) % 3]), -1, 1)) for k in range(3)], 1).reshape(-1)
    for a, b in zip(st, en):
        fs = sf[a:b]; nn = un[fs]; w = ang[o[a:b]]
        W = (nn @ nn.T > ca) * w[None, :]
        out[o[a:b]] = W @ nn
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    return P.reshape(-1, 3), out, un


def part(man, col, mat=20, spec=0.6, cut=None, cutcol=RED, angle=35.0):
    """cut: (eksen, deger): o duzlemdeki yuzler ayri renkte (kesit yuzu, kirmizi)."""
    V, F = tri(man); P, Nn, un = soup(V, F, angle)
    if cut is None: return [(P, Nn, col, mat, spec)]
    ax, val = cut; c = P.reshape(-1, 3, 3)
    on = (np.abs(c[:, :, ax] - val).max(1) < 1e-4) & (np.abs(un[:, ax]) > 0.99); k = np.repeat(on, 3)
    r = [(P[~k], Nn[~k], col, mat, spec)]
    if on.any(): r.append((P[k], Nn[k], cutcol, 0, 0.25))
    return r


def raw(V, F, col, mat=0, spec=0.1, angle=60): P, Nn, _ = soup(np.asarray(V, float), np.asarray(F, int), angle); return [(P, Nn, col, mat, spec)]


# ------------------------------------------------------------------ tek silindir
def port(sgn):
    p = bez((sgn * VX, DECK + 0.02, 0), (sgn * VX, DECK + 0.42, 0), (sgn * 0.55, DECK + 0.40, 0), (sgn * 1.12, DECK + 0.42, 0))
    return p


def build():
    K = {}
    cut = (2, 0.0)
    half = lambda a: a.trim_by_plane([0, 0, -1], 0.0)
    # govde (kalin duvarli silindir + flanslar)
    prof = [(BORE, 0.95), (0.98, 0.95), (1.0, 0.97), (1.0, 1.10), (0.98, 1.12), (0.84, 1.12), (0.80, 1.17), (0.80, 2.39), (0.84, 2.44), (0.98, 2.44), (1.0, 2.46), (1.0, 2.60), (0.98, DECK), (BORE, DECK)]
    K["barrel"] = part(half(lathe(prof)), "#8f99a3", 21, 0.4, cut)
    K["barrel_full"] = part(lathe(prof), "#8f99a3", 21, 0.4)
    bl = []
    for k in range(9):
        a = math.radians(180 + 10 + k * 20); x, z = 0.9 * math.cos(a), 0.9 * math.sin(a)
        if k % 2 == 0: bl += [hexbolt(0.06, 0.07).translate([x, 1.12, z])]
    K["bolts"] = part(union(bl), "#d9b45a", 20, 0.7)
    # duz kapak (portsuz)
    cap = lathe([(0, DECK), (0.98, DECK), (1.0, DECK + .02), (1.0, 2.86), (0.96, 2.90), (0.5, 2.90), (0.46, 2.96), (0, 2.96)])
    K["cap0"] = part(half(cap), "#6f7c8a", 21, 0.4, cut)
    # portlu kapak
    hd = lathe([(0, DECK), (0.98, DECK), (1.0, DECK + .02), (1.0, 3.26), (0.97, 3.30), (0, 3.30)])
    sub = [lathe([(0, DECK - .1), (0.60, DECK - .1), (0.60, DECK + .02), (0.45, DECK + .07), (0, DECK + .07)])]
    for s in (-1, 1): sub += [tube(port(s), 0.165, 28), cyly(0.05, 1.0, 3.2, 20).translate([s * VX, 0, 0])]
    sub += [cyly(0.09, 1.0, 3.0, 32)]
    K["head"] = part(half(hd - union(sub)), "#8d98a3", 21, 0.4, cut)
    # borular: emme (huni agizli) ve egzoz
    def pipe(pts, r0, r1, flare=None):
        o, i = tube(pts, r1), tube(pts, r0)
        q = o - i
        d = pts[0] - pts[1]; q = q.trim_by_plane([float(np.sign(pts[-1][0])), 0, 0], 1.0)
        e = pts[-1]; dd = (pts[-1] - pts[-2]) / np.linalg.norm(pts[-1] - pts[-2])
        return q.trim_by_plane([float(-c) for c in dd], float(-np.dot(e, dd)))
    ip = bez((-0.9, DECK + .42, 0), (-1.35, DECK + .44, 0), (-1.55, DECK + .46, 0), (-1.75, DECK + .75, 0))
    ep = np.vstack([bez((0.9, DECK + .42, 0), (1.35, DECK + .44, 0), (1.62, DECK + .42, 0), (1.62, DECK + 0.95, 0)), [(1.62, DECK + 1.5, 0)]])
    fl = lambda x: lathe([(x, 0), (x + .16, 0), (x + .16, .09), (x, .09)], 64)
    inh = lathe([(0.165, 0), (0.30, 0.18), (0.40, 0.28), (0.43, 0.28), (0.33, 0.16), (0.20, 0)], 64)
    dd = ip[-1] - ip[-2]; an = math.degrees(math.atan2(-dd[0], dd[1]))
    K["intake"] = part(union([pipe(ip, 0.165, 0.205), fl(0.165).rotate([0, 0, 90]).translate([-1.0, DECK + .42, 0]), inh.rotate([0, 0, an]).translate([float(ip[-1][0]), float(ip[-1][1]) - .01, 0])]), "#3f7fc4", 21, 0.6)
    muf = lathe([(0.165, 0), (0.24, .02), (0.30, .10), (0.30, .72), (0.24, .80), (0.17, .82), (0.17, .98), (0.13, .98), (0.13, .70), (0.165, .70)], 64)
    K["exhaust"] = part(union([pipe(ep, 0.165, 0.205), fl(0.165).rotate([0, 0, -90]).translate([1.0, DECK + .42, 0]), muf.translate([1.62, DECK + 1.42, 0])]), "#b9a58f", 20, 0.6)
    # supap, yay, kam
    K["valve"] = part(lathe([(0, 0), (0.20, 0), (0.205, .02), (0.20, .045), (0.10, .10), (0.045, .20), (0.036, .32), (0.036, VY - DECK - .10), (0.06, VY - DECK - .10), (0.10, VY - DECK - .07), (0.12, VY - DECK), (0, VY - DECK)], 48), "#bcc3ca", 20, 0.7)
    t = np.linspace(0, 5 * 2 * math.pi, 110); sp = np.stack([0.105 * np.cos(t), t / t[-1], 0.105 * np.sin(t)], 1)
    vv, ff = sweep(np.stack([sp[:, 0], sp[:, 1] * 0.40, sp[:, 2]], 1), 0.017, 10)
    K["spring"] = raw(vv, ff, "#e0b040", 20, 0.8)
    th = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    cam_p = C.batch_hull([C.circle(0.14, 96), C.circle(0.055, 48).translate([0, 0.265])])
    K["cam"] = part(ext(cam_p, 0.20), "#c9ced4", 20, 0.8)
    K["_camp"] = np.vstack([np.asarray(q) for q in cam_p.to_polygons()])
    K["shaft"] = part(cylz(0.06, 1.0), "#aab1b8", 20, 0.8)
    # buji
    pl = [(0, 0), (0.028, 0), (0.028, .06), (0.085, .06), (0.085, .52), (0.12, .54), (0.12, .60), (0, .60)]
    K["plug_metal"] = part(union([lathe(pl, 48), ext(C.circle(0.165, 6), .16).rotate([-90, 0, 0]).translate([0, .68, 0]), box(0.03, .10, .05, (.07, .02, 0)), box(.10, .025, .05, (.035, -.035, 0)),
                                    lathe([(0, 1.22), (.05, 1.22), (.05, 1.27), (.035, 1.29), (.05, 1.31), (.05, 1.36), (0, 1.36)], 32)]), "#b2bac2", 20, 0.8)
    K["plug_cer"] = part(lathe([(0, .74), (.115, .74), (.115, .82), (.10, .84), (.115, .87), (.10, .90), (.115, .93), (.10, .96), (.11, .99), (.075, 1.22), (0, 1.22)], 48), "#fbfaf4", 0, 0.9)
    # piston
    pp = [(0, .40), (.615, .40), (.625, .385)]
    for y in (.30, .20, .10): pp += [(.625, y + .025), (.585, y + .025), (.585, y - .025), (.625, y - .025)]
    pp += [(.625, -.33), (.61, -.35), (.54, -.35), (.54, .02), (.50, .10), (.42, .16), (0, .18)]
    ps = lathe(pp) - cylz(0.12, 2) - box(.62, .44, 1.0, (0, -.18, .5))
    boss = (union([cylz(0.20, .30, -.36), cylz(0.20, .06, .33)]) - cylz(0.12, 2)) ^ lathe([(0, -.35), (.60, -.35), (.60, .2), (0, .2)])
    K["piston"] = part(ps + boss, "#b4bbc2", 20, 0.6)
    K["rings"] = part(union([lathe([(.58, y - .02), (.637, y - .02), (.637, y + .02), (.58, y + .02)]) for y in (.30, .20, .10)]), "#3a3f45", 20, 0.8)
    K["wpin"] = part(cylz(0.118, 0.98, -.04), "#b9c0c6", 20, 0.9)
    # biyel (I kesit)
    cs = C.batch_boolean([C.circle(.30, 80), C.circle(.20, 64).translate([0, L]), poly([(-.17, .15), (.17, .15), (.115, L - .1), (-.115, L - .1)])], m3.OpType.Add)
    cs = cs.offset(.05, m3.JoinType.Round).offset(-.05, m3.JoinType.Round)
    rod = ext(cs, .20)
    pk = poly([(-.10, .40), (.10, .40), (.062, L - .30), (-.062, L - .30)]).offset(-.02).offset(.02, m3.JoinType.Round)
    rod = rod - ext(pk, .1, .12) - ext(pk, .1, -.12) - cylz(.17, 1) - cylz(.12, 1).translate([0, L, 0]) - box(.8, .012, 1)
    rod = rod + union([hexbolt(.055, .06).rotate([180, 0, 0]).translate([s * .24, -.13, 0]) for s in (-1, 1)]) 
    K["rod"] = part(rod, "#aeb6bd", 20, 0.8)
    K["rodbush"] = part(union([ext(C.circle(.205, 64) - C.circle(.168, 64), .215), ext(C.circle(.145, 64) - C.circle(.118, 64), .215).translate([0, L, 0])]), "#d99a4e", 20, 0.8)
    # krank
    web = C.batch_hull([C.circle(.26, 64).translate([0, R]), C.circle(.27, 64)]) + (C.circle(.70, 96) ^ poly([(-.75, -.05), (-.75, -.8), (.75, -.8), (.75, -.05), (.3, .12), (-.3, .12)]))
    web = web.offset(.04, m3.JoinType.Round).offset(-.04, m3.JoinType.Round)
    K["web"] = part(ext(web, .15), "#8b949d", 20, 0.8)
    cr = [ext(web, .15, .20), ext(web, .15, -.20), cylz(.165, .5).translate([0, R, 0]), cylz(.19, 1.45, -.95), cylz(.19, .30, .38), cylz(.13, .16, .60)]
    K["crank"] = part(union(cr), "#8b949d", 20, 0.8)
    K["cranknut"] = part(ext(C.circle(.19, 6), .10, .60), "#d9b45a", 20, 0.8)
    # volan (disli cemberli, delikli)
    nt = 84; g = []
    for k in range(nt):
        for d, r in ((-.32, 1.12), (-.16, 1.185), (.16, 1.185), (.32, 1.12)): a = 2 * math.pi * (k + d) / nt; g.append((r * math.cos(a), r * math.sin(a)))
    fw = ext(poly(g), .12) + ext(C.circle(1.06, 128) - C.circle(.84, 128), .26) + cylz(.30, .30)
    for k in range(6): a = k * math.pi / 3; fw = fw - cylz(.185, 1).translate([.57 * math.cos(a), .57 * math.sin(a), 0])
    K["fly"] = part(fw - cylz(.185, 1), "#4f5a66", 20, 0.8)
    K["flymark"] = part(ext((C.circle(1.0, 128) - C.circle(.90, 128)) ^ poly([(0, 0), (1.2, -.28), (1.2, .28)]), .285), "#f2b632", 0, 0.5)
    # sehpa: arka plaka + ayaklar + taban
    fp = poly([(-1.22, -1.2), (1.22, -1.2), (.98, .95), (-.98, .95)]) - C.circle(.72, 96).translate([0, .05]) 
    br = C.circle(.36, 80) + poly([(-1.0, -.12), (1.0, -.12), (1.0, .12), (-1.0, .12)]) + poly([(-.12, -1.2), (.12, -1.2), (.12, 0), (-.12, 0)])
    br = br ^ poly([(-1.22, -1.2), (1.22, -1.2), (.98, .95), (-.98, .95)])
    fr = ext(fp + br, .18, -.62) + cylz(.32, .34, -.62) - cylz(.192, 3)
    posts = union([cyly(.075, 2.15, -.125, 40).translate([s * 1.06, 0, -.10]) for s in (-1, 1)])
    base = rbox(3.1, .22, 2.3, .07, (0, -1.29, -.45))
    K["frame"] = part(fr, "#c23b2e", 21, 0.5)
    K["base"] = part(base, "#a8322a", 21, 0.5)
    K["posts"] = part(posts, "#b2bac2", 20, 0.8)
    K["basebolts"] = part(union([hexbolt(.09, .09).translate([sx * 1.36, -1.18, -.45 + sz * .95]) for sx in (-1, 1) for sz in (-1, 1)]), "#d9b45a", 20, 0.8)
    # su gomlegi
    jk = lathe([(1.02, 1.12), (1.09, 1.12), (1.11, 1.14), (1.11, 2.42), (1.09, 2.44), (1.02, 2.44)])
    st = [tube([(1.0, 1.32, -.25), (1.45, 1.32, -.25)], .12), tube([(1.0, 2.24, -.25), (1.45, 2.24, -.25)], .12)]
    jk = (jk + (union(st) - cyly(1.05, 3, 1.8))) - union([tube([(.9, y, -.25), (1.7, y, -.25)], .085) for y in (1.32, 2.24)])
    K["jacket"] = part(half(jk.trim_by_plane([-1, 0, 0], -1.42)), "#2f6fb0", 21, 0.6, cut)
    K["water"] = part(half(lathe([(.815, 1.13), (1.015, 1.13), (1.015, 2.43), (.815, 2.43)])), "#2aa8ff", 0, 0.6)
    K["hoses"] = part(union([tube(bez((1.38, y, -.25), (1.75, y, -.25), (1.85, y2, -.45), (2.2, y2, -.45)), .15) for y, y2 in ((1.32, .75), (2.24, 2.45))]), "#22262b", 0, 0.5)
    fin = union([box(.022, 1.75, .26, (2.36 + k * .062, 1.6, -.45)) for k in range(24)])
    K["radfins"] = part(fin, "#dfe5ea", 20, 0.6)
    K["radtank"] = part(union([rbox(1.75, .30, .42, .09, (3.07, 2.55, -.45)), rbox(1.75, .30, .42, .09, (3.07, .65, -.45)), box(.07, 1.9, .34, (2.27, 1.6, -.45)), box(.07, 1.9, .34, (3.87, 1.6, -.45)), cyly(.13, .14, 2.76, 32).translate([3.4, 0, -.45]),
                                box(.12, 1.8, .2, (2.45, -.35, -.45)), box(.12, 1.8, .2, (3.7, -.35, -.45))]), "#33383e", 21, 0.5)
    K.update(build4()); K.update(build_props())
    return K


def sweep(c, r, n=12, closed=False):
    """egri boyunca boru (yuzey) - paralel tasima."""
    c = np.asarray(c, float); t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    u = np.cross(t[0], [0, 1, 0.123]); u /= np.linalg.norm(u); rows = []
    for i in range(len(c)):
        u = u - t[i] * np.dot(u, t[i]); u /= np.linalg.norm(u); w = np.cross(t[i], u); a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        rr = r[i] if hasattr(r, "__len__") else r
        rows.append(c[i] + rr * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w))
    V = np.vstack(rows + [c[:1], c[-1:]]); F = []; m = len(c); e0, e1 = m * n, m * n + 1
    for i in range(m - 1):
        for j in range(n):
            a, b, d, e = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
            F += [(a, b, e), (a, e, d)]
    for j in range(n): F += [(e0, (j + 1) % n, j), (e1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n)]
    return V, np.array(F)


# ------------------------------------------------------------------ dort silindir
Z4 = [-2.25, -0.75, 0.75, 2.25]; PH4 = [0, 540, 180, 360]     # atesleme sirasi 1-3-4-2
def build4():
    K = {}; cut = (0, 0.0); half = lambda a: a.trim_by_plane([-1, 0, 0], 0.0)
    blk = rbox(2.1, DECK - .95, 6.35, .06, (0, (DECK + .95) / 2, 0))
    bores = union([cyly(BORE, 4, 2).translate([0, 0, z]) for z in Z4])
    ja = union([cyly(.96, 1.12, 1.86).translate([0, 0, z]) for z in Z4]) - union([cyly(.74, 3, 1.86).translate([0, 0, z]) for z in Z4])
    solid = blk - bores
    K["blk4"] = part(half(solid - ja), "#8f99a3", 21, 0.4, cut)
    K["water4"] = part(half(ja.scale([.995, .99, .998])), "#2aa8ff", 0, 0.6)
    hd = rbox(2.1, .68, 6.35, .06, (0, DECK + .34, 0)); sub = []
    for z in Z4:
        sub += [cyly(.60, .16, DECK).translate([0, 0, z]), cyly(.09, 1.2, 3.0, 32).translate([0, 0, z])]
        for s in (-1, 1):
            p = bez((0, DECK + .02, z + s * VX), (0, DECK + .45, z + s * VX), (-.3, DECK + .40, z + s * VX), (-1.3, DECK + .40, z + s * VX)); sub += [tube(p, .165, 24), cyly(.05, 1, 3.2, 20).translate([0, 0, z + s * VX])]
    K["head4"] = part(half(hd - union(sub)), "#aab3bc", 21, 0.4, cut)
    cc = rbox(2.3, 2.1, 6.35, .08, (0, -.08, 0)) - box(2.0, 1.95, 6.05, (0, 0, 0))
    bulk = union([box(2.1, 1.0, .16, (0, .45, z)) for z in (-1.5, 0, 1.5)])
    K["case4"] = part(half((cc + bulk) - cylz(.21, 9)), "#c23b2e", 21, 0.5, cut, "#7a1f18")
    K["oil4"] = part(half(box(1.98, .30, 6.04, (0, -.82, 0))), "#e09a1c", 0, 0.9)
    web = C.batch_hull([C.circle(.26, 64).translate([0, R]), C.circle(.27, 64)]) + (C.circle(.66, 96) ^ poly([(-.75, -.05), (-.75, -.8), (.75, -.8), (.75, -.05), (.3, .12), (-.3, .12)]))
    ps = [cylz(.19, .95, z) for z in (-3.05, -1.5, 0, 1.5, 3.15)]
    for z, ph in zip(Z4, PH4):
        q = union([ext(web, .14, .20), ext(web, .14, -.20), cylz(.165, .5).translate([0, R, 0])]).translate([0, 0, z])
        ps.append(q.rotate([0, 0, -float(ph)]))
    K["crank4"] = part(union(ps), "#aab2ba", 20, 0.9)
    pul = lathe([(0, -.12), (.48, -.12), (.52, -.10), (.44, -.02), (.44, .02), (.52, .10), (.48, .12), (.30, .12), (.26, .06), (0, .06)], 80).rotate([90, 0, 0])
    K["pulley"] = part(pul, "#2f353b", 20, 0.8)
    # disaridan gorunen butun motor (arabaya takilan)
    cov = rbox(1.5, .55, 6.2, .22, (0, 3.55, 0)); ribs = union([rbox(1.54, .06, 5.6, .029, (0, y, 0)) for y in (3.42, 3.52, 3.62)])
    K["cover"] = part(cov + ribs, "#d8402f", 21, 0.8)
    K["blkfull"] = part(union([blk, rbox(2.3, 2.1, 6.35, .10, (0, -.08, 0)), union([rbox(2.22, .10, 6.4, .04, (0, y, 0)) for y in (1.25, 1.6, 1.95, 2.3)])]), "#7d8893", 21, 0.5)
    K["headfull"] = part(union([hd, union([hexbolt(.09, .09).translate([s * .9, 3.3, z]) for s in (-1, 1) for z in (-2.9, -1.5, 0, 1.5, 2.9)])]), "#c5ccd3", 21, 0.6)
    pi = []
    for z in Z4: pi.append(tube(np.vstack([bez((1.0, DECK + .35, z), (1.6, DECK + .35, z), (1.75, DECK + .2, z), (1.75, DECK - .4, z)), bez((1.75, DECK - .4, z), (1.75, .9, z), (1.75, .9, z * .4), (1.75, .3, z * .12))[1:]]), .17, 20))
    K["headers"] = part(union(pi + [tube([(1.75, .35, 0), (1.75, -.3, 0)], .26), tube(bez((1.75, -.3, 0), (1.75, -1.0, 0), (2.2, -1.0, -1.5), (2.2, -1.0, -3.6)), .22)]), "#d8b48a", 20, 0.8)
    K["carb"] = part(union([tube([(-1.0, DECK + .35, z), (-1.7, DECK + .5, z * .55)], .16, 20) for z in Z4] + [rbox(.6, .5, 3.0, .2, (-1.85, DECK + .5, 0)), cyly(.62, .34, DECK + 1.05).translate([-1.85, 0, 0])]), "#3f7fc4", 21, 0.7)
    fan = union([rbox(.26, .95, .05, .024, (0, .62, 0)).rotate([0, 28, 0]).rotate([0, 0, k * 60.0]) for k in range(6)] + [cylz(.24, .22)])
    K["fan"] = part(fan, "#f2b632", 0, 0.5)
    return K


# ------------------------------------------------------------------ araba, kabak, yol, agac...
def noise3(P, f, seed):
    r = np.random.RandomState(seed); s = np.zeros(len(P))
    for k in range(7):
        d = r.normal(size=3); d /= np.linalg.norm(d); s += np.sin(P @ d * f * r.uniform(.7, 1.5) + r.uniform(0, 6.28))
    return s / 7


def blob(rad, seed, nu=40, nv=24, amp=.12, f=5.0):
    th, ph = np.meshgrid(np.linspace(0, 2 * math.pi, nu, endpoint=False), np.linspace(0, math.pi, nv), indexing="ij")
    P = np.stack([np.sin(ph) * np.cos(th), np.cos(ph), np.sin(ph) * np.sin(th)], -1).reshape(-1, 3)
    P = P * (rad * (1 + amp * noise3(P, f, seed) * 2))[:, None]; F = []
    for i in range(nu):
        for j in range(nv - 1):
            a, b, c, d = i * nv + j, ((i + 1) % nu) * nv + j, ((i + 1) % nu) * nv + j + 1, i * nv + j + 1
            F += [(a, b, c), (a, c, d)]
    return P, np.array(F)


def merge(l):
    V, F, o = [], [], 0
    for v, f in l: V.append(v); F.append(f + o); o += len(v)
    return np.vstack(V), np.vstack(F)


def build_props():
    K = {}
    # tahta tezgah
    top = union([rbox(3.6, .12, .335, .025, (0, .74, -.86 + k * .345)) for k in range(6)])
    legs = union([rbox(.16, .72, .16, .03, (sx * 1.55, .34, sz * .75)) for sx in (-1, 1) for sz in (-1, 1)] + [rbox(3.2, .12, .10, .03, (0, .22, sz * .75)) for sz in (-1, 1)] + [rbox(.10, .12, 1.5, .03, (sx * 1.55, .60, 0)) for sx in (-1, 1)])
    K["bench"] = part(top, "#a9773f", 22, 0.2) + part(legs, "#7c5228", 22, 0.15)
    # araba: kasa, tekerlek
    fl = union([rbox(3.6, .09, .27, .02, (0, .78, -.70 + k * .28)) for k in range(6)])
    sd = union([rbox(2.3, .17, .07, .02, (-.62, .93 + k * .20, s * .82)) for k in range(3) for s in (-1, 1)] + [rbox(.07, .17, 1.6, .02, (x, .93 + k * .20, 0)) for k in range(3) for x in (-1.75, .52)])
    ps = union([rbox(.10, .82, .10, .025, (x, 1.10, s * .82)) for x in (-1.72, -.62, .50) for s in (-1, 1)] + [rbox(3.5, .16, .14, .03, (0, .66, s * .55)) for s in (-1, 1)] + [rbox(.2, .16, 1.5, .03, (x, .56, 0)) for x in (-1.2, 1.25)])
    K["cart"] = part(fl, "#b07c42", 22, 0.15) + part(sd, "#c08a4c", 22, 0.15) + part(ps, "#7c5228", 22, 0.15)
    rim = lathe([(.42, -.06), (.52, -.06), (.52, .06), (.42, .06)], 80).rotate([90, 0, 0]); hub = lathe([(0, -.13), (.10, -.13), (.13, -.06), (.13, .06), (.10, .13), (0, .13)], 40).rotate([90, 0, 0])
    spk = union([M.batch_hull([M.sphere(.035, 12).translate([0, .1, 0]), M.sphere(.026, 12).translate([0, .44, 0])]).rotate([0, 0, k * 30.0]) for k in range(12)])
    K["wheel"] = part(rim + hub + spk, "#8a5a2c", 22, 0.15) + part(lathe([(.515, -.065), (.55, -.065), (.55, .065), (.515, .065)], 80).rotate([90, 0, 0]), "#5b636b", 20, 0.8) + part(cylz(.055, .30), "#d9b45a", 20, 0.8)
    K["axle"] = part(cylz(.045, 1.9), "#5b636b", 20, 0.7)
    # kabak: dilimli
    nu, nv = 96, 28; th, ph = np.meshgrid(np.linspace(0, 2 * math.pi, nu, endpoint=False), np.linspace(0, math.pi, nv), indexing="ij")
    lob = 1 - .13 * (1 - np.abs(np.sin(th * 5))) ** 2.2 * np.sin(ph); rr = .5 * lob
    y = .38 * np.cos(ph) - .10 * np.exp(-(ph / .35) ** 2) + .06 * np.exp(-((math.pi - ph) / .35) ** 2)
    P = np.stack([rr * np.sin(ph) ** .8 * np.cos(th), y, rr * np.sin(ph) ** .8 * np.sin(th)], -1).reshape(-1, 3); F = []
    for i in range(nu):
        for j in range(nv - 1): a, b, c, d = i * nv + j, ((i + 1) % nu) * nv + j, ((i + 1) % nu) * nv + j + 1, i * nv + j + 1; F += [(a, b, c), (a, c, d)]
    s = bez((0, .22, 0), (0, .36, 0), (.03, .42, 0), (.13, .48, .02)); sv, sf = sweep(s, np.linspace(.055, .035, len(s)), 10)
    K["pumpkin"] = raw(P, F, "#ee7d16", 0, 0.45) + raw(sv, sf, "#5d7a2c", 0, .1)
    # benzin bidonu
    jc = rbox(.62, .80, .30, .06, (0, .40, 0)); ind = union([rbox(.05, .72, .03, .012, (0, 0, .155)).rotate([0, 0, a]).translate([0, .40, 0]) for a in (38.0, -38.0)])
    jc = jc + ind + union([tube([(-.20, .80, 0), (-.16, .90, 0), (.10, .90, 0), (.14, .80, 0)], .03, 16)])
    sp = tube([(.24, .78, 0), (.30, .92, 0), (.46, 1.02, 0)], [.05, .045, .035], 16)
    K["can"] = part(jc, "#d62828", 21, 0.6) + part(sp, "#2b2d30", 0, 0.5)
    # canak, tava, yumurta
    K["bowl"] = part(lathe([(0, 0), (.22, 0), (.26, .03), (.42, .22), (.46, .30), (.50, .31), (.50, .335), (.45, .335), (.38, .22), (.22, .06), (0, .05)]), "#aeb6bd", 20, 0.9)
    K["pan"] = part(lathe([(0, 0), (.62, 0), (.66, .03), (.76, .18), (.78, .18), (.78, .20), (.74, .20), (.63, .05), (0, .04)]) + tube([(.74, .15, 0), (1.05, .24, 0), (1.65, .27, 0)], [.05, .055, .07], 20), "#2c3035", 20, 0.8)
    a = np.linspace(0, 2 * math.pi, 90, endpoint=False); eg = C([np.stack([(.42 + .05 * np.sin(3 * a + .5) + .03 * np.sin(5 * a)) * np.cos(a), (.38 + .05 * np.sin(2 * a) + .03 * np.cos(7 * a)) * np.sin(a)], 1)])
    w = [M.extrude(eg.offset(-d, m3.JoinType.Round), h).rotate([-90, 0, 0]) for d, h in ((0, .015), (.015, .028), (.04, .038), (.08, .045))]
    K["egg"] = part(union(w), "#fffdf5", 0, 0.5, angle=70) + part(M.sphere(.15, 48).scale([1, .62, 1]).translate([.03, .045, 0]), "#ffb000", 0, 1.0)
    K["arrow"] = part(lathe([(0, 0), (.10, 0), (.10, .55), (.24, .55), (0, 1.0)], 48), "#20dcc8", 0, 0.5)
    # agac: govde + yaprak obekleri
    for q in range(3):
        r = np.random.RandomState(20 + q); tr = [sweep(bez((0, -.1, 0), (.02, .5, 0), (-.05, .9, .03), (.03, 1.6, 0)), np.linspace(.15, .07, 14), 14)]
        lv = [blob(.62, q, amp=.10)]; lv[0] = (lv[0][0] + [0, 2.0, 0], lv[0][1])
        for k in range(11):
            an = k * 2.4 + r.uniform(-.3, .3); y_ = r.uniform(1.35, 2.55); rad = .62 - .28 * abs(y_ - 1.8); c = np.array([rad * math.cos(an), y_, rad * math.sin(an)])
            v, f = blob(r.uniform(.34, .50), 50 * q + k, 30, 18, .12); lv.append((v * [1, .85, 1] + c, f))
            if k < 5: tr.append(sweep(bez((0, 1.0, 0), (0, 1.3, 0), c * [.5, .9, .5], c * [.8, .98, .8]), np.linspace(.06, .025, 14), 8))
        K[f"tree{q}"] = raw(*merge(tr), "#6f4b2c", 22, .05) + raw(*merge(lv), ["#4f9440", "#5fa044", "#3f8540"][q], 25, .04, 70)
    # citler, bulut
    K["fence"] = part(union([rbox(.10, .95, .10, .03, (0, .42, 0))] + [rbox(2.4, .10, .05, .02, (1.2, yy, 0)) for yy in (.45, .75)]), "#c9a06a", 22, .1)
    cl = [blob(1.0, 90, amp=.05)] + [(lambda b, c: (b[0] + c, b[1]))(blob(rd, 91 + i, 32, 18, .06), np.array(c)) for i, (rd, c) in enumerate([(.72, (1.0, -.15, .1)), (.66, (-1.05, -.18, 0)), (.55, (1.7, -.32, 0)), (.5, (-1.75, -.34, .1)), (.7, (.45, .35, -.3)), (.6, (-.5, .3, .3))])]
    K["cloud"] = raw(*merge(cl), "#ffffff", 0, 0.0, 70)
    # tepe (yukseklik alani) + yol
    xs = np.linspace(14, 78, 200); zs = np.linspace(-34, 34, 110); X, Z = np.meshgrid(xs, zs, indexing="ij"); Y = hill(X, Z) - .02
    V = np.stack([X, Y, Z], -1).reshape(-1, 3); nz = len(zs); F = []
    for i in range(len(xs) - 1):
        for j in range(nz - 1): a_, b_, c_, d_ = i * nz + j, i * nz + j + 1, (i + 1) * nz + j + 1, (i + 1) * nz + j; F += [(a_, b_, c_), (a_, c_, d_)]
    K["hill"] = raw(V, F, "#6f9a4a", 7, .05, 80)
    xs = np.linspace(6, 60, 300); zs = np.linspace(-1.35, 1.35, 9); X, Z = np.meshgrid(xs, zs, indexing="ij"); Z = Z * (1 + .06 * np.sin(X * 1.7) + .05 * np.sin(X * 3.1)); Y = hill(X, Z) + .035 - .05 * (np.abs(Z) > 1.2)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3); nz = 9; F = []
    for i in range(len(xs) - 1):
        for j in range(nz - 1): a_, b_, c_, d_ = i * nz + j, i * nz + j + 1, (i + 1) * nz + j + 1, (i + 1) * nz + j; F += [(a_, b_, c_), (a_, c_, d_)]
    K["road"] = raw(V, F, "#b08d62", 24, .03, 80)
    return K


HX0, HX1, HH = 24.0, 46.0, 8.0
def hill(x, z=0.0):
    x = np.asarray(x, float); z = np.asarray(z, float); u = np.clip((x - HX0) / (HX1 - HX0), 0, 1); e = np.clip((x - 52) / 20, 0, 1)
    h = HH * (u * u * (3 - 2 * u)) * (1 - e * e * (3 - 2 * e)); az = np.clip((np.abs(z) - 5) / 26, 0, 1)
    return h * (1 - az * az * (3 - 2 * az)) + .25 * np.sin(x * .35) * np.sin(z * .3) * np.clip((np.abs(z) - 2.5) / 6, 0, 1) * np.clip((x - 16) / 6, 0, 1)


# ------------------------------------------------------------------ cizim
class Kit:
    def __init__(self, E):
        self.E = E; self.m = {}; self.tr = []
        h = hashlib.md5(open(__file__, "rb").read()).hexdigest()[:12]; p = f"/tmp/mt/kit_{h}.pkl"
        if os.path.exists(p): K = pickle.load(open(p, "rb"))
        else:
            K = build(); os.makedirs("/tmp/mt", exist_ok=True); pickle.dump(K, open(p + str(os.getpid()), "wb")); os.replace(p + str(os.getpid()), p)
        self.camp = K.pop("_camp")
        for k, ps in K.items():
            o = []
            for P, Nn, col, mat, spec in ps:
                b = E.ctx.buffer(np.concatenate([P, Nn], 1).astype("f4").tobytes())
                o.append((E.ctx.vertex_array(E.prog, [(b, "3f 3f", "in_pos", "in_norm")]), E.ctx.vertex_array(E.sprog, [(b, "3f 12x", "in_pos")]), col, mat, spec))
            self.m[k] = o

    def draw(self, key, Mx, color=None, emissive=0.0, alpha=1.0, cast=True, only=None):
        E = self.E
        if alpha < 1.0:
            if E.mode != "shadow": self.tr.append(lambda: self._d(key, Mx, color, emissive, alpha, only))
            return
        if E.mode == "shadow":
            if cast:
                E.sprog["mvp"].write(np.ascontiguousarray((E.LVP @ Mx).T, dtype="f4").tobytes())
                for q in self.m[key]: q[1].render()
            return
        self._d(key, Mx, color, emissive, 1.0, only)

    def _d(self, key, Mx, color, emissive, alpha, only):
        E = self.E; p = E.prog; Mx = np.asarray(Mx, float)
        p["mvp"].write(np.ascontiguousarray((E.VP @ Mx).T, dtype="f4").tobytes()); p["model"].write(np.ascontiguousarray(Mx.T, dtype="f4").tobytes())
        p["nmat"].write(np.ascontiguousarray(np.linalg.inv(Mx[:3, :3]), dtype="f4").tobytes())
        p["emissive"].value = float(emissive); p["alpha"].value = float(alpha); E.ctx.front_face = "ccw"
        if alpha < 1.0: E.ctx.enable(moderngl.BLEND); E.msaa.depth_mask = False
        for i, (v, _, col, mat, spec) in enumerate(self.m[key]):
            p["color"].value = tuple(srgb(color if color is not None and (only is None or only == i) else col)); p["mat"].value = mat; p["spec"].value = spec; v.render()
        if alpha < 1.0: E.ctx.disable(moderngl.BLEND); E.msaa.depth_mask = True
        E.ctx.front_face = "cw"

    def soft(self, shape, Mx, color, alpha, emissive=1.0):
        """saydam ilkel (gaz, duman, alev): opaklar bitince cizilir."""
        E = self.E
        if E.mode != "shadow": self.tr.append(lambda: E.draw(shape, Mx, color, emissive=emissive, alpha=min(.999, alpha * (1.35 if shape == "sphere" else 1)), depth_write=False, cast=False, mat=30 if shape == "sphere" else 0))

    def flush(self):
        for f in self.tr: f()
        self.tr = []

    # --- kinematik
    @staticmethod
    def py(th): return R * math.cos(th) + math.sqrt(L * L - (R * math.sin(th)) ** 2)      # piston pimi yuksekligi
    def lift(self, a):
        """kam acisi a: 0 = burun tam asagi. Duz itici kaldirma miktari."""
        P = self.camp; s, c = math.sin(a), math.cos(a)
        return max(0.0, float((P[:, 0] * s + P[:, 1] * c).max()) - 0.14)

    def moving(self, Mx, th, piston=True, crank=True, rod=True):
        if crank: self.draw("crank", Mx @ Rz(-th)); self.draw("cranknut", Mx @ Rz(-th))
        self.slider(Mx, th, piston, rod)

    def slider(self, Mx, th, piston=True, rod=True):
        px, pyy = R * math.sin(th), R * math.cos(th); y = self.py(th)
        if rod:
            Mr = Mx @ T(px, pyy, 0) @ Rz(math.atan2(px, y - pyy)); self.draw("rod", Mr); self.draw("rodbush", Mr)
        if piston: self.piston(Mx @ T(0, y, 0))

    def piston(self, Mx, pin=True):
        self.draw("piston", Mx); self.draw("rings", Mx)
        if pin: self.draw("wpin", Mx)

    def valves(self, Mx, cyc, drop=0.0, cams=True, zdir=False):
        """cyc: 0..720 derece. Emme x=-, egzoz x=+. zdir: supaplar z boyunca (4 silindir)."""
        for s, pk in ((-1, 90.0), (1, 630.0)):
            a = math.radians((cyc - pk) / 2.0); lf = self.lift(a)
            B = Mx @ (T(0, 0, s * VX) if zdir else T(s * VX, 0, 0)); D = B @ T(0, drop * (1.0 + .25 * s), 0)
            self.draw("valve", D @ T(0, DECK + .02 - lf, 0)); h = (VY - .10 - lf) - 3.31
            self.draw("spring", D @ T(0, 3.31, 0) @ Sc(1, h / .40, 1))
            if cams: self.draw("cam", B @ T(0, VY + .16 + drop * 1.8, 0) @ Rz(math.pi - a), color="#2f6fd0" if s < 0 else "#d9601e")

"""Federal Signal Thunderbolt 1003T tarzi uyari sireni (kodla kurulmus 3B model, hazir model yok).
Parcalar: rotator tabani + disli kutusu, ufleyici (volut govde + giris halkasi + motor), yukselti kanali,
siren tamburu (kanalli govde, iki sira port, valf kutulari), siren motoru (kanatli), kare korna (yuvarlak bogazdan
kare agza genisleyen, ic yuzlu, agiz halkali, kusakli). Hepsi motorun add_mesh yoluyla (CCW yuzler).
Kullanim: s = Siren(eng); s.draw(M, head=aci)   M = direk ucunun dunya matrisi, model +z'ye bakar."""
import math
import numpy as np
from engine3d import T, S, Rx, Ry, Rz


def _hex(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)] + [1.0])


def _fix(A, B, C, D, nA, nB, nC, nD):
    V = np.stack([A, B, C, A, C, D], 1)
    N = np.stack([nA, nB, nC, nA, nC, nD], 1)
    for t in (0, 3):
        fn = np.cross(V[:, t + 1] - V[:, t], V[:, t + 2] - V[:, t])
        nn = N[:, t] + N[:, t + 1] + N[:, t + 2]
        bad = (fn * nn).sum(1) < 0
        a = V[bad, t + 1].copy(); b = V[bad, t + 2].copy()
        V[bad, t + 1] = b; V[bad, t + 2] = a
        a = N[bad, t + 1].copy(); b = N[bad, t + 2].copy()
        N[bad, t + 1] = b; N[bad, t + 2] = a
    return V.reshape(-1, 3), N.reshape(-1, 3)


def _part(V, N, col, name=""):
    return dict(v=V.astype("f4"), n=N.astype("f4"), uv=np.zeros((len(V), 2), "f4"), tex=None, col=_hex(col), name=name)


def xf(parts, M):
    M = np.asarray(M, float); R = M[:3, :3]
    nm = np.linalg.inv(R).T
    out = []
    for p in parts:
        v = (R @ p["v"].T).T + M[:3, 3]
        n = (nm @ p["n"].T).T; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        q = dict(p); q["v"] = v.astype("f4"); q["n"] = n.astype("f4"); out.append(q)
    return out


def lathe(profile, col, seg=72, sharp=40, name=""):
    """profile: [(r, y)] alttan uste, DISARIDAN bakinca saga yuruyen kontur (kapali govde: eksenden basla, eksende bitir)."""
    pr = np.array(profile, float); K = len(pr) - 1
    d = pr[1:] - pr[:-1]; L = np.linalg.norm(d, axis=1, keepdims=True)
    keep = L[:, 0] > 1e-9
    nseg = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(L, 1e-12)
    n0 = nseg.copy(); n1 = nseg.copy(); cs = math.cos(math.radians(sharp))
    for k in range(K - 1):
        if keep[k] and keep[k + 1] and (nseg[k] * nseg[k + 1]).sum() > cs:
            a = nseg[k] + nseg[k + 1]; a /= np.linalg.norm(a); n1[k] = a; n0[k + 1] = a
    th = np.linspace(0, 2 * math.pi, seg + 1); c, s = np.cos(th), np.sin(th)
    i = np.arange(seg); j = i + 1
    Vs = []; Ns = []
    for k in range(K):
        if not keep[k]: continue
        (r0, y0), (r1, y1) = pr[k], pr[k + 1]
        P = lambda r, y, ii: np.stack([r * c[ii], np.full(len(ii), y), r * s[ii]], 1)
        NN = lambda n, ii: np.stack([n[0] * c[ii], np.full(len(ii), n[1]), n[0] * s[ii]], 1)
        v, n = _fix(P(r0, y0, i), P(r0, y0, j), P(r1, y1, j), P(r1, y1, i), NN(n0[k], i), NN(n0[k], j), NN(n1[k], j), NN(n1[k], i))
        Vs.append(v); Ns.append(n)
    return _part(np.concatenate(Vs), np.concatenate(Ns), col, name)


def quad_grid(P, N, col, wrap_v=False, name=""):
    """P,N: (M,K,3). M boyunca sarar; K boyunca (wrap_v ise) sarar."""
    M, K = P.shape[:2]
    m = np.arange(M)[:, None]; k = np.arange(K if wrap_v else K - 1)[None, :]
    m1 = (m + 1) % M; k1 = (k + 1) % K
    m = np.broadcast_to(m, (M, k.shape[1])); m1 = np.broadcast_to(m1, m.shape); kk = np.broadcast_to(k, m.shape); k1 = np.broadcast_to(k1, m.shape)
    g = lambda A, a, b: A[a.ravel(), b.ravel()]
    V, Nn = _fix(g(P, m, kk), g(P, m1, kk), g(P, m1, k1), g(P, m, k1), g(N, m, kk), g(N, m1, kk), g(N, m1, k1), g(N, m, k1))
    return _part(V, Nn, col, name)


def _grid_normals(P, outward_axis_z=True, inward=False):
    du = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    dv = np.gradient(P, axis=1)
    N = np.cross(du, dv); N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    rad = P.copy(); rad[..., 2] = 0
    if (N * rad).sum() < 0: N = -N
    return -N if inward else N


def horn_curves(L=1.55, r0=0.17, w1=0.64, h1=0.58, nz=44, nm=120, off=0.0, zmin=0.0, zmax=1.0):
    z = np.linspace(zmin, zmax, nz)
    f = z ** 1.7
    w = r0 + (w1 - r0) * f + off; h = r0 + (h1 - r0) * f + off
    sm = z * z * (3 - 2 * z); p = 2.0 + 5.2 * sm
    th = np.linspace(0, 2 * math.pi, nm, endpoint=False)
    c = np.cos(th)[:, None]; s = np.sin(th)[:, None]
    e = (2.0 / p)[None, :]
    X = np.sign(c) * np.abs(c) ** e * w[None, :]
    Y = np.sign(s) * np.abs(s) ** e * h[None, :]
    Z = np.broadcast_to((z * L)[None, :], X.shape)
    return np.stack([X, Y, Z], 2)


def tube_loop(curve, rad, col, na=14, name=""):
    """Kapali egri (M,3) boyunca yuvarlak kesitli boru (agiz halkasi). Egri z=sabit duzlemde."""
    M = len(curve); T_ = np.roll(curve, -1, 0) - np.roll(curve, 1, 0); T_ /= np.linalg.norm(T_, axis=1, keepdims=True)
    zh = np.array([0, 0, 1.0]); R = np.cross(T_, zh); R /= np.linalg.norm(R, axis=1, keepdims=True)
    cen = curve.mean(0)
    sgn = np.sign(((curve - cen) * R).sum(1).mean()); R *= sgn
    a = np.linspace(0, 2 * math.pi, na, endpoint=False)
    Nn = np.cos(a)[None, :, None] * R[:, None, :] + np.sin(a)[None, :, None] * zh[None, None, :]
    P = curve[:, None, :] + Nn * rad
    return quad_grid(P, Nn, col, wrap_v=True, name=name)


def horn_parts(col_out="#e3a912", col_in="#7d5d0a", col_band="#cf9610", L=1.55, t=0.022):
    parts = []
    out = horn_curves(L=L)
    parts.append(quad_grid(out, _grid_normals(out), col_out, name="korna_dis"))
    inn = horn_curves(L=L, off=-t)
    parts.append(quad_grid(inn, _grid_normals(inn, inward=True), col_in, name="korna_ic"))
    # agiz kenari (duz halka) ve bogaz kenari
    for ks, nz_ in ((-1, 1.0), (0, -1.0)):
        A = out[:, ks]; B = inn[:, ks]
        P = np.stack([A, B], 1); Nn = np.zeros_like(P); Nn[..., 2] = nz_
        parts.append(quad_grid(P, Nn, col_out, name="korna_kenar"))
    # agiz boru halkasi (kivrilmis kenar) + kusaklar
    mouth = out[:, -1] * 1.0
    parts.append(tube_loop(mouth + np.array([0, 0, 0.0]), 0.034, "#d29c12", name="korna_agiz"))
    for z0, z1, off in ((0.30, 0.37, 0.016), (0.62, 0.68, 0.018), (0.86, 0.91, 0.016)):
        g = horn_curves(L=L, off=off, zmin=z0, zmax=z1, nz=6)
        parts.append(quad_grid(g, _grid_normals(g), col_band, name="kusak"))
        for ks, nz_ in ((0, -1.0), (-1, 1.0)):
            gi = horn_curves(L=L, off=0.0, zmin=z0, zmax=z1, nz=6)
            P = np.stack([g[:, ks], gi[:, ks]], 1); Nn = np.zeros_like(P); Nn[..., 2] = nz_
            parts.append(quad_grid(P, Nn, col_band))
    return parts


def fin_profile(r, y0, y1, nfin, depth=0.022, w=0.5, cap=0.05):
    """Kanatli motor govdesi profili, y0<y1, y0 ucu kapali (kapakli). Alttan uste, disari sagda."""
    pr = [(0, y0 - cap), (r - depth - 0.04, y0 - cap), (r - depth, y0)]
    for i in range(nfin):
        a = y0 + (y1 - y0) * (i + 0.5) / nfin; hw = (y1 - y0) / nfin * w / 2
        pr += [(r - depth, a - hw * 1.4), (r, a - hw), (r, a + hw), (r - depth, a + hw * 1.4)]
    pr += [(r - depth, y1), (0, y1)]
    return pr


class Siren:
    def __init__(self, eng, horn_len=1.55):
        self.eng = eng
        Rz90 = Rx(math.pi / 2)            # lathe y ekseni -> z ekseni (ileri)
        Rx90 = Rz(-math.pi / 2)           # y -> x ekseni
        P = {}
        # --- rotator (direk basi) ---
        P["rot"] = [lathe([(0, 0), (0.46, 0), (0.46, 0.06), (0.40, 0.10), (0.36, 0.20), (0.34, 0.30), (0, 0.30)], "#5a6168", name="rotator"),
                    lathe([(0, 0.30), (0.34, 0.30), (0.34, 0.33), (0.30, 0.34), (0, 0.34)], "#3b4046")]
        # --- ufleyici (blower): yatay eksen = x ---
        r_b = 0.34
        blw = [lathe([(0, -0.20), (0.30, -0.20), (r_b - 0.03, -0.17), (r_b, -0.12), (r_b, 0.12), (r_b - 0.03, 0.17), (0.30, 0.20), (0, 0.20)], "#7b8791", name="ufleyici_govde"),
               lathe([(0.10, 0.20), (0.24, 0.20), (0.27, 0.26), (0.20, 0.34), (0.15, 0.40), (0.15, 0.43), (0.10, 0.43), (0.10, 0.31), (0, 0.31)], "#4b545c", name="ufleyici_giris"),
               lathe(fin_profile(0.19, -0.62, -0.20, 9), "#2f4a3b", name="ufleyici_motor"),
               lathe([(0, -0.73), (0.07, -0.73), (0.07, -0.67), (0, -0.67)], "#8a8f94")]
        P["blw"] = xf(blw, Rx90)
        P["ped"] = [lathe([(0, 0), (0.34, 0), (0.34, 0.12), (0.28, 0.14), (0, 0.14)], "#4b545c", name="kaide"),
                    lathe([(0, 0.0), (0.36, 0.0), (0.36, 0.03), (0, 0.03)], "#2f3439")]
        # --- yukselti kanali (blower -> tambur) ---
        P["duct"] = [lathe([(0.15, 0), (0.15, 0.42)], "#6c7780", name="kanal"),
                     lathe([(0.19, 0.0), (0.19, 0.05), (0.15, 0.05)], "#4b545c"), lathe([(0.15, 0.37), (0.19, 0.37), (0.19, 0.42)], "#4b545c")]
        # --- siren tamburu (rotor govdesi), eksen = z ---
        dr = 0.38
        prof = [(0, -0.12), (dr - 0.03, -0.12), (dr, -0.09), (dr, 0.0)]
        for i in range(5):
            y = 0.04 + i * 0.075
            prof += [(dr, y), (dr - 0.012, y + 0.012), (dr - 0.012, y + 0.05), (dr, y + 0.062)]
        prof += [(dr, 0.46), (dr + 0.045, 0.46), (dr + 0.045, 0.52), (dr, 0.52), (dr - 0.10, 0.56), (0.20, 0.58), (0.20, 0.60), (0.15, 0.60), (0.15, 0.55), (0, 0.55)]
        dr_parts = [lathe(prof, "#9aa5ad", name="tambur")]
        P["drum"] = xf(dr_parts, Rz90)
        # --- siren motoru (arkada, kanatli) ---
        mt = [lathe(fin_profile(0.27, -0.78, -0.12, 16, depth=0.03), "#2f4a3b", name="siren_motor"),
              lathe([(0, -0.89), (0.07, -0.89), (0.07, -0.83), (0, -0.83)], "#8a8f94")]
        P["motor"] = xf(mt, Rz90)
        # --- korna ---
        P["horn"] = xf(horn_parts(L=horn_len), T(0, 0, 0.60))
        self.horn_len = horn_len
        for k, parts in P.items():
            eng.add_mesh("siren_" + k, parts, np.eye(4))
        self.keys = list(P)

    def draw(self, M, head=0.0, fan=0.0, detail=True):
        eng = self.eng; M = np.asarray(M, float)
        eng.draw_mesh("siren_rot", M, spec=0.25)
        H = M @ T(0, 0.34, 0) @ Ry(head)
        # donen kafa: kayis kasnagi + uc parca
        if detail:
            eng.draw("cyl", H @ T(0.0, 0.015, 0) @ S(0.50, 0.03, 0.50), "#30353a", spec=0.2)
        eng.draw_mesh("siren_ped", H, spec=0.3)
        B = H @ T(0, 0.49, 0.02)          # ufleyici merkezi
        eng.draw_mesh("siren_blw", B, spec=0.35)
        eng.draw_mesh("siren_duct", H @ T(0, 0.49, 0.02) @ T(0, 0.34, 0), spec=0.3)
        D = H @ T(0, 1.24, 0.02)          # tambur merkezi
        eng.draw_mesh("siren_drum", D, spec=0.45)
        eng.draw_mesh("siren_motor", D, spec=0.2)
        eng.draw_mesh("siren_horn", D, spec=0.55)
        if detail:
            for i in range(6):   # ufleyici girisinde donen kanatlar
                eng.draw("box", B @ Rz(-math.pi / 2) @ T(0, 0.345, 0) @ Ry(fan + i * math.pi / 3) @ T(0.05, 0, 0) @ S(0.10, 0.012, 0.034), "#c9ced2", spec=0.4)
        if detail:
            self.drum_detail(D, B)

    def drum_detail(self, D, B=None):
        eng = self.eng
        if True:
            dr = 0.38
            # iki sira port (delik) yuvasi: tambur govdesinde koyu dikdortgenler (ust sira 5/6, alt sira 4/5 port orani)
            for ring, (n, zc) in enumerate(((24, 0.185), (30, 0.285))):
                for i in range(n):
                    a = 2 * math.pi * (i + 0.5) / n
                    eng.draw("box", D @ Rz(a) @ T(dr - 0.004, 0, zc) @ S(0.02, 0.06, 0.05) , "#15181b", spec=0.05)
            # valf (solenoid) kutulari + kablo
            for sgn_ in (-1, 1):
                eng.draw("box", D @ T(sgn_ * 0.41, 0.12, 0.30) @ S(0.12, 0.22, 0.16), "#2d3034", spec=0.3)
                eng.draw("cyl", D @ T(sgn_ * 0.41, 0.26, 0.30) @ S(0.05, 0.07, 0.05), "#b0b5ba", spec=0.5)
            # flans cıvataları (tambur on kenari)
            for i in range(18):
                a = 2 * math.pi * i / 18
                eng.draw("cyl", D @ Rz(a) @ T(0.40, 0, 0.49) @ Rx(math.pi / 2) @ S(0.03, 0.09, 0.03), "#bfc4c8", spec=0.6)
            # ufleyici cıvataları
            for i in range(14 if B is not None else 0):
                a = 2 * math.pi * i / 14
                eng.draw("cyl", B @ Rz(-math.pi / 2) @ T(0, 0.205, 0) @ Ry(a) @ T(0.29, 0, 0) @ S(0.035, 0.035, 0.035), "#bfc4c8", spec=0.6)

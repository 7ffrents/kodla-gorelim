"""Ortak 3B karakter/uzuv yardimcilari (Bolum 12'den ayrildi). person() (Mh, Mt) dondurur."""
import math
import numpy as np
from engine3d import T, S, Rx, Ry, Rz

SKIN, SHIRT, PANTS, SHOE, HAIR = "#ffcf9e", "#ff5d73", "#3d5a80", "#1f2433", "#2b2118"

def line(e, p0, p1, r, color, emissive=0.0):
    p0 = np.array(p0, float); p1 = np.array(p1, float)
    d = p1 - p0; L = np.linalg.norm(d)
    if L < 1e-6: return
    y = np.array([0, 1.0, 0]); v = d / L
    ax = np.cross(y, v); s = np.linalg.norm(ax)
    if s < 1e-6:
        R = np.eye(4) if v[1] > 0 else Rx(math.pi)
    else:
        ax /= s; ang = math.atan2(s, float(np.dot(y, v)))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R3 = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)
        R = np.eye(4); R[:3, :3] = R3
    e.draw("cyl", T(*((p0 + p1) / 2)) @ R @ S(2 * r, L, 2 * r), color, emissive)

def ik2(hx, hy, fx, fy, l1, l2, fwd=True):
    dx, dy = fx - hx, fy - hy
    d = max(1e-3, min(math.hypot(dx, dy), (l1 + l2) * 0.999))
    th = math.atan2(dx, -dy)
    A = math.acos(max(-1, min(1, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d))))
    B = math.acos(max(-1, min(1, (l2 * l2 + d * d - l1 * l1) / (2 * l2 * d))))
    return (th + A, th - B) if fwd else (th - A, th + B)

def limb(e, M, joint, a1, a2, l1, l2, r, c1, c2=None, hand=None):
    """Iki parcali uzuv: mutlak aci a1 (ust), a2 (alt); eklem noktasi joint (M uzayinda)."""
    c2 = c2 or c1
    M1 = M @ T(*joint) @ Rz(a1)
    e.draw("cyl", M1 @ T(0, -l1 / 2, 0) @ S(2 * r, l1, 2 * r), c1)
    e.draw("sphere", M1 @ T(0, 0, 0) @ S(2.2 * r), c1)
    M2 = M1 @ T(0, -l1, 0) @ Rz(a2 - a1)
    e.draw("cyl", M2 @ T(0, -l2 / 2, 0) @ S(2 * r * 0.92, l2, 2 * r * 0.92), c2)
    e.draw("sphere", M2 @ T(0, 0, 0) @ S(2.2 * r), c2)
    e.draw("sphere", M2 @ T(0, -l2, 0) @ S(2.5 * r), hand or SKIN)
    return M2 @ T(0, -l2, 0)

def person(e, M, hip_y, lean, head, legs, arms, face=None, puff=1.0, t=0.0, shirt=SHIRT, leg_l=0.46, eyes=1.0):
    """Profil karakter, +x'e bakar. legs=((a1,a2),(a1,a2)) (z=+0.14 ve -0.14), arms=(...) ayni."""
    Mt = M @ T(0, hip_y, 0) @ Rz(lean)
    e.draw("cyl", Mt @ T(0, 0.48, 0) @ S(0.64, 0.95, 0.56), shirt)
    e.draw("sphere", Mt @ T(0, 0.02, 0) @ S(0.64, 0.4, 0.56), PANTS)
    # bacaklar (kalcadan, M uzayinda degil govde disinda: kalca = hip_y)
    for k, zz in enumerate((0.15, -0.15)):
        a1, a2 = legs[k]
        end = limb(e, M, (0, hip_y, zz), a1, a2, leg_l, leg_l, 0.115, PANTS, PANTS, SHOE)
        e.draw("rbox", end @ T(0.12, -0.05, 0) @ S(0.42, 0.18, 0.22), SHOE, spec=0.35)
        e.draw("rbox", end @ T(0.12, -0.13, 0) @ S(0.44, 0.05, 0.23), "#e8e8ee", cast=False)
    # kollar govdeye bagli
    if arms is not None:
        for k, zz in enumerate((0.36, -0.36)):
            if arms[k][0] == "ik":   # ("ik", (x,y,z) dunya hedefi)
                sh = (Mt @ np.array([0, 0.88, zz, 1.0]))[:3]
                arm3(e, sh, arms[k][1], 0.4, 0.38, 0.085, shirt, SKIN)
                continue
            a1, a2 = arms[k]
            limb(e, Mt, (0, 0.88, zz), a1 - lean, a2 - lean, 0.4, 0.38, 0.085, shirt, SKIN, SKIN)
    e.draw("cyl", Mt @ T(0.0, 1.0, 0) @ S(0.24, 0.2, 0.24), SKIN)
    e.draw("sphere", Mt @ T(0.0, 0.96, 0) @ S(0.72, 0.18, 0.6), shirt)   # yaka
    Mh = Mt @ T(0.0, 1.05, 0) @ Rz(head)
    e.draw("sphere", Mh @ T(0.03, 0.2, 0) @ S(0.68 * puff, 0.7, 0.66 * puff), SKIN, spec=0.25)
    e.draw("sphere", Mh @ T(-0.07, 0.5, 0) @ S(0.72, 0.3, 0.7), HAIR, spec=0.35)
    e.draw("sphere", Mh @ T(0.16, 0.52, 0) @ S(0.34, 0.2, 0.5), HAIR, spec=0.35)     # kahkul
    e.draw("sphere", Mh @ T(-0.18, 0.62, 0) @ S(0.22, 0.16, 0.3), HAIR, spec=0.35)   # tutam
    for zz in (0.34, -0.34):
        e.draw("sphere", Mh @ T(-0.03, 0.2, zz) @ S(0.13, 0.17, 0.07), SKIN)         # kulak
        e.draw("sphere", Mh @ T(-0.03, 0.2, zz * 1.06) @ S(0.07, 0.1, 0.04), "#f2a98a")
    for zz in (0.14, -0.14):
        if eyes > 0.25:
            e.draw("sphere", Mh @ T(0.26 * puff, 0.26, zz) @ S(0.17, 0.17 * eyes, 0.17), "#ffffff", spec=0.5)
            e.draw("sphere", Mh @ T(0.33 * puff, 0.26, zz) @ S(0.09, 0.09 * eyes, 0.09), "#101018", spec=0.6)
            e.draw("sphere", Mh @ T(0.37 * puff, 0.29, zz + 0.015) @ S(0.03), "#ffffff", 1.0, cast=False)
        else:   # kapali goz: ince cizgi
            e.draw("rbox", Mh @ T(0.33 * puff, 0.25, zz) @ S(0.05, 0.03, 0.17), "#3b2a24", cast=False)
        e.draw("rbox", Mh @ T(0.27 * puff, 0.4, zz) @ Rx(0.0) @ Rz(-0.12) @ S(0.05, 0.035, 0.15), HAIR, cast=False)  # kas
    e.draw("sphere", Mh @ T(0.37 * puff, 0.17, 0) @ S(0.1, 0.1, 0.1), "#f2a98a")     # burun
    mo = 0.04 if face is None else face
    e.draw("rbox", Mh @ T(0.31 * puff, 0.07, 0) @ S(0.05, mo, 0.2), "#7a1f2b", cast=False)
    for zz in (0.19, -0.19):
        e.draw("sphere", Mh @ T(0.29 * puff, 0.13, zz) @ S(0.08, 0.06, 0.05), "#ff9aa2", cast=False)  # yanak
    return Mh

def arm3(e, sh, tg, l1=0.4, l2=0.38, r=0.085, c1=SHIRT, c2=SKIN, pole=(0, -1, 0.35)):
    """Iki parcali kol, dunya koordinatlarinda omuz->hedef. Uzaksa kol (karikatur) uzar. Doner: el konumu."""
    sh = np.array(sh, float); tg = np.array(tg, float)
    dv = tg - sh; dn = np.linalg.norm(dv)
    if dn < 1e-6: return sh
    u = dv / dn
    s = max(1.0, dn / (0.98 * (l1 + l2)))
    a1, a2 = l1 * s, l2 * s
    dd = min(dn, 0.999 * (a1 + a2))
    a = (a1 * a1 - a2 * a2 + dd * dd) / (2 * dd)
    h = math.sqrt(max(0.0, a1 * a1 - a * a))
    p = np.array(pole, float); p = p - u * np.dot(p, u)
    p = p / max(1e-6, np.linalg.norm(p))
    elbow = sh + u * a + p * h
    hand = sh + u * dd
    line(e, sh, elbow, r, c1); e.draw("sphere", T(*elbow) @ S(2.2 * r), c1)
    line(e, elbow, hand, r * 0.92, c2); e.draw("sphere", T(*hand) @ S(2.5 * r), c2)
    return hand

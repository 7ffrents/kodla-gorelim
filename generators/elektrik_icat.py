"""Bolum 12 (3B, komedi): "Elektrigin sinirli ama sabaha kadar oyun istiyorsun: nasil icat edersin?"
Her cozum yeni bir sorun cikarir: pedal -> spor, hamster -> sendika, ruzgar -> uflemek.
Kullanim:  python elektrik_icat.py <cikti_klasoru> [--prev] [--still SAHNE_ZAMANI cikti.png]
  --prev : 540x960 hizli onizleme (HUD yine 1080x1920 uzerine cizilir)
Ses: tools/tts.py (fahrettin, dolgun) + tools/music.py (rahat) + numpy SFX. Her sey ozgun/sentez."""
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools")); sys.path.insert(0, str(HERE))
from tts import synth  # noqa: E402
import music  # noqa: E402
from engine3d import Engine, T, S, Rx, Ry, Rz, post  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PREV = "--prev" in sys.argv
STILL = None
if "--still" in sys.argv:
    i = sys.argv.index("--still"); STILL = (float(sys.argv[i + 1]), sys.argv[i + 2])
TMP = Path("/tmp/elek"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 12
RW, RH = (540, 960) if PREV else (1080, 1920)

# ---------------- anlatim (komik) ----------------
SCENES = [
    ["Sabahtan akşama kadar bilgisayar oynamak istiyorsun.", "Ama elektriğin sınırlı. Pilin yüzde beş."],
    ["Çözüm: pedal çevir, elektrik üret!", "Harika fikir. Tek sorun, artık oyun oynamıyorsun, spor yapıyorsun."],
    ["O zaman bir hamster al, o çalışsın.", "Hamster bir hafta sonra sendika kurdu. Zam istiyor."],
    ["Rüzgar türbini kur! Rüzgar yok.", "Neyse, kendin üflersin."],
    ["Sekiz saat elektrik ürettin. Beş dakika oyun oynadın.", "Bu oyun değil, vardiya.", "Sen olsan ne icat ederdin? Yorumlara yaz."],
]
CAPS = SCENES  # ekran yazisi = soylenen cumle

def load_wav(p):
    out = TMP / (p.stem + "_44.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(p), "-ar", str(SR), "-ac", "1", str(out)], check=True)
    with wave.open(str(out)) as w:
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return raw.astype(np.float32) / 32768.0

clips = []   # (sahne, cumle, ses, baslangic)
cursor = 0.45
scene_start = []
for si, sents in enumerate(SCENES):
    scene_start.append(0.0 if si == 0 else cursor - 0.25)
    for ci, tx in enumerate(sents):
        wp = TMP / f"s{si}_{ci}.wav"
        if not wp.exists():
            synth(tx, wp, "fahrettin", "dolgun")
        a = load_wav(wp)
        clips.append(dict(scene=si, text=tx, audio=a, start=cursor, dur=len(a) / SR))
        cursor += len(a) / SR + (0.40 if ci == len(sents) - 1 else 0.16)
TOTAL = cursor + 1.6
NFR = int(TOTAL * FPS)
scene_end = scene_start[1:] + [TOTAL]
for c in clips:
    print(f"s{c['scene']} {c['start']:.1f}-{c['start'] + c['dur']:.1f}  {c['text']}")
print("toplam", round(TOTAL, 1), "sn")

# ---------------- 3B yardimcilar ----------------
def sc_of(t):
    for i in range(len(SCENES) - 1, -1, -1):
        if t >= scene_start[i]:
            return i
    return 0

def ease(x):
    x = max(0.0, min(1.0, x)); return x * x * (3 - 2 * x)

SKIN, SHIRT, PANTS, SHOE, HAIR = "#ffcf9e", "#ff5d73", "#3d5a80", "#1f2433", "#2b2118"
XS = [0, 12, 24, 36, 48]  # istasyon x ofsetleri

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

def blob(e, x, z, r, a=0.3):
    return  # gercek golge haritasi var

def room(e, cx, wallcol, rugcol, wall_w=11.0, rug_w=6.5, rug_d=4.5, wall_z=-2.4, wall_h=7.2, deco=0, rug_x=None):
    rug_x = cx if rug_x is None else rug_x
    e.draw("rbox", T(cx, wall_h / 2 - 0.1, wall_z) @ S(wall_w, wall_h, 0.2), wallcol, mat=2, spec=0.05)
    e.draw("rbox", T(cx, 0.22, wall_z + 0.16) @ S(wall_w, 0.44, 0.14), "#f4efe6", spec=0.2)
    e.draw("cyl", T(rug_x, 0.045, 0) @ S(rug_w, 0.09, rug_d), rugcol, mat=3, spec=0.0)
    e.draw("cyl", T(rug_x, 0.095, 0) @ S(rug_w * 0.96, 0.02, rug_d * 0.96), rugcol, mat=3, spec=0.0, cast=False)
    wz = wall_z + 0.14
    # pencere
    wx = cx + wall_w * 0.33
    e.draw("rbox", T(wx, 4.5, wz) @ S(2.3, 2.7, 0.14), "#f4efe6")
    e.draw("box", T(wx, 4.5, wz + 0.08) @ S(2.0, 2.4, 0.03), "#bfe6ff", 0.95)
    e.draw("rbox", T(wx, 4.5, wz + 0.1) @ S(0.07, 2.4, 0.05), "#f4efe6")
    e.draw("rbox", T(wx, 4.5, wz + 0.1) @ S(2.0, 0.07, 0.05), "#f4efe6")
    # poster
    px = cx - wall_w * 0.30
    e.draw("rbox", T(px, 4.6, wz) @ S(1.5, 2.0, 0.07), "#fff7e6")
    cols = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2"]
    e.draw("sphere", T(px, 4.95 - 0.1 * deco, wz + 0.05) @ S(0.8, 0.8, 0.06), cols[deco % 4])
    e.draw("rbox", T(px, 4.05, wz + 0.05) @ S(1.1, 0.18, 0.05), cols[(deco + 1) % 4])
    # saksi bitkisi
    qx = cx - wall_w * 0.43
    e.draw("cyl", T(qx, 0.4, wall_z + 1.0) @ S(0.8, 0.8, 0.8), "#c1664a")
    e.draw("cyl", T(qx, 0.82, wall_z + 1.0) @ S(0.7, 0.06, 0.7), "#3b2a1a")
    for k in range(5):
        a = k * 1.256
        e.draw("sphere", T(qx + 0.3 * math.cos(a), 1.3 + 0.1 * (k % 2), wall_z + 1.0 + 0.3 * math.sin(a)) @ S(0.55, 0.8, 0.45), "#3fa65b" if k % 2 else "#2f8f4a")
    e.draw("sphere", T(qx, 1.55, wall_z + 1.0) @ S(0.6, 0.8, 0.6), "#52bf6c")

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

def person(e, M, hip_y, lean, head, legs, arms, face=None, puff=1.0, t=0.0, shirt=SHIRT, leg_l=0.46):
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
    for k, zz in enumerate((0.36, -0.36)):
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
        e.draw("sphere", Mh @ T(0.26 * puff, 0.26, zz) @ S(0.17), "#ffffff", spec=0.5)
        e.draw("sphere", Mh @ T(0.33 * puff, 0.26, zz) @ S(0.09), "#101018", spec=0.6)
        e.draw("sphere", Mh @ T(0.37 * puff, 0.29, zz + 0.015) @ S(0.03), "#ffffff", 1.0, cast=False)
        e.draw("rbox", Mh @ T(0.27 * puff, 0.4, zz) @ Rx(0.0) @ Rz(-0.12) @ S(0.05, 0.035, 0.15), HAIR, cast=False)  # kas
    e.draw("sphere", Mh @ T(0.37 * puff, 0.17, 0) @ S(0.1, 0.1, 0.1), "#f2a98a")     # burun
    mo = 0.04 if face is None else face
    e.draw("rbox", Mh @ T(0.31 * puff, 0.07, 0) @ S(0.05, mo, 0.2), "#7a1f2b", cast=False)
    for zz in (0.19, -0.19):
        e.draw("sphere", Mh @ T(0.29 * puff, 0.13, zz) @ S(0.08, 0.06, 0.05), "#ff9aa2", cast=False)  # yanak
    return Mh

# ---------------- masa + bilgisayar ----------------
def game_screen(e, c, sc, t, bright=1.0, dead=False):
    cx, cy, cz = c
    bg = np.array([0.10, 0.12, 0.35]) * 255 * bright
    e.draw("box", T(cx, cy, cz) @ S(1.74 * sc, 1.04 * sc, 0.02 * sc), tuple(bg.astype(int)), 1.0)
    if dead:
        return
    rng = np.random.default_rng(3)
    for i in range(9):  # dusen meteorlar
        px = (rng.random() - .5) * 1.5; ph = rng.random()
        py = 0.5 - ((t * 0.5 + ph) % 1.0) * 1.0
        e.draw("box", T(cx + px * sc, cy + py * sc, cz + 0.02 * sc) @ Rz(t * 2 + i) @ S(0.11 * sc, 0.11 * sc, 0.02 * sc),
               tuple((np.array([255, 150, 60]) * bright).astype(int)), 1.0)
    sx = math.sin(t * 1.7) * 0.6
    e.draw("box", T(cx + sx * sc, cy - 0.4 * sc, cz + 0.025 * sc) @ S(0.2 * sc, 0.12 * sc, 0.02 * sc),
           tuple((np.array([80, 230, 255]) * bright).astype(int)), 1.0)
    e.draw("box", T(cx + sx * sc, cy - 0.3 * sc, cz + 0.025 * sc) @ S(0.06 * sc, 0.16 * sc, 0.02 * sc),
           tuple((np.array([80, 230, 255]) * bright).astype(int)), 1.0)

def desk_pc(e, M, t, bright=1.0, dead=False, led="#4cffb0"):
    e.draw("rbox", M @ T(1.5, 1.35, 0) @ S(3.0, 0.14, 1.3), "#a9794f", spec=0.3)
    for xx in (0.2, 2.8):
        e.draw("rbox", M @ T(xx, 0.67, 0) @ S(0.12, 1.34, 1.2), "#7a5336")
    e.draw("rbox", M @ T(1.5, 1.05, -0.5) @ S(2.7, 0.08, 0.1), "#7a5336")
    # monitor: taban, boyun, cerceve, ekran
    e.draw("cyl", M @ T(1.55, 1.44, -0.1) @ S(0.7, 0.06, 0.45), "#2b363c", spec=0.4)
    e.draw("rbox", M @ T(1.55, 1.78, -0.16) @ S(0.16, 0.7, 0.1), "#37474f", spec=0.4)
    e.draw("rbox", M @ T(1.55, 2.4, -0.15) @ S(1.95, 1.25, 0.12), "#1e272c", spec=0.5)
    game_screen(e, (M @ np.array([1.55, 2.4, -0.07, 1.0]))[:3], M[0, 0], t, bright, dead)
    # klavye + fare
    e.draw("rbox", M @ T(1.2, 1.46, 0.35) @ S(1.1, 0.07, 0.38), "#3c4a52", mat=4, spec=0.3)
    e.draw("rbox", M @ T(2.0, 1.46, 0.36) @ S(0.14, 0.06, 0.22), "#3c4a52", spec=0.4)
    # kasa + havalandirma + isik
    e.draw("rbox", M @ T(2.6, 1.86, -0.2) @ S(0.5, 0.9, 0.7), "#546e7a", spec=0.35)
    for k in range(4):
        e.draw("rbox", M @ T(2.6, 1.6 + 0.09 * k, 0.16) @ S(0.34, 0.025, 0.03), "#2b363c", cast=False)
    e.draw("sphere", M @ T(2.6, 2.2, 0.16) @ S(0.07), led, 1.0)

# ---------------- istasyonlar ----------------
def st_A(e, xs, t, u):
    M = T(xs, 0, 0)
    room(e, xs + 1.3, "#2a3470", "#3f4d9a", 11, 6.5, 4.5, deco=0, rug_x=xs + 1.2)
    # pil bitmeye yakin: ekran titrer / soner
    low = 0.55 + 0.45 * (math.sin(t * 7.0) > -0.2)
    desk_pc(e, M, t, bright=low, dead=False, led="#ff3b3b")
    blob(e, xs - 0.55, 0, 0.7); blob(e, xs + 1.5, 0, 1.6)
    # sandalye
    e.draw("box", M @ T(-0.6, 0.6, 0) @ S(0.85, 0.1, 0.85), "#455a64")
    e.draw("box", M @ T(-1.0, 1.15, 0) @ S(0.1, 1.1, 0.85), "#455a64")
    e.draw("cyl", M @ T(-0.6, 0.3, 0) @ S(0.12, 0.6, 0.12), "#263238")
    typ = math.sin(t * 14) * 0.08
    person(e, M @ T(-0.55, 0.0, 0), 0.72, -0.06, -0.02 + 0.05 * math.sin(t * 2.0),
           legs=((1.5, 0.0), (1.5, 0.0)),
           arms=((1.15 + typ, 1.55 - typ), (1.15 - typ, 1.55 + typ)))
    e.draw_mesh("fridge", M @ T(4.1, 0, -1.7) @ Ry(math.pi - 0.25))
    e.draw_mesh("shelf", M @ T(-2.4, 0, -1.9) @ Ry(0.15))
    e.draw_mesh("coke", M @ T(2.2, 1.42, 0.3) @ Ry(0.5))
    e.draw_mesh("cat", M @ T(0.45, 1.42, 0.0) @ Ry(0.5) @ S(0.55))

def pedal_pos(phi, cx, cy, R=0.26):
    return cx + R * math.cos(phi), cy + R * math.sin(phi)

def st_B(e, xs, t, u, dur):
    M = T(xs, 0, 0)
    room(e, xs + 1.0, "#2a7a62", "#36a07f", 11, 6.5, 4.5, deco=1)
    tired = ease((u - 0.45 * dur) / (0.45 * dur))
    spd = 9.0 - 5.5 * tired
    phi = spd * u - 0.0
    # bisiklet
    cxb, cyb = 0.2, 0.62
    for wx in (-0.95, 0.95):
        e.draw("torus", M @ T(wx, cyb, 0) @ Rx(math.pi / 2) @ S(1.1), "#22272e")
        for k in range(3):
            e.draw("box", M @ T(wx, cyb, 0) @ Rz(phi * 0.9 + k * math.pi / 3) @ S(1.1, 0.03, 0.03), "#b0bec5")
    line(e, (xs + -0.95, cyb, 0), (xs + cxb, cyb, 0), 0.05, "#ffb703")
    line(e, (xs + cxb, cyb, 0), (xs + -0.05, 1.2, 0), 0.05, "#ffb703")
    line(e, (xs + -0.05, 1.2, 0), (xs + -0.95, cyb, 0), 0.05, "#ffb703")
    line(e, (xs + cxb, cyb, 0), (xs + 0.85, 1.55, 0), 0.05, "#ffb703")
    line(e, (xs + 0.95, cyb, 0), (xs + 0.85, 1.55, 0), 0.05, "#ffb703")
    line(e, (xs + 0.85, 1.55, 0), (xs + 0.85, 1.7, 0), 0.04, "#ffb703")
    e.draw("box", M @ T(0.85, 1.74, 0) @ S(0.1, 0.08, 0.7), "#22272e")
    e.draw("box", M @ T(-0.1, 1.24, 0) @ S(0.5, 0.1, 0.3), "#22272e")
    # pedallar
    pa = pedal_pos(phi, cxb, cyb); pb = pedal_pos(phi + math.pi, cxb, cyb)
    for p, zz in ((pa, 0.2), (pb, -0.2)):
        e.draw("box", M @ T(p[0], p[1], zz) @ S(0.22, 0.06, 0.16), "#eceff1")
    line(e, (xs + cxb, cyb, 0.2), (xs + pa[0], pa[1], 0.2), 0.03, "#cfd8dc")
    line(e, (xs + cxb, cyb, -0.2), (xs + pb[0], pb[1], -0.2), 0.03, "#cfd8dc")
    # surucu
    hipx, hipy = -0.12, 1.34
    la = ik2(hipx, hipy, pa[0] - 0.05, pa[1] + 0.12, 0.52, 0.52)
    lb = ik2(hipx, hipy, pb[0] - 0.05, pb[1] + 0.12, 0.52, 0.52)
    lean = 0.3 + 0.55 * tired
    handx, handy = 0.82 - hipx, 1.78
    # kollar: omuz (lean ile) yaklasik -> el gidon
    sh = (hipx + math.sin(lean) * 0.88 * -1 + 0.0, hipy + math.cos(lean) * 0.88)
    sh = (hipx + 0.88 * math.sin(lean), hipy + 0.88 * math.cos(lean))
    aa = ik2(sh[0], sh[1], 0.85, 1.74, 0.4, 0.38, fwd=False)
    person(e, M @ T(hipx, 0, 0), hipy, -lean, -0.1 - 0.7 * tired,
           legs=((la[0], la[1]), (lb[0], lb[1])),
           arms=((aa[0], aa[1]), (aa[0], aa[1])),
           face=0.09 + 0.1 * tired, leg_l=0.52)
    # ter damlalari
    for i in range(7):
        ph = (u * 1.2 + i / 7.0) % 1.0
        e.draw("sphere", M @ T(0.18 + 0.3 * math.sin(i * 2.1) + 0.5 * ph, 2.75 - 1.4 * ph * ph - 0.1 * i % 0.3, 0.35) @ S(0.09 + 0.07 * tired),
               "#8fd8ff", 0.4)
    e.draw_mesh("armchair", M @ T(-3.0, 0, -1.0) @ Ry(0.6))
    e.draw_mesh("cat", M @ T(-3.0, 0.55, -1.0) @ Ry(0.5) @ S(0.9))
    e.draw_mesh("tv", M @ T(1.0, 3.4, -2.2) @ Ry(math.pi / 2))
    e.draw_mesh("pepsi", M @ T(1.9, 0, 1.3) @ Ry(1.0))
    e.draw_mesh("mouse", M @ T(-2.2, 0, 1.1) @ Ry(0.8))
    # PC
    desk_pc(e, M @ T(2.1, 0, -0.2) @ S(0.82), t, bright=0.5 + 0.5 * (1 - tired * 0.6))
    line(e, (xs + cxb, cyb - 0.12, 0.0), (xs + 3.3, 0.2, 0.7), 0.02, "#ff9f1c", 0.5)
    line(e, (xs + 3.3, 0.2, 0.7), (xs + 3.7, 0.5, 0.2), 0.02, "#ff9f1c", 0.5)

def hamster(e, M, t, run=1.0, upright=0.0, bounce=0.0, sign=False):
    b = 0.04 * math.sin(t * 16) * run + bounce
    Mb = M @ T(0, b, 0) @ Rz(upright * 1.35)
    e.draw("sphere", Mb @ S(0.72, 0.52, 0.55), "#f4a261")
    e.draw("sphere", Mb @ T(0.14, -0.05, 0.0) @ S(0.5, 0.36, 0.5), "#ffe8c2")
    e.draw("sphere", Mb @ T(0.34, 0.09, 0) @ S(0.44, 0.4, 0.42), "#f4a261")
    for zz in (0.17, -0.17):
        e.draw("sphere", Mb @ T(0.3, 0.3, zz) @ S(0.16, 0.18, 0.08), "#e07a5f")
        e.draw("sphere", Mb @ T(0.52, 0.14, zz * 0.6) @ S(0.075), "#101018")
    e.draw("sphere", Mb @ T(0.56, 0.06, 0) @ S(0.08), "#ff8fa3")
    e.draw("sphere", Mb @ T(0.32, 0.27, 0) @ S(0.44, 0.26, 0.42), "#ffd60a")   # kask
    for k, (lx, lz) in enumerate(((0.18, 0.2), (0.18, -0.2), (-0.15, 0.2), (-0.15, -0.2))):
        a = math.sin(t * 16 + k * math.pi) * 0.6 * run
        e.draw("cyl", Mb @ T(lx, -0.28, lz) @ Rz(a) @ T(0, -0.05, 0) @ S(0.1, 0.22, 0.1), "#e07a5f")

SIGN = None

def st_C(e, xs, t, u, dur):
    global SIGN
    M = T(xs, 0, 0)
    room(e, xs + 1.0, "#a1642a", "#c88a4a", 11, 6.5, 4.5, deco=2)
    tS = 0.5 * dur
    strike = ease((u - tS) / 0.9)
    ang = 7.5 * (min(u, tS) + (0.35 * (1 - math.exp(-(u - tS) * 3.0)) if u > tS else 0.0))
    R = 1.25; cx, cy = -0.3, 1.5; hs = 1.5
    e.draw("torus", M @ T(cx, cy, 0) @ Rx(math.pi / 2) @ S(2.5), "#c0c8d0")
    for k in range(8):
        e.draw("box", M @ T(cx, cy, 0) @ Rz(-ang + k * math.pi / 4) @ S(2.5, 0.05, 0.05), "#aab4be")
    for dx in (-0.95, 0.95):                     # arka destek (hayvani saklamasin)
        line(e, (xs + cx, cy, -0.5), (xs + cx + dx, 0.05, -0.5), 0.07, "#6d4c41")
    line(e, (xs + cx, cy, -0.5), (xs + cx, cy, 0.0), 0.05, "#6d4c41")
    # hamster: tekerlegin icinde kosar; grevde disari cikip pankart tutar
    inside_y = cy - R + 0.09 + 0.44 * hs
    out = ease(strike * 1.3)
    hx = cx + 2.15 * out
    hy = inside_y + (0.44 * hs - (inside_y - 0.0)) * out + 0.5 * math.sin(math.pi * min(1.0, out)) * (1 - out) * 2
    hy = inside_y * (1 - out) + 0.44 * hs * out + 0.7 * math.sin(math.pi * min(1.0, strike * 1.3))
    run = 1.0 - ease(strike * 3.0)
    ham3d(e, M @ T(hx, hy - 0.62, 0), t, run=run, upright=out, size=0.95)
    blob(e, xs + cx, 0, 1.3); blob(e, xs + hx, 0, 0.6 if out > 0.5 else 0.01, 0.3)
    SIGN = None
    if strike > 0.75:
        sy = hy + 1.15 * ease((strike - 0.75) / 0.25) + 0.05 * math.sin(t * 10)
        line(e, (xs + hx, hy + 0.7, 0.2), (xs + hx, sy + 0.9, 0.2), 0.04, "#d7ccc8")
        e.draw("box", M @ T(hx, sy + 1.25, 0.2) @ S(1.7, 0.85, 0.06), "#e63946")
        e.draw("box", M @ T(hx, sy + 1.25, 0.24) @ S(1.58, 0.73, 0.04), "#fffaf0")
        SIGN = (xs + hx, sy + 1.25, 0.3)
    e.draw_mesh("dtable", M @ T(-3.0, 0, -0.8) @ S(0.75))
    for k_, (cn, dx) in enumerate((("coke", -0.45), ("pepsi", 0.0), ("sprite", 0.45))):
        e.draw_mesh(cn, M @ T(-3.0 + dx * 0.9, 1.28, -0.8) @ Ry(2.0 + k_))
    e.draw_mesh("cat", M @ T(-3.0, 0, -1.9) @ Ry(0.3))
    e.draw_mesh("mouse", M @ T(-2.3, 1.28, -0.5) @ Ry(0.6) @ S(0.5))
    # PC
    desk_pc(e, M @ T(2.4, 0, -0.2) @ S(0.82), t, bright=0.35 + 0.65 * run)
    line(e, (xs + cx + 0.95, 0.12, -0.5), (xs + 3.6, 0.2, 0.7), 0.02, "#ff9f1c", 0.5)
    line(e, (xs + 3.6, 0.2, 0.7), (xs + 4.0, 0.5, 0.2), 0.02, "#ff9f1c", 0.5)

def turbine(e, M, t, theta, scale=1.0):
    e.draw("cyl", M @ T(0, 1.8 * scale, 0) @ S(0.3 * scale, 3.6 * scale, 0.3 * scale), "#eceff1")
    e.draw("box", M @ T(0.0, 3.7 * scale, 0) @ S(0.8 * scale, 0.45 * scale, 0.45 * scale), "#cfd8dc")
    hub = M @ T(-0.5 * scale, 3.7 * scale, 0)
    e.draw("sphere", hub @ S(0.35 * scale), "#ef476f")
    for k in range(3):
        R = Rx(theta + k * 2 * math.pi / 3)
        e.draw("box", hub @ R @ T(-0.05 * scale, 0.9 * scale, 0) @ S(0.1 * scale, 1.8 * scale, 0.3 * scale), "#f8f9fa")

def st_D(e, xs, t, u, dur):
    M = T(xs, 0, 0)
    room(e, xs + 1.0, "#4a90bd", "#5db57c", 13, 8.0, 5.5, wall_h=7.4, deco=3)
    f = 1.3
    gust = 3.0 + 2.6 * math.cos(2 * math.pi * f * u)
    theta = 3.0 * u + 2.6 * math.sin(2 * math.pi * f * u) / (2 * math.pi * f)
    turbine(e, M @ T(2.4, 0, 0), t, theta)
    dizzy = ease((u - 0.6 * dur) / 0.35)
    puff = 1.0 + 0.12 * max(0.0, math.cos(2 * math.pi * f * u)) * (1 - dizzy)
    sway = 0.18 * math.sin(t * 5) * dizzy
    person(e, M @ T(-0.9, 0, 0) @ Rz(sway), 0.9, 0.0, 0.18 * dizzy * math.sin(t * 6),
           legs=((0.0, 0.0), (0.0, 0.0)), arms=((0.35, 0.5), (0.2, 0.5)),
           face=0.16 * (1 - dizzy) + 0.05, puff=puff)
    sway2 = 0.05 * math.sin(t * 1.3)
    e.draw_mesh("man", M @ T(-3.0, 0, -0.9) @ Ry(0.9 + sway2), spec=0.1)
    # ruzgar cizgileri
    for i in range(9):
        ph = (u * 1.3 + i / 9.0) % 1.0
        e.draw("box", M @ T(-0.05 + 2.0 * ph, 2.15 + 1.4 * ((i * 0.37) % 1.0), 0.08 * (i % 3 - 1)) @ S(0.55, 0.035, 0.035), "#ffffff",
               0.8, 0.9 * (1 - ph) if ph < 1 else 0.0)
    # yildizlar (bas donmesi)
    if dizzy > 0.05:
        for k in range(4):
            a = t * 5 + k * math.pi / 2
            e.draw("sphere", M @ T(-0.9 + 0.5 * math.cos(a), 3.35, 0.5 * math.sin(a)) @ S(0.14 * dizzy), "#ffd60a", 1.0)
    # PC
    desk_pc(e, M @ T(3.4, 0, 0.1) @ S(0.74), t, bright=0.4 + 0.6 * (gust / 5.6))
    line(e, (xs + 2.4, 0.1, 0.3), (xs + 3.7, 0.2, 0.6), 0.02, "#ff9f1c", 0.5)

def st_E(e, xs, t, u, dur):
    M = T(xs, 0, 0)
    room(e, xs + 1.3, "#4a3680", "#6a52a8", 15, 9.5, 7.0, wall_z=-3.6, wall_h=8.4, deco=0, rug_x=xs + 1.3)
    # arka siradaki uretim hatti
    th = 4.0 * t
    # mini bisiklet
    Mb = M @ T(-2.9, 0, -2.2) @ S(0.6)
    for wx in (-0.95, 0.95):
        e.draw("torus", Mb @ T(wx, 0.62, 0) @ Rx(math.pi / 2) @ S(2.0), "#22272e")
        e.draw("box", Mb @ T(wx, 0.62, 0) @ Rz(th * 1.5) @ S(1.0, 0.04, 0.04), "#b0bec5")
    line(e, (xs - 2.9 - 0.57, 0.37, -2.2), (xs - 2.9 + 0.12, 0.37, -2.2), 0.03, "#ffb703")
    line(e, (xs - 2.9 + 0.12, 0.37, -2.2), (xs - 2.9 + 0.5, 0.93, -2.2), 0.03, "#ffb703")
    # mini hamster carki
    Mh = M @ T(-0.4, 0, -2.3) @ S(0.6)
    e.draw("torus", Mh @ T(0, 1.55, 0) @ Rx(math.pi / 2) @ S(2.5), "#c0c8d0")
    e.draw("box", Mh @ T(0, 1.55, 0) @ Rz(-th * 1.4) @ S(2.5, 0.05, 0.05), "#aab4be")
    ham3d(e, Mh @ T(0.1, 0.45, 0), t, run=1.0, size=0.9)
    # mini turbin
    turbine(e, M @ T(4.3, 0, -2.4), t, th * 1.2, scale=0.62)
    # masa + oyun
    ph = ease((u - 0.8) / (dur - 1.0 if dur > 1.0 else 1.0))
    desk_pc(e, M @ T(1.5, 0, 0.3) @ S(1.0), t, bright=1.0)
    # yere yigilmis karakter
    rot = Rz(math.pi / 2)
    person(e, M @ T(0.9, 0.38, 1.6) @ rot, 0.9, 0.0, -0.15, legs=((0.1, 0.1), (0.25, 0.2)),
           arms=((0.4, 0.2), (0.6, 0.3)), face=0.03)
    e.draw_mesh("fridge", M @ T(5.4, 0, -2.7) @ Ry(math.pi - 0.2))
    e.draw_mesh("armchair", M @ T(-3.9, 0, -0.5) @ Ry(0.6))
    e.draw_mesh("cat", M @ T(-3.9, 0.55, -0.5) @ Ry(0.5) @ S(0.9))
    for cn, (px_, pz_, ry_) in zip(("coke", "pepsi", "sprite", "pepper"), ((2.6, 1.7, 0.3), (3.3, 2.3, 1.2), (1.6, 2.5, 2.2), (-0.8, 2.4, 0.7))):
        e.draw_mesh(cn, M @ T(px_, 0, pz_) @ Ry(ry_))
    # "z z z" baloncuklari
    for k in range(3):
        pp = (t * 0.6 + k / 3.0) % 1.0
        e.draw("sphere", M @ T(-1.3 + 0.5 * pp, 1.2 + 1.3 * pp, 1.8) @ S(0.1 + 0.22 * pp), "#ffffff", 0.6, 0.85 * (1 - pp), False)

# ---------------- kamera ----------------
PAN = [1.6, 1.6, 1.8, 1.6, 1.8]
CAMS = [
    (lambda x: (x + 0.2, 3.2, 12.8), lambda x: (x + 0.4, 1.7, 0.0), 46),
    (lambda x: (x + 0.4, 3.2, 12.8), lambda x: (x + 0.6, 1.7, 0.0), 46),
    (lambda x: (x + 0.2, 3.3, 13.2), lambda x: (x + 0.4, 1.7, 0.0), 46),
    (lambda x: (x - 0.6, 3.4, 12.8), lambda x: (x - 0.4, 1.8, 0.0), 46),
    (lambda x: (x - 0.8, 3.9, 14.5), lambda x: (x - 0.6, 1.8, 0.0), 46),
]
CAM = [(np.array(c[0](XS[i])), np.array(c[1](XS[i])), c[2]) for i, c in enumerate(CAMS)]

def cam_at(t):
    si = sc_of(t)
    cur = CAM[si]
    if si > 0:
        a = ease((t - (scene_start[si] - 0.2)) / 0.9)
        if a < 1.0:
            prev = (CAM[si - 1][0] + np.array([PAN[si - 1] + 0.0, 0, -0.8]), CAM[si - 1][1] + np.array([PAN[si - 1], 0, 0]), CAM[si - 1][2])
            # tum kamerayi sirayla dolas: onceki -> simdiki (yay: biraz yukari)
            eye = prev[0] * (1 - a) + cur[0] * a; tgt = prev[1] * (1 - a) + cur[1] * a
            eye = eye + np.array([0, 2.0 * math.sin(math.pi * a), 3.0 * math.sin(math.pi * a)])
            return eye, tgt, 44
    # hafif el titremesi / yavas yaklasma
    k = (t - scene_start[si]) / max(scene_end[si] - scene_start[si], 1e-3)
    dx = PAN[si] * ease(k)
    eye = cur[0] + np.array([dx + 0.12 * math.sin(t * 0.7), 0.1 * math.sin(t * 0.9), -0.8 * k])
    return eye, cur[1] + np.array([dx, 0, 0]), cur[2]

# ---------------- HUD ----------------
FD = "/usr/share/fonts/truetype/dejavu/"
def font(sz, bold=True):
    return ImageFont.truetype(FD + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), sz)
INK = (240, 244, 255); AMBER = (251, 191, 36)
FB = {}
def fnt(sz):
    if sz not in FB: FB[sz] = font(sz)
    return FB[sz]
def center(d, y, text, f, fill, x0=0, x1=W, stroke=0, sfill=(0, 0, 0)):
    w = d.textlength(text, font=f)
    d.text(((x0 + x1) / 2 - w / 2, y), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=sfill)

TITLES = [("ELEKTRİĞİN SINIRLI", "ama sabaha kadar oyun istiyorsun"),
          ("ÇÖZÜM 1: PEDAL", "elektrik bedava, bacaklar senin"),
          ("ÇÖZÜM 2: HAMSTER", "iş gücü: 1 hamster"),
          ("ÇÖZÜM 3: RÜZGAR", "rüzgar: yok · üfleyen: sen"),
          ("SONUÇ", "bu oyun değil, vardiya")]

def battery_level(t):
    s0, s1, s2, s3, s4 = scene_start
    def lerp(a, b, x): return a + (b - a) * ease(x)
    if t < s1: return 5.0
    if t < s2: return lerp(5, 62, (t - s1) / (s2 - s1 - 0.8))
    if t < s3:
        u = (t - s2) / (s3 - s2); return 62 + 14 * ease(u / 0.5) - 26 * ease((u - 0.55) / 0.2)
    if t < s4: return lerp(50, 100, (t - s3) / (s4 - s3 - 0.6))
    return 100.0

def hud(img, t, e):
    d = ImageDraw.Draw(img)
    si = sc_of(t)
    # ust bant
    band = Image.new("RGBA", (W, 400), (10, 12, 26, 150))
    img.paste(band, (0, 0), band)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((270, 36, 810, 92), 28, fill=(30, 41, 80), outline=AMBER, width=3)
    center(d, 46, f"KODLA GÖRELİM · BÖLÜM {BOLUM}", font(31), AMBER)
    ti, su = TITLES[si]
    center(d, 112, ti, fnt(84), INK, stroke=3)
    center(d, 214, su, fnt(40), AMBER, stroke=2)
    # pil
    lv = battery_level(t)
    bx, by, bw, bh = 300, 292, 420, 72
    col = (235, 64, 64) if lv < 25 else ((250, 190, 40) if lv < 70 else (74, 222, 128))
    d.rounded_rectangle((bx, by, bx + bw, by + bh), 16, outline=(230, 235, 250), width=5, fill=(20, 24, 44))
    d.rectangle((bx + bw, by + 20, bx + bw + 14, by + bh - 20), fill=(230, 235, 250))
    fw = int((bw - 14) * lv / 100)
    if fw > 2:
        d.rounded_rectangle((bx + 7, by + 7, bx + 7 + fw, by + bh - 7), 10, fill=col)
    center(d, by + 10, f"ELEKTRİK %{int(round(lv))}", fnt(40), (255, 255, 255), x0=bx, x1=bx + bw, stroke=3)
    # oyun suresi sayaci (sonuc sahnesi)
    if si == 4:
        a = ease((t - scene_start[4] - 0.8) / 1.6)
        mins = int(a * 5); secs = int((a * 5 - mins) * 60) if a < 1 else 0
        d.rounded_rectangle((300, 378, 780, 448), 18, fill=(26, 18, 52), outline=(251, 113, 133), width=4)
        center(d, 386, f"OYUN SÜRESİ {mins}:{secs:02d}", fnt(44), (251, 113, 133), x0=300, x1=780)
        if a >= 1:
            center(d, 466, "ÜRETİM: 8 SAAT", fnt(46), (74, 222, 128), stroke=2)
    # altyazi (konusulan cumle)
    for c in clips:
        if c["start"] - 0.05 <= t <= c["start"] + c["dur"] + 0.25:
            lines = wrap(c["text"], fnt(58), 900)
            y0 = 1440 - (len(lines) - 1) * 32
            for i, ln in enumerate(lines):
                center(d, y0 + i * 70, ln, fnt(58), (255, 255, 255), stroke=5, sfill=(8, 10, 24))
            break
    # ekranda yerinde yazilar
    overlays(d, t, e)
    # sonda yarin bagi
    if t > TOTAL - 4.2:
        center(d, 575, "YARIN 06:00 · BÖLÜM 13", fnt(52), (56, 189, 248), stroke=3)
    return img

def wrap(text, f, maxw):
    words = text.split(); lines = []; cur = ""
    d = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    for w_ in words:
        tr = (cur + " " + w_).strip()
        if d.textlength(tr, font=f) <= maxw:
            cur = tr
        else:
            lines.append(cur); cur = w_
    lines.append(cur)
    return lines

def world_text(d, e, p, text, size_w, color, stroke=4):
    x, y = e.project(p)
    x2, y2 = e.project((p[0] + size_w, p[1], p[2]))
    px = abs(x2 - x) * (W / RW)
    f = fnt(max(14, int(px / (0.64 * len(text)))))
    xx = x * (W / RW); yy = y * (H / RH)
    w = d.textlength(text, font=f)
    d.text((xx - w / 2, yy - f.size * 0.6), text, font=f, fill=color, stroke_width=stroke, stroke_fill=(20, 20, 30))

def overlays(d, t, e):
    si = sc_of(t)
    if si == 0:
        x = XS[0]
        if math.sin(t * 7.0) > -0.2:
            world_text(d, e, (x + 1.55, 2.4, -0.04), "DÜŞÜK PİL", 1.5, (255, 80, 80), 5)
    if si == 2:
        s = scene_start[2]; u = t - s
        dur = scene_end[2] - s
        if SIGN is not None:
            world_text(d, e, SIGN, "ZAM!", 1.35, (200, 20, 40), 3)

# ---------------- cizim ----------------
eng = Engine(RW, RH)

# ---------------- sahibin verdigi 3B modeller ----------------
import glbload  # noqa: E402
UP = "/mnt/user-data/uploads/"
APT = UP + "b08c1e3c-studio_apartment_vray_baked_textures_included.glb"
CANS = UP + "f3173f51-soda_cans_-_classic_355ml__free_download.glb"

def loadprop(key, path, size, axis=1, only=None, skip=None):
    parts = glbload.load_parts(path, only=only, skip=skip)
    lo, hi = glbload.bounds(parts); ext = hi - lo
    eng.add_mesh(key, parts, S(size / ext[axis]) @ T(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2))

loadprop("ham", UP + "f23bf6d0-hamster.glb", 2.0, axis=2)
loadprop("cat", UP + "b3a82bf6-macdonald.glb", 1.7)
loadprop("mouse", UP + "b319aaaa-macdonald_mouse.glb", 1.2)
loadprop("fridge", UP + "bbddf52b-commercial_drink_fridge.glb", 3.4)
loadprop("man", UP + "07c86f80-my_story_has_no_end_shirt.glb", 2.8)
for _k, _o in (("coke", ["Coca-Cola.001", "Coca-Cola_PullTab"]), ("pepsi", ["Pepsi.001", "Pepsi_PullTab"]),
               ("sprite", ["Sprite.001", "Sprite_PullTab"]), ("pepper", ["Dr_Pepper_Dr", "Dr_Pepper_PullTab"])):
    loadprop(_k, CANS, 0.75, only=_o)
loadprop("armchair", APT, 1.5, only=["armchair_"])
loadprop("dtable", APT, 1.7, only=["dining_table"])
loadprop("dchair", APT, 1.5, only=["stul_sidenie001"])
loadprop("tv", APT, 2.0, only=["Box008", "tv_glass"])
loadprop("shelf", APT, 5.2, only=["stellaj2"])

def ham3d(e, M, t, run=1.0, upright=0.0, size=1.0):
    b = 0.05 * abs(math.sin(t * 9)) * run
    e.draw_mesh("ham", M @ T(0, b, 0) @ Rz(upright * 0.45 + 0.06 * math.sin(t * 9) * run) @ Ry(math.pi / 2) @ S(size * 1.3), tint=(1.5, 1.25, 1.0), spec=0.1)

def world(t, tx=0.0):
    eng.draw("rbox", T(24, -0.2, -2) @ S(120, 0.4, 40), "#b98a5e", mat=1, spec=0.25)
    near = lambda i: abs(XS[i] + 1.0 - tx) < 14.0
    if near(0): st_A(eng, XS[0], t, t - scene_start[0])
    if near(1): st_B(eng, XS[1], t, t - scene_start[1], scene_end[1] - scene_start[1])
    if near(2): st_C(eng, XS[2], t, t - scene_start[2], scene_end[2] - scene_start[2])
    if near(3): st_D(eng, XS[3], t, t - scene_start[3], scene_end[3] - scene_start[3])
    if near(4): st_E(eng, XS[4], t, t - scene_start[4], scene_end[4] - scene_start[4])

def render(t):
    si = sc_of(t); s0 = scene_start[si]; dur = scene_end[si] - s0; u = t - s0
    eye, tgt, fov = cam_at(t)
    eng.shadow_begin((tgt[0] + 0.5, 1.2, 0.0), 9.5)
    world(t, tgt[0])
    eng.begin(eye, tgt, fov, "#12142a")
    world(t, tgt[0])
    im = Image.fromarray(post(eng.end()))
    if PREV:
        im = im.resize((W, H), Image.LANCZOS)
    return hud(im, t, eng)

if STILL:
    render(STILL[0]).save(STILL[1]); print("kaydedildi", STILL[1]); sys.exit()

# ---------------- ses ----------------
def sfx_whoosh(dur=0.7):
    n = int(dur * SR); t = np.arange(n) / SR
    rng = np.random.default_rng(1); x = rng.standard_normal(n)
    k = 60; lp = np.convolve(x, np.ones(k) / k, mode="same")
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
    return (lp * env * 6.0).astype(np.float32)
def sfx_ding(f=880, dur=0.9):
    n = int(dur * SR); t = np.arange(n) / SR
    return ((np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * f * 2.01 * t)) * np.exp(-t * 5)).astype(np.float32) * 0.5
def sfx_boing(dur=0.5):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 220 + 160 * np.sin(2 * np.pi * 7 * t) * np.exp(-t * 5) + 260 * np.exp(-t * 6)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4)).astype(np.float32) * 0.5
def sfx_buzz(dur=0.5):
    n = int(dur * SR); t = np.arange(n) / SR
    return (np.sign(np.sin(2 * np.pi * 110 * t)) * 0.25 * np.exp(-t * 3)).astype(np.float32)
def sfx_tada():
    out = np.zeros(int(1.6 * SR), np.float32)
    for k, f in enumerate((523, 659, 784, 1047)):
        s = int(k * 0.12 * SR); d = sfx_ding(f, 1.0)
        out[s:s + len(d)] += d[: len(out) - s] * 0.8
    return out

NS = int(TOTAL * SR) + SR
voice = np.zeros(NS, np.float32); fx = np.zeros(NS, np.float32)
def put(arr, a, at, g=1.0):
    s = int(at * SR); e_ = min(NS, s + len(a))
    if s < NS: arr[s:e_] += a[: e_ - s] * g
for c in clips:
    put(voice, c["audio"], c["start"])
for i in range(1, len(SCENES)):
    put(fx, sfx_whoosh(), scene_start[i] - 0.25, 0.55)
put(fx, sfx_buzz(), scene_start[0] + 0.4, 0.5)
put(fx, sfx_ding(660), scene_start[1] + (scene_end[1] - scene_start[1]) * 0.55, 0.6)
put(fx, sfx_boing(), scene_start[2] + (scene_end[2] - scene_start[2]) * 0.52, 0.8)
put(fx, sfx_ding(990), scene_start[3] + (scene_end[3] - scene_start[3]) * 0.85, 0.5)
put(fx, sfx_tada(), scene_start[4] + 2.4, 0.7)
UM = Path("/tmp/user_music.wav")
if UM.exists():
    with wave.open(str(UM)) as w_:
        um = np.frombuffer(w_.readframes(w_.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32).T / 32768.0
    st0 = int(48 * SR); need = int((TOTAL + 1.0) * SR)
    seg = um[:, st0:st0 + need].copy()
    f_ = int(0.8 * SR); seg[:, :f_] *= np.linspace(0, 1, f_); seg[:, -int(1.2 * SR):] *= np.linspace(1, 0, int(1.2 * SR))
    mus = music.duck(seg, voice, depth=0.4) * 0.5
    print("muzik: sahibin verdigi dosya (48 sn'den)")
else:
    mus = music.make_music(TOTAL + 1.0, "rahat")
    mus = music.duck(mus, voice, depth=0.5) * 0.45
n = min(mus.shape[1], NS)
mix = np.zeros((2, NS), np.float32)
mix[:, :n] += mus[:, :n]
mix += voice[None, :] * 0.95 + fx[None, :] * 0.8
mix = mix[:, : int(TOTAL * SR)]
mix /= max(1.0, np.abs(mix).max() / 0.95)
wav = OUT / "ses.wav"; music.write_wav(wav, mix)

# ---------------- video ----------------
vid = OUT / "video.mp4"
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
       "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
       "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(vid)]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for k in range(NFR):
    fr = render(k / FPS)
    p.stdin.write(np.asarray(fr).tobytes())
    if k % 60 == 0:
        print("kare", k, "/", NFR, flush=True)
p.stdin.close(); p.wait()
print("video:", vid, round(vid.stat().st_size / 1e6, 1), "MB")

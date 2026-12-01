"""Bolum 15 (TAM 3B ev, surekli hareketli kamera, komedi, zincirleme): "Kanepeden kalkmadan kapiyi nasil acarsin?"
Sablon: ikinci tekil kisi, her cozum yeni sorun dogurur (sopa -> lamba/kedi -> ip -> kuryenin burnu -> sensor -> kedi -> pizza).
Kelime kelime altyazi (kirmizi = sorun, turkuaz = cozum), turkuaz parca etiketleri, kirmizi unlem.
Kullanim: python kapi_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png]
Ses: tools/tts.py (fahrettin, dolgun) + kullanici muzigi ya da tools/music.py + numpy SFX; hepsi ozgun/sentez."""
import math
import re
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
from karakter3d import person, line, arm3  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PREV = "--prev" in sys.argv
STILL = None
if "--still" in sys.argv:
    i = sys.argv.index("--still"); STILL = (float(sys.argv[i + 1]), sys.argv[i + 2])
TMP = Path("/tmp/kapi"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 15  # ekranda BONUS BÖLÜM yazar (Bölüm 15 kahve videosu bugün 06:00'da çıktı)
RW, RH = (540, 960) if PREV else (1080, 1920)

# ---------------- anlatim: *kirmizi* = sorun, _turkuaz_ = cozum ----------------
SCRIPT = [
    ["Zil çalıyor: *pizza* geldi!", "Ama kapı *dokuz adım* uzakta.", "Kalkmak mı? *Asla.*"],
    ["Uzun bir _sopa_ alırsın.", "Ama sopa *lambayı* devirir.", "Hem *kedi* uyanır."],
    ["O zaman kapıya _ip_ bağlarsın.", "İpi çekince kapı açılır.", "Ama kurye *burnunu* kaptırır."],
    ["O zaman kapıya _sensör_ takarsın.", "Yaklaşan olunca kapı açılır.", "Ama sensör *kediyi* insan sanır."],
    ["Tebrikler! _Otomatik kapıyı_ icat ettin.", "Tek sorun: *pizzayı* kedi yedi.", "Sen olsan kapıyı nasıl açardın? Yorumlara yaz."],
]

def parse(s):
    """'*kirmizi* _turkuaz_ duz' -> (temiz_metin, [(kelime, 'r'|'t'|'')...])"""
    toks = []; cur = ""; fl = ""; red = teal = False
    for ch in s:
        if ch == "*": red = not red; continue
        if ch == "_": teal = not teal; continue
        if ch == " ":
            if cur: toks.append((cur, fl)); cur = ""
            continue
        if not cur: fl = "r" if red else ("t" if teal else "")
        cur += ch
    if cur: toks.append((cur, fl))
    return " ".join(w for w, _ in toks), toks

def load_wav(p):
    out = TMP / (p.stem + "_44.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(p), "-ar", str(SR), "-ac", "1", str(out)], check=True)
    with wave.open(str(out)) as w:
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return raw.astype(np.float32) / 32768.0

GAPS = {(0, 2): 0.4, (1, 0): 0.9, (1, 1): 1.3, (1, 2): 1.0, (2, 0): 0.4, (2, 1): 0.7, (2, 2): 1.3, (3, 0): 0.5, (3, 1): 0.5, (3, 2): 0.8, (4, 1): 1.0}
clips = []
cursor = 0.45
scene_start = []
for si, sents in enumerate(SCRIPT):
    scene_start.append(0.0 if si == 0 else cursor - 0.25)
    for ci, raw_s in enumerate(sents):
        clean, toks = parse(raw_s)
        wp = TMP / f"s{si}_{ci}.wav"
        if not wp.exists():
            synth(clean, wp, "fahrettin", "dolgun")
        a = load_wav(wp)
        env = np.abs(a); idx = np.where(env > 0.02)[0]
        lead = idx[0] / SR if len(idx) else 0.0
        tail = idx[-1] / SR if len(idx) else len(a) / SR
        # kelime zamanlari: harf uzunluguna gore dagit
        wts = [len(w) + 1.5 + (2.5 if w[-1] in ".,:!?" else 0.0) for w, _ in toks]
        tot = sum(wts); tb = []; acc = 0.0
        for wgt in wts:
            tb.append((lead + (tail - lead) * acc / tot, lead + (tail - lead) * (acc + wgt) / tot)); acc += wgt
        clips.append(dict(scene=si, idx=ci, text=clean, toks=toks, tb=tb, audio=a, start=cursor, dur=len(a) / SR))
        cursor += len(a) / SR + (0.40 if ci == len(sents) - 1 else 0.16) + GAPS.get((si, ci), 0.0)
TOTAL = cursor + 1.6
NFR = int(TOTAL * FPS)
scene_end = scene_start[1:] + [TOTAL]
CL = {(c["scene"], c["idx"]): c for c in clips}
def T0(si, ci): return CL[(si, ci)]["start"]
def T1(si, ci): return CL[(si, ci)]["start"] + CL[(si, ci)]["dur"]
for c in clips:
    print(f"s{c['scene']}.{c['idx']} {c['start']:.1f}-{c['start'] + c['dur']:.1f}  {c['text']}")
print("toplam", round(TOTAL, 1), "sn")

# ---------------- yardimcilar ----------------
def sc_of(t):
    for i in range(len(SCRIPT) - 1, -1, -1):
        if t >= scene_start[i]:
            return i
    return 0

def ease(x):
    x = max(0.0, min(1.0, x)); return x * x * (3 - 2 * x)

def lerp(a, b, k):
    return a + (b - a) * k

def seg(t, a, b):
    """t'nin [a,b] araligindaki ilerleme 0..1."""
    return max(0.0, min(1.0, (t - a) / max(1e-6, b - a)))

def pop(t, t0, dur=0.35):
    """0 -> 1 asan (overshoot) buyume."""
    k = seg(t, t0, t0 + dur)
    if k <= 0: return 0.0
    return 1 - (1 - k) ** 3 + 0.28 * math.sin(k * math.pi) * (1 - k) * 2

def ballistic(p0, p1, k, peak):
    k = max(0.0, min(1.0, k))
    return np.array([lerp(p0[0], p1[0], k), lerp(p0[1], p1[1], k) + 4 * peak * k * (1 - k), lerp(p0[2], p1[2], k)])

SKIN, SHIRT, PANTS, SHOE, HAIR = "#ffcf9e", "#ff5d73", "#3d5a80", "#1f2433", "#2b2118"
LEG0 = ((0.0, 0.0), (0.0, 0.0))

def walk_legs(ph, amp=0.62):
    out = []
    for k in range(2):
        p = ph + k * math.pi
        a1 = amp * math.sin(p)
        bend = 0.9 * max(0.0, math.cos(p))
        out.append((a1, a1 - bend))
    return tuple(out)


# ---------------- 3B ev: tam mekan (4 duvar + tavan), serbest kamera ----------------
V = lambda *a: np.array(a, float)
_orig_project = Engine.project
def _safe_project(self, pt):
    v = self.VP @ np.array([pt[0], pt[1], pt[2], 1.0])
    if v[3] <= 0.05: return (-99999.0, -99999.0)
    return ((v[0] / v[3] + 1) * 0.5 * self.W, (1 - (v[1] / v[3] + 1) * 0.5) * self.H)
Engine.project = _safe_project

RX0, RX1, RZ0, RZ1, RHT = -5.5, 5.5, -5.5, 5.5, 4.7
SOFA = (-2.2, 1.9)
DOOR_X, DOOR_W, DOOR_H = 3.0, 1.8, 3.5
HING_X = DOOR_X - DOOR_W / 2           # mentese (sol kenar)
LAMP = (0.3, -1.6)
CAT0 = (1.75, -3.4)
BELL = (4.5, 2.2, RZ0 + 0.1)
PIZZA_T0, PIZZA_T1 = 63.0, 19.0

eng = Engine(RW, RH)
import glbload  # noqa: E402
UP = "/mnt/user-data/uploads/"
def loadprop(key, path, size, axis=1, only=None, skip=None):
    parts = glbload.load_parts(path, only=only, skip=skip)
    lo, hi = glbload.bounds(parts); ext = hi - lo
    eng.add_mesh(key, parts, S(size / ext[axis]) @ T(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2))
CATGLB = Path(UP + "b3a82bf6-macdonald.glb").exists()
if CATGLB:
    loadprop("cat", UP + "b3a82bf6-macdonald.glb", 1.5)

def facing(dx, dz):
    """Karakter yerel +x'i (dx,dz) yonune cevirir."""
    return Ry(math.atan2(-dz, dx))

def door_pulse(t, a, b, c, d, amax=1.45):
    """a..b acilir, c'ye kadar acik, c..d kapanir (0..amax)."""
    if t <= a: return 0.0
    if t < b: return amax * ease(seg(t, a, b))
    if t <= c: return amax
    if t < d: return amax * (1 - ease(seg(t, c, d)))
    return 0.0

# ---- olay zamanlari ----
def cat_zone_open(t):
    """S3: kedi sensor bolgesindeyse kapi acik."""
    cx, cz = cat_state(t)["pos"]
    return (RZ0 + 0.2 < cz < RZ0 + 2.2 and DOOR_X - 1.1 < cx < DOOR_X + 1.1)

def door_angle(t):
    s = sc_of(t)
    if s == 0: return 0.0
    if s == 2:
        a = T0(2, 1) + 0.35; b = T0(2, 2) + 0.55
        return door_pulse(t, a, a + 0.5, b, b + 0.3)
    if s == 3:
        # kedi gidip gelirken otomatik acilir/kapanir (yumusak)
        k = 0.0
        for tt in np.arange(0.0, 9.0, 0.1):
            pass
        return 1.45 * auto_open(t)
    if s == 4:
        return door_pulse(t, T0(4, 1) + 0.3, T0(4, 1) + 0.9, 999, 999)
    return 0.0

_auto_cache = {}
def auto_open(t):
    """0..1 yumusatilmis otomatik kapi aciklik orani (sensor + 0.35 sn gecikme)."""
    key = round(t * 30)
    if key in _auto_cache: return _auto_cache[key]
    v = 0.0
    for dt in np.arange(0.0, 0.6, 0.05):    # gecmis 0.6 sn'ye yumusak ortalama
        v += 1.0 if cat_zone_open(max(0.0, t - dt)) else 0.0
    v = ease(min(1.0, v / 6.0))
    _auto_cache[key] = v
    return v

def stick_tip(t):
    """S1: sopanin ucu; None ise sopa yok."""
    if sc_of(t) != 1: return None
    c0, c1, c2 = T0(1, 0), T0(1, 1), T0(1, 2)
    base = V(SOFA[0], 1.45, SOFA[1] - 0.9)
    far = V(DOOR_X - 0.4, 1.7, RZ0 + 0.55)
    k = ease(seg(t, c0 + 0.35, c0 + 1.5))
    tip = base + (far - base) * k
    tip = tip + V(0.25 * math.sin(t * 3.1), 0.25 * math.sin(t * 2.3), 0.0) * k
    if t > c1 + 0.3:
        tip = tip + V(-0.6 * ease(seg(t, c1 + 0.3, c1 + 0.9)), 0.0, 0.8 * ease(seg(t, c1 + 0.3, c1 + 0.9)))
    return base, tip

def lamp_fall(t):
    """Lamba devrilme acisi (0..1.45)."""
    if sc_of(t) == 1:
        return 1.45 * ease(seg(t, T0(1, 1) + 0.75, T0(1, 1) + 1.25)) * (1.0)
    return 0.0 if sc_of(t) == 0 else (1.45 if sc_of(t) == 1 else 1.45)

def cat_state(t):
    s = sc_of(t)
    pos = V(CAT0[0], 0.0, CAT0[1]); yaw = 0.8; sc = 0.62; curled = False; puff = 1.0
    if s == 0:
        curled = True
    elif s == 1:
        c2 = T0(1, 2)
        if t < c2 + 0.45:
            curled = True
        else:
            k = (t - (c2 + 0.45)) / 0.55
            if k < 1.0:
                p = ballistic((CAT0[0], 0.0, CAT0[1]), (CAT0[0] + 0.5, 0.0, CAT0[1] + 0.6), k, 1.2)
                pos = p; puff = 1.35; yaw = 0.8 + 6.0 * k
            else:
                kk = ease(seg(t, c2 + 1.0, c2 + 2.0))
                pos = V(lerp(CAT0[0] + 0.5, 4.3, kk), 0.0, lerp(CAT0[1] + 0.6, -2.4, kk)); puff = 1.2; yaw = -0.3
    elif s == 2:
        pos = V(4.3, 0.0, -2.4); yaw = 2.2
    elif s == 3:
        # sensor bolgesinde ileri geri gezinir
        u = t - T0(3, 0)
        x = 3.0 + 1.5 * math.sin(u * 1.5)
        z = -3.0 - 1.5 * (0.5 + 0.5 * math.sin(u * 1.5 * 0.5 + 1.0))
        pos = V(x, 0.0, z); yaw = math.atan2(-(1.5 * 1.5 * math.cos(u * 1.5)), 1.0) + (0.0 if math.cos(u * 1.5) > 0 else math.pi)
        yaw = -math.pi / 2 if math.cos(u * 1.5) > 0 else math.pi / 2
    else:
        e1, e2 = T0(4, 1), T0(4, 2)
        k = ease(seg(t, e1 - 0.4, e1 + 0.9))
        pos = V(lerp(3.6, DOOR_X + 0.15, k), 0.0, lerp(-2.6, RZ0 + 1.0, k)); yaw = math.pi / 2
        if t > e1 + 0.9:
            pos = V(DOOR_X + 0.15, 0.0, RZ0 + 1.0)
    return dict(pos=(pos[0], pos[2]), p3=pos, yaw=yaw, sc=sc, curled=curled, puff=puff)

def courier_state(t):
    """Kurye: (konum x,z, yuz, kollar)"""
    s = sc_of(t)
    z = RZ0 - 1.25; arms = ((0.4, 1.9), (0.4, 1.9)); hit = 0.0
    if s == 2:
        a = T0(2, 1) + 0.35; b = T0(2, 2) + 0.55
        step = ease(seg(t, a + 0.5, a + 1.0))
        z = lerp(RZ0 - 1.25, RZ0 + 0.55, step)
        if t > b + 0.15:
            back = ease(seg(t, b + 0.15, b + 0.5))
            z = lerp(RZ0 + 0.55, RZ0 - 1.5, back); hit = 1.0
    if s == 4 and t > T0(4, 1) + 0.9:
        z = RZ0 - 0.35
    return z, arms, hit

def man_state(t):
    s = sc_of(t)
    st = dict(legs=((1.45, 0.05), (1.45, 0.05)), arms=((0.9, 1.0), (0.9, 1.0)), head=0.0, face=0.04, eyes=1.0, lean=0.18, hip=0.72)
    M = T(SOFA[0], 0.0, SOFA[1] - 0.05) @ facing(0, -1)
    sway = 0.04 * math.sin(t * 1.3)
    st["head"] = sway
    if s == 0:
        c0, c1, c2 = T0(0, 0), T0(0, 1), T0(0, 2)
        if t > c0 + 0.5:
            st["head"] = 0.22 * ease(seg(t, c0 + 0.5, c0 + 0.9))   # zili duyar, basini cevirir
            st["eyes"] = 1.2
        if t > c1:
            st["lean"] = 0.18 + 0.12 * ease(seg(t, c1 + 0.3, c1 + 1.0))
            st["arms"] = ((2.6, 2.7), (2.6, 2.7)); st["face"] = 0.02; st["eyes"] = 0.45
        if t > c2:
            st["arms"] = ((0.9, 1.0), (0.9, 1.0)); st["face"] = 0.22; st["eyes"] = 1.3
    elif s == 1:
        c0 = T0(1, 0)
        st["lean"] = 0.05
        if t > c0 + 0.1 and stick_tip(t):
            base, tip = stick_tip(t)
            d = tip - base; d /= np.linalg.norm(d)
            st["arms"] = (("ik", base + d * 0.15 + V(0.25, 0.05, 0.0)), ("ik", base + d * 1.0 + V(-0.25, 0.05, 0.0)))
        if T0(1, 1) + 0.8 < t < T0(1, 2):
            st["face"] = 0.2; st["eyes"] = 1.3
    elif s == 2:
        c0, c1 = T0(2, 0), T0(2, 1)
        a = c1 + 0.35; b = T0(2, 2) + 0.55
        pull = ease(seg(t, a - 0.25, a)) * (1 - ease(seg(t, a + 0.6, a + 1.0)))
        hand = V(SOFA[0] + 0.8, 1.3, SOFA[1] - 1.0 + 0.45 * pull)
        st["arms"] = (("ik", hand), (0.9, 1.0))
        st["lean"] = 0.12 - 0.15 * pull
        if t > b + 0.15: st["face"] = 0.2; st["eyes"] = 1.3
    elif s == 3:
        st["arms"] = ((2.4, 2.5), (2.4, 2.5)); st["lean"] = 0.25; st["face"] = 0.1
    else:
        e0, e1 = T0(4, 0), T0(4, 1)
        if t < e1 - 0.2:
            ch = 0.2 * math.sin(t * 9)
            st["arms"] = ((2.8 + ch, 2.8 + ch), (2.8 - ch, 2.8 - ch)); st["face"] = 0.24; st["eyes"] = 1.2
        else:
            st["arms"] = ((2.4, 2.5), (2.4, 2.5)); st["lean"] = 0.25; st["face"] = 0.05; st["eyes"] = 0.8
    st["M"] = M
    return st

# ---------------- cizim ----------------
def rings(e, pos, t, n=3):
    for i in range(n):
        ph = (t * 2.0 + i / n) % 1.0
        e.draw("torus", T(*pos) @ S(0.5 + 1.8 * ph, 0.3, 0.5 + 1.8 * ph), "#ffe066", 0.9, 0.6 * (1 - ph), False)

def room(e, t):
    W_ = RX1 - RX0; D_ = RZ1 - RZ0
    # zemin / tavan
    e.draw("rbox", T(0, -0.15, 0) @ S(W_ + 0.6, 0.3, D_ + 0.6), "#b98a5e", mat=1, spec=0.25)
    e.draw("rbox", T(0, RHT + 0.15, 0) @ S(W_ + 0.6, 0.3, D_ + 0.6), "#f5efe4", spec=0.05, cast=False)
    # arka duvar (kapi acikligi birakilarak) + disarisi
    zc = RZ0 - 0.15
    xl = HING_X - 0.05
    e.draw("rbox", T((RX0 - 0.3 + xl) / 2, RHT / 2, zc) @ S(xl - RX0 + 0.3, RHT, 0.3), "#6fb3b8", mat=2, spec=0.05, cast=False)
    xr = DOOR_X + DOOR_W / 2 + 0.05
    e.draw("rbox", T((xr + RX1 + 0.3) / 2, RHT / 2, zc) @ S(RX1 + 0.3 - xr, RHT, 0.3), "#6fb3b8", mat=2, spec=0.05, cast=False)
    e.draw("rbox", T(DOOR_X, (DOOR_H + RHT) / 2, zc) @ S(DOOR_W + 0.1, RHT - DOOR_H, 0.3), "#6fb3b8", mat=2, spec=0.05, cast=False)
    # disari: gokyuzu + cim + patika
    e.draw("box", T(DOOR_X, 4.0, RZ0 - 12) @ S(40, 22, 0.3), "#a9defc", 1.0, cast=False)
    e.draw("rbox", T(DOOR_X, -0.1, RZ0 - 6) @ S(30, 0.2, 12), "#86c06c", spec=0.05)
    e.draw("rbox", T(DOOR_X, -0.02, RZ0 - 2.2) @ S(2.6, 0.06, 4.6), "#d9cdb8", spec=0.1)
    for hx in (-3.5, -1.5, 8.0, 9.5):
        e.draw("sphere", T(DOOR_X + hx, 0.9, RZ0 - 4.5) @ S(1.6, 1.8, 1.6), "#4c9a4a")
    # sol duvar
    e.draw("rbox", T(RX0 - 0.15, RHT / 2, 0) @ S(0.3, RHT, D_ + 0.6), "#e3b98c", mat=2, spec=0.05, cast=False)
    # sag duvar
    e.draw("rbox", T(RX1 + 0.15, RHT / 2, 0) @ S(0.3, RHT, D_ + 0.6), "#e8c9a0", mat=2, spec=0.05, cast=False)
    # on duvar (kamera arkasi, mutfak kapisi)
    e.draw("rbox", T(0, RHT / 2, RZ1 + 0.15) @ S(W_ + 0.6, RHT, 0.3), "#d98f7a", mat=2, spec=0.05, cast=False)
    e.draw("box", T(-3.2, 1.7, RZ1 - 0.02) @ S(1.9, 3.4, 0.05), "#2a2230", cast=False)   # mutfak kapisi
    # supurgelik
    for (px, pz, sx, sz) in ((0, RZ0 + 0.06, W_, 0.12), (0, RZ1 - 0.06, W_, 0.12), (RX0 + 0.06, 0, 0.12, D_), (RX1 - 0.06, 0, 0.12, D_)):
        e.draw("rbox", T(px, 0.22, pz) @ S(sx, 0.44, sz), "#f6f0e6", spec=0.2, cast=False)
    # hali
    e.draw("cyl", T(-1.4, 0.04, 0.3) @ S(7.0, 0.08, 5.0), "#c84b4b", mat=3, spec=0.0)
    e.draw("cyl", T(-1.4, 0.09, 0.3) @ S(6.6, 0.02, 4.6), "#e07a5f", mat=3, spec=0.0, cast=False)
    # kapi cercevesi + kapi
    for sx in (-1, 1):
        e.draw("rbox", T(DOOR_X + sx * (DOOR_W / 2 + 0.07), DOOR_H / 2, RZ0 + 0.03) @ S(0.16, DOOR_H + 0.1, 0.34), "#fff5e1", spec=0.2)
    e.draw("rbox", T(DOOR_X, DOOR_H + 0.05, RZ0 + 0.03) @ S(DOOR_W + 0.4, 0.16, 0.34), "#fff5e1", spec=0.2)
    ang = door_angle(t)
    Hn = T(HING_X, 0, RZ0 + 0.05) @ Ry(-ang)
    e.draw("rbox", Hn @ T(DOOR_W / 2, DOOR_H / 2, 0) @ S(DOOR_W, DOOR_H, 0.14), "#c8553d", spec=0.3)
    e.draw("rbox", Hn @ T(DOOR_W / 2, DOOR_H / 2 + 0.7, 0.08) @ S(1.3, 1.1, 0.04), "#a8402c", spec=0.2)
    e.draw("rbox", Hn @ T(DOOR_W / 2, DOOR_H / 2 - 0.9, 0.08) @ S(1.3, 1.1, 0.04), "#a8402c", spec=0.2)
    e.draw("sphere", Hn @ T(DOOR_W - 0.22, 1.7, 0.16) @ S(0.14), "#ffd166", spec=0.8)
    e.draw("rbox", Hn @ T(DOOR_W - 0.22, 1.7, 0.1) @ S(0.3, 0.06, 0.06), "#ffd166", spec=0.8)
    # kapi zili
    e.draw("rbox", T(*BELL) @ S(0.3, 0.45, 0.1), "#f2f2f2", spec=0.3)
    e.draw("sphere", T(BELL[0], BELL[1], BELL[2] + 0.06) @ S(0.12), "#ffcc33", 0.4, cast=False)
    # pencere (sol duvar)
    sky = (150, 210, 255)
    e.draw("rbox", T(RX0 + 0.05, 2.5, 0.8) @ S(0.16, 2.2, 3.0), "#fff5e1")
    e.draw("box", T(RX0 + 0.14, 2.5, 0.8) @ S(0.04, 1.9, 2.7), sky, 1.0, cast=False)
    e.draw("box", T(RX0 + 0.16, 2.5, 0.8) @ S(0.05, 1.9, 0.07), "#fff5e1", cast=False)
    e.draw("box", T(RX0 + 0.16, 2.5, 0.8) @ S(0.05, 0.07, 2.7), "#fff5e1", cast=False)
    for zz in (-0.95, 2.55):
        e.draw("rbox", T(RX0 + 0.3, 2.4, zz) @ S(0.25, 2.7, 0.7), "#e76f51", spec=0.1)   # perde
    # kitaplik (sol duvar)
    e.draw("rbox", T(RX0 + 0.45, 1.6, -3.4) @ S(0.8, 3.2, 2.2), "#8a5a3c", spec=0.25)
    for r in range(4):
        e.draw("rbox", T(RX0 + 0.55, 0.45 + r * 0.8, -3.4) @ S(0.7, 0.06, 2.1), "#5a3a26", cast=False)
        cols = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#9b5de5"]
        for b in range(7):
            e.draw("rbox", T(RX0 + 0.55, 0.75 + r * 0.8, -4.3 + b * 0.3) @ S(0.5, 0.55 + 0.1 * ((b + r) % 3), 0.2), cols[(b + r) % 5], cast=False)
    # sag duvar: resim + sepet + raf
    e.draw("rbox", T(RX1 - 0.12, 2.9, -1.4) @ S(0.1, 1.5, 2.4), "#fff7e6")
    e.draw("sphere", T(RX1 - 0.19, 2.95, -1.4) @ S(0.05, 0.9, 1.4), "#06d6a0", cast=False)
    e.draw("sphere", T(RX1 - 0.22, 3.1, -1.1) @ S(0.05, 0.5, 0.5), "#ffd166", 0.5, cast=False)
    e.draw("rbox", T(RX1 - 0.12, 2.9, 2.2) @ S(0.1, 1.2, 1.8), "#fff7e6")
    e.draw("sphere", T(RX1 - 0.19, 2.9, 2.2) @ S(0.05, 0.7, 1.1), "#ef476f", cast=False)
    e.draw("cyl", T(5.0, 0.4, -4.4) @ S(0.8, 0.8, 0.8), "#c1664a")        # saksi
    for k in range(6):
        a = k * 1.05
        e.draw("sphere", T(5.0 + 0.3 * math.cos(a), 1.35 + 0.15 * (k % 2), -4.4 + 0.3 * math.sin(a)) @ S(0.55, 0.85, 0.45), "#3fa65b" if k % 2 else "#2f8f4a")
    # on duvar resmi
    e.draw("rbox", T(2.4, 3.0, RZ1 - 0.08) @ S(2.2, 1.5, 0.1), "#fff7e6")
    e.draw("sphere", T(2.4, 3.0, RZ1 - 0.15) @ S(1.3, 0.8, 0.05), "#118ab2", cast=False)
    # tavan lambasi
    e.draw("cyl", T(0, RHT - 0.4, 0) @ S(0.06, 0.8, 0.06), "#444444")
    e.draw("sphere", T(0, RHT - 0.9, 0) @ S(1.1, 0.7, 1.1), "#ffe9b0", 0.8, cast=False)
    # TV unitesi (arka duvar, solda)
    e.draw("rbox", T(-2.4, 0.5, RZ0 + 0.5) @ S(3.2, 1.0, 0.9), "#8a5a3c", spec=0.3)
    e.draw("rbox", T(-2.4, 1.95, RZ0 + 0.3) @ S(2.7, 1.5, 0.12), "#15151c", spec=0.6)
    e.draw("box", T(-2.4, 1.95, RZ0 + 0.37) @ S(2.5, 1.3, 0.02), "#3a7bd5", 0.7, cast=False)
    e.draw("box", T(-2.4 + 0.3 * math.sin(t * 0.9), 2.0, RZ0 + 0.39) @ S(0.6, 0.35, 0.02), "#ffd166", 0.8, cast=False)
    # ayakkabilik + paspas
    e.draw("rbox", T(DOOR_X + 1.9, 0.35, RZ0 + 0.35) @ S(1.0, 0.7, 0.6), "#7a5336", spec=0.2)
    e.draw("rbox", T(DOOR_X, 0.03, RZ0 + 0.9) @ S(1.7, 0.06, 1.0), "#2d6a4f", spec=0.0)

def furniture(e, t):
    sx, sz = SOFA
    e.draw("rbox", T(sx, 0.25, sz) @ S(3.7, 0.5, 1.8), "#4a6fa5", spec=0.15)
    e.draw("rbox", T(sx, 0.62, sz - 0.05) @ S(3.2, 0.26, 1.35), "#5b82bd", spec=0.15)
    e.draw("rbox", T(sx, 1.05, sz + 0.78) @ S(3.7, 1.2, 0.4), "#4a6fa5", spec=0.15)
    for k in (-1, 1):
        e.draw("rbox", T(sx + k * 1.8, 0.7, sz) @ S(0.4, 0.8, 1.8), "#41608f", spec=0.15)
    e.draw("rbox", T(sx - 1.2, 1.0, sz + 0.45) @ Rz(0.3) @ S(0.6, 0.6, 0.18), "#ffd166", spec=0.1)
    # sehpa + kumanda + pizza kutusu (tek bir kutu, kapi onunde degil)
    e.draw("rbox", T(sx, 0.45, sz - 2.2) @ S(2.2, 0.12, 1.1), "#a9794f", spec=0.3)
    for ax in (-0.9, 0.9):
        for az in (-0.4, 0.4):
            e.draw("cyl", T(sx + ax, 0.2, sz - 2.2 + az) @ S(0.12, 0.4, 0.12), "#7a5336")
    e.draw("rbox", T(sx + 0.6, 0.55, sz - 2.2) @ S(0.5, 0.06, 0.2), "#222222")
    # lamba (devrilebilir)
    fall = lamp_fall(t)
    Lm = T(LAMP[0], 0.0, LAMP[1]) @ Rx(0.0) @ Rz(-fall)
    e.draw("cyl", T(LAMP[0], 0.06, LAMP[1]) @ S(0.8, 0.12, 0.8), "#444444")
    e.draw("cyl", Lm @ T(0, 1.5, 0) @ S(0.1, 3.0, 0.1), "#555555", spec=0.5)
    e.draw("cyl", Lm @ T(0, 3.1, 0) @ S(0.9, 0.7, 0.9), "#fff1c1", 0.9, spec=0.0, cast=False)
    # vazo masada degil: kose sehpasi
    e.draw("rbox", T(-4.6, 0.5, 3.8) @ S(1.0, 1.0, 1.0), "#a9794f", spec=0.3)
    e.draw("sphere", T(-4.6, 1.3, 3.8) @ S(0.5, 0.7, 0.5), "#ffd166", spec=0.5)

def draw_cat(e, t):
    cs = cat_state(t)
    p = cs["p3"]
    if not CATGLB:
        return
    y = p[1]
    sc = cs["sc"] * cs["puff"]
    if cs["curled"]:
        M = T(p[0], y, p[2]) @ Ry(cs["yaw"]) @ S(sc * 1.05, sc * 0.55, sc * 1.05)
    else:
        M = T(p[0], y, p[2]) @ Ry(cs["yaw"]) @ S(sc)
    e.draw_mesh("cat", M)

def pizza_box(e, pos, ang=0.0):
    e.draw("rbox", T(*pos) @ Ry(ang) @ S(0.95, 0.12, 0.95), "#e8c07a", spec=0.2)
    e.draw("box", T(pos[0], pos[1] + 0.07, pos[2]) @ Ry(ang) @ S(0.9, 0.02, 0.18), "#d62828", cast=False)

def confetti(e, t, t0):
    if t < t0: return
    rng = np.random.default_rng(11)
    cols = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#ff9f1c"]
    for i in range(80):
        x = lerp(RX0 + 0.5, RX1 - 0.5, rng.random()); z = lerp(RZ0 + 0.5, RZ1 - 0.5, rng.random()); ph = rng.random(); sp = 1.3 + rng.random()
        y = RHT - 0.4 - ((t - t0) * sp + ph * 6.0) % (RHT - 0.4)
        if y < 0.1: continue
        e.draw("box", T(x, y, z) @ Rx(t * 3 + i) @ Rz(t * 4 + i) @ S(0.16, 0.02, 0.1), cols[i % 5], 0.0, cast=False)

def stars(e, pos, t):
    for k in range(4):
        a = t * 8 + k * 1.57
        e.draw("sphere", T(pos[0] + 0.45 * math.cos(a), pos[1] + 0.15 * math.sin(a * 2), pos[2] + 0.45 * math.sin(a)) @ S(0.14), "#ffe066", 1.0, cast=False)

def world(t):
    s = sc_of(t)
    room(eng, t)
    furniture(eng, t)
    # zil
    if s == 0 and T0(0, 0) + 0.3 < t < T0(0, 1) + 0.2:
        if int(t * 4) % 2 == 0: rings(eng, V(BELL[0], BELL[1], BELL[2] + 0.2), t)
    # adam
    st = man_state(t)
    person(eng, st["M"], st["hip"], st["lean"], st["head"], st["legs"], st["arms"], face=st["face"], eyes=st["eyes"], t=t)
    # sopa
    if s == 1:
        stk = stick_tip(t)
        if stk and t > T0(1, 0) + 0.1:
            base, tip = stk
            line(eng, base, tip, 0.07, "#bc6c25")
            eng.draw("sphere", T(*tip) @ S(0.16), "#e63946", spec=0.5)
    # ip (S2)
    if s == 2:
        a = T0(2, 1) + 0.35
        pull = ease(seg(t, a - 0.25, a)) * (1 - ease(seg(t, a + 0.6, a + 1.0)))
        handle = V(DOOR_X + 0.6, 1.7, RZ0 + 0.35) if door_angle(t) < 0.05 else V(HING_X + DOOR_W * math.cos(door_angle(t)) - 0.22 * math.cos(door_angle(t)), 1.7, RZ0 + 0.05 + (DOOR_W - 0.22) * math.sin(door_angle(t)))
        hand = V(SOFA[0] + 0.8, 1.3, SOFA[1] - 1.0 + 0.45 * pull)
        # tavandaki makaradan gecen ip (3 parca)
        pul = V(DOOR_X - 1.2, RHT - 0.5, RZ0 + 1.2)
        pts = [handle, pul, V(SOFA[0] + 1.0, RHT - 0.5, SOFA[1] - 1.0), hand]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            line(eng, p0, p1, 0.035, "#f4d35e")
        eng.draw("sphere", T(*pul) @ S(0.22), "#cfd8dc", spec=0.6)
        # yay (mentese uzerinde)
        for i in range(8):
            eng.draw("torus", T(HING_X + 0.15, 3.35 + 0.08 * i, RZ0 + 0.3) @ S(0.28, 0.5, 0.28), "#cfd8dc", spec=0.7)
    # sensor kutusu (S3, S4)
    if s >= 3:
        k = max(0.03, pop(t, T0(3, 0) + 0.15, 0.5)) if s == 3 else 1.0
        led = auto_open(t) > 0.1 if s == 3 else (door_angle(t) > 0.1)
        eng.draw("rbox", T(DOOR_X, DOOR_H + 0.4, RZ0 + 0.35) @ S(1.0, 0.35, 0.4) @ S(k), "#37474f", spec=0.4)
        eng.draw("sphere", T(DOOR_X, DOOR_H + 0.4, RZ0 + 0.6) @ S(0.14 * k), "#ff3b3b" if led else "#31ff7a", 1.0, cast=False)
        if s == 3 and k > 0.5:
            eng.draw("cyl", T(DOOR_X, DOOR_H / 2, RZ0 + 1.2) @ S(2.2 * k, 0.04, 2.0 * k), "#2de2d2", 0.5, 0.25, False, cast=False)   # sensor alani (zemin)
    # kedi
    draw_cat(eng, t)
    # kurye
    cz, carms, hit = courier_state(t)
    legs = LEG0 if hit < 0.5 else ((0.5, 0.2), (-0.3, 0.0))
    ca = ((1.5, 1.6), (1.5, 1.6)) if hit < 0.5 else ((2.5, 2.2), (2.5, 2.2))
    if s == 4 and t > T0(4, 1) + 0.9:
        ca = ((2.7, 2.6), (2.7, 2.6))    # kollar yukari: "ne yapayim"
    person(eng, T(DOOR_X, 0.0, cz) @ facing(0, 1), 1.0, 0.0, 0.0, LEG0, ca, face=0.06 if hit < 0.5 else 0.22, eyes=1.0 if hit < 0.5 else 1.3, shirt="#ffd166", t=t)
    if hit > 0.5 and sc_of(t) == 2:
        stars(eng, V(DOOR_X, 3.1, cz), t)
    # pizza kutusu: kuryede (kapiyi acarken), S4'te kedinin altinda
    if s <= 3:
        pizza_box(eng, V(DOOR_X, 1.55, cz + 0.62), 0.0)
    else:
        if t < T0(4, 1) + 0.9: pizza_box(eng, V(DOOR_X, 1.55, cz + 0.62), 0.0)
        else: pizza_box(eng, V(DOOR_X + 0.15, 0.1, RZ0 + 1.0), 0.3)
    if s == 4:
        confetti(eng, t, T0(4, 0) + 0.15)

# ---------------- kamera: zamana bagli surekli yol (Hermite spline) ----------------
def K(si, ci, off, eye, tgt, fov):
    return (T0(si, ci) + off, V(*eye), V(*tgt), float(fov))

def build_wp():
    return [
        (0.0, V(-4.9, 3.9, 5.0), V(-0.5, 1.2, -1.5), 66.0),
        K(0, 0, 1.0, (-5.0, 2.4, 3.6), (-2.2, 1.6, 0.4), 62),
        K(0, 1, 0.1, (-4.2, 2.8, 5.0), (-2.0, 1.7, -0.5), 60),
        K(0, 1, 1.3, (0.6, 2.7, 3.4), (2.6, 1.8, -4.8), 64),
        K(0, 2, 0.3, (2.4, 2.6, 1.0), (3.0, 1.9, -5.4), 66),
        K(0, 2, 2.0, (4.0, 2.3, -4.2), (-2.2, 1.4, 1.9), 62),
        K(1, 0, 0.3, (-4.2, 1.5, 3.8), (-1.0, 1.5, -2.2), 62),
        K(1, 0, 1.7, (-0.6, 2.1, 1.6), (2.4, 1.7, -4.5), 64),
        K(1, 1, 0.3, (2.4, 2.1, 0.4), (0.4, 1.4, -1.6), 62),
        K(1, 1, 1.6, (-0.6, 2.4, -0.4), (0.8, 1.2, -2.2), 62),
        K(1, 2, 0.4, (3.6, 1.5, -0.8), (1.9, 0.9, -3.4), 60),
        K(1, 2, 2.0, (4.6, 2.5, -3.0), (3.4, 1.0, -4.2), 62),
        K(2, 0, 0.5, (-4.8, 4.3, 4.8), (0.2, 1.5, -2.4), 68),
        K(2, 0, 2.2, (1.2, 4.0, 0.5), (2.8, 2.6, -5.0), 64),
        K(2, 1, 0.3, (1.4, 2.0, -2.0), (3.0, 1.9, -5.4), 62),
        K(2, 1, 1.3, (5.0, 2.2, -2.6), (3.0, 1.9, -5.5), 62),
        K(2, 2, 0.3, (0.2, 2.5, -2.4), (3.0, 2.0, -5.4), 62),
        K(2, 2, 2.2, (-0.5, 2.0, -2.2), (3.0, 2.2, -5.5), 62),
        K(3, 0, 0.4, (1.0, 3.7, -2.0), (3.0, 3.3, -5.4), 64),
        K(3, 0, 2.2, (4.8, 2.6, -2.2), (3.0, 1.9, -5.2), 62),
        K(3, 1, 0.8, (2.0, 1.8, -1.4), (3.0, 1.5, -4.4), 64),
        K(3, 1, 2.0, (4.5, 1.3, -2.0), (2.6, 0.8, -4.0), 62),
        K(3, 2, 0.6, (1.2, 2.0, -3.0), (3.2, 1.0, -4.0), 62),
        K(3, 2, 2.4, (5.0, 2.4, -1.2), (3.0, 1.2, -4.0), 62),
        K(4, 0, 0.4, (-1.2, 3.8, 4.8), (1.0, 1.7, -2.2), 66),
        K(4, 0, 2.4, (3.0, 3.6, 3.6), (0.0, 1.8, -1.0), 66),
        K(4, 1, 0.6, (1.6, 1.7, -0.8), (3.0, 1.2, -5.0), 62),
        K(4, 1, 2.0, (4.4, 1.5, -3.2), (3.1, 0.9, -5.0), 60),
        K(4, 2, 0.4, (1.6, 2.9, 0.6), (-2.2, 1.5, 1.9), 62),
        K(4, 2, 2.6, (-4.6, 2.8, 4.6), (-2.2, 1.6, 1.9), 58),
        K(4, 2, 5.2, (0.2, 2.9, 5.0), (-2.2, 1.6, 1.9), 54),
        (TOTAL, V(0.8, 2.9, 5.0), V(-2.2, 1.6, 1.9), 54.0),
    ]
WP = build_wp()
WP.sort(key=lambda w: w[0])
# gecerli (artan) zaman anahtarlari
_wp = [WP[0]]
for w in WP[1:]:
    if w[0] > _wp[-1][0] + 0.2: _wp.append(w)
WP = _wp

def _herm(p0, p1, m0, m1, h, u):
    u2, u3 = u * u, u * u * u
    return (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * h * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * h * m1

def cam_at(t):
    if CAMO is not None: return CAMO
    t = max(WP[0][0], min(WP[-1][0], t))
    i = 0
    while i < len(WP) - 2 and t > WP[i + 1][0]: i += 1
    a, b = WP[i], WP[i + 1]
    h = b[0] - a[0]; u = (t - a[0]) / h
    pa = WP[i - 1] if i > 0 else a
    pb = WP[i + 2] if i + 2 < len(WP) else b
    def tang(prev, cur, nxt, k):
        dt = max(1e-3, nxt[0] - prev[0])
        return (np.asarray(nxt[k], float) - np.asarray(prev[k], float)) / dt
    out = []
    for k in (1, 2, 3):
        m0 = tang(pa, a, b, k); m1 = tang(a, b, pb, k)
        out.append(_herm(np.asarray(a[k], float), np.asarray(b[k], float), m0, m1, h, u))
    e, g, f = out
    # hafif el titremesi / nefes
    e = e + V(0.05 * math.sin(t * 1.9), 0.04 * math.sin(t * 2.7 + 1), 0.05 * math.sin(t * 1.3 + 2))
    return e, g, float(f)

CAMO = None
if "--cam" in sys.argv:
    i = sys.argv.index("--cam"); v = [float(x) for x in sys.argv[i + 1:i + 8]]
    CAMO = (V(*v[0:3]), V(*v[3:6]), v[6])

# ---------------- HUD ----------------
TITLES = ["SORUN: KAPI ÇOK UZAK", "ÇÖZÜM 1: UZUN SOPA", "ÇÖZÜM 2: İP + YAY", "ÇÖZÜM 3: SENSÖR", "SONUÇ"]
SUBS = ["pizza kapıda, sen kanepede", "9 adım yerine 0 adım", "ipi çek, kapı açılsın", "kendi kendine açılan kapı", "otomatik kapı"]

def hud(img, t, e):
    si = sc_of(t)
    band = Image.new("RGBA", (W, 400), (10, 12, 26, 140))
    img.paste(band, (0, 0), band)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((270, 36, 810, 92), 28, fill=(30, 41, 80), outline=AMBER, width=3)
    center(d, 46, "KODLA GÖRELİM · BONUS BÖLÜM", fnt(31), AMBER)
    center(d, 112, TITLES[si], fnt(68), INK, stroke=3)
    center(d, 204, SUBS[si], fnt(38), AMBER, stroke=2)
    temp = lerp(PIZZA_T0, PIZZA_T1, t / TOTAL)
    col = (255, 120, 80) if temp > 40 else (120, 190, 255)
    d.rounded_rectangle((300, 290, 780, 372), 22, fill=(20, 24, 44), outline=col, width=5)
    center(d, 298, f"PİZZA: {temp:.0f}°C", fnt(54), col, x0=300, x1=780, stroke=2)
    overlays(d, t, e)
    caption(d, t)
    if t > TOTAL - 3.6:
        center(d, 1290, "YARIN 06:00 · BÖLÜM 16", fnt(50), (56, 189, 248), stroke=3)
    return img

def overlays(d, t, e):
    s = sc_of(t)
    door_c = V(DOOR_X, 2.2, RZ0 + 0.2)
    if s == 0:
        if t > T0(0, 0) + 0.45:
            bang(d, e, V(BELL[0], BELL[1] + 0.2, BELL[2]), t, T0(0, 0) + 0.45, off=(-60, -90))
        if t > T0(0, 1) + 0.2:
            tag(d, e, V(DOOR_X, 2.9, RZ0 + 0.2), "KAPI: 9 ADIM", t, T0(0, 1) + 0.3, off=(-90, -190))
    elif s == 1:
        stk = stick_tip(t)
        if stk and t > T0(1, 0) + 0.7:
            base, tip = stk
            tag(d, e, (base + tip) / 2, "UZUN SOPA: 8 METRE", t, T0(1, 0) + 0.8, off=(0, -200))
        if t > T0(1, 1) + 0.75:
            bang(d, e, V(LAMP[0] + 0.5, 2.0, LAMP[1]), t, T0(1, 1) + 0.8)
        if t > T0(1, 2) + 0.3:
            cs = cat_state(t)["p3"]
            bang(d, e, V(cs[0], cs[1] + 1.4, cs[2]), t, T0(1, 2) + 0.4, off=(70, -20))
            readout(d, e, V(cs[0], cs[1] + 1.0, cs[2]), "KEDİ: SİNİRLİ", RED, t, T0(1, 2) + 0.6, off=(-110, -150))
    elif s == 2:
        tag(d, e, V(DOOR_X - 1.2, RHT - 0.5, RZ0 + 1.2), "İP + MAKARA", t, T0(2, 0) + 0.5, off=(-60, 170))
        tag(d, e, V(HING_X + 0.15, 3.6, RZ0 + 0.3), "YAY", t, T0(2, 0) + 1.2, off=(-120, 150), size=40)
        b = T0(2, 2) + 0.55
        if t > b + 0.1:
            bang(d, e, V(DOOR_X, 3.5, RZ0 + 0.4), t, b + 0.15)
            readout(d, e, V(DOOR_X, 2.2, RZ0 - 1.0), "KURYENİN BURNU", RED, t, b + 0.3, off=(0, -250), size=38)
    elif s == 3:
        tag(d, e, V(DOOR_X, DOOR_H + 0.4, RZ0 + 0.35), "SENSÖR", t, T0(3, 0) + 0.3, off=(-120, 190))
        op = auto_open(t) > 0.1
        readout(d, e, V(DOOR_X + 1.4, 2.5, RZ0 + 0.3), "KAPI: AÇIK" if op else "KAPI: KAPALI", (74, 222, 128) if op else (255, 160, 80), t, T0(3, 0) + 0.8, off=(120, -150), size=36)
        if t > T0(3, 2) + 0.3:
            cs = cat_state(t)["p3"]
            bang(d, e, V(cs[0], cs[1] + 1.4, cs[2]), t, T0(3, 2) + 0.4, off=(80, -10))
            readout(d, e, V(cs[0], cs[1] + 1.0, cs[2]), "KEDİ = İNSAN?", RED, t, T0(3, 2) + 0.6, off=(-100, -140))
    else:
        if t < T0(4, 1) + 0.3:
            tag(d, e, V(DOOR_X, DOOR_H + 0.4, RZ0 + 0.35), "OTOMATİK KAPI", t, T0(4, 0) + 0.3, off=(-120, 190), size=48)
        if t > T0(4, 1) + 0.9:
            readout(d, e, V(DOOR_X + 0.15, 1.0, RZ0 + 1.0), "PİZZA: KEDİDE", RED, t, T0(4, 1) + 1.0, off=(130, -200))

def render(t):
    eye, tgt, fov = cam_at(t)
    eng.shadow_begin((0.0, 1.4, 0.0), 9.0)
    world(t)
    eng.begin(eye, tgt, fov, "#1a1d33")
    world(t)
    im = Image.fromarray(post(eng.end()))
    if PREV:
        im = im.resize((W, H), Image.LANCZOS)
    return hud(im, t, eng)

# ---------------- HUD ----------------
FD = "/usr/share/fonts/truetype/dejavu/"
FB = {}
def fnt(sz):
    if sz not in FB: FB[sz] = ImageFont.truetype(FD + "DejaVuSans-Bold.ttf", sz)
    return FB[sz]
INK = (240, 244, 255); AMBER = (251, 191, 36); TEAL = (45, 226, 210); RED = (255, 77, 77)
def center(d, y, text, f, fill, x0=0, x1=W, stroke=0, sfill=(0, 0, 0)):
    w = d.textlength(text, font=f)
    d.text(((x0 + x1) / 2 - w / 2, y), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=sfill)

def caption(d, t):
    for c in clips:
        if c["start"] - 0.05 <= t <= c["start"] + c["dur"] + 0.3:
            rel = t - c["start"]
            toks = c["toks"]; tb = c["tb"]
            cur = 0
            for i, (a, b) in enumerate(tb):
                if rel >= a - 0.02: cur = i
            # sayfa: en cok 3 kelime / 880 px
            pages = []; page = []
            f = fnt(76)
            for i in range(len(toks)):
                trial = page + [i]
                wtxt = " ".join(toks[j][0] for j in trial)
                if len(trial) > 3 or d.textlength(wtxt, font=f) > 900:
                    pages.append(page); page = [i]
                else:
                    page = trial
            if page: pages.append(page)
            pg = next((p for p in pages if cur in p), pages[-1])
            fnt_big = fnt(86)
            # genislikler
            ws = []; x_tot = 0
            for j in pg:
                fn = fnt_big if j == cur else f
                ww = d.textlength(toks[j][0], font=fn); ws.append(ww); x_tot += ww
            sp = 22
            x = W / 2 - (x_tot + sp * (len(pg) - 1)) / 2
            y = 1380
            for j, ww in zip(pg, ws):
                w_, fl = toks[j]
                if fl == "r": col = (255, 84, 84)
                elif fl == "t": col = (45, 226, 210)
                elif j == cur: col = (255, 226, 90)
                else: col = (255, 255, 255)
                fn = fnt_big if j == cur else f
                d.text((x, y - (6 if j == cur else 0)), w_, font=fn, fill=col, stroke_width=7, stroke_fill=(10, 12, 28))
                x += ww + sp
            return

def tag(d, e, p, text, t, t0, off=(0, -170), col=TEAL, size=44):
    """Dunya noktasina uzanan turkuaz etiket."""
    k = pop(t, t0, 0.4)
    if k <= 0.01: return
    x, y = e.project(p)
    x *= W / RW; y *= H / RH
    f = fnt(size)
    tw = d.textlength(text, font=f)
    bx, by = x + off[0], y + off[1]
    bx = max(tw / 2 + 50, min(W - tw / 2 - 50, bx)); by = max(430, min(1280, by))
    d.line((x, y, bx, by), fill=col, width=5)
    d.ellipse((x - 11, y - 11, x + 11, y + 11), fill=col, outline=(255, 255, 255), width=3)
    pw, ph = tw + 44, size + 30
    # pop: pill buyur
    s = min(1.0, k)
    d.rounded_rectangle((bx - pw / 2 * s, by - ph / 2 * s, bx + pw / 2 * s, by + ph / 2 * s), 22, fill=(10, 40, 48), outline=col, width=5)
    if s > 0.8:
        d.text((bx - tw / 2, by - size * 0.62), text, font=f, fill=col)

def bang(d, e, p, t, t0, off=(0, -80)):
    k = pop(t, t0, 0.3)
    if k <= 0.01: return
    x, y = e.project(p); x *= W / RW; y *= H / RH
    bx = x + off[0]; by = y + off[1] + 8 * math.sin(t * 9)
    r = 52 * min(1.1, k)
    d.ellipse((bx - r, by - r, bx + r, by + r), fill=(235, 40, 50), outline=(255, 255, 255), width=6)
    f = fnt(int(r * 1.35))
    tw = d.textlength("!", font=f)
    d.text((bx - tw / 2, by - r * 0.85), "!", font=f, fill=(255, 255, 255))

def readout(d, e, p, text, col, t, t0, off=(0, -110), size=36):
    k = pop(t, t0, 0.3)
    if k <= 0.01: return
    x, y = e.project(p); x *= W / RW; y *= H / RH
    f = fnt(size); tw = d.textlength(text, font=f)
    bx, by = x + off[0], y + off[1]
    bx = max(tw / 2 + 40, min(W - tw / 2 - 40, bx)); by = max(430, min(1280, by))
    d.rounded_rectangle((bx - tw / 2 - 18, by - size * 0.8, bx + tw / 2 + 18, by + size * 0.8), 14, fill=(14, 14, 28), outline=col, width=4)
    d.text((bx - tw / 2, by - size * 0.62), text, font=f, fill=col)


if STILL:
    render(STILL[0]).save(STILL[1]); print("kaydedildi", STILL[1]); sys.exit()
if "--stills" in sys.argv:
    i = sys.argv.index("--stills"); ts = [float(x) for x in sys.argv[i + 1].split(",")]; pre = sys.argv[i + 2]
    for tt in ts:
        render(tt).resize((540, 960), Image.LANCZOS).save(f"{pre}_{tt:05.1f}.png"); print("kaydedildi", tt, flush=True)
    sys.exit()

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
def sfx_alarm(dur=1.6):
    n = int(dur * SR); t = np.arange(n) / SR
    gate = (np.sin(2 * np.pi * 9 * t) > 0).astype(np.float32)
    return (np.sin(2 * np.pi * 1760 * t) * gate * 0.25 * np.minimum(1, t * 30) * np.minimum(1, (dur - t) * 30)).astype(np.float32)
def sfx_slap(dur=0.25):
    n = int(dur * SR); t = np.arange(n) / SR
    rng = np.random.default_rng(3)
    return (rng.standard_normal(n) * np.exp(-t * 28) * 0.7).astype(np.float32)
def sfx_splash(dur=1.0):
    n = int(dur * SR); t = np.arange(n) / SR
    rng = np.random.default_rng(5); x = rng.standard_normal(n)
    lp = np.convolve(x, np.ones(18) / 18, mode="same")
    return (lp * np.exp(-t * 3.5) * 1.8).astype(np.float32)
def sfx_twang(dur=0.6):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 90 + 380 * np.exp(-t * 9)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 7) * 0.7).astype(np.float32)
def sfx_tada():
    out = np.zeros(int(1.6 * SR), np.float32)
    for k, f in enumerate((523, 659, 784, 1047)):
        s = int(k * 0.12 * SR); d = sfx_ding(f, 1.0)
        out[s:s + len(d)] += d[: len(out) - s] * 0.8
    return out
def sfx_meow(dur=0.5):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 520 + 340 * np.sin(np.pi * t / dur)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / dur) * 0.35).astype(np.float32)

NS = int(TOTAL * SR) + SR
voice = np.zeros(NS, np.float32); fx = np.zeros(NS, np.float32)
def put(arr, a, at, g=1.0):
    s = int(at * SR); e_ = min(NS, s + len(a))
    if s < NS and s >= 0: arr[s:e_] += a[: e_ - s] * g
for c in clips:
    put(voice, c["audio"], c["start"])
for i in range(1, len(SCRIPT)):
    put(fx, sfx_whoosh(), scene_start[i] - 0.25, 0.55)
def bell_sfx():
    a = sfx_ding(1320, 0.8); b = sfx_ding(990, 0.8) * 0.8
    return a + b
for k in range(2):
    put(fx, bell_sfx(), T0(0, 0) + 0.3 + 0.5 * k, 0.7)
put(fx, sfx_slap(), T0(0, 2) + 0.8, 0.6)
put(fx, sfx_whoosh(0.5), T0(1, 0) + 0.4, 0.5)
put(fx, sfx_slap(), T0(1, 1) + 0.75, 0.9)
put(fx, sfx_boing(), T0(1, 1) + 1.0, 0.5)
put(fx, sfx_meow(0.7), T0(1, 2) + 0.5, 0.8)
put(fx, sfx_ding(660), T0(2, 0) + 0.4, 0.5)
put(fx, sfx_twang(), T0(2, 1) + 0.35, 0.8)
put(fx, sfx_slap(), T0(2, 2) + 0.55, 1.0)
put(fx, sfx_boing(), T0(2, 2) + 0.7, 0.6)
put(fx, sfx_ding(740), T0(3, 0) + 0.2, 0.6)
put(fx, sfx_ding(880), T0(3, 1) + 0.3, 0.5)
put(fx, sfx_meow(0.5), T0(3, 2) + 0.4, 0.7)
put(fx, sfx_tada(), T0(4, 0) + 0.15, 0.7)
put(fx, sfx_meow(0.8), T0(4, 1) + 1.2, 0.7)
put(fx, sfx_boing(), T0(4, 1) + 1.0, 0.4)
UM = Path("/tmp/user_music.wav")
if UM.exists():
    with wave.open(str(UM)) as w_:
        um = np.frombuffer(w_.readframes(w_.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32).T / 32768.0
    st0 = int(48 * SR); need = int((TOTAL + 1.0) * SR)
    seg_ = um[:, st0:st0 + need].copy()
    f_ = int(0.8 * SR); seg_[:, :f_] *= np.linspace(0, 1, f_); seg_[:, -int(1.2 * SR):] *= np.linspace(1, 0, int(1.2 * SR))
    mus = music.duck(seg_, voice, depth=0.4) * 0.5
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

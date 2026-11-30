"""Bolum 14 (3B, komedi, zincirleme): "Evde klima yok: serinlemeyi nasil icat edersin?"
Sablon Bolum 13 ile ayni (ikinci tekil kisi, her cozum yeni sorun; kelime kelime altyazi, kirmizi sorun / turkuaz cozum, etiketler).
Kullanim: python serinlik_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Sahibin .glb modelleri kullanilmaz: kedi ve tum nesneler kodla uretilen ilkellerden. Ses: tools/tts.py + tools/music.py + numpy SFX.
Kisim: Bolum 13 uretici dosyasindan (uyanma_icat.py) turetilmistir."""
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
TMP = Path("/tmp/serin"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 14
RW, RH = (540, 960) if PREV else (1080, 1920)

# ---------------- anlatim: *kirmizi* = sorun, _turkuaz_ = cozum ----------------
SCRIPT = [
    ["Yaz ortası, termometre *kırk iki* derece.", "Evde klima *yok.*", "Sen de *eriyorsun.*"],
    ["O zaman _vantilatör_ alırsın.", "Ama kâğıtlar *uçuşur,*", "kedi de *havalanır.*"],
    ["O zaman _buz dolu kova_ getirirsin.", "Ama buz *iki dakikada* erir.", "Ayakların *göle* döner."],
    ["O zaman kovayı _vantilatörün önüne_ koyarsın.", "Hava _buz gibi_ olur.", "Ama kedi *kovayı devirir.*"],
    ["Tebrikler! _Klimayı_ icat ettin.", "Tek sorun: kedi *senin yerine* oturdu.", "Sen olsan nasıl serinlerdin? Yorumlara yaz."],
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

GAPS = {(2, 2): 0.2}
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

# ---------------- sahne geometrisi ----------------
MX0, MZ = -1.0, 0.3          # adamin yeri
FAN_X, FAN_Z = 2.75, -0.5    # vantilator
BK_X, BK_Z = 1.55, 0.1       # kovanin vantilator onundeki yeri (S3/S4)
CAT_X, CAT_Z = 1.3, 0.6      # kedi (S0)
SHIRT_WET = "#a8456a"

eng = Engine(RW, RH)

def temp(t):
    s = sc_of(t)
    f = lambda a, b, t0, t1: lerp(a, b, ease(seg(t, t0, t1)))
    if s == 0: return 42.0
    if s == 1: return f(42, 40, T0(1, 0) + 0.9, T0(1, 0) + 2.4)
    if s == 2:
        d = f(40, 35, T0(2, 0) + 0.6, T0(2, 0) + 2.0)
        return f(35, 41, T0(2, 1) + 0.3, T0(2, 2) + 0.6) if t > T0(2, 1) else d
    if s == 3:
        a = f(41, 24, T0(3, 0) + 1.3, T0(3, 1) + 0.9)
        return f(24, 42, T0(3, 2) + 1.0, T0(3, 2) + 2.4) if t > T0(3, 2) + 1.0 else a
    return f(42, 24, T0(4, 0) + 0.1, T0(4, 0) + 0.9)

def fan_on(t):
    s = sc_of(t)
    return (s == 1 and t > T0(1, 0) + 0.9) or (s == 3 and t > T0(3, 0) + 1.0) or s == 4

def cool(t):
    return max(0.0, min(1.0, (42 - temp(t)) / 18.0))

def mix_hex(c0, c1, k):
    a = np.array([int(c0[i:i + 2], 16) for i in (1, 3, 5)], float); b = np.array([int(c1[i:i + 2], 16) for i in (1, 3, 5)], float)
    v = (a * (1 - k) + b * k).astype(int)
    return "#%02x%02x%02x" % tuple(v)

# ---------------- eylem durumlari ----------------
TIP0 = None
def tip_t(): return T0(3, 2) + 0.7

def man_state(t):
    s = sc_of(t)
    st = dict(M=T(MX0, 0, MZ), legs=LEG0, arms=((0.15, 0.1), (0.15, 0.1)), head=0.0, face=0.05, eyes=0.9, lean=0.0, hip=1.0, sweat=0.0, wet=0.0, sy=1.0)
    hot = cool(t) < 0.3
    if s == 0:
        melt = ease(seg(t, T0(0, 2), T0(0, 2) + 1.6))
        st["sweat"] = 1.0
        if t < T0(0, 1) - 0.1:      # yelpazeleniyor
            st["arms"] = (("ik", np.array([MX0 + 0.3 + 0.16 * math.sin(t * 11), 2.5, MZ + 0.36])), (0.15, 0.1))
            st["eyes"] = 0.6; st["face"] = 0.16; st["lean"] = -0.04
        elif t < T0(0, 2):
            st["arms"] = ((0.9 + 0.1 * math.sin(t * 7), 0.4), (0.9, 0.4)); st["eyes"] = 0.95; st["face"] = 0.1; st["lean"] = -0.05
        else:
            st["arms"] = ((0.35, 0.2), (0.35, 0.2)); st["eyes"] = 0.35; st["face"] = 0.05
            st["lean"] = -0.22 * melt; st["head"] = -0.12 * melt; st["sy"] = 1 - 0.16 * melt
    elif s == 1:
        on = t > T0(1, 0) + 0.9
        st["sweat"] = 0.0 if (on and t < T0(1, 1) - 0.2) else (1.0 if not on else 0.0)
        if not on:
            st["lean"] = -0.12; st["eyes"] = 0.45; st["face"] = 0.05; st["arms"] = ((0.3, 0.2), (0.3, 0.2))
        elif t < T0(1, 1) + 0.1:
            fl = 0.12 * math.sin(t * 5)
            st["arms"] = ((2.0 + fl, 1.8), (2.0 - fl, 1.8)); st["eyes"] = 0.1; st["face"] = 0.14
        elif t < T0(1, 2) + 0.2:
            fl = 0.3 * math.sin(t * 14)
            st["arms"] = ((2.6 + fl, 2.4), (2.4 - fl, 2.2)); st["eyes"] = 1.2; st["face"] = 0.22
        else:
            st["head"] = 0.25 if t < T0(1, 2) + 2.2 else 0.0
            st["arms"] = ((2.7, 2.4), (2.5, 2.3)) if t < T0(1, 2) + 2.2 else ((0.2, 0.1), (0.2, 0.1))
            st["eyes"] = 1.25; st["face"] = 0.24
    elif s == 2:
        b0, b1, b2 = T0(2, 0), T0(2, 1), T0(2, 2)
        melt = seg(t, b1 + 0.1, b2 + 0.3)
        if t < b0 + 0.7:
            st["lean"] = -0.12; st["eyes"] = 0.45; st["sweat"] = 1.0; st["arms"] = ((0.3, 0.2), (0.3, 0.2))
        elif t < b1 + 1.6:
            st["eyes"] = 0.1; st["face"] = 0.12; st["arms"] = ((0.8, 0.5), (0.8, 0.5))
            if t > b1 + 1.4:
                st["eyes"] = 0.9
        else:
            fl = 0.25 * math.sin(t * 13)
            st["arms"] = ((2.4 + fl, 2.1), (2.2 - fl, 2.0)); st["eyes"] = 1.2; st["face"] = 0.22
            st["sweat"] = min(1.0, melt * 1.5)
            if t > b2 + 0.4: st["head"] = -0.3
    elif s == 3:
        c0, c1, c2 = T0(3, 0), T0(3, 1), T0(3, 2)
        tip = tip_t()
        st["M"] = T(MX0 - 0.1, 0, MZ)
        if t < c0 + 1.2:
            st["lean"] = -0.12; st["eyes"] = 0.45; st["sweat"] = 1.0; st["arms"] = ((0.3, 0.2), (0.3, 0.2))
        elif t < tip + 0.2:
            st["eyes"] = 0.1; st["face"] = 0.14; st["arms"] = ((1.7 + 0.08 * math.sin(t * 4), 1.5), (1.7, 1.5))
        else:
            fl = 0.3 * math.sin(t * 14)
            st["arms"] = ((2.6 + fl, 2.4), (2.4 - fl, 2.2)); st["eyes"] = 1.3; st["face"] = 0.25
            if t > tip + 1.4:
                st["arms"] = ((0.2, 0.1), (0.2, 0.1)); st["face"] = 0.04; st["eyes"] = 0.6; st["head"] = -0.15
        st["wet"] = ease(seg(t, tip + 0.8, tip + 1.4))
    else:
        e0, e1, e2 = T0(4, 0), T0(4, 1), T0(4, 2)
        st["wet"] = 1.0
        x = 0.45
        if t < e1 + 0.5:
            cheer = 0.2 * math.sin(t * 9)
            st["M"] = T(x, 0, MZ)
            st["arms"] = ((2.7 + cheer, 2.7), (2.7 - cheer, 2.7)); st["face"] = 0.22; st["eyes"] = 1.1
            if t > e1 + 0.15: st["eyes"] = 1.3; st["face"] = 0.2
        else:
            u = t - (e1 + 0.5)
            k = ease(seg(u, 0.0, 1.5))
            xx = lerp(x, -1.15, k)
            st["M"] = T(xx, 0, MZ) @ Ry(math.pi)
            st["M"] = T(xx, 0, MZ) @ (Ry(math.pi) if k < 1.0 else np.eye(4))
            moving = 0.0 < k < 1.0
            if k > 0.0 and k < 1.0:
                st["M"] = T(xx, 0, MZ) @ Ry(math.pi)   # sirtini donup yurur (-x'e bakar)
                st["legs"] = walk_legs(u * 12, 0.5); st["lean"] = -0.12
            else:
                st["M"] = T(xx, 0, MZ)
            st["arms"] = ((0.3, 0.2), (0.3, 0.2)); st["eyes"] = 0.4; st["face"] = 0.04; st["sweat"] = min(1.0, k * 1.5)
            st["head"] = -0.15
    return st

CATC, CATW, CATP = "#f2a65a", "#fff1e0", "#ff8fa3"

def cat(e, M, t, sit=0.0, flat=0.0, eyes=1.0, tongue=0.0, paw=0.0, fly=0.0, walk=0.0):
    k = 1.0 - 0.55 * flat
    by = lerp(0.56, 0.3, flat)
    B = M @ T(-0.05, by + 0.1 * sit, 0) @ Rz(0.5 * sit)
    e.draw("sphere", B @ S(1.3, 0.8 * k, 0.84), CATC, spec=0.2)
    e.draw("sphere", B @ T(0.05, -0.14 * k, 0) @ S(0.95, 0.5 * k, 0.72), CATW, spec=0.1)
    # sirt cizgileri
    for i in range(3):
        e.draw("rbox", B @ T(-0.25 + 0.25 * i, 0.36 * k, 0) @ S(0.07, 0.05, 0.5), "#d9813a", cast=False)
    H = M @ T(0.66 - 0.04 * sit, by + 0.42 + 0.3 * sit - 0.18 * flat, 0)
    e.draw("sphere", H @ S(0.62, 0.55, 0.66), CATC, spec=0.25)
    e.draw("sphere", H @ T(0.22, -0.1, 0) @ S(0.3, 0.2, 0.36), CATW)
    for zz in (0.21, -0.21):
        e.draw("rbox", H @ T(-0.06, 0.32, zz) @ Rz(0.15) @ S(0.2, 0.3, 0.1), CATC, spec=0.2)
        e.draw("rbox", H @ T(-0.03, 0.31, zz * 1.1) @ Rz(0.15) @ S(0.11, 0.18, 0.06), CATP, cast=False)
    for zz in (0.16, -0.16):
        if eyes > 0.25:
            e.draw("sphere", H @ T(0.25, 0.06, zz) @ S(0.17, 0.17 * eyes, 0.15), "#ffffff", spec=0.5)
            e.draw("sphere", H @ T(0.31, 0.06, zz) @ S(0.09, 0.1 * eyes, 0.08), "#101018", spec=0.6)
        else:
            e.draw("rbox", H @ T(0.29, 0.05, zz) @ S(0.04, 0.025, 0.17), "#3b2a24", cast=False)
    e.draw("sphere", H @ T(0.34, -0.02, 0) @ S(0.09, 0.07, 0.1), CATP)
    if tongue > 0.01:
        e.draw("rbox", H @ T(0.3, -0.2 - 0.05 * tongue, 0) @ S(0.07, 0.22 * tongue, 0.1), CATP, cast=False)
    for zz in (0.16, -0.16):
        e.draw("rbox", H @ T(0.3, -0.07, zz * 1.6) @ S(0.02, 0.02, 0.5), "#ffffff", cast=False)
    # bacaklar
    for xx in (0.42, -0.45):
        for zz in (0.24, -0.24):
            if sit > 0.5 and xx < 0: continue
            leg = 0.42 * (1 - flat) + 0.08
            ph = math.sin(t * 14 + (xx > 0) * 3 + (zz > 0) * 1.5) * 0.35 * walk
            Lm = M @ T(xx, leg * 0.55, zz)
            if fly > 0.01:
                Lm = Lm @ Rz((0.9 if xx > 0 else -0.9) * fly) @ Rx(0.0)
            if paw > 0.01 and xx > 0 and zz > 0:
                Lm = M @ T(xx, leg * 0.8, zz) @ Rz(-1.0 * paw) @ T(0, -leg * 0.25, 0)
            e.draw("cyl", Lm @ Rz(ph) @ S(0.17, leg, 0.17), CATC, spec=0.2)
            e.draw("sphere", Lm @ Rz(ph) @ T(0, -leg * 0.5, 0.0) @ S(0.22, 0.14, 0.2), CATW)
    # kuyruk
    wag = math.sin(t * 5)
    for i in range(7):
        px = -0.68 - 0.1 * i
        py = by + 0.1 + 0.07 * i + 0.012 * i * i
        pz = 0.06 * i * wag
        e.draw("sphere", M @ T(px, py, pz) @ S(0.17 - 0.012 * i), CATC if i < 6 else "#d9813a", spec=0.2)

def cat_state(t):
    """Kedi: dict(M, kw)"""
    s = sc_of(t)
    if s == 0:
        return dict(M=T(CAT_X, 0, CAT_Z) @ Ry(0.3), kw=dict(flat=0.85, eyes=0.1, tongue=1.0))
    if s == 1:
        c2 = T0(1, 2)
        if t < c2 + 0.3:
            return dict(M=T(0.95, 0, 0.55) @ Ry(0.6), kw=dict(sit=1.0, eyes=0.9 if t < T0(1, 1) else 1.2))
        k = seg(t, c2 + 0.3, c2 + 1.7)
        p = ballistic((0.95, 0.0, 0.55), (-3.4, 0.0, 0.4), k, 3.4)
        M = T(*p) @ Rz(-k * 2 * math.pi * 1.5) @ T(0, -0.5, 0) @ Ry(0.6)
        return dict(M=M, kw=dict(fly=1.0, eyes=1.3))
    if s == 2:
        c2 = T0(2, 2)
        return dict(M=T(1.95, 0, 0.7) @ Ry(2.4), kw=dict(sit=1.0, eyes=1.0 if t < c2 else 0.1))
    if s == 3:
        c1, c2 = T0(3, 1), T0(3, 2)
        tip = tip_t()
        face = 2.3
        if t < c1 + 0.2:
            return dict(M=T(4.8, 0, 1.25) @ Ry(math.pi), kw=dict(eyes=1.0))
        k = ease(seg(t, c1 + 0.2, c1 + 1.7))
        x = lerp(4.8, 2.95, k)
        bob = 0.05 * abs(math.sin(t * 10)) if 0 < k < 1 else 0.0
        yaw = lerp(math.pi, face, ease(seg(t, c1 + 1.2, c1 + 1.7)))
        pw = ease(seg(t, c2 + 0.1, c2 + 0.55)) * (1 - ease(seg(t, tip + 0.1, tip + 0.5)))
        M = T(x, bob, 1.25) @ Ry(yaw)
        if t > tip + 0.6:
            return dict(M=T(x, 0, 1.25) @ Ry(face), kw=dict(sit=1.0, eyes=0.1))
        return dict(M=M, kw=dict(paw=pw, walk=1.0 if 0 < k < 1 else 0.0, eyes=1.0))
    e0, e1, e2 = T0(4, 0), T0(4, 1), T0(4, 2)
    if t < e1 + 0.1:
        return dict(M=T(4.4, 0, 1.15) @ Ry(math.pi), kw=dict(eyes=1.0))
    k = seg(t, e1 + 0.1, e1 + 0.95)
    x = lerp(4.4, 0.55, ease(k)); z = lerp(1.15, 0.45, ease(k))
    yaw = math.pi if k < 1.0 else lerp(math.pi, 0.0, ease(seg(t, e1 + 0.95, e1 + 1.3)))
    y = 0.4 * math.sin(math.pi * seg(t, e1 + 0.8, e1 + 1.0)) if k >= 1.0 else 0.0
    if t < e1 + 1.3:
        return dict(M=T(x, y, z) @ Ry(yaw), kw=dict(walk=1.0 if k < 1.0 else 0.0, eyes=1.0))
    return dict(M=T(0.55, 0, 0.45), kw=dict(sit=1.0, eyes=0.1))

# ---------------- cizim: nesneler ----------------
def room(e, t):
    c = cool(t)
    sky = tuple(int(v) for v in (np.array([255, 200, 90]) * (1 - c) + np.array([150, 215, 255]) * c))
    wall = mix_hex("#e8a47a", "#8fb4d8", c)
    e.draw("rbox", T(0.5, -0.2, 8) @ S(44, 0.4, 40), "#b98a5e", mat=1, spec=0.25)
    e.draw("rbox", T(0.5, 3.9, -2.55) @ S(24, 8.2, 0.2), wall, mat=2, spec=0.05)
    e.draw("rbox", T(0.5, 0.26, -2.4) @ S(24, 0.5, 0.14), "#f4efe6", spec=0.2)
    # hali
    e.draw("cyl", T(0.5, 0.045, 0.1) @ S(8.6, 0.09, 3.8), "#c84b4b", mat=3, spec=0.0)
    e.draw("cyl", T(0.5, 0.095, 0.1) @ S(8.2, 0.02, 3.4), "#e07a5f", mat=3, spec=0.0, cast=False)
    # pencere + guneş
    wx, wy = -0.4, 4.7
    e.draw("rbox", T(wx, wy, -2.4) @ S(3.2, 2.9, 0.14), "#f4efe6")
    e.draw("box", T(wx, wy, -2.3) @ S(2.8, 2.5, 0.03), sky, 0.95)
    e.draw("box", T(wx, wy, -2.28) @ S(0.07, 2.5, 0.05), "#f4efe6")
    e.draw("box", T(wx, wy, -2.28) @ S(2.8, 0.07, 0.05), "#f4efe6")
    sunk = 1.0 - c
    if sunk > 0.02:
        e.draw("sphere", T(wx + 0.5, wy + 0.4, -2.25) @ S(0.55 + 0.7 * sunk, 0.55 + 0.7 * sunk, 0.1), "#ffe45c", 1.0, cast=False)
    # tablo
    e.draw("rbox", T(2.7, 4.6, -2.4) @ S(1.6, 1.25, 0.09), "#fff7e6")
    e.draw("sphere", T(2.7, 4.65, -2.33) @ S(0.75, 0.65, 0.06), "#06d6a0"); e.draw("rbox", T(2.7, 4.25, -2.33) @ S(1.05, 0.15, 0.05), "#ffd166")
    # saksi
    qx = -3.0
    e.draw("cyl", T(qx, 0.4, -1.8) @ S(0.8, 0.8, 0.8), "#c1664a")
    for k in range(5):
        a = k * 1.256
        e.draw("sphere", T(qx + 0.3 * math.cos(a), 1.3 + 0.1 * (k % 2), -1.8 + 0.3 * math.sin(a)) @ S(0.55, 0.8, 0.45), "#3fa65b" if k % 2 else "#2f8f4a")

def fan(e, t, k_show):
    if k_show < 0.01: return
    on = fan_on(t)
    spin = t * 45 if on else 0.4
    base = T(FAN_X, 0, FAN_Z) @ S(k_show)
    e.draw("cyl", base @ T(0, 0.07, 0) @ S(1.0, 0.14, 1.0), "#546e7a", spec=0.4)
    e.draw("cyl", base @ T(0, 1.1, 0) @ S(0.13, 2.1, 0.13), "#b0bec5", spec=0.6)
    Mh = base @ T(0, 2.3, 0) @ Ry(-math.pi / 2)
    e.draw("cyl", Mh @ T(0, 0, -0.25) @ Rx(math.pi / 2) @ S(0.5, 0.35, 0.5), "#78909c", spec=0.5)
    e.draw("torus", Mh @ Rx(math.pi / 2) @ S(1.55, 0.4, 1.55), "#90a4ae", spec=0.7)
    for i in range(3):
        e.draw("rbox", Mh @ T(0, 0, 0.05) @ Rz(spin + i * 2 * math.pi / 3) @ T(0, 0.34, 0) @ S(0.24, 0.62, 0.04), "#4fc3f7", alpha=1.0, spec=0.4)
    e.draw("sphere", Mh @ T(0, 0, 0.1) @ S(0.22), "#eceff1", spec=0.6)

def wind(e, t, col, t_on):
    if not fan_on(t): return
    for i in range(10):
        y = 1.3 + 0.22 * i + 0.04 * math.sin(i * 3)
        z = FAN_Z + 0.2 + 0.18 * ((i * 7) % 5) - 0.1
        ph = (t * 1.6 + i * 0.173) % 1.0
        x = FAN_X - 0.9 - ph * 6.5
        a = 0.55 * math.sin(math.pi * ph)
        e.draw("box", T(x, y, z) @ S(0.8, 0.035, 0.035), col, 0.6, a, False, cast=False)

def papers(e, t):
    s = sc_of(t)
    t0 = T0(1, 1) - 0.1
    if s != 1 or t < t0: return
    rng = np.random.default_rng(5)
    for i in range(8):
        ph = rng.random(); y0 = 1.2 + rng.random() * 2.0; z = -0.3 + rng.random() * 1.0
        u = ((t - t0) * 0.55 + ph) % 1.0
        x = FAN_X - 0.7 - u * 7.6
        y = y0 + 0.5 * math.sin(u * 14 + i)
        e.draw("box", T(x, y, z) @ Rx(u * 20 + i) @ Rz(u * 13) @ S(0.55, 0.02, 0.7), "#ffffff", 0.0, cast=False)

def bucket(e, t, x, z, ang=0.0, ice=1.0, k_show=1.0, water=True, wobble=0.0):
    if k_show < 0.01: return
    px = x - 0.75
    G = T(px, 0, z) @ Rz(ang) @ T(-px, 0, -z)
    M = G @ T(x, 0, z) @ S(k_show)
    e.draw("cyl", M @ T(0, 0.45, 0) @ S(1.5, 0.9, 1.5), "#ff8f3c", spec=0.35)
    e.draw("torus", M @ T(0, 0.88, 0) @ S(1.5, 1.4, 1.5), "#c2611a", spec=0.4)
    e.draw("rbox", M @ T(0, 0.62, 0.0) @ S(1.52, 0.18, 1.52), "#2d6cdf", spec=0.3, cast=False)
    return M

def bucket_top(e, t, M, ice, melt_t):
    """Su yuzeyi + buz kupleri (saydam parcalar, en son cizilir)."""
    if M is None: return
    e.draw("cyl", M @ T(0, 0.86, 0) @ S(1.42, 0.03, 1.42), "#8fd8ff", 0.2, 0.75, False, cast=False)
    if ice < 0.03: return
    for i in range(7):
        a = i * 0.9 + 0.3; rr = 0.42 * (0.4 + (i % 3) * 0.3)
        sz = 0.34 * ice
        bob = 0.03 * math.sin(t * 3 + i)
        e.draw("rbox", M @ T(rr * math.cos(a), 0.93 + bob, rr * math.sin(a)) @ Ry(a) @ S(sz), "#d9f3ff", 0.15, 0.88, False, cast=False)

def puddle(e, x, z, r, a=0.7):
    if r < 0.05: return
    e.draw("cyl", T(x, 0.115, z) @ S(2 * r, 0.03, 1.1 * r), "#7fd0ff", 0.12, a, False, spec=0.8, cast=False)

def sweat(e, t, pos, amount, col="#aee6ff"):
    if amount < 0.05: return
    for i in range(6):
        ph = (t * 1.4 + i / 6.0) % 1.0
        e.draw("sphere", T(pos[0] + 0.45 * math.sin(i * 2.1) * (0.4 + ph), pos[1] + 0.1 - 1.3 * ph * ph, pos[2] + 0.2 * math.cos(i * 1.7)) @ S(0.075, 0.12, 0.075), col, 0.3, 0.9 * amount * (1 - ph * 0.6), False, cast=False)

def confetti(e, t, t0):
    if t < t0: return
    rng = np.random.default_rng(11)
    cols = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#ff9f1c"]
    for i in range(70):
        x = lerp(-3.0, 4.2, rng.random()); ph = rng.random(); sp = 1.4 + rng.random()
        y = 7.5 - ((t - t0) * sp + ph * 6.0) % 7.6
        if y < 0.1: continue
        e.draw("box", T(x, y, -0.8 + rng.random() * 1.6) @ Rx(t * 3 + i) @ Rz(t * 4 + i) @ S(0.16, 0.02, 0.1), cols[i % 5], 0.0, cast=False)

def splash_arcs(e, t, t0):
    """Kova devrilince adama dogru ucan su damlalari."""
    if not (t0 < t < t0 + 1.6): return
    rng = np.random.default_rng(9)
    for i in range(16):
        d = rng.random() * 0.5
        k = (t - t0 - d * 0.5) / 0.9
        if not (0 < k < 1): continue
        p = ballistic((BK_X - 0.8, 0.7, BK_Z + 0.2 * (rng.random() - 0.5)), (MX0 + 0.3 + rng.random() * 0.8 - 0.4, 1.4 + rng.random(), MZ), k, 0.9)
        e.draw("sphere", T(*p) @ S(0.12), "#8fd8ff", 0.2, 0.9, False, cast=False)

def world(t):
    s = sc_of(t)
    room(eng, t)
    # puddle (altta, alfa) en son cizilecek; once opak nesneler
    st = man_state(t)
    shirt = mix_hex(SHIRT, SHIRT_WET, st["wet"]) if st["wet"] > 0 else SHIRT
    person(eng, st["M"] @ S(1, st["sy"], 1), st["hip"], st["lean"], st["head"], st["legs"], st["arms"], face=st["face"], eyes=st["eyes"], t=t, shirt=shirt)
    cs = cat_state(t)
    cat(eng, cs["M"] @ S(1.0), t, **cs["kw"])
    # vantilator (S1'den itibaren)
    kfan = pop(t, T0(1, 0) + 0.2, 0.5) if s == 1 else (1.0 if s >= 2 else 0.0)
    fan(eng, t, kfan)
    # kova
    Mb = None; ice = 1.0
    if s == 2:
        kb = pop(t, T0(2, 0) + 0.2, 0.45)
        ice = 1.0 - seg(t, T0(2, 1) + 0.1, T0(2, 2) + 0.2)
        Mb = bucket(eng, t, MX0, MZ, ice=ice, k_show=kb)
    elif s == 3:
        kb = pop(t, T0(3, 0) + 0.15, 0.45)
        tip = tip_t()
        ang = 1.75 * ease(seg(t, tip, tip + 0.7))
        Mb = bucket(eng, t, BK_X, BK_Z, ang=ang, k_show=kb)
        ice = 1.0 - 0.5 * ease(seg(t, tip + 0.1, tip + 0.9))
    elif s == 4:
        kb = pop(t, T0(4, 0) + 0.1, 0.45)
        Mb = bucket(eng, t, BK_X, BK_Z, k_show=kb)
    # saydam katman
    if s == 3 and t > tip_t() + 0.05:
        pass
    bucket_top(eng, t, Mb, ice if Mb is not None and not (s == 3 and t > tip_t() + 0.05) else (0.0 if s == 3 else ice), 0)
    # su birikintileri
    if s == 0:
        puddle(eng, MX0, MZ + 0.1, 0.5 + 0.9 * ease(seg(t, T0(0, 2), T0(0, 2) + 2.0)))
    if s == 2:
        r = 0.9 + 2.6 * ease(seg(t, T0(2, 1) + 0.5, T0(2, 2) + 1.4))
        puddle(eng, MX0, MZ, r)
    if s == 3 and t > tip_t() + 0.25:
        k = ease(seg(t, tip_t() + 0.25, tip_t() + 1.5))
        puddle(eng, lerp(BK_X - 0.9, -0.2, k), 0.5, 0.2 + 2.2 * k)
        splash_arcs(eng, t, tip_t() + 0.1)
    # ruzgar ve kagitlar
    wind(eng, t, "#ffd9a8" if cool(t) < 0.35 and s <= 2 else "#bfefff", 0)
    papers(eng, t)
    # ter / damla
    hp = (st["M"][0, 3] + 0.25, 2.55, st["M"][2, 3])
    sweat(eng, t, hp, st["sweat"])
    if st["wet"] > 0.1:
        sweat(eng, t * 1.3, hp, st["wet"], "#8fd8ff")
    if s == 4:
        confetti(eng, t, T0(4, 0) + 0.2)

# ---------------- kamera ----------------
def V(*a): return np.array(a, float)
KEYS = {
    (0, 0): (V(0.2, 3.2, 12.5), V(0.3, 1.9, 0.0), 46),
    (0, 1): (V(-0.3, 3.0, 9.5), V(-0.5, 2.0, 0.0), 42),
    (0, 2): (V(0.2, 3.0, 11.0), V(0.2, 1.5, 0.0), 46),
    (1, 0): (V(0.6, 3.2, 13.5), V(0.6, 1.9, 0.0), 46),
    (1, 1): (V(0.5, 3.4, 14.5), V(0.5, 2.2, 0.0), 46),
    (1, 2): (V(-0.2, 3.6, 15.0), V(-0.2, 2.7, 0.0), 46),
    (2, 0): (V(-0.4, 3.0, 10.5), V(-0.5, 1.5, 0.0), 44),
    (2, 1): (V(0.0, 3.4, 12.5), V(0.0, 1.4, 0.0), 46),
    (2, 2): (V(0.2, 4.5, 14.0), V(0.2, 1.0, 0.0), 46),
    (3, 0): (V(1.0, 3.2, 14.5), V(1.0, 2.0, 0.0), 46),
    (3, 1): (V(0.9, 3.0, 12.5), V(0.9, 2.0, 0.0), 46),
    (3, 2): (V(1.2, 3.4, 13.5), V(1.0, 1.6, 0.0), 46),
    (4, 0): (V(0.6, 3.2, 12.5), V(0.6, 2.0, 0.0), 46),
    (4, 1): (V(0.8, 3.4, 14.0), V(0.6, 1.6, 0.0), 46),
    (4, 2): (V(0.8, 3.0, 10.5), V(0.7, 1.4, 0.0), 44),
}
ORDER = sorted(KEYS.keys())

CAMO = None
if "--cam" in sys.argv:
    i = sys.argv.index("--cam"); v = [float(x) for x in sys.argv[i + 1:i + 8]]
    CAMO = (V(*v[0:3]), V(*v[3:6]), v[6])

def cam_at(t):
    if CAMO is not None: return CAMO
    cur = None
    for key in ORDER:
        if t >= T0(*key) - 0.12:
            cur = key
    if cur is None: cur = ORDER[0]
    i = ORDER.index(cur)
    e, g, f = KEYS[cur]
    t0 = T0(*cur)
    u = t - t0
    if i > 0:
        pe, pg, pf = KEYS[ORDER[i - 1]]
        a = ease(seg(t, t0 - 0.12, t0 + 0.5))
        e = pe * (1 - a) + e * a; g = pg * (1 - a) + g * a; f = pf * (1 - a) + f * a
    drift = 0.35 * u / max(1.0, CL[cur]["dur"])
    d = g - e; d /= np.linalg.norm(d)
    e = e + d * drift * 1.4 + V(0.09 * math.sin(t * 0.8), 0.06 * math.sin(t * 1.1), 0)
    return e, g, f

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

TITLES = ["SORUN: KLİMA YOK", "ÇÖZÜM 1: VANTİLATÖR", "ÇÖZÜM 2: BUZ KOVASI", "ÇÖZÜM 3: BUZ + FAN", "SONUÇ"]
SUBS = ["termometre 42 derece", "ama ortalık uçuşuyor", "ama buz hemen eriyor", "ama kedi kovayı devirir", "ev yapımı klima"]

def fit(d, text, size, maxw):
    while d.textlength(text, font=fnt(size)) > maxw and size > 30:
        size -= 2
    return fnt(size)

def hud(img, t, e):
    si = sc_of(t)
    band = Image.new("RGBA", (W, 400), (10, 12, 26, 140))
    img.paste(band, (0, 0), band)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((270, 36, 810, 92), 28, fill=(30, 41, 80), outline=AMBER, width=3)
    center(d, 46, f"KODLA GÖRELİM · BÖLÜM {BOLUM}", fnt(31), AMBER)
    center(d, 112, TITLES[si], fit(d, TITLES[si], 70, 980), INK, stroke=3)
    center(d, 206, SUBS[si], fnt(38), AMBER, stroke=2)
    tp = temp(t)
    col = (255, 100, 100) if tp > 34 else ((74, 222, 128) if tp < 28 else (255, 200, 90))
    d.rounded_rectangle((300, 290, 780, 372), 22, fill=(20, 24, 44), outline=col, width=5)
    center(d, 298, f"SICAKLIK {tp:.0f}°C", fnt(54), col, x0=300, x1=780, stroke=2)
    overlays(d, t, e)
    caption(d, t)
    if t > TOTAL - 3.6:
        center(d, 1292, "YARIN 06:00 · BÖLÜM 15", fnt(50), (56, 189, 248), stroke=3)
    return img

def overlays(d, t, e):
    s = sc_of(t)
    st = man_state(t); mx = st["M"][0, 3]
    if s == 0:
        readout(d, e, V(MX0 + 0.3, 3.0, MZ), "42°C", RED, t, T0(0, 0) + 0.3, off=(170, -60), size=44)
        if t > T0(0, 1) - 0.1:
            tag(d, e, V(0.6, 4.0, -2.3), "KLİMA: YOK", t, T0(0, 1) + 0.15, off=(0, -150), col=(255, 90, 90), size=46)
            bang(d, e, V(0.6, 4.0, -2.3), t, T0(0, 1) + 0.3, off=(210, -10))
    elif s == 1:
        tag(d, e, V(FAN_X - 0.2, 3.5, FAN_Z), "VANTİLATÖR", t, T0(1, 0) + 0.5, off=(-120, -230))
        if t > T0(1, 1) + 0.2:
            bang(d, e, V(0.4, 3.2, 0.5), t, T0(1, 1) + 0.5, off=(-30, -60))
        if t > T0(1, 2) + 0.2 and t < T0(1, 2) + 2.0:
            readout(d, e, V(-1.5, 3.9, 0.4), "KEDİ: HAVADA", RED, t, T0(1, 2) + 0.5, off=(80, -120), size=38)
    elif s == 2:
        tag(d, e, V(MX0 + 0.5, 0.95, MZ + 0.3), "BUZ KOVASI", t, T0(2, 0) + 0.5, off=(150, -330))
        if T0(2, 1) < t:
            readout(d, e, V(MX0 + 0.1, 1.5, MZ + 0.3), "BUZ: 2 DK", (255, 200, 90), t, T0(2, 1) + 0.4, off=(180, -230), size=38)
        if t > T0(2, 2) + 0.5:
            readout(d, e, V(0.4, 0.2, 0.9), "GÖL: 3 METRE", RED, t, T0(2, 2) + 0.7, off=(110, -170), size=40)
    elif s == 3:
        if t > T0(3, 0) + 0.7:
            tag(d, e, V(1.0, 2.7, 0.2), "SOĞUK RÜZGÂR", t, T0(3, 0) + 1.0, off=(-30, -300), size=44)
        if t > T0(3, 2) + 0.4 and t < tip_t() + 0.2:
            bang(d, e, V(2.3, 1.5, 1.0), t, T0(3, 2) + 0.5, off=(110, -80))
        if t > tip_t() + 0.5:
            readout(d, e, V(BK_X - 0.9, 0.9, 0.6), "KOVA DEVRİLDİ", RED, t, tip_t() + 0.6, off=(90, -230), size=38)
    else:
        tag(d, e, V(FAN_X - 0.3, 3.2, FAN_Z), "EV YAPIMI KLİMA", t, T0(4, 0) + 0.2, off=(-100, -210), size=46)
        if t > T0(4, 1) + 1.6:
            readout(d, e, V(0.55, 1.7, 0.45), "KEDİ: 24°C", (74, 222, 128), t, T0(4, 1) + 1.7, off=(140, -150), size=40)
            readout(d, e, V(mx, 3.0, MZ), "SEN: 42°C", RED, t, T0(4, 1) + 1.9, off=(0, -120), size=40)

def render(t):
    eye, tgt, fov = cam_at(t)
    eng.shadow_begin((tgt[0] + 0.5, 1.2, 0.0), 11.0)
    world(t)
    eng.begin(eye, tgt, fov, "#12142a")
    world(t)
    im = Image.fromarray(post(eng.end()))
    if PREV:
        im = im.resize((W, H), Image.LANCZOS)
    return hud(im, t, eng)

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
def sfx_fan(dur):
    n = int(dur * SR); t = np.arange(n) / SR
    rng = np.random.default_rng(2); x = rng.standard_normal(n)
    lp = np.convolve(x, np.ones(40) / 40, mode="same")
    hum = np.sin(2 * np.pi * 110 * t) * (1 + 0.25 * np.sin(2 * np.pi * 9 * t)) * 0.1
    return ((lp * 1.6 + hum) * np.minimum(1, t * 8) * np.minimum(1, (dur - t) * 8)).astype(np.float32) * 0.5
def sfx_sizzle(dur=1.6):
    n = int(dur * SR); t = np.arange(n) / SR
    rng = np.random.default_rng(8); x = rng.standard_normal(n)
    hp = x - np.convolve(x, np.ones(6) / 6, mode="same")
    return (hp * (0.5 + 0.5 * np.sin(2 * np.pi * 11 * t)) * 0.12 * np.minimum(1, t * 10) * np.minimum(1, (dur - t) * 5)).astype(np.float32)
def sfx_clink(f=2600):
    n = int(0.5 * SR); t = np.arange(n) / SR
    return (np.sin(2 * np.pi * f * t) * np.exp(-t * 14) * 0.4).astype(np.float32)

put(fx, sfx_sizzle(2.4), 0.2, 0.9)
put(fx, sfx_ding(330), T0(0, 1) + 0.15, 0.6)
put(fx, sfx_boing(), T0(0, 2) + 0.2, 0.6)
put(fx, sfx_ding(660), T0(1, 0) + 0.3, 0.6)
put(fx, sfx_fan(T0(2, 0) - T0(1, 0) - 0.4), T0(1, 0) + 0.9, 0.8)
put(fx, sfx_meow(0.7), T0(1, 2) + 0.5, 0.8)
put(fx, sfx_boing(), T0(1, 2) + 0.5, 0.5)
put(fx, sfx_ding(740), T0(2, 0) + 0.3, 0.6)
for k_ in range(4): put(fx, sfx_clink(2400 + 300 * k_), T0(2, 0) + 0.7 + 0.18 * k_, 0.7)
put(fx, sfx_splash(), T0(2, 2) + 0.2, 0.8)
put(fx, sfx_ding(880), T0(3, 0) + 0.3, 0.6)
put(fx, sfx_fan(T0(4, 2) + 3.0 - T0(3, 0) - 1.0), T0(3, 0) + 1.0, 0.8)
put(fx, sfx_meow(0.5), T0(3, 1) + 0.3, 0.7)
put(fx, sfx_slap(), tip_t(), 0.8)
put(fx, sfx_splash(), tip_t() + 0.2, 0.9)
put(fx, sfx_tada(), T0(4, 0) + 0.15, 0.7)
put(fx, sfx_meow(0.6), T0(4, 1) + 0.5, 0.8)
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

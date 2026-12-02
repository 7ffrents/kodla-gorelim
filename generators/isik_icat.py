"""Bolum 16 (3B, komedi, zincirleme): "Isigi yataktan kalkmadan nasil kapatirsin?"
Oyun gibi gercek 3B: iki odali ev, 4 duvar + tavan, dolu esyalar, zamana bagli surekli kamera yolu (Hermite).
Karakter: man3d.Man (CC0 iskeletli erkek taban model, calisma zamaninda indirilir), kedi + nesneler kodla uretilir.
Kullanim: python isik_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Kisim: Bolum 15 uretici dosyasindan (kahve_icat.py) turetilmistir (zamanlama, altyazi, etiket, ses kodu ortak)."""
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
from karakter3d import line  # noqa: E402
from man3d import Man  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
PREV = "--prev" in sys.argv
STILL = None
if "--still" in sys.argv:
    i = sys.argv.index("--still"); STILL = (float(sys.argv[i + 1]), sys.argv[i + 2])
TMP = Path("/tmp/isik"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 16
RW, RH = (540, 960) if PREV else (1080, 1920)

# ---------------- anlatim: *kirmizi* = sorun, _turkuaz_ = cozum ----------------
SCRIPT = [
    ["Gece oldu, yataktasın.", "Işık *açık,* düğme ise *çok* uzakta.", "Kalkmak? *Asla.*"],
    ["O zaman düğmeye _ip_ bağlarsın.", "Ama ip çekince düğme *duvardan sökülür,*", "ışık da *açık* kalır."],
    ["O zaman _uzun sopayla_ lambaya vurursun.", "Ama lamba *düşer,*", "ışık *yüzüne* bakar."],
    ["O zaman lambayı _yastığın_ altına koyarsın.", "Ama yastık *parlar,*", "kafan da *fener* gibi yanar."],
    ["Tebrikler! _Uyku maskesini_ icat ettin.", "Hep yanındaydı, sen ip ve sopayla uğraştın.", "Işık hâlâ açık, kimin umurunda?", "Sen olsan ne icat ederdin? Yorumlara yaz."],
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


# ---------------- dunya ----------------
def V(*a): return np.array(a, float)
def bx(e, c, s, col, mat=5, **kw): e.draw("box", T(*c) @ S(*s), col, mat=mat, **kw)
def rb(e, c, s, col, **kw): e.draw("rbox", T(*c) @ S(*s), col, **kw)
def cy(e, c, s, col, **kw): e.draw("cyl", T(*c) @ S(*s), col, **kw)
def sp(e, c, s, col, **kw): e.draw("sphere", T(*c) @ S(*s), col, **kw)

eng = Engine(RW, RH)
ZEYE = [0.0]

CEIL = 5.7
DZ = 1.15
MX = -5.3                     # adamin kalca x'i
MAN_H = 2.0
SW = V(-0.27, 2.5, 1.6)       # duvar dugmesi
LAMP0 = V(-3.5, 5.35, 0.0)
LAMP_LAND = V(-4.25, 2.0, 0.4)
PILLOW = V(-6.0, 1.36, 0.0)
MASK0 = V(-5.1, 1.31, -0.78)
CAT0 = V(-3.0, 1.8, -0.95)
BASE = V(-5.0, 1.5, 0.55)      # sopanin tutuldugu taban
STICK_L = 4.15

# zamanlar
t_rope = T0(1, 0) + 0.3
t_pull = T0(1, 1) + 0.1
t_rip = t_pull + 0.35
t_plate = t_rip + 1.0
t_stick = T0(2, 0) + 0.15
t_hit = T0(2, 1) + 0.25
t_land = t_hit + 0.95
t_carry0 = T0(3, 0) + 0.7
t_carry1 = t_carry0 + 0.9
t_halo = T0(3, 1) + 0.2
t_mask0 = T0(4, 0) + 0.5
t_mask1 = t_mask0 + 1.0

def room(e, t):
    """Iki odali ev: yatak odasi (x<0) + mutfak (x>0). Duvarlar/tavan golge atmaz (isik disaridan)."""
    # zemin
    bx(e, (-3.55, -0.1, 0), (7.1, 0.2, 8.2), "#b98a5e", mat=1, spec=0.25, cast=False)
    bx(e, (3.55, -0.12, 0), (7.1, 0.2, 8.2), "#9aa7b4", cast=False)
    for i in range(7):
        for j in range(8):
            c = "#f3efe6" if (i + j) % 2 == 0 else "#6fa3c7"
            bx(e, (0.5 + i, 0.0, -3.5 + j), (0.98, 0.03, 0.98), c, spec=0.3, cast=False)
    # duvarlar
    bx(e, (-3.6, 2.9, -4.15), (7.3, 5.8, 0.3), "#9db6e0", mat=2, cast=False)
    bx(e, (3.6, 2.9, -4.15), (7.3, 5.8, 0.3), "#f5d58f", mat=2, cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (-3.6, 2.9, 4.15), (7.3, 5.8, 0.3), "#9db6e0", mat=2, cast=False)
        bx(e, (3.6, 2.9, 4.15), (7.3, 5.8, 0.3), "#f5d58f", mat=2, cast=False)
    bx(e, (-7.15, 2.9, 0), (0.3, 5.8, 8.6), "#8fa8d4", mat=2, cast=False)
    bx(e, (7.15, 2.9, 0), (0.3, 5.8, 8.6), "#f2cb7a", mat=2, cast=False)
    # ara duvar (acik kemerli kapi: tavana kadar acik)
    zc = (4.0 + DZ) / 2
    for sg in (-1, 1):
        bx(e, (-0.09, 2.9, sg * zc), (0.18, 5.8, 4.0 - DZ), "#8fa8d4", mat=2, cast=False)
        bx(e, (0.09, 2.9, sg * zc), (0.18, 5.8, 4.0 - DZ), "#f2cb7a", mat=2, cast=False)
        rb(e, (0.0, 2.9, sg * (DZ + 0.02)), (0.42, 5.8, 0.2), "#f7f2ea", cast=False)
    # tavan
    bx(e, (0, 5.8, 0), (14.4, 0.2, 8.4), "#f7f3ec", cast=False)
    # supurgelik
    for (c, s) in [((-3.5, 0.18, -3.95), (7.0, 0.36, 0.1)), ((3.5, 0.18, -3.95), (7.0, 0.36, 0.1)),
                   ((-6.95, 0.18, 0), (0.1, 0.36, 8.0)), ((6.95, 0.18, 0), (0.1, 0.36, 8.0))]:
        bx(e, c, s, "#fbf8f2", cast=False)
    # ---- yatak odasi ----
    # hali
    cy(e, (-3.2, 0.03, 0.0), (6.4, 0.06, 5.2), "#c8554f", mat=3, spec=0.0, cast=False)
    cy(e, (-3.2, 0.07, 0.0), (5.8, 0.02, 4.6), "#e98f62", mat=3, spec=0.0, cast=False)
    # yatak
    rb(e, (-4.45, 0.55, 0), (4.5, 0.9, 3.1), "#6b4a34", spec=0.25)
    rb(e, (-4.4, 1.0, 0), (4.2, 0.45, 2.85), "#cfc8bd", spec=0.05)
    rb(e, (-6.85, 2.2, 0), (0.25, 3.6, 3.3), "#5a3d2a", spec=0.3)       # bas ucu
    rb(e, (-2.25, 1.25, 0), (0.22, 1.1, 3.2), "#5a3d2a", spec=0.3)      # ayak ucu
    # dolap (sol duvar, on kose)
    rb(e, (-6.4, 2.6, 3.05), (1.2, 5.2, 1.7), "#8c6a47", spec=0.2)
    for sg in (-1, 1):
        rb(e, (-5.78, 2.6, 3.05 + sg * 0.42), (0.06, 4.8, 0.78), "#9b7853", spec=0.2, cast=False)
        sp(e, (-5.74, 2.6, 3.05 + sg * 0.1), (0.12, 0.12, 0.14), "#e9d9a8", spec=0.7)
    # komodin + lamba
    rb(e, (-6.35, 0.75, -2.5), (1.1, 1.5, 1.2), "#7b563a", spec=0.2)
    rb(e, (-6.35, 0.95, -1.88), (0.9, 0.5, 0.04), "#6a4830", cast=False)
    cy(e, (-6.35, 1.58, -2.5), (0.5, 0.16, 0.5), "#c9c1b2", spec=0.5)
    cy(e, (-6.35, 1.95, -2.5), (0.1, 0.7, 0.1), "#c9c1b2", spec=0.5)
    cy(e, (-6.35, 2.55, -2.5), (0.95, 0.75, 0.95), "#ffd98a", emissive=0.9, cast=False)
    # alarm saati
    rb(e, (-5.65, 1.77, -2.6), (0.5, 0.35, 0.3), "#2a2d3a", spec=0.4)
    rb(e, (-5.65, 1.78, -2.44), (0.36, 0.2, 0.03), "#ff4d4d", emissive=0.9, cast=False)
    # pencere (arka duvar) + perde
    bx(e, (-4.6, 3.5, -3.96), (3.0, 2.7, 0.1), "#f7f2ea", mat=5)
    bx(e, (-4.6, 3.5, -3.9), (2.6, 2.3, 0.03), "#bfe3ff", mat=5, emissive=0.95, cast=False)
    bx(e, (-4.6, 3.5, -3.88), (0.07, 2.3, 0.04), "#f7f2ea"); bx(e, (-4.6, 3.5, -3.88), (2.6, 0.07, 0.04), "#f7f2ea")
    sp(e, (-3.9, 4.1, -3.86), (0.9, 0.9, 0.05), "#fff3a8", emissive=1.0, cast=False)
    for sg in (-1, 1):
        rb(e, (-4.6 + sg * 1.75, 3.5, -3.6), (0.7, 3.4, 0.3), "#e56b6f", spec=0.1, cast=False)
    rb(e, (-4.6, 5.2, -3.7), (4.4, 0.1, 0.1), "#5a3d2a", cast=False)
    # sol duvar: posterler + raf
    for k, (zz, col, col2) in enumerate([(-2.4, "#ffd166", "#ef476f"), (-0.1, "#06d6a0", "#118ab2")]):
        rb(e, (-6.93, 3.9, zz), (0.08, 1.7, 1.3), "#fff7e6", cast=False)
        sp(e, (-6.88, 3.95, zz), (0.05, 0.85, 0.85), col, cast=False)
        rb(e, (-6.86, 3.45, zz), (0.04, 0.3, 1.0), col2, cast=False)
    rb(e, (-1.9, 3.0, -3.75), (2.4, 0.1, 0.5), "#8c6a47", cast=False)
    for k in range(7):
        rb(e, (-2.9 + 0.3 * k, 3.3 + 0.0, -3.75), (0.2, 0.55 + 0.1 * (k % 3), 0.3), ["#ef476f", "#118ab2", "#ffd166", "#06d6a0"][k % 4], cast=False)
    # bitki
    cy(e, (-1.2, 0.45, -3.2), (0.9, 0.9, 0.9), "#c1664a")
    for k in range(6):
        a = k * 1.05
        sp(e, (-1.2 + 0.35 * math.cos(a), 1.5 + 0.12 * (k % 2), -3.2 + 0.35 * math.sin(a)), (0.6, 1.0, 0.5), "#3fa65b" if k % 2 else "#2f8f4a")
    # duvar saati (ara duvar yatak tarafi)
    cy(e, (-0.28, 4.7, -2.4), (1.1, 0.08, 1.1), "#ffffff", spec=0.4); e.draw("cyl", T(-0.28, 4.7, -2.4) @ Rz(math.pi / 2) @ S(1.1, 0.08, 1.1), "#ffffff", spec=0.4)
    rb(e, (-0.34, 4.7, -2.4), (0.04, 0.08, 0.46), "#222222", cast=False); rb(e, (-0.34, 4.85, -2.4), (0.04, 0.3, 0.08), "#222222", cast=False)
    # tavan lambasi (yatak odasi)
    cy(e, (-3.5, 5.62, 0), (0.12, 0.2, 0.12), "#d9d2c4")
    # ---- mutfak ----
    # tezgah (sag duvar)
    rb(e, (6.45, 1.3, 0), (1.0, 2.6, 5.4), "#7a5c45", spec=0.15)
    bx(e, (6.45, 2.65, 0), (1.15, 0.12, 5.6), "#efe9de", spec=0.4)
    for sg in (-1, 1):
        rb(e, (6.62, 4.7, sg * 2.6), (0.7, 1.6, 2.2), "#8a6a4f", spec=0.15)
        rb(e, (6.26, 4.7, sg * 2.6), (0.04, 1.4, 1.0), "#9d7c5d", cast=False, spec=0.15)
    # kahve makinesi
    rb(e, (6.62, 3.55, 0), (0.7, 1.6, 0.9), "#2b2f3a", spec=0.4)
    rb(e, (6.3, 3.9, 0), (0.12, 0.5, 0.6), "#3c4150", spec=0.4)
    rb(e, (6.27, 3.1, 0), (0.1, 0.1, 0.7), "#c0c7d1", spec=0.6)
    sp(e, (6.27, 4.2, 0.38), (0.12, 0.12, 0.05), "#ff4d4d", emissive=1.0, cast=False)
    # buzdolabi (arka duvar)
    rb(e, (1.4, 2.9, -3.3), (1.9, 5.8, 1.4), "#f1f4f7", spec=0.4)
    rb(e, (1.4, 3.6, -2.57), (1.8, 0.04, 0.06), "#aaaabb", cast=False)
    rb(e, (0.7, 3.8, -2.55), (0.1, 1.2, 0.12), "#8d99a6", spec=0.7); rb(e, (0.7, 1.8, -2.55), (0.1, 1.0, 0.12), "#8d99a6", spec=0.7)
    for k, col in enumerate(["#ef476f", "#ffd166", "#06d6a0"]):
        rb(e, (1.9 - 0.5 * k, 4.6 - 0.3 * k, -2.5), (0.34, 0.34, 0.04), col, cast=False)
    # masa + sandalyeler (arka tarafa: rayin yolu bos kalsin)
    TX, TZ = 4.3, -2.2
    cy(e, (TX, 2.15, TZ), (2.2, 0.12, 2.2), "#a77b52", spec=0.3)
    cy(e, (TX, 1.05, TZ), (0.3, 2.1, 0.3), "#6b4a34")
    for (cx_, cz_, bk) in [(TX - 1.5, TZ, "x-"), (TX + 1.5, TZ, "x+"), (TX, TZ + 1.5, "z+")]:
        rb(e, (cx_, 1.1, cz_), (0.9, 0.16, 0.9), "#d1495b", spec=0.2)
        if bk == "x-": rb(e, (cx_ - 0.4, 1.9, cz_), (0.12, 1.5, 0.9), "#d1495b", spec=0.2)
        elif bk == "x+": rb(e, (cx_ + 0.4, 1.9, cz_), (0.12, 1.5, 0.9), "#d1495b", spec=0.2)
        else: rb(e, (cx_, 1.9, cz_ + 0.4), (0.9, 1.5, 0.12), "#d1495b", spec=0.2)
        for ddx in (-0.35, 0.35):
            for ddz in (-0.35, 0.35):
                cy(e, (cx_ + ddx, 0.5, cz_ + ddz), (0.1, 1.0, 0.1), "#5a3d2a")
    cy(e, (TX, 2.26, TZ), (0.9, 0.1, 0.9), "#ffffff", spec=0.5)
    for k in range(4):
        sp(e, (TX - 0.15 + 0.17 * k, 2.45 + 0.04 * (k % 2), TZ + 0.1 * (k % 3 - 1)), (0.3, 0.3, 0.3), ["#ff7b54", "#ffd166", "#ef476f", "#8ac926"][k], spec=0.5)
    cy(e, (TX, 4.8, TZ), (0.05, 1.9, 0.05), "#333333"); cy(e, (TX, 3.75, TZ), (1.3, 0.45, 1.3), "#118ab2", spec=0.3)
    sp(e, (TX, 3.55, TZ), (0.5, 0.35, 0.5), "#fff2c6", emissive=1.0, cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (3.6, 3.5, 3.96), (3.0, 2.7, 0.1), "#ffffff")
        bx(e, (3.6, 3.5, 3.9), (2.6, 2.3, 0.03), "#bfe3ff", emissive=0.95, cast=False)
        bx(e, (3.6, 3.5, 3.88), (0.07, 2.3, 0.04), "#ffffff"); bx(e, (3.6, 3.5, 3.88), (2.6, 0.07, 0.04), "#ffffff")
        for sg in (-1, 1):
            rb(e, (3.6 + sg * 1.75, 3.5, 3.6), (0.6, 3.4, 0.3), "#06d6a0", spec=0.1, cast=False)
    # sol-on tezgah (on duvar, kapi yaninda) + bitki
    rb(e, (1.4, 1.3, 3.4), (1.6, 2.6, 1.0), "#7a5c45", spec=0.15); bx(e, (1.4, 2.65, 3.4), (1.7, 0.12, 1.15), "#efe9de", spec=0.4)
    cy(e, (1.4, 3.0, 3.4), (0.7, 0.6, 0.7), "#c1664a")
    for k in range(5):
        a = k * 1.256
        sp(e, (1.4 + 0.25 * math.cos(a), 3.6 + 0.1 * (k % 2), 3.4 + 0.25 * math.sin(a)), (0.45, 0.7, 0.4), "#3fa65b" if k % 2 else "#2f8f4a")
    # arka duvarda raf + kalori takvimi
    rb(e, (5.6, 3.6, -3.9), (1.3, 1.7, 0.06), "#ffffff", cast=False)
    rb(e, (5.6, 4.1, -3.86), (1.2, 0.5, 0.04), "#ef476f", cast=False)
    rb(e, (0.6, 4.4, -3.9), (1.1, 0.8, 0.08), "#fff7e6", cast=False); sp(e, (0.6, 4.4, -3.84), (0.55, 0.45, 0.05), "#118ab2", cast=False)
    # mutfak tavan lambasi
    cy(e, (5.0, 5.6, -1.0), (0.5, 0.2, 0.5), "#d9d2c4"); sp(e, (5.0, 5.4, -1.0), (0.8, 0.4, 0.8), "#fff2c6", emissive=0.85, cast=False)



# ---------------- nesneler ----------------
def lamp_state(t):
    """(konum, egim, parlaklik). Tavandan sallanir, vurulunca duser, yastigin altina gider."""
    if t < t_hit:
        sw = 0.04 * math.sin(t * 3) if t > t_stick else 0.0
        return LAMP0, sw, 0.9
    if t < t_land:
        k = (t - t_hit) / (t_land - t_hit)
        p = V(lerp(LAMP0[0], LAMP_LAND[0], ease(k)), lerp(LAMP0[1], LAMP_LAND[1], k * k), lerp(LAMP0[2], LAMP_LAND[2], ease(k)))
        return p, k * 5.0, 1.0
    if t < t_carry0:
        sq = 0.07 * max(0.0, 1 - (t - t_land) * 5)   # yere carpinca ziplar
        return LAMP_LAND + V(0, abs(math.sin((t - t_land) * 9)) * 0.25 * math.exp(-(t - t_land) * 4), 0), 1.2, 1.0
    if t < t_carry1:
        k = ease((t - t_carry0) / (t_carry1 - t_carry0))
        p = V(lerp(LAMP_LAND[0], -5.7, k), lerp(LAMP_LAND[1], 1.75, k) + 1.1 * math.sin(math.pi * k), lerp(LAMP_LAND[2], 0.15, k))
        return p, 1.2 - 0.6 * k, 1.0
    return V(-5.95, 1.55, 0.0), 0.6, 1.0

def lamp_draw(e, t):
    p, tilt, br = lamp_state(t)
    if t > t_carry1 + 0.15 and t < 1e9:
        return   # yastigin icinde
    M = T(*p) @ Rz(tilt)
    cy(e, tuple(p + V(0, 0.28, 0)), (0.12, 0.7, 0.12), "#d9d2c4") if t < t_hit else None
    e.draw("cyl", M @ T(0, 0.0, 0) @ S(0.7, 0.2, 0.7), "#d9d2c4", spec=0.4)
    e.draw("sphere", M @ T(0, -0.25, 0) @ S(1.0, 0.5, 1.0), "#fff2c6", emissive=br, cast=False)

def pillow_draw(e, t):
    glow = ease(seg(t, t_carry1, t_carry1 + 0.5))
    e.draw("rbox", T(*PILLOW) @ S(1.2, 0.26, 1.7), "#dcdce6" if glow < 0.05 else "#fff0b8", emissive=0.85 * glow, spec=0.05, cast=False)

def pillow_glow(e, t):
    glow = ease(seg(t, t_carry1, t_carry1 + 0.5))
    if glow > 0.05:
        for r_, a_ in ((1.6, 0.18), (2.6, 0.10)):
            e.draw("sphere", T(PILLOW[0] + 0.1, PILLOW[1] + 0.3, PILLOW[2]) @ S(r_ * glow, r_ * glow, r_ * glow), "#fff3b0", 1.0, a_ * glow, False, cast=False)

def blanket(e, t):
    rb(e, (-3.55, 1.25 + 0.275, 0), (2.1, 0.55, 3.0), "#c4573f", spec=0.05)
    for k in range(5):
        rb(e, (-3.55 - 1.1 + 0.55 * k, 1.25 + 0.56, 0), (0.18, 0.02, 3.02), "#e9b48a", cast=False)

def rope_pts(a, b, slack, n=18):
    pts = []
    for i in range(n + 1):
        s = i / n
        p = a + (b - a) * s
        p = p + V(0, -slack * math.sin(math.pi * s), 0)
        pts.append(p)
    return pts

def switch_draw(e, t):
    if t < t_rip:
        e.draw("rbox", T(*SW) @ S(0.06, 0.55, 0.38), "#f7f2ea", spec=0.3)
        e.draw("rbox", T(SW[0] + 0.03, SW[1] + (0.07 if t < t_pull else -0.07), SW[2]) @ S(0.06, 0.2, 0.16), "#d6d0c4", spec=0.4)
    else:
        # sokulmus yer: koyu cukur + kablo
        e.draw("rbox", T(*SW) @ S(0.04, 0.5, 0.34), "#2a2a2e", cast=False)
        for dz_, c_ in ((-0.06, "#ef476f"), (0.06, "#118ab2")):
            sway = 0.1 * math.sin(t * 6 + dz_ * 10)
            line(e, V(SW[0] + 0.02, SW[1], SW[2] + dz_), V(SW[0] + 0.3, SW[1] - 0.4 - 0.2 * abs(sway), SW[2] + dz_ + sway), 0.025, c_)
        for k in range(5):
            if 0 < ((t - t_rip) * 3 + k * 0.37) % 1.0 < 0.3 and t < t_rip + 2.0:
                a_ = ((t - t_rip) * 3 + k * 0.37) % 1.0
                e.draw("sphere", T(SW[0] + 0.1 + 0.25 * a_, SW[1] - 0.1 * k * 0.2 - 0.1, SW[2] + 0.1 * (k % 3 - 1)) @ S(0.07), "#ffe27a", 1.0, cast=False)

def plate_pos(t):
    k = ease(seg(t, t_rip, t_plate))
    if t < t_rip: return SW
    p = ballistic(SW, V(-4.4, 1.95, 0.85), k, 0.8)
    return p

def man_hand_pos(t):
    """Dugme ipi tutan el konumu (dunya)."""
    pull = ease(seg(t, t_pull, t_rip))
    return V(lerp(-4.85, -5.45, pull), lerp(2.1, 2.45, pull), 0.55)

def rope_draw(e, t):
    if t < t_rope or t > T1(1, 2) + 0.2: return
    h = man_hand_pos(t)
    grow = ease(seg(t, t_rope, t_rope + 0.8))
    tip = h + (SW - h) * grow
    if t < t_rip:
        slack = 0.5 * (1 - ease(seg(t, t_pull, t_rip))) + 0.0
        pts = rope_pts(h, tip, slack)
    else:
        end = plate_pos(t)
        pts = rope_pts(h, end, 0.25 + 0.0)
    for a, b in zip(pts[:-1], pts[1:]):
        line(e, a, b, 0.035, "#e9c46a")
    if t >= t_rip:
        pp = plate_pos(t)
        e.draw("rbox", T(*pp) @ Rx(t * 6) @ Rz(t * 4) @ S(0.06, 0.45, 0.32), "#f7f2ea", spec=0.3)
    if t < t_rip:
        pass

def stick_dir(t):
    low = V(-1.6, 3.2, 0.7)
    tgt = LAMP0 + V(0.12, 0.0, 0.0)
    k = ease(seg(t, T0(2, 0) + 0.7, t_hit))
    tip = low + (tgt - low) * k
    if t > t_hit:
        tip = tgt + V(0.3, 0.6, 0.0) * ease(seg(t, t_hit, t_hit + 0.3))
    d = tip - BASE
    return d / np.linalg.norm(d)

def stick_draw(e, t):
    if t < t_stick or t > t_hit + 1.0: return
    d = stick_dir(t)
    gr = ease(seg(t, t_stick, t_stick + 0.4))
    out = 1 - ease(seg(t, t_hit + 0.7, t_hit + 1.0))
    L_ = STICK_L * gr * out
    line(e, BASE, BASE + d * L_, 0.065, "#c98f4d")
    sp(e, tuple(BASE + d * L_), (0.17, 0.17, 0.17), "#8a5a2b")

def mask_world(t, mf):
    """Maske konumu: yatakta durur, taşınır, yuze takilir. mf=(poz,matris) yuz cercevesi (dunya)."""
    if t < t_mask0: return T(*MASK0) @ Ry(0.5), 0
    if t < t_mask1:
        k = ease(seg(t, t_mask0, t_mask1))
        p0 = MASK0 + V(0, 0.0, 0)
        p1 = mf[0]
        p = V(lerp(p0[0], p1[0], k), lerp(p0[1], p1[1], k) + 0.6 * math.sin(math.pi * k), lerp(p0[2], p1[2], k))
        return T(*p) @ Ry(0.5 * (1 - k) + math.pi / 2 * k), 1
    return mf[1], 2

def mask_draw(e, Mm, state, sc=1.0):
    c = "#2b3a8c"
    e.draw("rbox", Mm @ S(0.30, 0.10, 0.20) if state < 2 else Mm @ S(0.25, 0.085, 0.045), c, spec=0.3)
    if state < 2:
        e.draw("rbox", Mm @ T(0, 0.055, 0) @ S(0.22, 0.02, 0.12), "#4663d9", cast=False)
        e.draw("sphere", Mm @ T(0.07, 0.07, 0.0) @ S(0.05), "#ffd166", cast=False)
    else:
        e.draw("rbox", Mm @ T(0, 0, -0.1) @ S(0.27, 0.03, 0.2), "#1f2a66", cast=False)   # kayis
        e.draw("sphere", Mm @ T(0.0, 0.0, 0.026) @ S(0.045, 0.045, 0.012), "#ffd166", cast=False)

# ---------------- karakter ----------------
MAN = Man(eng, "man", height=MAN_H)
def Mman(): return T(MX, 0, 0) @ Ry(math.pi / 2)

def reach_w(man, Mw, p):
    pc = (np.linalg.inv(Mw) @ np.array([p[0], p[1], p[2], 1.0]))[:3]
    # hangi el yakin: karakter uzayi x>0 = sol
    side = "L" if pc[0] > 0 else "R"
    man.reach(side, pc)
    return side

def reach_side(man, Mw, side, p):
    pc = (np.linalg.inv(Mw) @ np.array([p[0], p[1], p[2], 1.0]))[:3]
    man.reach(side, pc)

def set_arms(man, Mw, t, s):
    """Eller: sagdaki L/R karakter taraflari; dunya hedefleri verilir."""
    # varsayilan: eller battaniye ustunde
    zl = lambda zz: V(-4.7, 1.9, zz)
    L_t = zl(-0.45); R_t = zl(0.45)   # (sol karakter = dunya -z)
    face = 0.1; eyes = 0.9; look = (0.0, 0.0); head = 0.0
    if s == 0:
        a0, a1, a2 = T0(0, 0), T0(0, 1), T0(0, 2)
        if t < a1 - 0.1:
            eyes = 0.6; face = 0.0
        elif t < a2 - 0.1:
            eyes = 1.15; face = 0.25; L_t = V(-4.9, 2.9, -0.6); R_t = V(-4.9, 2.6, 0.6) # kollar sinirli
            head = 0.0
        else:
            eyes = 0.3; face = -0.4; yaw = 0.35 * math.sin(t * 9)
            L_t = V(-5.0, 2.5, -0.35); R_t = V(-5.0, 2.5, 0.35); head = yaw   # kollari kavusturur
    elif s == 1:
        h = man_hand_pos(t)
        if t < t_pull - 0.1:
            eyes = 1.0; face = 0.2; R_t = h; 
        elif t < t_plate + 0.3:
            eyes = 1.3; face = 0.35; R_t = h
        else:
            eyes = 0.4; face = -0.4; R_t = V(-4.6, 2.9, 0.4); L_t = V(-4.6, 2.7, -0.4)
        L_t = L_t if t > t_plate + 0.3 else V(-4.6, 1.95, -0.75)
    elif s == 2:
        d = stick_dir(t)
        if t_stick - 0.2 < t < t_hit + 0.8:
            R_t = BASE + d * 0.55; L_t = BASE + d * 1.15
            eyes = 1.1 + (0.3 if t > t_hit else 0.0); face = 0.25 if t < t_hit else 0.4
        else:
            eyes = 0.15; face = -0.5; L_t = V(-4.9, 2.7, -0.2); R_t = V(-4.9, 2.7, 0.2); head = 0.2 * math.sin(t * 11)
        if t > t_hit + 0.8: eyes = 0.15
    elif s == 3:
        p, _, _ = lamp_state(t)
        if t < t_carry1 + 0.1 and t > t_carry0 - 0.2:
            R_t = p + V(0.0, 0.0, 0.0)
            eyes = 0.6; face = 0.0
        else:
            eyes = 0.15 if t < t_halo else 0.35; face = -0.4 if t > t_halo else 0.0
            L_t = V(-4.9, 2.6, -0.3); R_t = V(-4.9, 2.6, 0.3) if t > t_halo else V(-4.6, 1.95, 0.75)
    else:
        mf = None
        if t < t_mask1:
            eyes = 1.0; face = 0.2
            if t > t_mask0 - 0.35:
                mp = mask_world(t, ((V(-4.85, 2.55, 0.0)), np.eye(4)))[0][:3, 3]
                L_t = mp
        else:
            eyes = 0.0; face = 0.5   # maskeli, gulumser
            L_t = V(-4.9, 1.95, -0.8)
    return dict(L=L_t, R=R_t, face=face, eyes=eyes, head=head)

def man_draw(e, t):
    s = sc_of(t)
    Mw = Mman()
    MAN.sit(1.3, hip_z=0.0)
    st = set_arms(MAN, Mw, t, s)
    # karakter uzayinda: L = dunya -z (Ry(pi/2): char +x -> world -z). Elleri dunya hedeflerine gore atama
    ptL = st["L"]; ptR = st["R"]
    reach_side(MAN, Mw, "L", ptL); reach_side(MAN, Mw, "R", ptR)
    MAN.look(yaw=st["head"], pitch=0.0)
    MAN.push()
    MAN.draw(Mw, expr=st["face"], eyes=st["eyes"])
    # yuz cercevesi (dunya) -> maske
    pos, R = MAN.rc.head_frame("spine.005")
    sc_ = MAN.scale
    def at(off): return pos + R @ (np.asarray(off, float) * sc_)
    Fm = np.eye(4); Fm[:3, :3] = R; Fm[:3, 3] = at((0.0, 0.115, 0.098))
    Fw = Mw @ Fm
    mp_, ms_ = mask_world(t, (Fw[:3, 3].copy(), Fw))
    mask_draw(e, mp_, ms_)
    return Mw, Fw

def head_world():
    return V(MX + 0.0, 2.55, 0.0)

def cat_state(t):
    s = sc_of(t)
    sleepy = dict(flat=0.85, eyes=0.1, tongue=1.0)
    if s <= 1 or (s == 2 and t < t_hit + 0.2):
        return dict(M=T(*CAT0) @ Ry(math.pi + 0.5), kw=sleepy)
    if s == 2:
        k = seg(t, t_hit + 0.2, t_hit + 1.3)
        if k < 1.0:
            p = ballistic(CAT0 + V(0, 0.2, 0), V(-2.0, 0.0, -2.4), k, 2.2)
            M = T(*p) @ Rz(-k * 2 * math.pi * 1.2) @ T(0, -0.5, 0) @ Ry(0.6)
            return dict(M=M, kw=dict(fly=1.0, eyes=1.3))
    return dict(M=T(-2.0, 0.0, -2.4) @ Ry(1.2), kw=dict(sit=1.0, eyes=1.0))

def confetti(e, t, t0):
    if t < t0: return
    rng = np.random.default_rng(11)
    cols = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#ff9f1c"]
    for i in range(70):
        x = lerp(-6.5, -2.0, rng.random()); ph = rng.random(); sp_ = 1.0 + rng.random()
        y = 5.5 - ((t - t0) * sp_ + ph * 5.0) % 5.6
        if y < 0.1: continue
        e.draw("box", T(x, y, -2.0 + rng.random() * 4.0) @ Rx(t * 3 + i) @ Rz(t * 4 + i) @ S(0.16, 0.02, 0.1), cols[i % 5], 0.0, cast=False)

def zzz(e, t, p):
    for i in range(3):
        ph = (t * 0.5 + i / 3.0) % 1.0
        e.draw("rbox", T(p[0], p[1] + ph * 1.2, p[2] + 0.2 * i) @ S(0.3 + 0.2 * ph, 0.05, 0.02), "#cfe3ff", 0.5, 0.8 * (1 - ph), False, cast=False)

def world(t):
    s = sc_of(t)
    room(eng, t)
    blanket(eng, t)
    pillow_draw(eng, t)
    switch_draw(eng, t)
    lamp_draw(eng, t)
    rope_draw(eng, t)
    stick_draw(eng, t)
    man_draw(eng, t)
    cs = cat_state(t)
    cat(eng, cs["M"], t, **cs["kw"])
    if s == 4:
        confetti(eng, t, T0(4, 0) + 0.2)
    if s == 4 and t > t_mask1 + 0.3:
        zzz(eng, t, V(-5.2, 3.1, 0.0))
    pillow_glow(eng, t)
    if t > t_halo and s == 3 or (s == 4 and t < t_mask1):
        k = ease(seg(t, t_halo, t_halo + 0.5)) if s == 3 else 1.0 - ease(seg(t, t_mask0, t_mask1))
        for r_, a_ in ((0.75, 0.30), (1.2, 0.14)):
            eng.draw("sphere", T(*head_world()) @ S(r_ * k, r_ * k, r_ * k), "#fff3b0", 1.0, a_ * k, False, cast=False)

# ---------------- kamera: zamana bagli surekli yol (Hermite) ----------------
def K(s, c, off, eye, tgt, fov, g=None):
    return (T0(s, c) + off, V(*eye), V(*tgt), float(fov), s if g is None else g)

WP = [
    (0.0, V(-2.6, 3.3, 3.4), V(-5.2, 2.0, 0.0), 54.0, 0),
    K(0, 1, -0.2, (-2.2, 3.1, 3.0), (-5.2, 2.1, 0.0), 52),
    K(0, 1, 0.9, (-3.4, 3.0, 3.0), (-0.4, 2.5, 1.6), 58),
    K(0, 2, -0.5, (-3.0, 3.0, 3.0), (-1.2, 2.5, 1.6), 58),
    K(0, 2, 0.3, (-2.8, 2.8, 1.8), (-5.3, 2.2, 0.0), 50, 0.5),
    K(0, 2, 1.2, (-2.6, 2.9, 2.0), (-5.3, 2.2, 0.0), 50, 0.5),
    K(1, 0, 0.0, (-3.6, 3.4, 3.0), (-4.8, 2.1, 0.5), 54),
    K(1, 0, 1.5, (-2.0, 3.2, 3.4), (-1.6, 2.4, 1.4), 58),
    K(1, 1, 0.4, (-3.0, 3.0, 3.0), (-0.8, 2.4, 1.5), 56),
    K(1, 1, 0.95, (-1.0, 3.2, 3.6), (-2.6, 3.0, 1.2), 56),
    K(1, 1, 1.7, (-2.4, 3.2, 3.0), (-4.4, 2.2, 0.8), 54),
    K(1, 2, 0.1, (-2.4, 3.2, 4.0), (-4.6, 3.2, 0.0), 50),
    K(1, 2, 1.0, (-2.2, 3.3, 4.0), (-4.5, 3.3, 0.0), 50),
    K(2, 0, 0.0, (-2.0, 3.0, 3.4), (-4.9, 2.6, 0.2), 60),
    K(2, 0, 1.4, (-2.2, 3.1, 3.4), (-4.9, 2.9, 0.2), 60),
    K(2, 1, -0.3, (-5.6, 2.2, 3.0), (-3.8, 4.4, 0.0), 66),
    K(2, 1, 0.5, (-2.6, 3.6, 3.0), (-4.2, 3.4, 0.4), 58),
    K(2, 2, 0.0, (-2.9, 3.0, 2.2), (-5.1, 2.4, 0.1), 46),
    K(2, 2, 1.0, (-3.0, 3.1, 2.2), (-5.1, 2.4, 0.1), 46),
    K(3, 0, 0.0, (-2.8, 3.2, 2.8), (-5.0, 2.0, 0.4), 52),
    K(3, 0, 0.9, (-3.0, 3.0, 2.5), (-5.3, 1.9, 0.2), 50),
    K(3, 1, 0.0, (-6.4, 3.4, 2.6), (-5.9, 1.8, 0.0), 58),
    K(3, 1, 1.0, (-6.3, 3.2, 2.2), (-5.8, 1.9, 0.0), 58),
    K(3, 2, 0.0, (-3.0, 3.0, 2.2), (-5.3, 2.5, 0.0), 46),
    K(3, 2, 1.2, (-3.1, 3.0, 2.0), (-5.3, 2.5, 0.0), 46),
    K(4, 0, 0.0, (-2.8, 3.0, 2.4), (-5.3, 1.9, -0.4), 52),
    K(4, 0, 1.0, (-3.0, 3.0, 2.0), (-5.3, 2.2, -0.2), 48),
    K(4, 0, 1.8, (-3.2, 3.0, 1.6), (-5.3, 2.4, 0.0), 44),
    K(4, 1, 0.3, (-1.8, 3.4, 3.4), (-4.8, 2.2, 0.2), 56),
    K(4, 2, 0.0, (-2.6, 4.0, 3.8), (-4.6, 2.0, 0.2), 58),
    K(4, 3, 0.0, (-1.2, 3.8, 3.4), (-4.8, 2.2, 0.0), 60),
    (TOTAL - 0.1, V(-2.4, 4.2, 3.4), V(-5.0, 2.0, 0.0), 62.0, 4),
]

WP.sort(key=lambda w: w[0])
for _i in range(1, len(WP)):
    if WP[_i][4] == WP[_i - 1][4] and WP[_i][0] <= WP[_i - 1][0] + 0.25:
        WP[_i] = (WP[_i - 1][0] + 0.25,) + WP[_i][1:]
def _chan(w):
    d = w[2] - w[1]; L = float(np.linalg.norm(d))
    return [w[1][0], w[1][1], w[1][2], math.atan2(d[0], -d[2]), math.asin(d[1] / L), L, w[3]]
def _tang(P, WT):
    n = len(P); m = np.zeros_like(P)
    for i in range(n):
        a = max(0, i - 1); b = min(n - 1, i + 1)
        m[i] = (P[b] - P[a]) / (WT[b] - WT[a])
    return m
GRP = {}; GSTART = {}
for _g in sorted(set(w[4] for w in WP)):
    ws = [w for w in WP if w[4] == _g]
    WT_ = np.array([w[0] for w in ws]); WC_ = np.array([_chan(w) for w in ws])
    for _i in range(1, len(WC_)):
        while WC_[_i, 3] - WC_[_i - 1, 3] > math.pi: WC_[_i, 3] -= 2 * math.pi
        while WC_[_i, 3] - WC_[_i - 1, 3] < -math.pi: WC_[_i, 3] += 2 * math.pi
    GRP[_g] = (WT_, WC_, _tang(WC_, WT_))
    GSTART[_g] = scene_start[int(_g)] if float(_g) == int(_g) else WT_[0] - 0.4
GORDER = sorted(GRP.keys(), key=lambda g: GSTART[g])

def herm(P, M_, i, u, h):
    u2, u3 = u * u, u * u * u
    return (2 * u3 - 3 * u2 + 1) * P[i] + (u3 - 2 * u2 + u) * h * M_[i] + (-2 * u3 + 3 * u2) * P[i + 1] + (u3 - u2) * h * M_[i + 1]

CAMO = None
if "--cam" in sys.argv:
    i = sys.argv.index("--cam"); v = [float(x) for x in sys.argv[i + 1:i + 8]]
    CAMO = (V(*v[0:3]), V(*v[3:6]), v[6])

def cam_at(t):
    if CAMO is not None: return CAMO
    gg = GORDER[0]
    for g_ in GORDER:
        if t >= GSTART[g_]: gg = g_
    WT_, WC_, MC_ = GRP[gg]
    if t <= WT_[0]:
        c = WC_[0] + MC_[0] * (t - WT_[0])
    elif t >= WT_[-1]:
        c = WC_[-1] + MC_[-1] * (t - WT_[-1])
    else:
        i = int(np.searchsorted(WT_, t, side="right") - 1); i = min(i, len(WT_) - 2)
        h = WT_[i + 1] - WT_[i]; u = (t - WT_[i]) / h
        c = herm(WC_, MC_, i, u, h)
    e = V(c[0], c[1], c[2])
    e = e + V(0.07 * math.sin(t * 0.9), 0.05 * math.sin(t * 1.3), 0.06 * math.cos(t * 0.7))
    e = V(min(6.6, max(-6.6, e[0])), min(5.3, max(0.45, e[1])), min(7.0, max(-3.0, e[2])))
    yaw, pit, L, fov = c[3], c[4], c[5], float(c[6])
    d = V(math.sin(yaw) * math.cos(pit), math.sin(pit), -math.cos(yaw) * math.cos(pit))
    return e, e + d * L, fov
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

TITLES = ["SORUN: IŞIK AÇIK", "ÇÖZÜM 1: İPLİ DÜĞME", "ÇÖZÜM 2: UZUN SOPA", "ÇÖZÜM 3: YASTIK ALTI", "SONUÇ"]
SUBS = ["düğme kapıda, sen yatakta", "ama düğme duvardan sökülüyor", "ama lamba yüzüne düşüyor", "ama yastık fener gibi parlıyor", "uyku maskesi"]
CHIPS = ["DÜĞME: 5 ADIM", "İP: 7 METRE", "SOPA: 4 METRE", "YASTIK: 1 ADET", "MASKE: 1 ADET"]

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
    col = (255, 100, 100) if si in (0, 1, 2, 3) else (74, 222, 128)
    d.rounded_rectangle((250, 290, 830, 372), 22, fill=(20, 24, 44), outline=col, width=5)
    center(d, 298, CHIPS[si], fnt(50), col, x0=250, x1=830, stroke=2)
    overlays(d, t, e)
    caption(d, t)
    if t > TOTAL - 3.4:
        center(d, 1292, "YARIN 06:00 · BÖLÜM 17", fnt(50), (56, 189, 248), stroke=3)
    return img

GREEN = (74, 222, 128)
def overlays(d, t, e):
    s = sc_of(t)
    if s == 0:
        if t < T0(0, 2) + 0.2:
            tag(d, e, SW, "DÜĞME", t, T0(0, 1) + 0.2, off=(-30, -230), col=(255, 190, 70), size=50)
        if t > T0(0, 1) + 1.0:
            bang(d, e, LAMP0 + V(0, -0.3, 0), t, T0(0, 1) + 1.1, off=(90, 20))
        if t > T0(0, 0) + 0.2 and t < T0(0, 1) - 0.2:
            readout(d, e, V(MX, 3.1, 0.0), "SEN: YATAKTA", GREEN, t, T0(0, 0) + 0.3, off=(60, -150), size=40)
        if t < T0(0, 1) - 0.1 and t > T0(0, 0) + 1.0:
            tag(d, e, MASK0 + V(0, 0.1, 0), "MASKE", t, T0(0, 0) + 1.2, off=(120, 230), col=(150, 160, 255), size=40)
    elif s == 1:
        if t < t_pull:
            mid = (SW + man_hand_pos(t)) / 2
            tag(d, e, V(mid[0], mid[1] - 0.2, mid[2]), "İPLİ DÜĞME", t, T0(1, 0) + 0.5, off=(-40, -250), size=46)
        if t > t_rip and t < t_plate + 1.2:
            bang(d, e, SW + V(0, 0.4, 0), t, t_rip, off=(110, -60))
            readout(d, e, SW + V(0, -0.3, 0), "DÜĞME: SÖKÜLDÜ", RED, t, t_rip + 0.3, off=(-30, 200), size=38)
        if t > T0(1, 2) - 0.2:
            readout(d, e, LAMP0, "IŞIK: AÇIK", RED, t, T0(1, 2) - 0.1, off=(0, 230), size=40)
    elif s == 2:
        if t_stick < t < t_hit:
            tag(d, e, BASE + stick_dir(t) * 2.4, "UZUN SOPA", t, t_stick + 0.6, off=(-60, -200), size=46)
        if t > t_hit and t < t_hit + 1.6:
            bang(d, e, LAMP0 + V(0, -1.0, 0), t, t_hit, off=(110, 0))
        if t > T0(2, 2) - 0.1:
            readout(d, e, V(MX + 0.4, 3.0, 0.0), "IŞIK: YÜZÜNDE", RED, t, T0(2, 2), off=(60, -170), size=40)
    elif s == 3:
        if t < t_carry1 + 0.3:
            p, _, _ = lamp_state(t)
            tag(d, e, PILLOW + V(0, 0.2, 0), "YASTIK", t, T0(3, 0) + 0.6, off=(-130, 220), size=46)
        if t > t_carry1 + 0.4:
            readout(d, e, PILLOW + V(0, 0.8, 0), "YASTIK: PARLIYOR", RED, t, t_carry1 + 0.5, off=(-90, 200), size=36)
        if t > T0(3, 2):
            readout(d, e, V(MX, 3.2, 0.0), "KAFA: FENER", RED, t, T0(3, 2) + 0.1, off=(70, -170), size=40)
    else:
        if t < t_mask1:
            tag(d, e, MASK0 + V(0, 0.1, 0), "UYKU MASKESİ", t, T0(4, 0) + 0.2, off=(60, 220), col=(150, 160, 255), size=44)
        if t > t_mask1 + 0.2 and t < T0(4, 2) + 0.2:
            readout(d, e, V(MX, 3.0, 0.0), "SEN: UYUYORSUN", GREEN, t, t_mask1 + 0.3, off=(60, -170), size=40)
        if t > T0(4, 2) - 0.2 and t < T0(4, 3) - 0.2:
            readout(d, e, LAMP0, "IŞIK: UMURUMDA DEĞİL", (255, 200, 90), t, T0(4, 2) - 0.1, off=(0, 240), size=34)

def dim(t):
    """Maske takilinca karanlik: ekrani karart."""
    if sc_of(t) == 4 and t > t_mask1:
        return 0.55 * ease(seg(t, t_mask1, t_mask1 + 0.6))
    return 0.0


def flash(t):
    """Lamba yuzune dusunce beyaz parlama."""
    k = seg(t, t_land - 0.3, t_land + 0.1)
    if t > t_land + 0.1:
        return 0.6 * max(0.0, 1.0 - (t - t_land - 0.1) / 1.8) + 0.0
    return 0.6 * ease(k)

def render(t):
    eye, tgt, fov = cam_at(t)
    ZEYE[0] = float(eye[2])
    eng.shadow_begin((0.0, 1.5, 0.0), 11.5)
    world(t)
    eng.begin(eye, tgt, fov, "#2a2438")
    eng.prog["fogd"].value = 60.0
    world(t)
    im = Image.fromarray(post(eng.end()))
    dm = dim(t)
    if dm > 0.01:
        arr = np.asarray(im).astype(np.float32) * (1 - dm) + np.array([8, 10, 30], np.float32) * dm
        im = Image.fromarray(arr.astype(np.uint8))
    fl = flash(t)
    if fl > 0.01:
        arr = np.asarray(im).astype(np.float32) * (1 - fl) + 255.0 * fl
        im = Image.fromarray(arr.astype(np.uint8))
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


put(fx, sfx_ding(330), T0(0, 1) + 0.2, 0.6)
put(fx, sfx_boing(), T0(0, 2) + 0.2, 0.5)
put(fx, sfx_ding(660), T0(1, 0) + 0.4, 0.6)
put(fx, sfx_whoosh(1.2), t_pull, 0.6)
put(fx, sfx_slap(), t_rip, 0.9)
put(fx, sfx_sizzle(1.0), t_rip, 0.9)
put(fx, sfx_slap(0.15), t_plate, 0.5)
put(fx, sfx_boing(), T0(1, 2) + 0.2, 0.4)
put(fx, sfx_ding(740), T0(2, 0) + 0.3, 0.6)
put(fx, sfx_twang(), t_hit - 0.05, 0.8)
put(fx, sfx_slap(), t_hit, 0.9)
put(fx, sfx_whoosh(0.8), t_hit, 0.5)
put(fx, sfx_boing(0.4), t_land, 0.8)
put(fx, sfx_meow(0.7), t_hit + 0.3, 0.9)
put(fx, sfx_ding(880), T0(3, 0) + 0.3, 0.6)
put(fx, sfx_whoosh(0.9), t_carry0, 0.5)
put(fx, sfx_ding(990), t_carry1, 0.7)
put(fx, sfx_tada(), T0(4, 0) + 0.15, 0.7)
put(fx, sfx_ding(520), t_mask1, 0.6)
put(fx, sfx_meow(0.6), T0(4, 2) + 0.2, 0.5)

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

"""Bolum 15 (3B, komedi, zincirleme): "Yataktan kalkmadan kahveyi nasil icat edersin?"
Oyun gibi gercek 3B: iki odali ev (yatak odasi + mutfak, aradaki kapidan gecen kamera), 4 duvar + tavan, dolu esyalar,
zamana bagli surekli kamera yolu (Hermite), karakter derinlikte hareket eder. Kamera hicbir karede durmaz.
Kullanim: python kahve_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Sahibin .glb modelleri kullanilmaz: tum nesneler kodla uretilen ilkellerden. Ses: tools/tts.py + tools/music.py + numpy SFX.
Kisim: Bolum 14 uretici dosyasindan (serinlik_icat.py) turetilmistir (zamanlama, altyazi, etiket, ses kodu ortak)."""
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
TMP = Path("/tmp/kahve"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 15
RW, RH = (540, 960) if PREV else (1080, 1920)

# ---------------- anlatim: *kirmizi* = sorun, _turkuaz_ = cozum ----------------
SCRIPT = [
    ["Sabah oldu, yataktasın.", "Kahve *mutfakta,* yani *çok* uzakta.", "Kalkmak? *Asla.*"],
    ["O zaman _ip ve makara_ kurarsın.", "Ama kupa *duvara çarpar,*", "kahve de *tavana* sıçrar."],
    ["O zaman yatağa _minik tren_ rayı döşersin.", "Ama kedi *rayda uyuyor.*", "Tren *çarpar,* kahve *kediye* dökülür."],
    ["O zaman _tavana vinç_ kurarsın.", "Ama vinç kahveyi *değil,*", "*seni* kaldırır."],
    ["Tebrikler! _Kahve vincini_ icat ettin.", "Yataktan kalkmadan mutfağa vardın.", "Kedi de *yatağını* aldı.", "Sen olsan ne icat ederdin? Yorumlara yaz."],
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

CEIL = 5.7          # tavan alt yuzu
DZ = 1.15           # kapi yarim genisligi (z)
LN = V(-5.6, 1.68, 0.0)      # yatan adamin boynu
COF = V(6.45, 2.7, 0.0)      # kahve makinesi tabani
MUG0 = V(5.9, 2.72, 0.0)
CAT0 = V(1.0, 0.0, 0.15)

# zamanlar
t_zip0 = T0(1, 0) + 0.9
t_hit = T1(1, 1) - 0.1
t_rail0 = T0(2, 0) + 0.15
t_tr0 = T0(2, 0) + 1.5
t_imp = T0(2, 2) + 0.3
tl0 = T0(3, 2) + 0.2          # vinc adami kapar
tl1 = tl0 + 0.9
tc1 = T0(4, 0) + 2.1          # mutfaga vardi
td1 = tc1 + 0.7               # indirme bitti
tr1 = td1 + 0.25              # birakti
t_mug = T0(4, 1) + 0.5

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
    rb(e, (-6.05, 1.36, 0.0), (1.2, 0.26, 1.7), "#dcdce6", spec=0.05)      # yastik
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
    cy(e, (-3.5, 5.6, 0), (0.7, 0.2, 0.7), "#d9d2c4"); sp(e, (-3.5, 5.35, 0), (1.0, 0.5, 1.0), "#fff2c6", emissive=0.85, cast=False)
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

def mug_draw(e, M, t, steam=True, fill=1.0):
    cy(e, (0, 0, 0), (1, 1, 1), "#ffffff", alpha=0.0) if False else None
    e.draw("cyl", M @ T(0, 0.28, 0) @ S(0.55, 0.56, 0.55), "#f4f1ea", spec=0.5)
    e.draw("torus", M @ T(0.3, 0.3, 0) @ Rx(math.pi / 2) @ S(0.5, 0.5, 0.5), "#f4f1ea", spec=0.5)
    if fill > 0.01:
        e.draw("cyl", M @ T(0, 0.55, 0) @ S(0.47, 0.03, 0.47), "#4a2c17", spec=0.6, cast=False)

def steam(e, t, p, a=1.0):
    for i in range(5):
        ph = (t * 0.8 + i * 0.2) % 1.0
        e.draw("sphere", T(p[0] + 0.1 * math.sin(i * 2 + ph * 6), p[1] + 0.2 + ph * 1.1, p[2]) @ S(0.16 + 0.12 * ph), "#ffffff", 0.3, 0.45 * (1 - ph) * a, False, cast=False)

def cable(e, p0, p1, r=0.03, col="#2b2b2b"):
    line(e, p0, p1, r, col)

# ---- ip + makara ----
def zip_k(t):
    return seg(t, t_zip0, t_hit)

def zip_x(t):
    k = zip_k(t)
    return lerp(MUG0[0] - 0.1, -6.55, k ** 1.7)

CAB0 = V(6.15, 4.15, 0.0); CAB1 = V(-6.8, 2.75, 0.0)
def cable_y(x):
    k = (CAB0[0] - x) / (CAB0[0] - CAB1[0])
    return lerp(CAB0[1], CAB1[1], k)

def zip_draw(e, t):
    s = sc_of(t)
    if s < 1: return
    kk = pop(t, T0(1, 0) + 0.1, 0.5)
    if s == 1 or (s == 2 and t < T0(2, 0) + 0.8) :
        a = CAB0; b = V(lerp(CAB0[0], CAB1[0], min(1.0, kk)), lerp(CAB0[1], CAB1[1], min(1.0, kk)), 0)
        cable(e, a, b, 0.04)
        sp(e, tuple(CAB0), (0.2, 0.2, 0.2), "#bbbbbb", spec=0.6)
        sp(e, tuple(CAB1 + V(0.05, 0, 0)), (0.2, 0.2, 0.2), "#bbbbbb", spec=0.6)

# ---- tren ----
def train_x(t):
    return lerp(5.35, 1.55, seg(t, t_tr0, t_imp)) if t < t_imp else 1.55 + 0.35 * ease(seg(t, t_imp, t_imp + 0.4))

def rails(e, t):
    s = sc_of(t)
    if s < 2: return
    xe = lerp(6.0, -2.1, ease(seg(t, t_rail0, t_rail0 + 1.0)))
    L = 6.0 - xe
    if L < 0.05: return
    for zz in (0.3, -0.3):
        bx(e, ((6.0 + xe) / 2, 0.1, zz), (L, 0.08, 0.07), "#8d99a6", mat=5, spec=0.7, cast=False)
    x = 6.0
    while x > xe:
        bx(e, (x, 0.05, 0), (0.14, 0.05, 0.9), "#7b563a", cast=False)
        x -= 0.45

def train(e, t, x):
    M = T(x, 0, 0) @ Ry(math.pi)   # -x'e bakar
    spin = (x - 0.0) / 0.22
    rb(e, tuple(V(x, 0.58, 0)), (1.2, 0.5, 0.55), "#e63946", spec=0.35)
    cy(e, (x - 0.5 * -1 * -1, 0.9, 0), (0.0, 0.0, 0.0), "#e63946") if False else None
    # lokomotif (kabin arkada +x), baca onde (-x)
    rb(e, (x - 0.35, 0.95, 0), (0.45, 0.45, 0.5), "#c1121f", spec=0.35)
    cy(e, (x - 0.4, 1.0, 0), (0.2, 0.55, 0.2), "#222222", spec=0.4)
    sp(e, (x - 0.4, 1.3, 0), (0.28, 0.12, 0.28), "#222222")
    rb(e, (x + 0.35, 1.0, 0), (0.55, 0.6, 0.6), "#f4a261", spec=0.3)
    for (dx, r_) in ((-0.38, 0.17), (0.0, 0.17), (0.38, 0.2)):
        for zz in (0.3, -0.3):
            e.draw("cyl", T(x + dx, 0.2, zz) @ Rx(math.pi / 2) @ Rz(-spin) @ S(2 * r_, 0.09, 2 * r_), "#2b2d42", spec=0.5)
    sp(e, (x - 0.65, 0.5, 0), (0.18, 0.18, 0.18), "#ffd166", emissive=1.0, cast=False)
    # vagon
    xv = x + 1.35
    rb(e, (xv, 0.58, 0), (1.1, 0.4, 0.62), "#1d7874", spec=0.3)
    for dx in (-0.3, 0.3):
        for zz in (0.32, -0.32):
            e.draw("cyl", T(xv + dx, 0.2, zz) @ Rx(math.pi / 2) @ Rz(-spin) @ S(0.34, 0.09, 0.34), "#2b2d42", spec=0.5)
    cy(e, (x + 0.8, 0.45, 0), (0.1, 0.5, 0.06), "#555555", cast=False)
    return xv

def mug_pose(t):
    """(M | None, fill) kupa konumu."""
    s = sc_of(t)
    if s == 0 or (s == 1 and t < t_zip0 - 0.1):
        return T(*MUG0), 1.0
    if s == 1 and t < t_hit + 0.05:
        x = zip_x(t); sw = 0.12 * math.sin(t * 4) * (1 - zip_k(t))
        return T(x, cable_y(x) - 0.95, sw), 1.0
    if s == 1:
        return None, 0
    if s == 2 and t < t_imp + 0.05:
        if t < t_tr0 - 0.1: return T(*MUG0), 1.0
        xv = train_x(t) + 1.35
        return T(xv, 0.82, 0) @ S(0.6), 1.0
    if s == 2:
        return None, 0
    if s == 3: return T(*MUG0), 1.0
    if t < t_mug: return T(*MUG0), 1.0
    return None, 1.0

# ---- vinc ----
def crane_x(t):
    if t < tl0 + 0.7:
        return lerp(0.0, -5.6, ease(seg(t, T0(3, 0) + 0.35, T0(3, 1) + 0.9)))
    return lerp(-5.6, 5.05, ease(seg(t, tl0 + 0.7, tc1)))

def claw_y(t):
    rest = 4.55
    if t < tl0:
        return lerp(rest, LN[1] + 0.42, ease(seg(t, T0(3, 1) + 0.55, T0(3, 2) + 0.05)))
    if t < tl1: return lerp(LN[1] + 0.42, 3.75, ease(seg(t, tl0 + 0.05, tl1)))
    if t < tc1: return 3.75
    if t < td1: return lerp(3.75, 2.42, ease(seg(t, tc1, td1)))
    return lerp(2.42, rest, ease(seg(t, tr1, tr1 + 1.1)))

def claw_close(t):
    if t < tl0 - 0.2: return 0.0
    if t < tr1: return ease(seg(t, tl0 - 0.2, tl0 + 0.1))
    return 1.0 - ease(seg(t, tr1, tr1 + 0.3))

def crane(e, t):
    s = sc_of(t)
    if s < 3: return
    k = pop(t, T0(3, 0) + 0.1, 0.5)
    if k < 0.01: return
    cx = crane_x(t); yh = claw_y(t)
    bx(e, (0, 5.55, 0), (13.8, 0.13, 0.3), "#7c8a99", spec=0.6, cast=False)
    for xe in (-6.8, 6.8):
        bx(e, (xe, 5.45, 0), (0.15, 0.3, 0.5), "#444444", cast=False)
    rb(e, (cx, 5.35, 0), (0.95 * k, 0.4 * k, 0.75 * k), "#ffc300", spec=0.4, cast=False)
    cable(e, V(cx, 5.3, 0), V(cx, yh + 0.1, 0), 0.035, "#222222")
    cy(e, (cx, yh + 0.05, 0), (0.28, 0.2, 0.28), "#e63946", spec=0.5)
    c = claw_close(t)
    for i in range(3):
        a = i * 2.094 + 0.5
        o = lerp(0.62, 0.22, c)
        p0 = V(cx + 0.14 * math.cos(a), yh - 0.02, 0.14 * math.sin(a))
        p1 = V(cx + o * math.cos(a), yh - 0.3, o * math.sin(a))
        p2 = V(cx + (o - 0.1) * math.cos(a) * 0.5, yh - 0.62, (o - 0.1) * math.sin(a) * 0.5)
        line(e, p0, p1, 0.05, "#c0c7d1"); line(e, p1, p2, 0.045, "#c0c7d1")
        sp(e, tuple(p1), (0.11, 0.11, 0.11), "#9aa4b1", spec=0.6)

# ---- karakterler ----
def lyM(theta, N): return T(*N) @ Rz(theta) @ T(0, -2.0, 0)

def man_state(t):
    s = sc_of(t)
    st = dict(M=lyM(math.pi / 2, LN), legs=LEG0, arms=((0.15, 0.1), (0.15, 0.1)), head=0.0, face=0.04, eyes=0.9, lean=0.0, hip=1.0, wet=0.0)
    if s == 0:
        a0, a1, a2 = T0(0, 0), T0(0, 1), T0(0, 2)
        if t < a0 + 0.5: st["eyes"] = 0.1
        elif t < a1 - 0.1:
            st["eyes"] = 0.9; st["arms"] = ((0.3, 0.2), (0.3, 0.2)); st["head"] = 0.1
        elif t < a2 - 0.1:
            fl = 0.25 * math.sin(t * 7)
            st["eyes"] = 1.2; st["face"] = 0.16; st["arms"] = ((2.1 + fl, 1.6), (0.9, 0.6)); st["head"] = -0.12
        else:
            st["eyes"] = 0.1; st["face"] = 0.12; st["head"] = 0.25 * math.sin(t * 11)
            st["arms"] = ((2.9, 2.6), (2.7, 2.5))
    elif s == 1:
        if t < t_hit - 0.1:
            st["eyes"] = 1.1; st["face"] = 0.1; st["arms"] = ((0.4 + 0.1 * math.sin(t * 3), 0.3), (0.3, 0.2)); st["head"] = 0.15
        elif t < T0(1, 2) + 1.2:
            fl = 0.3 * math.sin(t * 15)
            st["eyes"] = 1.4; st["face"] = 0.24; st["arms"] = ((2.4 + fl, 2.2), (2.2 - fl, 2.0))
        else:
            st["eyes"] = 0.15; st["face"] = 0.3; st["head"] = 0.2 * math.sin(t * 13); st["arms"] = ((2.8, 2.5), (2.6, 2.4))
    elif s == 2:
        if t < t_imp - 0.2:
            st["eyes"] = 1.1; st["face"] = 0.1; st["arms"] = ((1.0, 0.8), (1.0, 0.8)); st["head"] = 0.1
        else:
            fl = 0.3 * math.sin(t * 15)
            st["eyes"] = 1.3; st["face"] = 0.25; st["arms"] = ((2.6 + fl, 2.3), (2.4 - fl, 2.2)); st["head"] = -0.15
    elif s == 3:
        if t < tl0 - 0.1:
            st["eyes"] = 1.3; st["face"] = 0.28; st["arms"] = ((1.6, 1.3), (1.5, 1.2)); st["head"] = 0.1 * math.sin(t * 6)
        else:
            yh = claw_y(t); cx = crane_x(t)
            N = V(cx, yh - 0.42, 0.0)
            th = (math.pi / 2) * (1 - ease(seg(t, tl0 + 0.1, tl1)))
            st["M"] = lyM(th, N) if t < tl1 else T(N[0], N[1] - 2.0, 0)
            fl = 0.45 * math.sin(t * 12)
            st["legs"] = ((0.35 + fl, 0.2), (-0.1 - fl, 0.1)); st["arms"] = ((2.6 + fl, 2.2), (2.3 - fl, 2.0)); st["eyes"] = 1.3; st["face"] = 0.3
    else:
        if t < tr1:
            yh = claw_y(t); cx = crane_x(t)
            N = V(cx, yh - 0.42, 0.0)
            fl = 0.4 * math.sin(t * 11)
            st["M"] = T(N[0], N[1] - 2.0, 0)
            moving = t < td1
            st["legs"] = ((0.3 + fl, 0.2), (-0.1 - fl, 0.1)) if moving else LEG0
            st["arms"] = ((2.4 + fl, 2.0), (2.2 - fl, 1.9)) if moving else ((0.3, 0.2), (0.3, 0.2))
            st["eyes"] = 1.2; st["face"] = 0.26
        else:
            xs = 5.05
            st["M"] = T(xs, 0, 0)
            mt = seg(t, T0(4, 1) + 0.0, t_mug)
            if t < t_mug:
                st["arms"] = (("ik", V(xs + 0.9, 2.45 + 0.1 * math.sin(t * 6), 0.0)), (0.3, 0.2)); st["eyes"] = 1.0; st["face"] = 0.2
            else:
                cheer = 0.25 * math.sin(t * 9)
                st["arms"] = (("ik", V(xs + 0.75, 2.35 + 0.35 * max(0.0, math.sin(t * 3)), 0.25)), (2.6 + cheer, 2.4))
                st["eyes"] = 1.1; st["face"] = 0.24
    return st

def cat_state(t):
    s = sc_of(t)
    sleepy = dict(flat=0.85, eyes=0.1, tongue=1.0)
    if s <= 1 or (s == 2 and t < t_imp):
        return dict(M=T(*CAT0) @ Ry(math.pi + 0.5), kw=sleepy)
    if s == 2:
        k = seg(t, t_imp, t_imp + 1.5)
        if k < 1.0:
            p = ballistic(CAT0 + V(0, 0.2, 0), V(-3.0, 1.1, 1.0), k, 4.2)
            M = T(*p) @ Rz(-k * 2 * math.pi * 1.5) @ T(0, -0.5, 0) @ Ry(0.6)
            return dict(M=M, kw=dict(fly=1.0, eyes=1.3))
        return dict(M=T(-3.0, 1.1, 1.0) @ Ry(2.0), kw=dict(sit=1.0, eyes=1.0))
    if s == 3:
        return dict(M=T(-3.0, 1.1, 1.0) @ Ry(2.0), kw=dict(sit=1.0, eyes=1.0))
    # S4: kedi adamin yerine yatar
    k = seg(t, T0(4, 0) + 0.9, T0(4, 0) + 1.7)
    p = ballistic(V(-3.0, 1.1, 1.0), V(-5.0, 1.1, 0.0), k, 1.0)
    if k < 1.0:
        return dict(M=T(*p) @ Ry(math.pi), kw=dict(walk=1.0 if k < 1 else 0.0, eyes=1.0))
    return dict(M=T(-5.0, 1.1, 0.0) @ Ry(math.pi), kw=dict(flat=0.85, eyes=0.1, tongue=1.0))

def blanket(e, t):
    s = sc_of(t)
    h = 0.95
    if s == 3 and t > tl0: h = lerp(0.95, 0.12, ease(seg(t, tl0 + 0.1, tl0 + 0.6)))
    elif s == 4: h = 0.12 if t < T0(4, 0) + 1.5 else lerp(0.12, 0.62, ease(seg(t, T0(4, 0) + 1.5, T0(4, 0) + 2.0)))
    if s == 4 and t < T0(4, 0) + 1.5: pass
    cyc = ["#c4573f", "#f4a261"]
    xs, xc = (2.1, -3.55)
    rb(e, (xc, 1.25 + h / 2, 0), (xs, h, 3.0), "#c4573f", spec=0.05)
    for k in range(5):
        rb(e, (xc - 1.1 + 0.55 * k, 1.25 + h + 0.01, 0), (0.18, 0.02, 3.02), "#e9b48a", cast=False)

# ---- efektler ----
def sweat_free(): pass

def coffee_fx(e, t):
    s = sc_of(t)
    brown = "#5b3a24"
    rng = np.random.default_rng(21)
    if s == 1 and t > t_hit:
        for i in range(30):
            d = 0.25 * rng.random(); k = (t - t_hit - d) / 0.8
            tx = lerp(-6.4, -3.6, rng.random()); tz = lerp(-1.4, 1.4, rng.random())
            if 0 < k < 1:
                p = ballistic(V(-6.5, 2.7, tz * 0.3), V(tx, 5.55, tz), k, 0.8)
                sp(e, tuple(p), (0.17, 0.17, 0.17), brown, cast=False)
        r = 1.5 * ease(seg(t, t_hit + 0.6, t_hit + 1.3))
        if r > 0.05:
            cy(e, (-5.2, 5.66, 0.2), (r * 2.0, 0.03, r * 1.5), brown, cast=False)
            for i in range(4):
                cy(e, (-5.2 + 0.7 * math.cos(i * 1.7), 5.65, 0.2 + 0.5 * math.sin(i * 1.7)), (r * 0.6, 0.03, r * 0.6), brown, cast=False)
    if s >= 2 and s < 4 or (s == 4):
        # tavandaki leke kalir
        a = 1.0
        cy(e, (-5.2, 5.66, 0.2), (3.0, 0.03, 2.25), brown, cast=False)
        for i in range(4):
            cy(e, (-5.2 + 0.7 * math.cos(i * 1.7), 5.65, 0.2 + 0.5 * math.sin(i * 1.7)), (0.9, 0.03, 0.9), brown, cast=False)
    if s == 1 and t > T0(1, 2) + 0.3:
        for i in range(5):
            ph = ((t - T0(1, 2) - 0.3) * 0.9 + i * 0.2) % 1.0
            x = -5.5 + 0.3 * math.sin(i * 2.3); z = 0.25 * math.cos(i * 1.9)
            sp(e, (x, 5.5 - ph * 3.75, z), (0.13, 0.2, 0.13), brown, cast=False)
    if s == 2 and t > t_imp:
        for i in range(24):
            d = 0.2 * rng.random(); k = (t - t_imp - d) / 0.8
            if 0 < k < 1:
                p = ballistic(V(1.7, 0.9, 0), V(CAT0[0] + 0.6 * (rng.random() - 0.5), 0.5 + 1.5 * rng.random(), CAT0[2] + 0.6 * (rng.random() - 0.5)), k, 1.2)
                sp(e, tuple(p), (0.14, 0.14, 0.14), brown, cast=False)
    if s == 2 and t > t_imp + 1.1:
        # kediyi saran leke izi (yatakta)
        pass
    if s == 4 and t > T0(4, 1) + 0.2:
        pass

def confetti(e, t, t0):
    if t < t0: return
    rng = np.random.default_rng(11)
    cols = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#ff9f1c"]
    for i in range(70):
        x = lerp(2.5, 6.6, rng.random()); ph = rng.random(); sp_ = 1.0 + rng.random()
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
    st = man_state(t)
    person(eng, st["M"], st["hip"], st["lean"], st["head"], st["legs"], st["arms"], face=st["face"], eyes=st["eyes"], t=t)
    cs = cat_state(t)
    cat(eng, cs["M"], t, **cs["kw"])
    zip_draw(eng, t)
    rails(eng, t)
    if s == 2:
        if t > t_tr0 - 0.6:
            tx = train_x(t) if t > t_tr0 - 0.1 else 5.35
            train(eng, t, tx)
    crane(eng, t)
    mp, fill = mug_pose(t)
    if mp is not None:
        mug_draw(eng, mp, t, fill=fill)
        if s == 0 or (s == 4 and t < t_mug + 1.5):
            steam(eng, t, (mp[0, 3], mp[1, 3] + 0.5, mp[2, 3]))
    # makara (kupanin ustunde)
    if s == 1 and mp is not None:
        x = mp[0, 3]
        cy(eng, (x, cable_y(x) - 0.1, 0), (0.3, 0.1, 0.3), "#e63946", spec=0.5)
        line(eng, V(x, cable_y(x) - 0.05, 0), V(x, mp[1, 3] + 0.55, 0), 0.02, "#222222")
    coffee_fx(eng, t)
    if s == 4:
        confetti(eng, t, T0(4, 0) + 0.2)
    if s == 4 and t > T0(4, 0) + 1.7:
        zzz(eng, t, V(-5.9, 2.3, 0.0))

# ---------------- kamera: zamana bagli surekli yol (Hermite) ----------------
def K(s, c, off, eye, tgt, fov, g=None):
    return (T0(s, c) + off, V(*eye), V(*tgt), float(fov), s if g is None else g)

WP = [
    (0.0, V(-2.6, 3.4, 4.6), V(-5.3, 1.7, 0.0), 60.0, 0),
    K(0, 1, 0.5, (-5.0, 3.4, 2.3), (5.0, 2.8, -0.3), 70),
    K(0, 2, 0.6, (-0.3, 3.4, 0.8), (-5.2, 1.7, 0.0), 60),
    K(1, 0, 0.3, (3.0, 3.4, 5.4), (6.4, 3.4, 0.0), 64),
    K(1, 1, 0.3, (3.0, 3.4, 1.2), (-4.0, 2.8, -0.2), 66),
    K(1, 1, 1.6, (-1.6, 3.2, 1.0), (-6.4, 2.6, 0.0), 62),
    K(1, 2, 0.9, (-2.8, 2.6, 3.4), (-5.4, 5.0, 0.0), 74),
    K(2, 0, 0.7, (2.2, 2.2, 5.0), (4.2, 0.6, 0.0), 68),
    K(2, 1, 0.0, (6.4, 1.6, 4.2), (3.0, 0.7, 0.0), 66),
    K(2, 2, -0.2, (3.6, 1.8, 3.4), (1.0, 0.8, 0.0), 60),
    K(2, 2, 1.3, (2.8, 3.0, 1.6), (-1.5, 1.8, 0.4), 64),
    K(3, 0, 0.0, (-2.2, 1.9, 4.2), (-1.0, 5.3, 0.0), 74),
    K(3, 1, 0.3, (-2.4, 4.7, 4.8), (-5.4, 2.3, 0.0), 66),
    K(3, 2, 0.1, (-2.0, 3.6, 4.4), (-4.6, 2.4, 0.0), 62),
    # tasima: kesim, kamera vincle birlikte kapidan gecer
    K(3, 2, 0.5, (-5.2, 4.2, 2.6), (-3.2, 3.0, 0.0), 64, 3.5),
    K(4, 0, 0.6, (-1.8, 4.2, 1.2), (1.8, 3.2, 0.0), 66, 3.5),
    K(4, 0, 1.6, (1.4, 4.0, 0.5), (5.2, 2.8, 0.0), 64, 3.5),
    K(4, 0, 2.2, (2.6, 3.4, 4.6), (5.1, 2.4, 0.0), 62, 3.9),
    K(4, 1, 0.5, (3.0, 3.2, -2.4), (5.4, 2.3, 0.2), 60, 3.9),
    K(4, 2, 0.0, (3.5, 3.2, 1.5), (-5.0, 1.8, 0.0), 66, 4.5),
    K(4, 3, 0.0, (-0.4, 3.8, 0.9), (-5.0, 1.8, 0.0), 64, 4.5),
    (TOTAL - 0.1, V(-2.2, 4.8, 3.2), V(-5.0, 1.8, 0.0), 70.0, 4.5),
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

TITLES = ["SORUN: KAHVE UZAKTA", "ÇÖZÜM 1: İP + MAKARA", "ÇÖZÜM 2: MİNİK TREN", "ÇÖZÜM 3: TAVAN VİNCİ", "SONUÇ"]
SUBS = ["kahve mutfakta, sen yatakta", "ama kupa duvara çarpıyor", "ama kedi rayda uyuyor", "ama vinç seni kaldırıyor", "kahve vinci"]
CHIPS = ["MESAFE: 12 METRE", "İP: 12 METRE", "RAY: 8 METRE", "VİNÇ: 14 METRE", "KAHVE: HAZIR"]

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
        center(d, 1292, "YARIN 06:00 · BÖLÜM 16", fnt(50), (56, 189, 248), stroke=3)
    return img

def overlays(d, t, e):
    s = sc_of(t)
    if s == 0:
        tag(d, e, V(6.2, 3.3, 0.0), "KAHVE", t, T0(0, 1) + 0.2, off=(-60, -260), col=(255, 190, 70), size=50)
        if t > T0(0, 1) + 1.0:
            bang(d, e, V(6.2, 4.6, 0.0), t, T0(0, 1) + 1.1, off=(0, -30))
        if t > T0(0, 0) + 0.2 and t < T0(0, 1) - 0.2:
            readout(d, e, V(-5.6, 2.4, 0.0), "SEN: YATAKTA", (74, 222, 128), t, T0(0, 0) + 0.3, off=(60, -170), size=40)
    elif s == 1:
        if t < t_hit:
            x = float(np.clip(zip_x(t) + 0.2, -6, 6))
            tag(d, e, V(2.0, cable_y(2.0) + 0.05, 0.0), "İP + MAKARA", t, T0(1, 0) + 0.5, off=(-70, -250), size=46)
        if t > t_hit - 0.05 and t < t_hit + 1.4:
            bang(d, e, V(-6.6, 2.7, 0.0), t, t_hit, off=(130, -40))
        if t > t_hit + 1.2:
            readout(d, e, V(-5.2, 5.5, 0.2), "TAVANDA KAHVE", RED, t, t_hit + 1.2, off=(60, -180), size=40)
    elif s == 2:
        if T0(2, 0) + 0.6 < t < t_imp:
            tag(d, e, V(train_x(t) + 0.6, 1.2, 0.0), "MİNİK TREN", t, T0(2, 0) + 1.3, off=(-40, -230), size=46)
        if t > T0(2, 1) + 0.2 and t < t_imp:
            bang(d, e, V(CAT0[0], 1.1, CAT0[2]), t, T0(2, 1) + 0.4, off=(0, -90))
            readout(d, e, V(CAT0[0], 0.7, CAT0[2]), "KEDİ: RAYDA", RED, t, T0(2, 1) + 0.5, off=(-120, 90), size=38)
        if t > t_imp + 0.3 and t < t_imp + 2.2:
            readout(d, e, V(1.2, 1.5, 0.0), "KEDİ: KAHVELİ", (255, 200, 90), t, t_imp + 0.4, off=(110, -200), size=38)
    elif s == 3:
        if t < tl0:
            tag(d, e, V(crane_x(t), 5.3, 0.0), "TAVAN VİNCİ", t, T0(3, 0) + 0.5, off=(100, 230), size=46)
        if t > T0(3, 1) + 0.2 and t < tl1 + 0.4:
            bang(d, e, V(-5.4, 2.5, 0.0), t, T0(3, 1) + 0.3, off=(120, -80))
        if t > tl1 + 0.2:
            cx = crane_x(t)
            readout(d, e, V(cx, 4.4, 0.0), "SEN: HAVADA", RED, t, tl1 + 0.3, off=(0, -180), size=40)
    else:
        if t < tr1:
            tag(d, e, V(crane_x(t), 5.3, 0.0), "KAHVE VİNCİ", t, T0(4, 0) + 0.2, off=(0, 200), size=46)
        if t > T0(4, 1) + 0.9 and t < T0(4, 2) + 0.2:
            readout(d, e, V(5.05, 3.4, 0.0), "SEN: MUTFAKTA", (74, 222, 128), t, T0(4, 1) + 1.0, off=(-120, -140), size=40)
        if t > T0(4, 2) - 0.1:
            readout(d, e, V(-5.0, 1.9, 0.0), "KEDİ: YATAKTA", (255, 200, 90), t, T0(4, 2), off=(120, -240), size=40)

def render(t):
    eye, tgt, fov = cam_at(t)
    ZEYE[0] = float(eye[2])
    eng.shadow_begin((0.0, 1.5, 0.0), 11.5)
    world(t)
    eng.begin(eye, tgt, fov, "#2a2438")
    eng.prog["fogd"].value = 60.0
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

put(fx, sfx_ding(330), T0(0, 1) + 0.2, 0.6)
put(fx, sfx_boing(), T0(0, 2) + 0.2, 0.5)
put(fx, sfx_ding(660), T0(1, 0) + 0.4, 0.6)
put(fx, sfx_whoosh(2.4), t_zip0, 0.6)
put(fx, sfx_slap(), t_hit, 0.9)
put(fx, sfx_splash(), t_hit + 0.05, 0.8)
put(fx, sfx_boing(), T0(1, 2) + 0.3, 0.4)
put(fx, sfx_ding(740), T0(2, 0) + 0.3, 0.6)
for k_ in range(6): put(fx, sfx_clink(2000 + 220 * k_), t_rail0 + 0.15 * k_, 0.5)
for k_ in range(8): put(fx, sfx_slap(0.12), t_tr0 + 0.35 * k_, 0.25)
put(fx, sfx_meow(0.5), T0(2, 1) + 0.5, 0.6)
put(fx, sfx_slap(), t_imp, 0.9)
put(fx, sfx_meow(0.7), t_imp + 0.1, 0.9)
put(fx, sfx_boing(), t_imp + 0.2, 0.6)
put(fx, sfx_ding(880), T0(3, 0) + 0.3, 0.6)
put(fx, sfx_fan(tc1 - T0(3, 0) - 0.4), T0(3, 0) + 0.5, 0.7)
put(fx, sfx_twang(), tl0, 0.8)
put(fx, sfx_boing(), tl1, 0.5)
put(fx, sfx_tada(), T0(4, 0) + 0.15, 0.7)
put(fx, sfx_meow(0.6), T0(4, 0) + 1.0, 0.7)
put(fx, sfx_ding(990), t_mug, 0.6)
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

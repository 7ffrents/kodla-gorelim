"""Bolum 18 (3B, komedi, zincirleme): "Telefon yuzde 1, sarj aleti mutfakta: kalkmadan nasil sarj edersin?"
Oyun gibi gercek 3B: iki odali ev, 4 duvar + tavan, dolu esyalar, zamana bagli surekli kamera yolu (Hermite).
Karakter: man3d.Man (CC0 iskeletli erkek taban model, calisma zamaninda indirilir), kedi + nesneler kodla uretilir.
Kullanim: python sarj_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Kisim: Bolum 17 uretici dosyasindan (gunes_icat.py) turetilmistir (zamanlama, altyazi, etiket, ses kodu ortak)."""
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
TMP = Path("/tmp/sarj"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 18
RW, RH = (540, 960) if PREV else (1080, 1920)

SCRIPT = [
    ["Telefon *yüzde bir.*", "Şarj aleti ise *mutfakta.*", "Kalkmak? *Asla.*"],
    ["O zaman _teleskopik oltayla_ kabloyu çekersin.", "Ama kablo *kısa,*", "fiş duvardan *fırlar.*"],
    ["O zaman fişi _kediye_ taktırırsın.", "Ama kablo *yetmez,*", "kedi geri *fırlar.*"],
    ["O zaman telefonu _sopayla_ prize uzatırsın.", "Ama sopa *avizeye* çarpar,", "ev *kararır.*"],
    ["Tebrikler! _Powerbank'i_ icat ettin.", "Komodinde duruyordu, sabahtan beri yüzde yüz.", "Sen olsan ne icat ederdin? Yorumlara yaz."],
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
HEAD = V(MX, 2.55, 0.0)
SOCKET = V(5.0, 0.5, -3.88)   # mutfak prizi (arka duvar)
AVIZE = V(4.1, 3.55, -2.0)    # sarkit lamba (sopanin carptigi yer)
PH = V(-4.45, 2.28, 0.5)      # telefon elde
PHL = V(-4.78, 1.99, 0.32)    # telefon dizde
HB = V(-4.35, 2.55, 0.4)      # sopa/olta tutulan nokta
PB0 = V(-6.05, 1.62, -2.2)    # komodindeki powerbank
PBL = V(-4.9, 2.02, -0.25)    # powerbank dizde
CAT0 = V(-6.3, 1.8, -1.0)
LAND = V(-3.9, 1.82, -0.9)     # kedinin yatakta indigi yer
CAB_L = 5.5                   # kablo uzunlugu (m)

# kablo yolu: priz -> mutfak zemini -> kemer -> yatak -> telefon
PATHPTS = np.array([
    SOCKET + V(0, 0, 0.0), (4.9, 0.04, -3.5), (2.8, 0.04, -2.9), (1.4, 0.04, -1.3), (-0.3, 0.04, -0.2),
    (-1.8, 0.04, 0.6), (-2.5, 0.04, 1.85), (-2.9, 1.4, 1.75), (-3.3, 1.84, 1.2), (-4.3, 1.84, 0.7), tuple(PHL)], float)
_seg = np.linalg.norm(np.diff(PATHPTS, axis=0), axis=1)
PCUM = np.concatenate([[0.0], np.cumsum(_seg)])
S_END = float(PCUM[-1]); S_B0 = float(PCUM[3])
def ppos(s):
    s = max(0.0, min(S_END, s))
    i = int(np.searchsorted(PCUM, s, side="right") - 1); i = min(i, len(PATHPTS) - 2)
    u = (s - PCUM[i]) / max(1e-6, PCUM[i + 1] - PCUM[i])
    return PATHPTS[i] * (1 - u) + PATHPTS[i + 1] * u

# zamanlar
t_pdown = T0(1, 0) + 0.05
t_rod0 = T0(1, 0) + 0.35
t_rod1 = t_rod0 + 0.7
t_reel0 = t_rod1 + 0.05
t_taut = max(T0(1, 1) + 0.25, t_reel0 + 0.7)
t_pop = max(T0(1, 2) + 0.1, t_taut + 0.5)
t_arr = t_pop + 1.3
t_cat0 = T0(2, 0) + 0.3
t_cat1 = t_cat0 + 0.8
t_fling = max(T0(2, 2) - 0.1, t_cat1 + 1.4)
t_cland = t_fling + 1.0
t_p0 = T0(3, 0) + 0.3
t_p1 = max(T0(3, 1) - 0.1, t_p0 + 1.1)
t_hit = max(T0(3, 1) + 0.9, t_p1 + 0.9)
t_black = t_hit + 0.15
t_ret = max(T0(3, 2) + 1.0, t_black + 0.7)
t_ret1 = t_ret + 0.7
t_pb0 = T0(4, 0) + 0.5
t_pb1 = t_pb0 + 0.9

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
def blanket(e, t):
    rb(e, (-3.55, 1.25 + 0.275, 0), (2.1, 0.55, 3.0), "#c4573f", spec=0.05)
    for k in range(5):
        rb(e, (-3.55 - 1.1 + 0.55 * k, 1.25 + 0.56, 0), (0.18, 0.02, 3.02), "#e9b48a", cast=False)

def unit(v):
    v = np.asarray(v, float); return v / max(1e-9, np.linalg.norm(v))

def sB_of(t):
    if t < t_reel0: return S_B0
    if t < t_taut: return lerp(S_B0, CAB_L, ease(seg(t, t_reel0, t_taut)))
    if t < t_pop: return CAB_L + 0.03 * math.sin(t * 45)
    if t < t_arr: return lerp(CAB_L, S_END, ease(seg(t, t_pop, t_arr)))
    return S_END

def sA_of(t):
    a_rest = S_END - CAB_L
    if t < t_pop: return 0.0
    if t < t_arr: return max(0.0, sB_of(t) - CAB_L)
    if t < t_fling: return a_rest
    if t < t_cland: return lerp(a_rest, S_END - 0.35, ease(seg(t, t_fling, t_cland)))
    return S_END - 0.35

def yaw_to(dx, dz): return math.atan2(-dz, dx)

def cat_state(t):
    sleepy = dict(flat=0.85, eyes=0.1, tongue=1.0)
    apos = ppos(S_END - CAB_L) + V(0, 0.0, 0.0)
    if t < t_cat0:
        return dict(M=T(*CAT0) @ Ry(math.pi + 0.5), kw=sleepy, p=CAT0)
    if t < t_cat1:
        k = seg(t, t_cat0, t_cat1)
        p = ballistic(CAT0 + V(0, 0.2, 0), apos, k, 1.6)
        yw = yaw_to(*(apos - CAT0)[[0, 2]])
        return dict(M=T(*p) @ Ry(yw) @ Rz(-0.3 * math.sin(math.pi * k)), kw=dict(fly=1.0, eyes=1.3), p=p)
    if t < t_fling:
        st = 0.1 + 0.55 * ease(seg(t, t_cat1 + 0.5, t_fling)) + 0.05 * math.sin(t * 25)
        p = apos + V(st, 0.0, -st * 0.25)
        return dict(M=T(*p) @ Ry(0.25) @ Rz(0.12 + 0.25 * st), kw=dict(walk=1.0, eyes=1.2), p=p)
    if t < t_cland:
        k = seg(t, t_fling, t_cland)
        a0 = apos + V(0.65, 0.0, -0.16)
        p = ballistic(a0, LAND, k, 2.4)
        return dict(M=T(*p) @ Ry(0.25 + 2.9 * ease(k)) @ Rz(-k * 2 * math.pi), kw=dict(fly=1.0, eyes=1.3), p=p)
    return dict(M=T(*LAND) @ Ry(3.3), kw=dict(sit=1.0, eyes=0.5, tongue=0.0), p=LAND)

def cat_mouth(cs):
    return (cs["M"] @ S(0.75, 0.75, 0.75) @ np.array([1.02, 0.78, 0.0, 1.0]))[:3]

def a_point(t, cs):
    if t_cat1 <= t < t_cland:
        return cat_mouth(cs)
    return ppos(sA_of(t))

def cable_draw(e, t, cs):
    sA, sB = sA_of(t), sB_of(t)
    A = a_point(t, cs)
    if t >= t_p0:
        B = PHL.copy(); sB = S_END
    else:
        B = ppos(sB)
    slack = max(0.0, CAB_L - (sB - sA))
    n = 34
    pts = []
    for i in range(n + 1):
        u = i / n
        p = ppos(lerp(sA, sB, u)).copy()
        pn = ppos(lerp(sA, sB, min(1.0, u + 0.02))); pm = ppos(lerp(sA, sB, max(0.0, u - 0.02)))
        tg = pn - pm; nz = unit(V(-tg[2], 0.0, tg[0])) if np.linalg.norm(tg) > 1e-6 else V(0, 0, 1)
        env = math.sin(math.pi * u)
        amp = min(0.55, 0.28 * slack)
        wig = amp * env * math.sin(u * 9.0 + 1.3)
        p = p + nz * wig + V(0, 0.07 * min(slack, 3.0) * env * (0.5 + 0.5 * math.sin(u * 7)), 0)
        pts.append(p)
    pts[0] = A.copy(); pts[-1] = B.copy()
    for i in range(n):
        line(e, pts[i], pts[i + 1], 0.045, "#ff9f1c")
    # fis (kablonun duvar ucu)
    plug_draw(e, t, A, pts[1] - pts[0])
    # telefon ucu (USB)
    rb(e, tuple(B), (0.14, 0.09, 0.09), "#2b2f3a", cast=False)

def plug_draw(e, t, A, d):
    if t < t_pop:
        rb(e, tuple(SOCKET + V(0, 0, 0.1)), (0.2, 0.26, 0.16), "#e8e8ee", spec=0.4)
        for sx in (-0.04, 0.04):
            rb(e, tuple(SOCKET + V(sx, 0.0, 0.0)), (0.02, 0.07, 0.06), "#b7bcc6", cast=False)
    else:
        rb(e, tuple(A + V(0, 0.06, 0)), (0.2, 0.14, 0.2), "#e8e8ee", spec=0.4)
        for sx in (-0.04, 0.04):
            rb(e, tuple(A + V(sx, 0.06, 0.12)), (0.02, 0.05, 0.12), "#b7bcc6", cast=False)

def socket_draw(e, t):
    rb(e, tuple(SOCKET + V(0, 0, 0.04)), (0.36, 0.44, 0.05), "#f4f4f0", cast=False)
    for sx in (-0.07, 0.07):
        rb(e, tuple(SOCKET + V(sx, 0.02, 0.075)), (0.03, 0.09, 0.02), "#2a2a2a", cast=False)
    if t >= t_pop:
        sp(e, tuple(SOCKET + V(0, 0, 0.09)), (0.05, 0.05, 0.03), "#ff4d4d", emissive=0.8, cast=False)

def pole_tip(t):
    tip1 = V(3.0, 1.3, -1.6)
    if t_rod0 <= t < t_arr + 0.3:
        b0 = ppos(S_B0)
        if t < t_rod1:
            return lerp_v(HB + unit(b0 - HB) * 0.9, b0 + V(0, 0.08, 0), ease(seg(t, t_rod0, t_rod1)))
        if t < t_arr:
            return ppos(sB_of(t)) + V(0, 0.08, 0)
        return lerp_v(PHL + V(0, 0.08, 0), HB + V(0.3, 0, 0), ease(seg(t, t_arr, t_arr + 0.3)))
    tip0 = HB + unit(tip1 - HB) * 0.9
    if t < t_p1: return lerp_v(tip0, tip1, ease(seg(t, t_p0, t_p1))) + V(0, 0.12 * math.sin(t * 6), 0)
    if t < t_hit:
        k = ease(seg(t, t_p1, t_hit)); w = 1.0 - k
        return lerp_v(tip1, AVIZE, k) + V(0, 0.25 * math.sin(t * 9) * w, 0.2 * math.sin(t * 7) * w)
    if t < t_ret: return AVIZE + V(0.05 * math.sin(t * 40), 0.0, 0.0)
    return lerp_v(AVIZE, tip0, ease(seg(t, t_ret, t_ret1)))

def lerp_v(a, b, k): return np.asarray(a, float) * (1 - k) + np.asarray(b, float) * k

def pole_visible(t):
    return (t_rod0 <= t < t_arr + 0.3) or (t_p0 <= t < t_ret1)

def pole_draw(e, t):
    if not pole_visible(t): return
    tip = pole_tip(t)
    bend = 0.9 if t < t_p0 else 0.45
    n = 14; prev = None
    for i in range(n + 1):
        u = i / n
        p = lerp_v(HB, tip, u) + V(0, bend * 4 * u * (1 - u), 0)
        if prev is not None:
            r = lerp(0.07, 0.028, u)
            line(e, prev, p, r, "#2f6f73" if (i % 5) else "#e9c46a")
        prev = p
    if t < t_p0:
        sp(e, tuple(tip), (0.14, 0.14, 0.14), "#ef476f", spec=0.5)

def phone_state(t):
    if t < t_pdown: return PH, 0.0, 0.7
    if t < t_pdown + 0.4:
        k = ease(seg(t, t_pdown, t_pdown + 0.4)); return lerp_v(PH, PHL, k), k, 0.7
    if t < t_p0: return PHL, 1.0, 0.7
    tip = pole_tip(t) + V(0, 0.12, 0)
    if t < t_p0 + 0.5:
        k = ease(seg(t, t_p0, t_p0 + 0.5)); return lerp_v(PHL, tip, k), 1.0 - k, lerp(0.7, 1.25, k)
    if t < t_ret: return tip, 0.0, 1.25
    if t < t_ret1:
        k = ease(seg(t, t_ret, t_ret1)); return lerp_v(tip, PH, k), 0.0, lerp(1.25, 0.7, k)
    return PH, 0.0, 0.7

def phone_draw(e, t):
    p, flat, yaw = phone_state(t)
    M = T(*p) @ Ry(yaw * (1 - flat)) @ Rz(-math.pi / 2 * flat)
    ok = t >= t_pb1 + 0.15
    col = "#3ddc84" if ok else "#ff3b3b"
    e.draw("rbox", M @ S(0.05, 0.52, 0.28), "#15161d", spec=0.5)
    pulse = 0.75 + 0.25 * math.sin(t * 5)
    e.draw("rbox", M @ T(-0.028, 0, 0) @ S(0.012, 0.46, 0.23), col, emissive=pulse, cast=False)
    # pil ikonu cubugu
    fill = 1.0 if ok else 0.08
    e.draw("rbox", M @ T(-0.036, 0.0, 0) @ S(0.01, 0.12 + 0.0, 0.14 * fill + 0.02), "#ffffff", emissive=0.9, cast=False)

def phone_glow_pt(t):
    p, flat, yaw = phone_state(t); return p

def pb_state(t):
    if t < t_pb0: return PB0, 0.0
    if t < t_pb1:
        k = seg(t, t_pb0, t_pb1)
        return ballistic(PB0, PBL, k, 1.6), k
    return PBL, 1.0

def pb_draw(e, t):
    p, k = pb_state(t)
    spin = Ry((1 - ease(k)) * 5.0) if t < t_pb1 else np.eye(4)
    M = T(*p) @ spin
    e.draw("rbox", M @ S(0.34, 0.13, 0.66), "#1f6f8b", spec=0.35)
    e.draw("rbox", M @ T(0, 0.07, 0) @ S(0.3, 0.02, 0.6), "#2a9d8f", cast=False)
    lit = t >= t_pb1
    for i in range(4):
        e.draw("sphere", M @ T(0, 0.085, -0.22 + 0.15 * i) @ S(0.07, 0.04, 0.07), "#3ddc84" if (lit or i == 0) else "#335544", emissive=1.0 if (lit or i == 0) else 0.2, cast=False)
    if t >= t_pb1:
        a = PBL + V(0.0, 0.1, 0.3); b = PH + V(0.0, -0.3, 0.0)
        mid = lerp_v(a, b, 0.5) + V(0.15, -0.05, 0.2)
        line(e, a, mid, 0.03, "#e9c46a"); line(e, mid, b, 0.03, "#e9c46a")

def sparks(e, t, t0, pos, n=16, dur=0.7, seed=3, spd=2.2):
    if not (t0 <= t < t0 + dur): return
    rng = np.random.default_rng(seed); k = t - t0
    for i in range(n):
        d = rng.standard_normal(3); d = d / np.linalg.norm(d); d[1] = abs(d[1]) * 0.9 + 0.2
        p = np.asarray(pos, float) + d * spd * (0.4 + rng.random()) * k - V(0, 3.2 * k * k, 0)
        sz = 0.11 * (1 - k / dur)
        e.draw("box", T(*p) @ Rx(i + t * 9) @ Rz(i * 2 + t * 7) @ S(sz, sz, sz), "#ffd24a", emissive=1.0, cast=False)

def zap_glow(e, t):
    if t_hit <= t < t_hit + 0.5:
        k = 1.0 - (t - t_hit) / 0.5
        for r_, a_ in ((0.7, 0.55), (1.3, 0.25)):
            e.draw("sphere", T(*(AVIZE + V(0.2, 0.0, -0.2))) @ S(r_ * (1.3 - k * 0.3)), "#fff3b0", 1.0, a_ * k, False, cast=False)

def confetti(e, t, t0):
    if t < t0: return
    rng = np.random.default_rng(11)
    cols = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#ff9f1c"]
    for i in range(70):
        x = lerp(-6.5, -2.0, rng.random()); ph = rng.random(); sp_ = 1.0 + rng.random()
        y = 5.5 - ((t - t0) * sp_ + ph * 5.0) % 5.6
        if y < 0.1: continue
        e.draw("box", T(x, y, -2.0 + rng.random() * 4.0) @ Rx(t * 3 + i) @ Rz(t * 4 + i) @ S(0.16, 0.02, 0.1), cols[i % 5], 0.0, cast=False)

# ---------------- karakter ----------------
MAN = Man(eng, "man", height=MAN_H)
def Mman(): return T(MX, 0, 0) @ Ry(math.pi / 2)

def reach_side(man, Mw, side, p):
    pc = (np.linalg.inv(Mw) @ np.array([p[0], p[1], p[2], 1.0]))[:3]
    man.reach(side, pc)

def holding_pole(t):
    return (t_rod0 - 0.1 <= t < t_arr + 0.3) or (t_p0 - 0.1 <= t < t_ret1 + 0.1)

def set_arms(man, Mw, t, s):
    L_t = V(-4.9, 1.95, -0.45); R_t = V(-4.9, 1.95, 0.45)
    face = 0.1; eyes = 0.9; head = 0.0
    if holding_pole(t):
        R_t = HB + V(0.0, -0.05, 0.05); L_t = HB + V(0.5, 0.0, -0.25)
        face = 0.3; eyes = 1.0; head = 0.05 * math.sin(t * 5)
        if t_pop <= t < t_pop + 1.2 or t_hit <= t < t_hit + 1.2:
            face = -0.5; eyes = 1.35
        if t_black <= t:
            face = -0.4; eyes = 1.2
        return dict(L=L_t, R=R_t, face=face, eyes=eyes, head=head)
    if t < t_pdown:
        R_t = PH + V(0.0, -0.12, 0.02); face = -0.4; eyes = 1.1
        if t > T0(0, 2) - 0.1:
            head = 0.35 * math.sin(t * 9); face = -0.45; eyes = 0.4
    elif t < t_rod0:
        R_t = PHL + V(0, 0.1, 0.0); face = -0.2
    elif t < t_p0:
        R_t = PHL + V(0, 0.1, 0.0); face = -0.3; eyes = 1.1
        if t_cat1 < t < t_fling: face = -0.5; eyes = 1.3
        if t_fling <= t < t_cland + 0.6: face = -0.6; eyes = 1.4; L_t = V(-4.9, 2.7, -0.7); R_t = V(-4.9, 2.7, 0.7)
    else:
        # dorduncu sahne sonrasi: telefon elde, powerbank dizde
        R_t = PH + V(0.0, -0.12, 0.02); L_t = PBL + V(0, 0.1, 0.0)
        if t < t_ret1 + 0.5: face = -0.4; eyes = 1.1
        elif t < t_pb1 + 0.1: face = 0.2; eyes = 1.0
        else: face = 0.65; eyes = 0.8; head = 0.1 * math.sin(t * 4)
    return dict(L=L_t, R=R_t, face=face, eyes=eyes, head=head)

def man_draw(e, t):
    s = sc_of(t)
    Mw = Mman()
    MAN.sit(1.3, hip_z=0.0)
    st = set_arms(MAN, Mw, t, s)
    reach_side(MAN, Mw, "L", st["L"]); reach_side(MAN, Mw, "R", st["R"])
    MAN.look(yaw=st["head"], pitch=0.0)
    MAN.push()
    MAN.draw(Mw, expr=st["face"], eyes=st["eyes"])
    return Mw

def world(t):
    s = sc_of(t)
    room(eng, t)
    socket_draw(eng, t)
    blanket(eng, t)
    man_draw(eng, t)
    cs = cat_state(t)
    cat(eng, cs["M"] @ S(0.75, 0.75, 0.75), t, **cs["kw"])
    cable_draw(eng, t, cs)
    pole_draw(eng, t)
    phone_draw(eng, t)
    pb_draw(eng, t)
    if s == 4 and t > t_pb1:
        confetti(eng, t, t_pb1)
    sparks(eng, t, t_pop, SOCKET + V(0, 0, 0.2), seed=3)
    sparks(eng, t, t_hit, AVIZE + V(0.1, 0.0, -0.1), n=22, dur=0.9, seed=7, spd=2.8)
    zap_glow(eng, t)

# ---------------- kamera: zamana bagli surekli yol (Hermite) ----------------
def K(s, c, off, eye, tgt, fov, g=None):
    return (T0(s, c) + off, V(*eye), V(*tgt), float(fov), s if g is None else g)

WP = [
    (0.0, V(-2.4, 3.6, 3.4), V(-5.0, 2.2, 0.3), 54.0, 0),
    K(0, 0, 0.9, (-2.8, 3.7, 3.2), (-4.9, 2.2, 0.4), 52),
    K(0, 1, 0.0, (2.0, 3.6, 3.4), (4.4, 0.6, -3.0), 56, 0.5),
    K(0, 1, 1.5, (2.6, 3.4, 3.0), (4.8, 0.6, -3.4), 50, 0.5),
    K(0, 2, 0.0, (-2.4, 3.4, 3.4), (-4.4, 2.3, 0.2), 52, 0.7),
    K(0, 2, 1.0, (-3.2, 3.2, 2.6), (-5.0, 2.3, 0.3), 48, 0.7),
    K(1, 0, 0.0, (-3.0, 3.0, 1.5), (1.5, 0.8, -1.0), 62),
    K(1, 0, 1.2, (-2.4, 2.8, 1.2), (1.5, 0.6, -1.1), 62),
    K(1, 1, 0.0, (2.4, 3.8, 3.5), (2.6, 0.6, -2.0), 56, 1.5),
    K(1, 1, 1.2, (3.0, 3.6, 3.2), (4.4, 0.6, -3.2), 52, 1.5),
    K(1, 2, 0.2, (2.0, 3.8, 3.0), (4.8, 0.6, -3.6), 50, 1.5),
    K(1, 2, 1.0, (-1.4, 4.2, 3.6), (-3.0, 1.2, 0.4), 60, 1.7),
    K(1, 2, 1.5, (-1.8, 4.2, 3.6), (-3.2, 1.2, 0.4), 60, 1.7),
    K(2, 0, 0.0, (-1.2, 4.4, 3.7), (-2.2, 0.9, 0.3), 62),
    K(2, 0, 1.2, (-0.6, 4.2, 3.5), (-1.2, 0.6, 0.1), 58),
    K(2, 1, 0.0, (-0.8, 3.2, 2.6), (-0.8, 0.7, -0.1), 50),
    K(2, 1, 1.2, (-1.4, 3.6, 3.2), (-1.4, 0.9, 0.1), 54),
    K(2, 2, 0.0, (-2.0, 4.4, 3.6), (-3.0, 1.3, 0.0), 60),
    K(2, 2, 1.2, (-3.0, 4.4, 3.4), (-4.2, 1.8, 0.0), 56),
    K(3, 0, 0.0, (-2.8, 3.8, 3.5), (-3.6, 2.3, 0.3), 58),
    K(3, 0, 1.4, (-1.8, 4.6, 3.8), (1.0, 2.4, -1.4), 62),
    K(3, 1, 0.0, (2.4, 4.4, 3.6), (3.8, 2.8, -2.0), 54, 3.5),
    K(3, 1, 1.2, (3.0, 4.0, 3.0), (4.1, 3.3, -2.1), 48, 3.5),
    K(3, 2, 0.0, (2.8, 3.6, 2.4), (4.1, 3.3, -2.1), 44, 3.5),
    K(3, 2, 0.9, (-2.6, 3.6, 3.3), (-4.6, 2.3, 0.2), 56, 3.7),
    K(3, 2, 1.3, (-2.8, 3.6, 3.3), (-4.8, 2.3, 0.2), 56, 3.7),
    K(4, 0, 0.0, (-3.0, 3.4, 3.0), (-5.4, 2.0, -0.6), 54),
    K(4, 0, 1.0, (-3.4, 3.2, 1.8), (-5.8, 1.8, -1.8), 50),
    K(4, 1, 0.2, (-3.0, 3.4, 2.4), (-4.8, 2.1, 0.2), 48),
    K(4, 2, 0.0, (-2.6, 3.8, 3.4), (-4.8, 2.0, 0.2), 56),
    (TOTAL - 0.1, V(-2.2, 4.1, 3.6), V(-4.9, 2.0, 0.0), 62.0, 4),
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
    bx = x + off[0]; by = max(480, y + off[1] + 8 * math.sin(t * 9))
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

TITLES = ["SORUN: ŞARJ %1", "ÇÖZÜM 1: OLTA", "ÇÖZÜM 2: KEDİ", "ÇÖZÜM 3: UZUN SOPA", "SONUÇ"]
SUBS = ["şarj aleti mutfakta", "ama kablo kısa", "ama kablo yetmedi", "ama sopa avizeye çarptı", "powerbank"]
CHIPS = ["TELEFON: %1", "FİŞ: DUVARDAN ÇIKTI", "KEDİ: GERİ FIRLADI", "EV: KARANLIK", "ŞARJ: %100"]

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
        center(d, 1292, "YARIN 06:00 · BÖLÜM 19", fnt(50), (56, 189, 248), stroke=3)
    return img

GREEN = (74, 222, 128)
def overlays(d, t, e):
    s = sc_of(t)
    cs = cat_state(t)
    if s == 0:
        readout(d, e, PH + V(0, 0.2, 0), "TELEFON: %1", RED, t, T0(0, 0) + 0.25, off=(60, -210), size=40)
        if T0(0, 1) - 0.1 < t < T0(0, 2) + 0.2:
            tag(d, e, SOCKET, "PRİZ", t, T0(0, 1) + 0.15, off=(-80, 240), col=(255, 190, 70), size=50)
            bang(d, e, SOCKET + V(0, 1.1, 0), t, T0(0, 1) + 0.6, off=(110, 0))
    elif s == 1:
        if t_rod1 - 0.1 < t < t_pop:
            tag(d, e, pole_tip(t), "TELESKOPİK OLTA", t, t_rod1 - 0.05, off=(-30, -200), size=40)
        if t_taut - 0.3 < t < t_pop + 0.2:
            readout(d, e, ppos(sB_of(t)), "KABLO: 5,5 METRE", (255, 200, 90), t, t_taut - 0.2, off=(40, 230), size=34)
        if t > t_pop:
            bang(d, e, SOCKET + V(0, 1.0, 0), t, t_pop, off=(110, 0))
            readout(d, e, SOCKET + V(0, 0.4, 0), "FİŞ: ÇIKTI", RED, t, t_pop + 0.1, off=(-40, 250), size=40)
    elif s == 2:
        if t_cat0 < t < t_fling:
            tag(d, e, cs["p"] + V(0, 0.7, 0), "KEDİ", t, t_cat0 + 0.3, off=(-30, -230), size=48)
        if t_cat1 + 0.9 < t < t_fling + 0.3:
            bang(d, e, cs["p"] + V(0, 1.5, 0), t, t_cat1 + 0.9, off=(110, 0))
        if t > t_fling:
            readout(d, e, cs["p"] + V(0, 0.6, 0), "KEDİ: GERİ FIRLADI", RED, t, t_fling + 0.1, off=(-40, -230), size=36)
    elif s == 3:
        if t_p0 < t < t_hit:
            tag(d, e, pole_tip(t), "SOPA: 9 METRE", t, t_p0 + 0.3, off=(-70, 230), size=42)
        if t > t_hit:
            bang(d, e, AVIZE + V(0, 1.0, 0), t, t_hit, off=(110, 0))
            readout(d, e, AVIZE, "AVİZE: PATLADI", RED, t, t_hit + 0.1, off=(-30, 250), size=38)
    else:
        if t_pb0 - 0.4 < t < t_pb1:
            tag(d, e, pb_state(t)[0] + V(0, 0.2, 0), "POWERBANK", t, T0(4, 0) + 0.15, off=(80, 230), col=(80, 240, 160), size=44)
        if t > t_pb1 + 0.2:
            readout(d, e, PH + V(0, 0.4, 0), "ŞARJ: %100", GREEN, t, t_pb1 + 0.2, off=(60, -230), size=42)

def dim(t):
    """Avize patlayinca ev kararir; powerbank'in isigi kalir."""
    if t < t_black: return 0.0
    if t < t_black + 0.25: return 0.72 * ease(seg(t, t_black, t_black + 0.25))
    if t < t_pb1: return 0.72
    return lerp(0.72, 0.3, ease(seg(t, t_pb1, t_pb1 + 0.7)))

def flash(t):
    if t_hit <= t < t_hit + 0.25:
        return 0.6 * (1 - (t - t_hit) / 0.25)
    return 0.0

def glow_add(im, e, pts):
    """Karanlikta telefon ve powerbank isigi: (dunya_noktasi, yaricap_px, renk, guc) listesi."""
    arr = np.asarray(im).astype(np.float32)
    h, w = arr.shape[:2]
    for p, r, col, g in pts:
        x, y = e.project(p); x *= w / RW; y *= h / RH
        x0, x1 = int(max(0, x - r)), int(min(w, x + r)); y0, y1 = int(max(0, y - r)), int(min(h, y + r))
        if x1 <= x0 or y1 <= y0: continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        a = np.clip(1 - np.hypot(xx - x, yy - y) / r, 0, 1) ** 2 * g
        arr[y0:y1, x0:x1] += a[..., None] * np.array(col, np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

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
        gp = [(phone_glow_pt(t) + V(0, 0, 0.1), 230, (255, 70, 70) if t < t_pb1 + 0.15 else (70, 255, 140), 0.55 * dm / 0.72)]
        pbp = pb_state(t)[0]
        gp.append((pbp + V(0, 0.1, 0), 200, (70, 255, 140), 0.5 * dm / 0.72))
        im = glow_add(im, eng, gp)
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


def sfx_zap(dur=0.6):
    n = int(dur * SR); t = np.arange(n) / SR
    rng = np.random.default_rng(9); x = rng.standard_normal(n)
    return (x * np.exp(-t * 7) * (0.6 + 0.4 * np.sin(2 * np.pi * 60 * t)) * 0.7).astype(np.float32)
def sfx_thud(dur=0.8):
    n = int(dur * SR); t = np.arange(n) / SR
    return (np.sin(2 * np.pi * (70 - 30 * t) * t) * np.exp(-t * 5) * 0.9).astype(np.float32)
def sfx_pop(dur=0.25):
    n = int(dur * SR); t = np.arange(n) / SR
    return (np.sin(2 * np.pi * np.cumsum(900 * np.exp(-t * 25) + 120) / SR) * np.exp(-t * 18) * 0.7).astype(np.float32)

put(fx, sfx_ding(330), T0(0, 0) + 0.4, 0.5)
put(fx, sfx_ding(260), T0(0, 1) + 0.1, 0.4)
put(fx, sfx_boing(), T0(0, 2) + 0.2, 0.5)
put(fx, sfx_whoosh(0.8), t_rod0, 0.6)
put(fx, sfx_twang(), t_taut, 0.6)
put(fx, sfx_pop(), t_pop, 0.9)
put(fx, sfx_zap(0.4), t_pop, 0.5)
put(fx, sfx_whoosh(1.0), t_pop + 0.2, 0.5)
put(fx, sfx_meow(0.7), t_cat0 + 0.1, 0.9)
put(fx, sfx_twang(), t_cat1 + 1.0, 0.7)
put(fx, sfx_meow(0.5), t_fling + 0.1, 0.9)
put(fx, sfx_boing(0.6), t_cland, 0.8)
put(fx, sfx_whoosh(0.9), t_p0, 0.6)
put(fx, sfx_zap(0.7), t_hit, 0.9)
put(fx, sfx_thud(), t_black, 0.9)
put(fx, sfx_whoosh(0.7), t_ret, 0.5)
put(fx, sfx_tada(), T0(4, 0) + 0.1, 0.7)
put(fx, sfx_whoosh(0.7), t_pb0, 0.5)
put(fx, sfx_ding(990), t_pb1, 0.7)
put(fx, sfx_ding(1320), t_pb1 + 0.15, 0.5)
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

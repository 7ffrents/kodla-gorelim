"""Bolum 21 (3B, komedi, zincirleme): "Canin dondurma cekti, dondurma mutfakta: kalkmadan nasil yersin?"
Zincir: dondurmaya balon bagla (tavana cikar) -> ipinden cek (yatagin ustune suzulur ama tavan lambasina carpip balonlar patlar) -> dondurma yuzune duser -> kedi yalar -> sonuc: yatagin yanina mini buzdolabi.
Oyun gibi gercek 3B: iki odali ev, her cekimde surekli hareket eden kamera. Karakter man3d.Man (CC0, calisma zamaninda indirilir).
Kullanim: python balon_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Kisim: Bolum 20 uretici dosyasindan (yemek_icat.py) turetilmistir."""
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
TMP = Path("/tmp/balon"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 21
RW, RH = (540, 960) if PREV else (1080, 1920)

SCRIPT = [
    ["Canın *dondurma* çekti.", "Dondurma ise *mutfakta.*", "Kalkmak? *Asla.*"],
    ["O zaman dondurmaya _balon_ bağlarsın.", "Ama balonlar *çok güçlü,*", "dondurma *tavana* çıkar."],
    ["O zaman _ipinden_ çekersin.", "Dondurma yatağa süzülür,", "ama *lambaya* çarpar, balonlar *patlar.*"],
    ["Dondurma *yüzüne* düşer.", "Ama kedi _kokuyu_ alır,", "seni *yalamaya* başlar."],
    ["Tebrikler! _Mini buzdolabını_ icat ettin.", "Yatağın yanına koysan yeterdi.", "Sen olsan ne icat ederdin? Yorumlara yaz."],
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

GAPS = {}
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
def lerp_v(a, b, k): return np.asarray(a, float) * (1 - k) + np.asarray(b, float) * k

eng = Engine(RW, RH)
ZEYE = [0.0]
CEIL = 5.7
DZ = 1.15
MX = -5.3
MAN_H = 2.0
HEAD = V(MX, 2.55, 0.0)
MOUTH = V(-4.98, 2.52, 0.02)
CATB = V(-3.5, 1.82, -0.9)        # kedi baslangic (yatakta)
CATL = V(-4.1, 1.95, 0.05)        # kedi yuzunu yalarken
THR_X = 0.0
IC0 = V(6.15, 2.83, 0.6)          # dondurma tezgahta (taban)
IC_UP = V(5.6, 3.5, 0.6)          # tavana cikmis
IC_HIT = V(-3.1, 3.5, 0.0)        # lambaya carpma
LAMP = V(-3.5, 4.75, 0.0)
FACE = V(-4.9, 2.4, 0.05)
HSTR = V(-4.55, 3.05, 0.35)
MOUTH = V(-4.98, 2.52, 0.02)
FR = V(-3.9, 1.58, 1.1)          # mini buzdolabi
ICS = 0.55
CL_OFF = V(0, 1.45, 0)            # balon kumesi (dondurma tabanina gore)

t_bal = T0(1, 0) + 0.35
ts1 = T0(1, 1) + 0.1
t_up = ts1 + 1.4
t_hit = T0(2, 2) + 0.3
t_pull = t_hit - 2.1
t_face = t_hit + 0.75
t_cat0 = T0(3, 1) + 0.7
t_land = t_cat0 + 0.9
t_eat1 = t_land + 1.9
t_fr = T0(4, 0) + 0.4
t_fo = T0(4, 0) + 1.5
t_b0 = T0(4, 1) + 0.2
t_b1 = t_b0 + 0.9
t_ds = scene_start[4]
print("bal %.1f ts1 %.1f up %.1f pull %.1f hit %.1f face %.1f cat %.1f land %.1f eat1 %.1f fr %.1f b0 %.1f S2 %.1f S3 %.1f S4 %.1f" % (t_bal, ts1, t_up, t_pull, t_hit, t_face, t_cat0, t_land, t_eat1, t_fr, t_b0, scene_start[2], scene_start[3], scene_start[4]))
assert t_up < scene_start[2] + 0.3, (t_up, scene_start[2])
assert t_pull > scene_start[2] + 0.4, (t_pull, scene_start[2])
assert t_face < scene_start[3] + 1.0, (t_face, scene_start[3])
assert t_eat1 < scene_start[4] + 0.5, (t_eat1, scene_start[4])


def room(e, t):
    """Iki odali ev: yatak odasi (x<0) + mutfak (x>0). Yatak ayri cizilir (suda yuzer)."""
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
    # ara duvar (acik kemerli kapi)
    zc = (4.0 + DZ) / 2
    for sg in (-1, 1):
        bx(e, (-0.09, 2.9, sg * zc), (0.18, 5.8, 4.0 - DZ), "#8fa8d4", mat=2, cast=False)
        bx(e, (0.09, 2.9, sg * zc), (0.18, 5.8, 4.0 - DZ), "#f2cb7a", mat=2, cast=False)
        rb(e, (0.0, 2.9, sg * (DZ + 0.02)), (0.42, 5.8, 0.2), "#f7f2ea", cast=False)
    # esik (damacanayi takan cubuk)
    rb(e, (THR_X, 0.07, 0.0), (0.22, 0.14, 2.3), "#7a5a3a", spec=0.3)
    # tavan
    bx(e, (0, 5.8, 0), (14.4, 0.2, 8.4), "#f7f3ec", cast=False)
    # supurgelik
    for (c, s) in [((-3.5, 0.18, -3.95), (7.0, 0.36, 0.1)), ((3.5, 0.18, -3.95), (7.0, 0.36, 0.1)),
                   ((-6.95, 0.18, 0), (0.1, 0.36, 8.0)), ((6.95, 0.18, 0), (0.1, 0.36, 8.0))]:
        bx(e, c, s, "#fbf8f2", cast=False)
    # ---- yatak odasi ----
    cy(e, (-3.2, 0.03, 0.0), (6.4, 0.06, 5.2), "#c8554f", mat=3, spec=0.0, cast=False)
    cy(e, (-3.2, 0.07, 0.0), (5.8, 0.02, 4.6), "#e98f62", mat=3, spec=0.0, cast=False)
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
    # duvar saati
    cy(e, (-0.28, 4.7, -2.4), (1.1, 0.08, 1.1), "#ffffff", spec=0.4); e.draw("cyl", T(-0.28, 4.7, -2.4) @ Rz(math.pi / 2) @ S(1.1, 0.08, 1.1), "#ffffff", spec=0.4)
    rb(e, (-0.34, 4.7, -2.4), (0.04, 0.08, 0.46), "#222222", cast=False); rb(e, (-0.34, 4.85, -2.4), (0.04, 0.3, 0.08), "#222222", cast=False)
    # tavan lambasi (yatak odasi)
    cy(e, (-3.5, 5.62, 0), (0.12, 0.2, 0.12), "#d9d2c4")
    # ---- mutfak ----
    rb(e, (6.45, 1.3, 0), (1.0, 2.6, 5.4), "#7a5c45", spec=0.15)
    bx(e, (6.45, 2.65, 0), (1.15, 0.12, 5.6), "#efe9de", spec=0.4)
    # evye + musluk (hortum buraya takilir)
    rb(e, (6.45, 2.72, 1.0), (0.8, 0.03, 0.9), "#8d99a6", spec=0.6, cast=False)
    cy(e, (6.5, 3.05, 1.0), (0.2, 0.8, 0.2), "#c0c7d1", spec=0.7)
    rb(e, (6.2, 3.4, 1.0), (0.75, 0.16, 0.16), "#c0c7d1", spec=0.7)
    sp(e, (6.5, 3.55, 1.0), (0.3, 0.18, 0.18), "#e63946", spec=0.5)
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
    # masa + sandalyeler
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
    # on tezgah + bitki
    rb(e, (1.4, 1.3, 3.4), (1.6, 2.6, 1.0), "#7a5c45", spec=0.15); bx(e, (1.4, 2.65, 3.4), (1.7, 0.12, 1.15), "#efe9de", spec=0.4)
    cy(e, (1.4, 3.0, 3.4), (0.7, 0.6, 0.7), "#c1664a")
    for k in range(5):
        a = k * 1.256
        sp(e, (1.4 + 0.25 * math.cos(a), 3.6 + 0.1 * (k % 2), 3.4 + 0.25 * math.sin(a)), (0.45, 0.7, 0.4), "#3fa65b" if k % 2 else "#2f8f4a")
    # arka duvarda raf + takvim
    rb(e, (5.6, 3.6, -3.9), (1.3, 1.7, 0.06), "#ffffff", cast=False)
    rb(e, (5.6, 4.1, -3.86), (1.2, 0.5, 0.04), "#ef476f", cast=False)
    rb(e, (0.6, 4.4, -3.9), (1.1, 0.8, 0.08), "#fff7e6", cast=False); sp(e, (0.6, 4.4, -3.84), (0.55, 0.45, 0.05), "#118ab2", cast=False)
    # mutfak tavan lambasi
    cy(e, (5.0, 5.6, -1.0), (0.5, 0.2, 0.5), "#d9d2c4"); sp(e, (5.0, 5.4, -1.0), (0.8, 0.4, 0.8), "#fff2c6", emissive=0.85, cast=False)

# ---------------- bed (sabit), rampa, pizza ----------------
def bed(e, t):
    def br(c, s, col, **kw): e.draw("rbox", T(*c) @ S(*s), col, **kw)
    br((-4.45, 0.55, 0), (4.5, 0.9, 3.1), "#6b4a34", spec=0.25)
    br((-4.4, 1.0, 0), (4.2, 0.45, 2.85), "#cfc8bd", spec=0.05)
    br((-6.85, 1.45, 0), (0.25, 2.1, 3.3), "#5a3d2a", spec=0.3)
    br((-2.25, 1.25, 0), (0.22, 1.1, 3.2), "#5a3d2a", spec=0.3)
    br((-6.25, 1.38, 0), (0.9, 0.3, 1.7), "#f6efe4", spec=0.05)
    br((-3.55, 1.525, 0), (2.1, 0.55, 3.0), "#c4573f", spec=0.05)
    for k in range(5):
        br((-3.55 - 1.1 + 0.55 * k, 1.25 + 0.56, 0), (0.18, 0.02, 3.02), "#e9b48a", cast=False)

def ice(e, base, sc=ICS, rot=0.0, tilt=0.0, cone=True, scoops=True):
    M = T(*base) @ Ry(rot) @ Rz(tilt) @ S(sc, sc, sc)
    if cone:
        for (w, y) in [(0.12, 0.1), (0.24, 0.3), (0.36, 0.5)]:
            e.draw("cyl", M @ T(0, y, 0) @ S(w, 0.21, w), "#d9a45b", spec=0.15, cast=False)
        e.draw("rbox", M @ T(0, 0.45, 0) @ S(0.4, 0.04, 0.4), "#b9813f", cast=False)
    if scoops:
        e.draw("sphere", M @ T(0, 0.8, 0) @ S(0.62, 0.52, 0.62), "#ff9ecb", spec=0.3)
        e.draw("sphere", M @ T(0, 1.2, 0) @ S(0.5, 0.44, 0.5), "#8fe3c9", spec=0.3)
        e.draw("sphere", M @ T(0, 1.5, 0) @ S(0.16, 0.16, 0.16), "#e63946", spec=0.6, cast=False)

def ic_pos(t):
    """dondurma tabani: tezgah -> tavan -> ip ile yatak ustu -> duser. None: yuzde."""
    if t < ts1: return IC0
    if t < t_up:
        k = ease(seg(t, ts1, t_up)); return lerp_v(IC0, IC_UP, k) + V(0, 0.0, 0.0)
    if t < t_pull: return IC_UP + V(0, 0.05 * math.sin(t * 3.0), 0)
    if t < t_hit:
        k = ease(seg(t, t_pull, t_hit)); return lerp_v(IC_UP, IC_HIT, k) + V(0, 0.07 * math.sin(t * 4.0), 0)
    if t < t_face:
        k = seg(t, t_hit, t_face)
        return V(lerp(IC_HIT[0], FACE[0] + 0.05, k), lerp(IC_HIT[1], FACE[1] - 0.4, k * k), lerp(IC_HIT[2], FACE[2], k))
    return None

def cluster(t):
    return ic_pos(t) + CL_OFF if t < t_hit else None

def strand(e, a, b, r=0.022, col="#f4f1ea"):
    line(e, a, b, r, col)

def balloons_draw(e, t):
    if t < t_bal or t >= t_hit: return
    p = ic_pos(t)
    k = pop(t, t_bal, 0.45)
    c = p + CL_OFF
    sway = 0.04 * math.sin(t * 2.4)
    offs = [(-0.32, 0.0, 0.12, "#ff4d6d"), (0.32, 0.06, -0.1, "#ffd166"), (0.0, 0.3, 0.0, "#4cc9f0"), (-0.08, 0.0, -0.34, "#8ac926"), (0.14, -0.04, 0.34, "#b388eb")]
    top = p + V(0, 0.8, 0)
    for (ox, oy, oz, col) in offs:
        bp = c + V(ox * k + sway, oy * k, oz * k)
        e.draw("sphere", T(*bp) @ S(0.78 * k, 0.92 * k, 0.78 * k), col, spec=0.7)
        strand(e, top, bp - V(0, 0.4 * k, 0), r=0.012, col="#dddddd")
    # elde tutulan ip
    if t_pull - 0.4 <= t < t_hit:
        kk = ease(seg(t, t_pull - 0.4, t_pull))
        strand(e, HSTR, lerp_v(HSTR, top, kk), r=0.03, col="#fff1b8")

def pendant(e, t):
    cy(e, (LAMP[0], 5.3, LAMP[2]), (0.07, 0.9, 0.07), "#3a3a44")
    e.draw("sphere", T(*LAMP) @ S(0.95, 0.62, 0.95), "#ffe9a8", emissive=0.85, spec=0.3, cast=False)

def face_blob(e, t):
    if t < t_face: return
    k = 1.0 - seg(t, t_land + 0.35, t_eat1)
    if k <= 0.02: return
    sq = 1.0 + 0.25 * math.sin(math.pi * seg(t, t_face, t_face + 0.3)) * (1 if t < t_face + 0.3 else 0)
    p = FACE + V(0.12, 0.0, 0.0)
    e.draw("sphere", T(*p) @ S(0.42 * k * sq, 0.36 * k, 0.42 * k), "#ff9ecb", spec=0.4, cast=False)
    e.draw("sphere", T(p[0] + 0.05, p[1] + 0.25 * k, p[2] + 0.08) @ S(0.28 * k, 0.24 * k, 0.28 * k), "#8fe3c9", spec=0.4, cast=False)
    # kopan kulah yatagin ustunde
    kk = ease(seg(t, t_face, t_face + 0.5))
    ice(e, lerp_v(FACE + V(0.2, -0.3, 0.1), V(-4.35, 1.3, 0.75), kk), sc=0.45, rot=1.2, tilt=1.2 * kk, cone=True, scoops=False)

def cat_pos(t):
    if t < t_cat0: return CATB, "sit"
    if t < t_land:
        k = seg(t, t_cat0, t_land); return ballistic(CATB, CATL, ease(k), 1.1), "fly"
    return CATL, "eat"

def cat_draw(e, t):
    cp, mode = cat_pos(t)
    if mode == "sit":
        kw = dict(sit=1.0, eyes=1.1, tongue=0.0, walk=0.0)
        if t > t_face: kw["eyes"] = 1.5
        M = T(*cp) @ Ry(3.0) @ S(0.75, 0.75, 0.75)
    elif mode == "fly":
        kw = dict(fly=1.0, eyes=1.5, paw=1.0, walk=1.0)
        M = T(*cp) @ Ry(3.0) @ Rz(0.35) @ S(0.75, 0.75, 0.75)
    else:
        lick = 1.0 if t < t_eat1 + 0.8 else 0.0
        kw = dict(sit=1.0, eyes=0.55 if t > t_eat1 else 1.2, tongue=lick * (0.5 + 0.5 * math.sin(t * 14)))
        M = T(*cp) @ Ry(3.0) @ S(0.75, 0.75, 0.75)
    cat(e, M, t, **kw)

def fridge_draw(e, t):
    if t < t_fr: return
    k = pop(t, t_fr, 0.45)
    F = T(*FR) @ Ry(math.pi / 2) @ S(0.78, 0.78, 0.78)
    e.draw("rbox", F @ S(0.82 * k, 0.9 * k, 0.76 * k), "#e6eef4", spec=0.5)
    ko = ease(seg(t, t_fo, t_fo + 0.5))
    if ko > 0.01:
        e.draw("rbox", F @ T(0, 0, 0.3) @ S(0.62, 0.7, 0.04), "#bfe9ff", emissive=0.9, cast=False)
        e.draw("rbox", F @ T(-0.05, 0.2, 0.28) @ S(0.5, 0.04, 0.3), "#f4fbff", cast=False)
    M = F @ T(0.4, 0, 0.38) @ Ry(-1.9 * ko) @ T(-0.4, 0, 0)
    e.draw("rbox", M @ S(0.8 * k, 0.88 * k, 0.05), "#d7e4ee", spec=0.5)
    e.draw("rbox", M @ T(0.3, 0.1, 0.05) @ S(0.05, 0.4, 0.05), "#8d99a6", spec=0.7, cast=False)
    e.draw("sphere", F @ T(-0.1, 0.52, 0.05) @ S(0.14 * k, 0.14 * k, 0.1 * k), "#ef476f", cast=False)

def ice2_pos(t):
    if t < t_fo + 0.4 or t >= t_b1: return None
    if t < t_b0:
        k = ease(seg(t, t_fo + 0.4, t_b0)); return FR + V(0.55, 0.3 + 0.4 * k, 0.0)
    k = ease(seg(t, t_b0, t_b1)); return lerp_v(FR + V(0.55, 0.7, 0.0), MOUTH + V(0.0, -0.45, 0.0), k)

def sparks(e, t, t0, pos, n=16, dur=0.7, seed=3, spd=2.2):
    if not (t0 <= t < t0 + dur): return
    rng = np.random.default_rng(seed); k = t - t0
    for i in range(n):
        d = rng.standard_normal(3); d = d / np.linalg.norm(d); d[1] = abs(d[1]) * 0.9 + 0.2
        p = np.asarray(pos, float) + d * spd * (0.4 + rng.random()) * k - V(0, 3.2 * k * k, 0)
        sz = 0.11 * (1 - k / dur)
        e.draw("box", T(*p) @ Rx(i + t * 9) @ Rz(i * 2 + t * 7) @ S(sz, sz, sz), "#ffd24a", emissive=1.0, cast=False)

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
Mw_man = T(MX, 0, 0) @ Ry(math.pi / 2)

def reach_side(man, Mw, side, p):
    pc = (np.linalg.inv(Mw) @ np.array([p[0], p[1], p[2], 1.0]))[:3]
    man.reach(side, pc)

def set_arms(t):
    LAP_L = V(-4.9, 1.95, -0.45); LAP_R = V(-4.9, 1.95, 0.45)
    UP_L = V(-4.9, 2.9, -0.7); UP_R = V(-4.9, 2.9, 0.7)
    L_t, R_t = LAP_L, LAP_R
    face = 0.1; eyes = 0.9; head = 0.0
    if t < scene_start[1]:
        face = -0.45; eyes = 1.0
        R_t = V(-4.75, 2.0, 0.15)
        head = 0.2 * math.sin(t * 5) if t > T0(0, 2) - 0.2 else 0.0
    elif t < ts1:
        face = 0.3; eyes = 1.0; R_t = V(-4.3, 2.6, 0.55)
    elif t < t_up:
        face = -0.2; eyes = 1.3; L_t, R_t = UP_L, UP_R
    elif t < t_pull:
        face = 0.0; eyes = 1.1; R_t = V(-4.6, 2.9, 0.3)
    elif t < t_hit:
        face = 0.2; eyes = 1.3; L_t = HSTR + V(0, -0.05, -0.1); R_t = HSTR
        head = 0.1 * math.sin(t * 6)
    elif t < t_face:
        face = -0.6; eyes = 1.5; L_t, R_t = UP_L, UP_R
    elif t < t_eat1:
        face = -0.7; eyes = 1.4; head = 0.25 * math.sin(t * 8)
        L_t = V(-4.9, 2.7, -0.4); R_t = V(-4.9, 2.7, 0.4)
    else:
        face = 0.0; eyes = 1.0
        if t >= t_fo:
            R_t = lerp_v(LAP_R, V(-4.3, 1.95, 0.7), ease(seg(t, t_fo, t_fo + 0.5)))
            face = 0.45
        if t >= t_b0:
            p2 = ice2_pos(t)
            R_t = (p2 + V(0.05, 0.3, 0.0)) if p2 is not None else MOUTH + V(0.05, -0.05, 0.0)
            face = 0.7; eyes = 0.8
        if t >= t_b1: face = 0.8; eyes = 0.7
    return dict(L=L_t, R=R_t, face=face, eyes=eyes, head=head)

def man_draw(e, t):
    MAN.sit(1.3, hip_z=0.0)
    st = set_arms(t)
    for side in ("L", "R"):
        reach_side(MAN, Mw_man, side, st[side])
    MAN.look(yaw=st["head"], pitch=0.0)
    MAN.push()
    MAN.draw(Mw_man, expr=st["face"], eyes=st["eyes"])

def world(t):
    room(eng, t)
    bed(eng, t)
    pendant(eng, t)
    man_draw(eng, t)
    cat_draw(eng, t)
    fridge_draw(eng, t)
    p = ic_pos(t)
    if p is not None: ice(eng, p, rot=t * 0.8 if t < t_hit else t * 6)
    p2 = ice2_pos(t)
    if p2 is not None: ice(eng, p2, sc=0.4, rot=0.5)
    face_blob(eng, t)
    if t > T0(4, 0) + 0.2: confetti(eng, t, T0(4, 0) + 0.2)
    c = ic_pos(t_hit - 0.01) + CL_OFF
    sparks(eng, t, t_hit, c, n=26, dur=0.9, seed=7, spd=2.8)
    sparks(eng, t, t_face, FACE + V(0.2, 0.0, 0.0), n=16, dur=0.7, seed=5, spd=2.0)
    balloons_draw(eng, t)

# ---------------- kamera: sahneler arasi sert kesim, her cekim icinde surekli hareket ----------------
def path_at(pts, t):
    if t <= pts[0][0]: return np.asarray(pts[0][1], float)
    if t >= pts[-1][0]: return np.asarray(pts[-1][1], float)
    i = 0
    while i < len(pts) - 2 and t > pts[i + 1][0]: i += 1
    a, b = pts[i], pts[i + 1]; h = b[0] - a[0]; u = (t - a[0]) / h
    pa = pts[i - 1] if i > 0 else a; pb = pts[i + 2] if i + 2 < len(pts) else b
    m0 = (np.asarray(b[1], float) - np.asarray(pa[1], float)) / max(1e-3, b[0] - pa[0])
    m1 = (np.asarray(pb[1], float) - np.asarray(a[1], float)) / max(1e-3, pb[0] - a[0])
    u2, u3 = u * u, u * u * u
    return ((2 * u3 - 3 * u2 + 1) * np.asarray(a[1], float) + (u3 - 2 * u2 + u) * h * m0 +
            (-2 * u3 + 3 * u2) * np.asarray(b[1], float) + (u3 - u2) * h * m1)

def wp_shot(wps):
    def fn(t):
        e_ = path_at([(w[0], V(*w[1])) for w in wps], t)
        g_ = path_at([(w[0], V(*w[2])) for w in wps], t)
        f_ = float(path_at([(w[0], np.array([w[3]])) for w in wps], t)[0])
        return e_, g_, f_
    return fn

def follow_shot(t0, t1):
    def fn(t):
        tt = max(t0, t - 0.1)
        p = ic_pos(min(tt, t_hit - 0.01)) + CL_OFF * 0.7
        k = seg(t, t0, t1)
        eye = p + V(1.9 + 0.6 * k, -0.3 + 0.3 * k, 3.8 - 0.2 * k)
        tgt = p + V(-1.3, -0.5, 0.0)
        return eye, tgt, 58.0 + 4 * k
    return fn

S1_, S2_, S3_, S4_ = scene_start[1], scene_start[2], scene_start[3], scene_start[4]
SHOTS = [
    (0.0, wp_shot([(0.0, (-2.4, 3.6, 3.4), (-5.0, 2.2, 0.3), 54), (T0(0, 1), (-2.9, 3.7, 3.2), (-4.9, 2.2, 0.4), 50)])),
    (T0(0, 1) - 0.05, wp_shot([(T0(0, 1), (3.4, 3.9, 3.7), (6.0, 2.8, 0.6), 54), (T0(0, 2), (2.6, 3.8, 3.3), (5.9, 2.8, 0.6), 48)])),
    (T0(0, 2) - 0.05, wp_shot([(T0(0, 2), (-2.2, 3.9, 3.7), (-4.4, 2.3, 0.2), 52), (S1_, (-3.0, 3.6, 3.2), (-5.0, 2.3, 0.3), 48)])),
    (S1_, wp_shot([(S1_, (2.0, 3.6, 4.0), (6.0, 2.9, 0.6), 58), (ts1, (3.0, 3.9, 3.9), (6.0, 3.2, 0.6), 56)])),
    (ts1 - 0.1, wp_shot([(ts1 - 0.1, (3.0, 3.6, 4.2), (5.9, 3.2, 0.6), 58), (t_up, (3.4, 4.5, 4.2), (5.6, 4.0, 0.6), 60), (S2_ + 0.3, (2.8, 4.7, 4.3), (5.4, 4.2, 0.6), 58)])),
    (S2_ + 0.3, wp_shot([(S2_ + 0.3, (-6.5, 3.3, 2.3), (-1.0, 3.7, 0.4), 62), (t_pull, (-6.4, 3.4, 2.0), (-1.0, 3.9, 0.3), 62), (t_hit + 0.2, (-6.3, 3.7, 1.6), (-2.6, 4.3, 0.1), 58)])),
    (t_hit + 0.2, wp_shot([(t_hit + 0.2, (-1.0, 4.2, 3.6), (-4.0, 3.4, 0.2), 58), (S3_ + 0.3, (-1.3, 3.8, 3.2), (-4.7, 2.6, 0.1), 52)])),
    (S3_ + 0.3, wp_shot([(S3_ + 0.3, (-1.9, 3.3, 3.2), (-4.4, 2.4, 0.1), 52), (t_land, (-1.5, 3.6, 3.0), (-4.5, 2.3, 0.1), 48), (S4_, (-1.3, 3.3, 2.8), (-4.5, 2.2, 0.1), 46)])),
    (S4_, wp_shot([(S4_, (-1.0, 4.2, 3.9), (-4.3, 2.0, 0.7), 54), (t_b0, (-1.4, 4.0, 3.5), (-4.3, 2.1, 0.7), 50)])),
    (t_b0, wp_shot([(t_b0, (-1.4, 4.1, 3.7), (-4.6, 2.2, 0.5), 56), (TOTAL - 0.1, (-1.0, 4.3, 4.0), (-4.6, 2.1, 0.4), 62)])),
]
CAMO = None
if "--cam" in sys.argv:
    i = sys.argv.index("--cam"); v = [float(x) for x in sys.argv[i + 1:i + 8]]
    CAMO = (V(*v[0:3]), V(*v[3:6]), v[6])

def cam_at(t):
    if CAMO is not None: return CAMO
    fn = SHOTS[0][1]
    for t0_, f_ in SHOTS:
        if t >= t0_: fn = f_
    eye, tgt, fov = fn(t)
    eye = eye + V(0.07 * math.sin(t * 0.9), 0.05 * math.sin(t * 1.3), 0.06 * math.cos(t * 0.7))
    eye = V(min(6.6, max(-6.6, eye[0])), min(5.3, max(0.45, eye[1])), min(7.0, max(-3.0, eye[2])))
    return eye, tgt, fov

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

TITLES = ["SORUN: DONDURMA", "ÇÖZÜM 1: BALON", "ÇÖZÜM 2: İP", "SORUN: YÜZÜN", "SONUÇ"]
SUBS = ["dondurma mutfakta", "ama balonlar çok güçlü", "ama lamba balonları patlattı", "ama kedi yalamaya başladı", "mini buzdolabı"]
CHIPS = ["DONDURMA: MUTFAKTA", "DONDURMA: TAVANDA", "DONDURMA: YOLDA", "DONDURMA: YÜZÜNDE", "DONDURMA: SENDE"]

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
    chip = CHIPS[si]
    if si == 1 and t < t_up: chip = "DONDURMA: YÜKSELİYOR"
    if si == 2 and t >= t_hit: chip = "DONDURMA: DÜŞTÜ"
    if si == 3 and t >= t_land + 0.6: chip = "DONDURMA: KEDİDE"
    center(d, 298, chip, fnt(50), col, x0=250, x1=830, stroke=2)
    overlays(d, t, e)
    caption(d, t)
    if t > TOTAL - 3.4:
        center(d, 1292, "YARIN 06:00 · BÖLÜM 22", fnt(50), (56, 189, 248), stroke=3)
    return img

GREEN = (74, 222, 128)
def overlays(d, t, e):
    s = sc_of(t)
    if s == 0:
        readout(d, e, HEAD + V(0, 0.5, 0), "CANIN: DONDURMA", RED, t, T0(0, 0) + 0.25, off=(60, -210), size=40)
        if T0(0, 1) - 0.1 < t < T0(0, 2) - 0.15:
            tag(d, e, IC0 + V(0, 0.5, 0), "DONDURMA", t, T0(0, 1) + 0.15, off=(-100, -230), col=(255, 190, 70), size=50)
            bang(d, e, IC0 + V(0, 1.5, 0), t, T0(0, 1) + 0.6, off=(110, 0))
    elif s == 1:
        if t_bal < t < t_up:
            tag(d, e, ic_pos(t) + CL_OFF, "BALON", t, t_bal + 0.1, off=(-60, 240), size=46)
        if ts1 < t < S2_ + 0.5:
            p = ic_pos(t)
            readout(d, e, p + V(0, 1.0, 0), f"YÜKSEKLİK: {p[1] + 1.0:.1f} M", RED, t, ts1 + 0.1, off=(40, 220), size=38)
        if t >= t_up:
            bang(d, e, IC_UP + CL_OFF + V(0, 0.4, 0), t, t_up, off=(110, 0))
    elif s == 2:
        if t_pull - 0.3 < t < t_hit:
            tag(d, e, HSTR, "İP", t, t_pull - 0.2, off=(-50, -200), size=46)
        if t_pull < t < t_hit:
            readout(d, e, ic_pos(t) + CL_OFF + V(0, 0.5, 0), "TAVAN LAMBASI: ÖNDE", RED, t, t_pull + 0.2, off=(0, 210), size=34)
        if t >= t_hit:
            bang(d, e, LAMP + V(0, 0.8, 0), t, t_hit, off=(110, 0))
            readout(d, e, LAMP + V(0, 0.3, 0), "BALONLAR: PATLADI", RED, t, t_hit + 0.1, off=(0, 230), size=38)
    elif s == 3:
        if t >= t_face and t < t_cat0:
            bang(d, e, FACE + V(0, 0.9, 0), t, t_face, off=(110, 0))
        cp, mode = cat_pos(t)
        if t_cat0 - 0.2 < t < t_land + 0.6:
            tag(d, e, cp + V(0, 0.9, 0), "KEDİ", t, t_cat0 - 0.1, off=(-90, -220), size=46)
        if t >= t_land + 0.3:
            pct = int(100 * max(0.0, 1.0 - seg(t, t_land + 0.35, t_eat1)))
            readout(d, e, FACE + V(0.2, 1.0, 0), f"DONDURMA: %{pct}", RED, t, t_land + 0.3, off=(-30, -200), size=42)
    else:
        if T0(4, 0) < t < t_b0:
            tag(d, e, FR + V(0, 0.5, 0), "MİNİ BUZDOLABI", t, T0(4, 0) + 0.3, off=(40, -240), col=(80, 240, 160), size=46)
        if t > t_b1:
            readout(d, e, HEAD + V(0, 0.8, 0), "YAM YAM", GREEN, t, t_b1, off=(60, -230), size=42)

def render(t):
    eye, tgt, fov = cam_at(t)
    if "--dbg" in sys.argv: print('cam', round(t, 2), np.round(eye, 2), np.round(tgt, 2), round(fov, 1))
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
def sfx_gush(dur=2.5):
    n = int(dur * SR); t = np.arange(n) / SR
    rng = np.random.default_rng(12); x = rng.standard_normal(n)
    lp = np.convolve(x, np.ones(9) / 9, mode="same")
    return (lp * 1.1 * np.minimum(1, t * 6) * np.minimum(1, (dur - t) * 3)).astype(np.float32) * 0.6
def sfx_gulp(dur=0.35):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 260 - 140 * t / dur
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / dur) * 0.5).astype(np.float32)
def sfx_bump(dur=0.5):
    n = int(dur * SR); t = np.arange(n) / SR
    return (np.sin(2 * np.pi * (140 - 80 * t) * t) * np.exp(-t * 9) * 1.0 + np.random.default_rng(2).standard_normal(n) * np.exp(-t * 40) * 0.4).astype(np.float32)
def sfx_growl(dur=1.2):
    n = int(dur * SR); t = np.arange(n) / SR
    f = 70 + 25 * np.sin(2 * np.pi * 5 * t)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * (0.6 + 0.4 * np.sin(2 * np.pi * 9 * t)) * np.sin(np.pi * t / dur) * 0.9).astype(np.float32)
def sfx_crunch(dur=0.5):
    n = int(dur * SR); t = np.arange(n) / SR
    rng = np.random.default_rng(4); x = rng.standard_normal(n)
    return (x * (np.sin(2 * np.pi * 16 * t) > 0.3) * np.exp(-t * 6) * 0.45).astype(np.float32)
put(fx, sfx_gulp(0.45), T0(0, 0) + 0.3, 0.8)
put(fx, sfx_ding(260), T0(0, 1) + 0.1, 0.4)
put(fx, sfx_boing(), T0(0, 2) + 0.2, 0.5)
put(fx, sfx_pop(), t_bal, 0.8)
put(fx, sfx_whoosh(1.6), ts1, 0.6)
put(fx, sfx_ding(1200), t_up, 0.5)
put(fx, sfx_twang(), t_pull - 0.3, 0.6)
put(fx, sfx_whoosh(2.0), t_pull, 0.5)
for k in range(5): put(fx, sfx_pop(), t_hit + 0.05 * k, 0.9)
put(fx, sfx_slap(0.3), t_face, 0.9)
put(fx, sfx_thud(), t_face, 0.5)
put(fx, sfx_meow(0.5), t_cat0, 0.8)
put(fx, sfx_whoosh(0.6), t_cat0, 0.5)
put(fx, sfx_thud(), t_land, 0.6)
for k in range(5): put(fx, sfx_gulp(0.3), t_land + 0.4 + 0.3 * k, 0.5)
put(fx, sfx_tada(), T0(4, 0) + 0.1, 0.7)
put(fx, sfx_pop(), t_fr, 0.8)
put(fx, sfx_ding(990), t_fo + 0.3, 0.7)
put(fx, sfx_whoosh(0.7), t_b0, 0.5)
for k in range(3): put(fx, sfx_crunch(0.4), t_b1 + 0.1 + 0.35 * k, 0.8)
put(fx, sfx_ding(1320), t_b1 + 1.3, 0.5)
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
PATCH = None; PRNG = []
if "--patch" in sys.argv:
    i = sys.argv.index("--patch"); PATCH = sys.argv[i + 1]
    PRNG = [tuple(float(x) for x in r.split("-")) for r in sys.argv[i + 2].split(",")]
    dec = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", PATCH, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
for k in range(NFR):
    if PATCH:
        raw = dec.stdout.read(W * H * 3)
        if not any(a_ <= k / FPS < b_ for a_, b_ in PRNG) and len(raw) == W * H * 3:
            p.stdin.write(raw); continue
    fr = render(k / FPS)
    p.stdin.write(np.asarray(fr).tobytes())
    if k % 60 == 0:
        print("kare", k, "/", NFR, flush=True)
p.stdin.close(); p.wait()
print("video:", vid, round(vid.stat().st_size / 1e6, 1), "MB")

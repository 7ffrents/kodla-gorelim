"""Bolum 41 (3B, komedi, zincirleme): Portakal suyu hastanenin oteki ucunda: kalkmadan nasil alirsin? (drone)
Kullanim: python hastane_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Kisim: kantin_icat.py dosyasindan python ile turetilmistir (mk_hastane)."""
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
Path("/tmp/hastane").mkdir(exist_ok=True)
TMP = Path("/tmp/hastane_tts"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 41
RW, RH = (540, 960) if PREV else (1080, 1920)


SCRIPT = [
    ["Portakal suları *sepette,*", "hemşire masası koridorun *öbür ucunda.*", "Kalkmak? *Asla.*"],
    ["O zaman _arabaya_ ip bağlarsın.", "Çekince araba *gelir,*", "ama *devrilir!*"],
    ["O zaman _drone_ gönderirsin.", "Suları sana *taşıyacak,*", "ama pervane rüzgârı *hepsini savuruyor!*"],
    ["Portakal suları *hemşire masasına,*", "tek tek *yağıyor,*", "ve masa *portakal suyu oldu!*"],
    ["Tebrikler! _Uçan portakal suyu servisini_ icat ettin.", "Ama hemşire: *ziyaret saati bitti!*", "Sen olsan ne icat ederdin? Yorumlara yaz."],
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
THR_X = 0.0
MX = -5.3
MAN_H = 2.0
HEAD = V(MX, 2.55, 0.0)
MOUTH = V(-4.98, 2.52, 0.02)
CATB = V(-6.3, 1.7, 1.2)        # kedi baslangic (yatakta)
CLK0 = V(-5.65, 1.58, -2.6)       # alarm saati komodinde
CLK_FLOOR = V(-4.5, 0.07, -2.5)   # saat yere duser
CATL = V(-5.95, 1.5, -2.45)       # kedi komodine konar
LAMP_P = V(-6.35, 1.52, -2.5)     # lamba devrilme noktasi
LHIT = V(-6.15, 2.55, -2.4)       # yastik lambaya carpar
PL_REST = V(-5.0, 1.38, -1.0)     # yastik yatakta kalir
TVC = V(-4.6, 3.6, -3.78)
HSTR = V(-4.55, 3.05, 0.35)
BL0 = V(-4.3, 1.95, 0.85)         # yastik yatakta

t_close = T0(1, 2) - 0.15           # yastik lambaya carpar
t_bl0 = t_close - 0.9
t_cat0 = T0(2, 2) + 0.05
t_land = t_cat0 + 0.85
t_fall = max(t_land + 0.1, T0(3, 0) + 1.0)
t_floor = t_fall + 0.6
t_wrap = T0(4, 0) + 0.5
t_dark0 = t_close + 0.15
print("S1 %.1f bl0 %.1f close %.1f S2 %.1f cat %.1f land %.1f S3 %.1f fall %.1f floor %.1f S4 %.1f wrap %.1f" % (scene_start[1], t_bl0, t_close, scene_start[2], t_cat0, t_land, scene_start[3], t_fall, t_floor, scene_start[4], t_wrap))
pass
pass
pass


def room(e, t):
    """Iki odali ev: yatak odasi (x<0) + salon (x>0). Yatak ayri cizilir (suda yuzer)."""
    # zemin
    bx(e, (-3.55, -0.1, 0), (7.1, 0.2, 8.2), "#b98a5e", mat=1, spec=0.25, cast=False)
    bx(e, (3.55, -0.12, 0), (7.1, 0.2, 8.2), "#a47e58", mat=1, spec=0.25, cast=False)
    for j in range(8):
        bx(e, (3.55, 0.0, -3.5 + j), (7.0, 0.02, 0.04), "#8d6a47", cast=False)
    # duvarlar
    bx(e, (-3.6, 2.9, -4.15), (7.3, 5.8, 0.3), "#9db6e0", mat=2, cast=False)
    bx(e, (3.6, 2.9, -4.15), (7.3, 5.8, 0.3), "#bfe0c3", mat=2, cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (-3.6, 2.9, 4.15), (7.3, 5.8, 0.3), "#9db6e0", mat=2, cast=False)
        bx(e, (3.6, 2.9, 4.15), (7.3, 5.8, 0.3), "#bfe0c3", mat=2, cast=False)
    bx(e, (-7.15, 2.9, 0), (0.3, 5.8, 8.6), "#8fa8d4", mat=2, cast=False)
    bx(e, (7.15, 2.9, 0), (0.3, 5.8, 8.6), "#a9d3b0", mat=2, cast=False)
    # ara duvar (acik kemerli kapi)
    zc = (4.0 + DZ) / 2
    for sg in (-1, 1):
        bx(e, (-0.09, 2.9, sg * zc), (0.18, 5.8, 4.0 - DZ), "#8fa8d4", mat=2, cast=False)
        bx(e, (0.09, 2.9, sg * zc), (0.18, 5.8, 4.0 - DZ), "#a9d3b0", mat=2, cast=False)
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
    # TV + TV dolabi (ekran dinamik cizilir)
    rb(e, (-4.6, 1.3, -3.55), (3.5, 2.6, 0.9), "#6b4a34", spec=0.25)
    for sg in (-1, 1):
        rb(e, (-4.6 + sg * 0.85, 1.3, -3.08), (1.55, 2.2, 0.04), "#7d5a3f", cast=False)
        sp(e, (-4.6 + sg * 0.12, 1.3, -3.04), (0.1, 0.1, 0.08), "#e9d9a8", spec=0.7)
    rb(e, (-4.6, 2.9, -3.8), (0.5, 0.5, 0.3), "#1b1d26")
    rb(e, (-4.6, 3.6, -3.88), (3.3, 1.95, 0.2), "#14161d", spec=0.5)
    # sol duvar: posterler + raf
    for k, (zz, col, col2) in enumerate([(-2.4, "#ffd166", "#ef476f"), (-0.1, "#06d6a0", "#118ab2")]):
        rb(e, (-6.93, 3.9, zz), (0.08, 1.7, 1.3), "#fff7e6", cast=False)
        sp(e, (-6.88, 3.95, zz), (0.05, 0.85, 0.85), col, cast=False)
        rb(e, (-6.86, 3.45, zz), (0.04, 0.3, 1.0), col2, cast=False)
    rb(e, (-1.9, 3.0, -3.75), (2.4, 0.1, 0.5), "#8c6a47", cast=False)
    for k in range(0):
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
    # ---- salon ----
    rug_draw(e, t)
    # kanepe (adam oturur, yuzu -z'ye bakar)
    rb(e, (4.3, 0.55, -0.75), (3.7, 1.1, 1.5), "#d1495b", spec=0.15)
    rb(e, (4.3, 1.18, -0.75), (3.3, 0.2, 1.3), "#e5677a", spec=0.15)
    rb(e, (4.3, 1.45, 0.15), (3.7, 1.1, 0.4), "#d1495b", spec=0.15)
    for sx in (-1, 1):
        rb(e, (4.3 + sx * 1.95, 0.8, -0.6), (0.4, 1.6, 1.8), "#b83a4b", spec=0.15)
    rb(e, (5.6, 1.7, 0.1), (0.8, 0.7, 0.2), "#ffd166", spec=0.1); rb(e, (3.0, 1.7, 0.1), (0.8, 0.7, 0.2), "#118ab2", spec=0.1)
    # dolap (buzdolabi yerine ahsap bufe)
    rb(e, (1.4, 2.9, -3.3), (1.9, 5.8, 1.4), "#7b4a2d", spec=0.25)
    # yuksek sehpa (adamin onunde) + cerez kasesi
    TX, TZ = 4.3, -2.2
    cy(e, (TX, 2.15, TZ), (2.2, 0.12, 2.2), "#8c5a3a", spec=0.3)
    cy(e, (TX, 1.05, TZ), (0.3, 2.1, 0.3), "#5a3d2a")
    cy(e, (TX, 2.26, TZ), (0.9, 0.1, 0.9), "#ffffff", spec=0.5)
    cy(e, (TX + 0.55, 2.4, TZ - 0.3), (0.36, 0.34, 0.36), "#ffffff", spec=0.4)
    rb(e, (TX - 0.5, 2.28, TZ + 0.25), (0.55, 0.08, 0.2), "#222831", spec=0.4)
    # ayaklı lamba + bitki
    cy(e, (6.5, 2.2, -3.3), (0.08, 4.4, 0.08), "#333333"); cy(e, (6.5, 4.6, -3.3), (0.9, 0.7, 0.9), "#fff2c6", emissive=0.7, spec=0.2, cast=False)
    cy(e, (6.5, 0.05, -3.3), (0.7, 0.1, 0.7), "#333333")
    cy(e, (1.2, 0.6, 2.6), (0.9, 1.2, 0.9), "#c1664a")
    for k in range(6):
        a_ = k * 1.05
        sp(e, (1.2 + 0.35 * math.cos(a_), 1.9 + 0.15 * (k % 2), 2.6 + 0.35 * math.sin(a_)), (0.7, 1.1, 0.6), "#3fa65b" if k % 2 else "#2f8f4a")
    # sag duvar: tablo
    rb(e, (6.93, 3.9, 0.8), (0.08, 1.7, 2.2), "#fff7e6", cast=False)
    sp(e, (6.88, 4.0, 0.8), (0.05, 1.0, 1.7), "#e76f51", cast=False)
    rb(e, (6.86, 3.35, 0.8), (0.04, 0.3, 1.7), "#264653", cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (3.6, 3.5, 3.96), (3.0, 2.7, 0.1), "#ffffff")
        bx(e, (3.6, 3.5, 3.9), (2.6, 2.3, 0.03), "#bfe3ff", emissive=0.95, cast=False)
        bx(e, (3.6, 3.5, 3.88), (0.07, 2.3, 0.04), "#ffffff"); bx(e, (3.6, 3.5, 3.88), (2.6, 0.07, 0.04), "#ffffff")
        for sg in (-1, 1):
            rb(e, (3.6 + sg * 1.75, 3.5, 3.6), (0.6, 3.4, 0.3), "#e76f51", spec=0.1, cast=False)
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


# ---------------- lamba, saat, yastik ----------------
def lamp_ang(t):
    return 0.95 * ease(seg(t, t_close, t_close + 0.55))

def lamp_draw(e, t):
    ang = lamp_ang(t)
    M = T(*LAMP_P) @ Rx(-ang) @ T(-LAMP_P[0], -LAMP_P[1], -LAMP_P[2])
    on = t < t_close + 0.05 or t >= t_wrap
    if t >= t_close and t < t_close + 0.8:
        M = M @ T(0, 0, 0)
    e.draw("cyl", M @ T(-6.35, 1.58, -2.5) @ S(0.5, 0.16, 0.5), "#c9c1b2", spec=0.5)
    e.draw("cyl", M @ T(-6.35, 1.95, -2.5) @ S(0.1, 0.7, 0.1), "#c9c1b2", spec=0.5)
    e.draw("cyl", M @ T(-6.35, 2.55, -2.5) @ S(0.95, 0.75, 0.95), "#ffd98a" if on else "#8a7a55", emissive=0.9 if on else 0.0, cast=False)

def alarm_vol(t):
    if t < t_dark0: return 25
    if t < t_wrap: return 3
    return 100 - int(75 * (1 - ease(seg(t, t_wrap, t_wrap + 0.8))))

def clk_pose(t):
    if t < t_fall: return CLK0, 0.0, 0.0, "top"
    k = seg(t, t_fall, t_floor)
    if k < 1.0:
        p = ballistic(CLK0, CLK_FLOOR, k, 0.5)
        return p, k * 6.2832, k * 3.0, "air"
    return CLK_FLOOR, math.pi * 2, 0.0, "floor"

def glasses_parts(e, M, k=1.0):
    for sg in (-1, 1):
        e.draw("cyl", M @ T(0, 0, sg * 0.27 * k) @ S(0.44 * k, 0.05 * k, 0.44 * k), "#16171f", spec=0.4)
        e.draw("cyl", M @ T(0, 0.012 * k, sg * 0.27 * k) @ S(0.34 * k, 0.06 * k, 0.34 * k), "#aee4ff", spec=0.8, emissive=0.35, cast=False)
        e.draw("rbox", M @ T(-0.3 * k, 0, sg * 0.5 * k) @ S(0.6 * k, 0.04 * k, 0.04 * k), "#16171f", cast=False)
    e.draw("rbox", M @ T(0.0, 0.0, 0.0) @ S(0.05 * k, 0.04 * k, 0.16 * k), "#16171f", cast=False)

def clock_draw(e, t):
    p, rx, rz, mode = clk_pose(t)
    if t >= t_wrap: return
    M = T(p[0], p[1], p[2]) @ Rx(rx) @ Rz(rz)
    glasses_parts(e, M, 1.0)

def tv_draw(e, t):
    pass

def bl_pos(t):
    if t < t_bl0: return BL0
    if t < t_close: return ballistic(BL0, LHIT, ease(seg(t, t_bl0, t_close)), 0.9)
    return ballistic(LHIT, PL_REST, ease(seg(t, t_close, t_close + 0.7)), 0.4)

def blanket_draw(e, t):
    col = "#f4f1ff"
    if t < t_bl0:
        e.draw("rbox", T(*BL0) @ Ry(0.4) @ S(1.2, 0.3, 0.8), col, spec=0.05); return
    if t < t_close + 0.7:
        e.draw("rbox", T(*bl_pos(t)) @ Rx(t * 9) @ Rz(t * 7) @ S(1.2, 0.3, 0.8), col, spec=0.05); return
    e.draw("rbox", T(*PL_REST) @ Ry(0.5) @ S(1.2, 0.3, 0.8), col, spec=0.05)

CAL = V(-5.15, 2.4, 0.0)
def blanket_on(e, t):
    if t < t_wrap: return
    k = max(0.03, pop(t, t_wrap, 0.45)) * 0.62
    for sg in (-1, 1):
        zc = sg * 0.2 * k
        e.draw("cyl", T(CAL[0], CAL[1], zc) @ Rz(math.pi / 2) @ S(0.3 * k, 0.05 * k, 0.3 * k) @ T(0, 0, 0), "#16171f", spec=0.4, cast=False)
        e.draw("cyl", T(CAL[0] + 0.02, CAL[1], zc) @ Rz(math.pi / 2) @ S(0.22 * k, 0.05 * k, 0.22 * k), "#aee4ff", spec=0.8, emissive=0.5, cast=False)
    e.draw("rbox", T(CAL[0], CAL[1], 0) @ S(0.04 * k, 0.04 * k, 0.12 * k), "#16171f", cast=False)

def curtains(e, t): pass
def window_draw(e, t): pass
def wind(e, t): pass

def cat_pos(t):
    if t < t_cat0: return CATB, "sit"
    if t < t_land:
        k = seg(t, t_cat0, t_land); return ballistic(CATB, CATL, ease(k), 1.5), "fly"
    return CATL, "sit2"

def cat_M(t):
    cp, mode = cat_pos(t)
    if mode == "sit":
        kw = dict(sit=1.0, eyes=1.1, tongue=0.0, walk=0.0)
        M = T(*cp) @ Ry(3.0) @ S(0.5, 0.5, 0.5)
    elif mode == "fly":
        kw = dict(fly=1.0, eyes=1.5, paw=1.0, walk=1.0)
        M = T(*cp) @ Ry(3.0) @ Rz(0.35) @ S(0.5, 0.5, 0.5)
    else:
        kw = dict(sit=1.0, eyes=1.4, tongue=0.0)
        M = T(*cp) @ Ry(0.2) @ S(0.5, 0.5, 0.5)
    return M, kw

def cat_draw(e, t):
    M, kw = cat_M(t)
    cat(e, M, t, **kw)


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

ORIG_SPARKS = sparks
# ---------------- karakter ----------------
MAN = Man(eng, "man", height=MAN_H)
Mw_man = T(MX, 0, 0) @ Ry(math.pi / 2)

def reach_side(man, Mw, side, p):
    pc = (np.linalg.inv(Mw) @ np.array([p[0], p[1], p[2], 1.0]))[:3]
    man.reach(side, pc)

def set_arms(t):
    LAP_L = V(-4.9, 1.95, -0.45); LAP_R = V(-4.9, 1.95, 0.45)
    UP_L = V(-4.9, 2.9, -0.7); UP_R = V(-4.9, 2.9, 0.7)
    EARS_L = V(-4.85, 2.3, -0.3); EARS_R = V(-4.85, 2.3, 0.3)
    L_t, R_t = LAP_L, LAP_R
    face = 0.1; eyes = 0.9; head = 0.0
    if t < scene_start[1]:
        face = -0.5; eyes = 1.0; L_t, R_t = EARS_L, EARS_R
        head = 0.10 * math.sin(t * 3)
    elif t < t_bl0 - 0.5:
        face = -0.5; eyes = 1.2; L_t, R_t = UP_L, UP_R
    elif t < t_bl0:
        face = 0.3; eyes = 1.0; L_t = BL0 + V(0, 0.2, -0.4); R_t = BL0 + V(0, 0.2, 0.4)
    elif t < t_close:
        face = 0.4; eyes = 1.2; L_t, R_t = UP_L, UP_R
    elif t < scene_start[2] + 0.4:
        face = 0.7; eyes = 1.4
    elif t < t_land:
        face = 0.2; eyes = 1.3; R_t = V(-5.0, 2.4, -1.1); L_t = LAP_L
    elif t < t_wrap:
        face = -0.7; eyes = 1.5; head = 0.25 * math.sin(t * 14)
        L_t, R_t = EARS_L, EARS_R
    else:
        face = 0.8; eyes = 0.7
    return dict(L=L_t, R=R_t, face=face, eyes=eyes, head=head)

def man_draw(e, t):
    MAN.sit(1.27, hip_z=0.0)
    st = set_arms(t)
    for side in ("L", "R"):
        reach_side(MAN, Mw_man, side, st[side])
    MAN.look(yaw=st["head"], pitch=0.0)
    MAN.push()
    MAN.draw(Mw_man, expr=st["face"], eyes=st["eyes"])

def world(t):
    room(eng, t)
    bed(eng, t)
    curtains(eng, t)
    lamp_draw(eng, t)
    clock_draw(eng, t)
    man_draw(eng, t)
    cat_draw(eng, t)
    blanket_draw(eng, t)
    blanket_on(eng, t)
    if t > T0(4, 0) + 0.2: confetti(eng, t, T0(4, 0) + 0.2)
    sparks(eng, t, t_close, LHIT + V(0, 0, 0.2), n=22, dur=0.8, seed=7, spd=2.6)
    sparks(eng, t, t_fall, CLK0 + V(0, 0.2, 0.2), n=10, dur=0.5, seed=5, spd=1.6)
    wind(eng, t)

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
    (0.0, wp_shot([(0.0, (-1.6, 4.4, 3.8), (-5.0, 2.6, -0.3), 54), (T0(0, 1), (-2.4, 4.3, 3.4), (-5.0, 2.7, -0.9), 50)])),
    (T0(0, 1) - 0.05, wp_shot([(T0(0, 1), (-2.6, 3.7, 0.9), (-6.0, 1.9, -2.5), 56), (T0(0, 2), (-3.2, 3.5, 0.2), (-6.0, 1.8, -2.5), 50)])),
    (T0(0, 2) - 0.05, wp_shot([(T0(0, 2), (-2.4, 3.9, 3.9), (-5.0, 2.4, 0.1), 52), (S1_, (-3.0, 3.6, 3.6), (-5.1, 2.4, 0.2), 48)])),
    (S1_, wp_shot([(S1_, (-1.5, 4.4, 3.6), (-4.6, 2.7, 0.4), 54), (t_bl0, (-1.6, 4.5, 3.2), (-4.6, 3.0, 0.0), 52)])),
    (t_bl0 + 0.05, wp_shot([(t_bl0 + 0.05, (-2.6, 4.0, 1.4), (-5.6, 2.4, -1.8), 58), (t_close + 0.3, (-3.4, 3.7, 0.5), (-6.1, 2.2, -2.4), 54)])),
    (t_close + 0.3, wp_shot([(t_close + 0.3, (-3.4, 3.6, 0.6), (-6.1, 2.0, -2.4), 54), (S2_, (-2.8, 3.8, 0.9), (-5.6, 1.9, -2.2), 52)])),
    (S2_, wp_shot([(S2_, (-1.6, 4.3, 3.4), (-5.4, 2.0, 0.6), 56), (t_cat0, (-1.9, 4.2, 3.0), (-5.5, 2.0, 0.4), 54)])),
    (t_cat0, wp_shot([(t_cat0, (-3.2, 3.9, 2.0), (-6.0, 1.8, -0.8), 58), (t_land + 0.1, (-3.3, 3.5, -0.2), (-5.9, 1.8, -2.4), 56), (S3_, (-3.4, 3.3, -0.5), (-5.8, 1.7, -2.4), 54)])),
    (S3_, wp_shot([(S3_, (-3.4, 3.3, -0.6), (-5.6, 1.6, -2.5), 54), (t_fall, (-2.8, 3.0, -1.0), (-5.6, 1.6, -2.5), 54)])),
    (t_fall, wp_shot([(t_fall, (-1.0, 2.4, -2.1), (-5.0, 0.9, -2.5), 58), (T0(3, 2) - 0.1, (-1.6, 2.0, -2.3), (-4.8, 0.5, -2.5), 54)])),
    (T0(3, 2) - 0.1, wp_shot([(T0(3, 2) - 0.1, (-2.2, 3.9, 3.0), (-4.9, 2.0, 0.0), 54), (S4_, (-2.2, 4.0, 2.6), (-5.0, 2.4, -0.2), 52)])),
    (S4_, wp_shot([(S4_, (-1.0, 4.2, 3.9), (-4.3, 2.0, 0.7), 54), (t_wrap, (-1.4, 4.0, 3.5), (-4.5, 2.2, 0.2), 50)])),
    (t_wrap, wp_shot([(t_wrap, (-1.4, 4.1, 3.7), (-4.5, 2.5, 0.4), 56), (TOTAL - 0.1, (-1.0, 4.3, 4.0), (-4.5, 2.4, 0.4), 62)])),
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
    s = max(0.06, min(1.0, k))
    d.rounded_rectangle((bx - pw / 2 * s, by - ph / 2 * s, bx + pw / 2 * s, by + ph / 2 * s), max(1, min(22, int(ph / 2 * s) - 1)), fill=(10, 40, 48), outline=col, width=5)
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

TITLES = ["SORUN: SU UZAKTA", "ÇÖZÜM 1: İP", "ÇÖZÜM 2: DRONE", "SORUN: MASA SU OLDU", "SONUÇ"]
SUBS = ["sular arabada, masa uzakta", "çekince araba devriliyor", "pervane rüzgârı suları savuruyor", "hemşire masası su oldu", "hemşire: ziyaret saati bitti!"]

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
    nb = charge(t)
    col = (255, 190, 70) if nb > 0 else (74, 222, 128)
    d.rounded_rectangle((250, 290, 830, 372), 22, fill=(20, 24, 44), outline=col, width=5)
    center(d, 302, f"YERDEKİ SU: {nb}", fnt(44), col, x0=250, x1=830, stroke=2)
    overlays(d, t, e)
    caption(d, t)
    if t > TOTAL - 3.4:
        center(d, 1292, "YARIN 06:00 · BÖLÜM 41", fnt(50), (56, 189, 248), stroke=3)
    return img

GREEN = (74, 222, 128)
def overlays(d, t, e):
    s = sc_of(t)
    cp = clk_pose(t)[0]
    if s == 0:
        if T0(0, 1) - 0.2 < t:
            tag(d, e, CLK0 + V(0, 0.4, 0), "GÖZLÜK", t, T0(0, 1) - 0.1, off=(40, -230), col=(255, 190, 70), size=48)
        if t > T0(0, 2):
            bang(d, e, HEAD + V(0, 0.9, 0), t, T0(0, 2) + 0.3, off=(110, 0))
    elif s == 1:
        if t < t_close:
            tag(d, e, bl_pos(t) + V(0, 0.3, 0), "YASTIK", t, t_bl0 - 0.5, off=(-30, -220), size=44)
        if t >= t_close:
            bang(d, e, LAMP_P + V(0, 1.6, 0.4), t, t_close + 0.1, off=(110, 0))
            readout(d, e, LAMP_P + V(0.3, 0.6, 0.6), "LAMBA DEVRİLDİ", RED, t, t_close + 0.25, off=(0, 190), size=36)
    elif s == 2:
        cpp, mode = cat_pos(t)
        if t > T0(2, 0) + 0.6:
            tag(d, e, cpp + V(0, 0.9, 0), "KEDİ", t, T0(2, 0) + 0.7, off=(-90, -220), size=46)
        if t >= t_land:
            readout(d, e, CATL + V(0, 0.9, 0.2), "KOMODİNE ATLADI", GREEN, t, t_land + 0.1, off=(0, -200), size=36)
    elif s == 3:
        if t_fall <= t < T0(3, 2) - 0.1:
            bang(d, e, cp + V(0, 1.2, 0), t, t_fall, off=(110, 0))
            readout(d, e, cp + V(0, 0.5, 0.3), "GÖZLÜK YERE DÜŞTÜ", RED, t, t_fall + 0.2, off=(0, 170), size=36)
    else:
        if T0(4, 0) < t < T0(4, 2):
            tag(d, e, CAL, "ALNINDA!", t, t_wrap, off=(150, -150), col=(80, 240, 160), size=48)

def darkness(t):
    if t < t_dark0 or t >= t_wrap: return 0.0
    if t < t_dark0 + 0.35: return ease(seg(t, t_dark0, t_dark0 + 0.35))
    return 1.0 - ease(seg(t, t_wrap - 0.01, t_wrap + 0.01))

def dark_fx(im, t, e):
    k = darkness(t)
    if k <= 0.001: return im
    a = np.asarray(im).astype(np.float32)
    tint = np.array([0.42, 0.46, 0.70], np.float32)
    a = a * (1 - k * (1 - tint))
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    cp_, mode = cat_pos(t)
    M, _ = cat_M(t)
    for zz in (0.16, -0.16):
        wp = (M @ np.array([0.95 + 0.0, 0.56 + 0.42 + 0.06 + (0.3 if mode != "fly" else 0.0), zz, 1.0]))[:3]
        x, y = e.project(wp); x *= W / RW; y *= H / RH
        for r, col in ((26, (120, 255, 120)), (15, (230, 255, 150))):
            d.ellipse((x - r, y - r * 1.15, x + r, y + r * 1.15), fill=col)
    return out

def render(t):
    eye, tgt, fov = cam_at(t)
    if "--dbg" in sys.argv: print('cam', round(t, 2), np.round(eye, 2), np.round(tgt, 2), round(fov, 1))
    ZEYE[0] = float(eye[2])
    eng.shadow_begin((0.0, 1.5, 0.0), 11.5)
    world(t)
    eng.begin(eye, tgt, fov, "#1c1424")
    eng.prog["fogd"].value = 60.0
    world(t)
    im = Image.fromarray(post(eng.end()))
    if PREV:
        im = im.resize((W, H), Image.LANCZOS)
    im = dark_fx(im, t, eng)
    return hud(im, t, eng)

# ===== Bolum 30 ozel: salon + telefon + kablo + ip + robot supurge + dolap =====
MX = 4.3
MW = T(4.3, 0, -0.75) @ Ry(math.pi)
Mw_man = MW
HEAD = V(4.3, 2.6, -0.75)
def sparks(*a, **k): pass
def tv_draw(e, t): pass
PH0 = V(2.8, 0.15, -3.45)       # telefon (sarjda)
PH1 = V(2.0, 0.15, -2.05)        # ipin cektigi yer
OUTLET = V(2.8, 0.85, -3.93)
t_rope = T0(1, 0) + 0.6
t_pull0 = T0(1, 1) + 0.25
t_snap = T0(1, 2) + 0.05          # fisten cikar
t_pull1 = t_snap + 1.0
t_v0 = T0(2, 0) + 0.5
t_touch = T0(2, 1) + 0.9
t_hide = T1(2, 2) + 0.2
t_die = T0(3, 2) + 0.1
t_door = T0(4, 1) + 0.2
VST = (0.9, 1.7)
VBEH = (1.95, -0.55)              # telefonun arkasi (supurge buradan iter)
def vac_state(t):
    if t < t_v0: return V(VST[0], 0.26, VST[1]), math.pi, 0.0
    if t < t_touch:
        u = ease(seg(t, t_v0, t_touch)); x = lerp(VST[0], VBEH[0], u); z = lerp(VST[1], VBEH[1], u)
        return V(x, 0.26, z), math.atan2(-(VBEH[1] - VST[1]), VBEH[0] - VST[0]), 1.0
    if t < t_hide:
        u = seg(t, t_touch, t_hide)
        return V(VBEH[0], 0.26, lerp(VBEH[1], -1.95, ease(u))), math.pi / 2 + math.pi, 1.0
    return V(VBEH[0], 0.26, -1.95), math.pi / 2 + math.pi, 3.0
def phone_state(t):
    """konum, yaw, gorunur"""
    if t < t_pull0: return PH0, 0.0, True
    if t < t_snap:
        u = seg(t, t_pull0, t_snap); return lerp_v(PH0, PH0 + V(-0.25, 0, 0.55), ease(u)), 0.2 * u, True
    p0 = PH0 + V(-0.25, 0, 0.55)
    if t < t_pull1:
        u = ease(seg(t, t_snap, t_pull1)); return lerp_v(p0, PH1, u), 0.2 + 0.8 * u, True
    if t < t_touch: return PH1, 1.0, True
    vz = vac_state(t)[0][2]
    pz = min(PH1[2], vz - 0.7) if t < t_hide + 0.4 else -2.9
    pz = max(pz, -2.95)
    if pz < -2.62: return V(PH1[0], 0.15, pz), 1.0, False
    return V(PH1[0], 0.15, pz), 1.0, True
def ringing(t): return t < t_die
def charge(t):
    if t < t_snap: return 14
    if t < t_hide: return int(round(lerp(9, 6, seg(t, t_snap, t_hide))))
    if t < t_die: return int(round(lerp(5, 1, seg(t, t_hide, t_die))))
    return 0
def vac_draw(e, t):
    p, yaw, mode = vac_state(t)
    G = T(*p) @ Ry(yaw)
    e.draw("cyl", G @ S(0.95, 0.24, 0.95), "#3b4252", spec=0.5)
    e.draw("cyl", G @ T(0, 0.125, 0) @ S(0.8, 0.04, 0.8), "#e5e9f0", spec=0.6)
    led = {0.0: "#ffcf33", 1.0: "#2dd4bf", 2.0: "#4ade80", 3.0: "#ff4d4d"}[mode]
    e.draw("cyl", G @ T(0, 0.15, 0) @ S(0.42, 0.03, 0.42), led, emissive=1.0, cast=False)
    e.draw("cyl", G @ T(-0.18, 0.2, 0) @ S(0.2, 0.1, 0.2), "#2b2f3a", spec=0.4)
    e.draw("rbox", G @ T(0.47, 0.0, 0) @ S(0.08, 0.14, 0.6), "#1c1f27", spec=0.2)
cat_draw = vac_draw
def cat_pos(t): return vac_state(t)[0], "sit"
def rug_draw(e, t):
    cx = (RUGX0 + RUGX1) / 2 if False else (1.4 + 7.2) / 2
    for (c, h, w, d_, col) in [("a", 0.04, 5.8, 5.0, "#2a9d8f"), ("b", 0.08, 5.2, 4.4, "#e9c46a"), ("c", 0.10, 4.4, 3.6, "#2a9d8f")]:
        cy(e, (cx, h, -0.6), (w, 0.05 if c == "a" else 0.02, d_), col, mat=3, spec=0.0, cast=False)
def phone_draw(e, t):
    p, yaw, vis = phone_state(t)
    if not vis: return
    sh = (0.03 * math.sin(t * 46)) if ringing(t) else 0.0
    G = T(p[0] + sh, p[1], p[2]) @ Ry(yaw)
    on = ringing(t)
    e.draw("rbox", G @ S(0.62, 0.09, 1.15), "#f5f5f5", spec=0.5)
    pulse = 0.55 + 0.45 * (0.5 + 0.5 * math.sin(t * 14)) if on else 0.0
    e.draw("rbox", G @ T(0, 0.055, 0) @ S(0.54, 0.02, 1.0), "#ff8a00" if on else "#0b0d12", emissive=pulse, cast=False)
    if on:
        for k in range(3):
            ph = ((t * 1.3) + k / 3.0) % 1.0
            r = 0.5 + 1.3 * ph
            e.draw("cyl", T(p[0], p[1] - 0.02, p[2]) @ S(r, 0.012, r), "#ff8a00", emissive=0.8 * (1 - ph), cast=False)
    # kablo: duvar prizinden telefona
    if t < t_snap + 0.05:
        prev = OUTLET
        for i in range(1, 13):
            u = i / 12.0
            q = lerp_v(OUTLET, p + V(0, 0.0, -0.4), u) + V(0, -0.5 * 4 * u * (1 - u) * 0.0 - 0.0, 0)
            q = V(q[0], max(0.05, lerp(OUTLET[1], p[1], u) - 0.25 * math.sin(u * math.pi)), q[2])
            line(e, prev, q, 0.03, "#f2f2f2"); prev = q
    else:
        q0 = OUTLET; prev = q0
        for i in range(1, 9):
            u = i / 8.0
            q = V(OUTLET[0] + 0.1 * u, max(0.05, OUTLET[1] - 0.8 * u * u - 0.15 * math.sin(u * 5)), OUTLET[2] + 0.5 * u)
            line(e, prev, q, 0.03, "#f2f2f2"); prev = q
def wall_ring(e, t):
    """telefon dolabin icindeyken ses halkalari"""
    if t < t_hide or not ringing(t): return
    for k in range(3):
        ph = ((t * 1.3) + k / 3.0) % 1.0
        r = 0.5 + 1.6 * ph
        e.draw("cyl", T(1.95, 0.13, -2.55) @ S(r, 0.012, r * 0.8), "#ff8a00", emissive=0.7 * (1 - ph), cast=False)
def outlet_draw(e, t):
    rb(e, (OUTLET[0], OUTLET[1], -3.97), (0.34, 0.34, 0.05), "#f4f4f4", cast=False)
    rb(e, (OUTLET[0] - 0.06, OUTLET[1], -3.94), (0.05, 0.12, 0.03), "#222222", cast=False)
    rb(e, (OUTLET[0] + 0.06, OUTLET[1], -3.94), (0.05, 0.12, 0.03), "#222222", cast=False)
def hand_pos(t):
    k = ease(seg(t, t_pull0 - 0.3, t_pull1))
    return V(3.95, 2.55, -1.2) + V(-0.15, -0.05, 0.1) * k
def rope_draw(e, t):
    if t < t_rope or t >= t_v0: return
    p0 = hand_pos(t); ph = phone_state(t)[0]; p1 = ph + V(0, 0.05, 0)
    pull = ease(seg(t, t_pull0 - 0.3, t_pull1)); sag = 0.55 * (1 - pull) + 0.08
    k = max(0.03, pop(t, t_rope, 0.3)); prev = p0
    for i in range(1, 17):
        u = i / 16.0
        p = lerp_v(p0, p1, u) + V(0, -sag * 4 * u * (1 - u), 0)
        if u <= k: line(e, prev, p, 0.025, "#e0b25a")
        prev = p
def clock_draw(e, t):
    outlet_draw(e, t); phone_draw(e, t); vac_draw(e, t); wall_ring(e, t)
    if t_snap <= t < t_snap + 0.8:
        _sp(e, t, t_snap, OUTLET + V(0, 0, 0.15), n=22, dur=0.8, seed=7, spd=2.2)
_sp = ORIG_SPARKS
def blanket_draw(e, t): rope_draw(e, t)
def blanket_on(e, t): pass
def lamp_ang(t): return 0.0
def lamp_draw(e, t): pass
def darkness(t): return 0.0
def books_on_floor(t): return 0
def trash_count(t): return 0
def set_arms(t):
    TB_L = V(4.5, 2.45, -1.35); TB_R = V(3.95, 2.45, -1.35)
    L_t, R_t = TB_L, TB_R
    face = 0.1; eyes = 0.9; head = 0.0
    if t < scene_start[1]:
        face = -0.5; eyes = 1.0; head = 0.10 * math.sin(t * 3)
    elif t < scene_start[2]:
        face = 0.3; eyes = 1.2
        if t >= t_rope - 0.2: R_t = hand_pos(t)
    elif t < T0(3, 0):
        face = 0.5; eyes = 1.3
        if t < t_v0: R_t = hand_pos(t)
    elif t < scene_start[4]:
        face = -0.7; eyes = 1.5; head = 0.25 * math.sin(t * 14)
        L_t = V(4.6, 2.9, -0.9); R_t = V(4.0, 2.9, -0.9)
    else:
        face = 0.8; eyes = 0.7
    return dict(L=L_t, R=R_t, face=face, eyes=eyes, head=head)
def overlays(d, t, e):
    s_ = sc_of(t)
    vp = vac_state(t)[0]; pp = phone_state(t)[0]
    if s_ == 0:
        if T0(0, 0) + 0.2 < t < T0(0, 2) + 0.2:
            tag(d, e, pp + V(0, 0.2, 0), "TELEFON", t, T0(0, 0) + 0.3, off=(120, -240), col=(255, 190, 70), size=48)
        if T0(0, 1) + 0.1 < t < T0(0, 2) + 0.6:
            tag(d, e, OUTLET + V(0, 0.0, 0.1), "PRİZ", t, T0(0, 1) + 0.2, off=(-120, -230), size=44)
        if t > T0(0, 2):
            bang(d, e, HEAD + V(0, 0.9, 0), t, T0(0, 2) + 0.3, off=(110, 0))
    elif s_ == 1:
        if t_rope < t < t_pull0 + 0.8:
            tag(d, e, hand_pos(t) + V(0, 0.1, 0), "İP", t, t_rope + 0.1, off=(40, -220), size=46)
        if t >= t_snap:
            bang(d, e, OUTLET + V(0, 0.9, 0.2), t, t_snap + 0.05, off=(110, 0))
            readout(d, e, OUTLET + V(0, 0.3, 0.3), "FİŞTEN ÇIKTI", RED, t, t_snap + 0.2, off=(-30, 190), size=36)
    elif s_ == 2:
        if T0(2, 0) + 0.3 < t < T0(2, 1) + 0.8:
            tag(d, e, vp + V(0, 0.4, 0), "ROBOT SÜPÜRGE", t, T0(2, 0) + 0.4, off=(80, -250), size=44)
        if t_touch + 0.2 < t < t_hide + 0.8:
            readout(d, e, vp + V(0, 0.5, 0), "YANLIŞ YÖN", RED, t, t_touch + 0.3, off=(0, -150), size=36)
    elif s_ == 3:
        tag(d, e, V(1.9, 0.3, -2.7), "DOLABIN ALTI", t, scene_start[3] + 0.3, off=(-60, -230), col=(80, 240, 160), size=44)
        if t >= t_die:
            bang(d, e, V(1.9, 0.9, -2.7), t, t_die, off=(110, 0))
            readout(d, e, V(1.9, 0.4, -2.6), "TELEFON KAPANDI", RED, t, t_die + 0.15, off=(0, -190), size=36)
    else:
        if t > T0(4, 1) + 0.2:
            bang(d, e, HEAD + V(0, 1.0, 0), t, T0(4, 1) + 0.3, off=(110, 0))
            tag(d, e, HEAD + V(0, 0.4, 0), "ANNEN KAPIDA", t, T0(4, 1) + 0.4, off=(-120, -170), col=(255, 190, 70), size=50)
S1_, S2_, S3_, S4_ = scene_start[1], scene_start[2], scene_start[3], scene_start[4]
SHOTS = [
    (0.0, wp_shot([(0.0, (6.4, 4.7, 2.8), (4.3, 2.0, -1.0), 56), (T0(0, 1), (5.9, 4.4, 2.3), (4.0, 1.8, -1.2), 52)])),
    (T0(0, 1) - 0.05, wp_shot([(T0(0, 1), (0.5, 1.7, 0.6), (2.8, 0.3, -3.4), 62), (T0(0, 2), (0.6, 1.5, -0.3), (2.8, 0.3, -3.4), 58)])),
    (T0(0, 2) - 0.05, wp_shot([(T0(0, 2), (6.0, 4.0, 0.9), (4.3, 2.5, -0.9), 52), (S1_, (5.7, 4.1, 0.7), (4.3, 2.5, -0.9), 50)])),
    (S1_, wp_shot([(S1_, (0.5, 2.9, 1.6), (2.2, 0.2, -2.3), 66), (t_snap - 0.1, (0.5, 2.5, 0.8), (2.4, 0.2, -2.7), 62)])),
    (t_snap - 0.1, wp_shot([(t_snap - 0.1, (0.6, 1.9, -0.6), (2.8, 0.6, -3.6), 56), (t_snap + 0.9, (0.6, 2.0, -0.5), (2.3, 0.3, -2.6), 58), (S2_, (0.5, 2.6, 0.8), (2.0, 0.2, -1.8), 62)])),
    (S2_, wp_shot([(S2_, (0.5, 3.4, 2.4), (1.8, 0.2, -1.0), 64), (t_touch, (0.5, 3.0, 1.6), (1.9, 0.2, -1.1), 62)])),
    (t_touch, wp_shot([(t_touch, (0.5, 2.6, 0.1), (1.9, 0.2, -1.6), 58), (t_hide, (0.5, 2.2, -0.6), (1.9, 0.2, -2.3), 54), (S3_, (0.5, 2.2, -0.4), (1.9, 0.2, -2.5), 52)])),
    (S3_, wp_shot([(S3_, (0.5, 2.0, 0.3), (1.9, 0.3, -2.6), 58), (t_die, (0.7, 2.2, 0.6), (1.9, 0.3, -2.6), 54)])),
    (t_die, wp_shot([(t_die, (6.0, 4.1, 1.0), (4.3, 2.5, -0.9), 54), (S4_, (5.9, 4.1, 0.9), (4.3, 2.5, -0.9), 52)])),
    (S4_, wp_shot([(S4_, (5.8, 4.4, 2.6), (4.3, 2.4, -0.9), 54), (T0(4, 1), (5.2, 4.2, 1.5), (4.3, 2.5, -0.9), 52)])),
    (T0(4, 1), wp_shot([(T0(4, 1), (5.2, 4.2, 0.8), (4.3, 2.5, -1.2), 58), (TOTAL - 0.1, (4.8, 4.3, 0.9), (4.3, 2.5, -1.2), 64)])),
]

# ===== Bolum 31 ozel: balkon, camasir sepeti, ip, robot supurge, yagmur =====
t_eat0 = T0(2, 2) + 0.1
t_hide = t_die
VC = V(1.9, 0.26, -0.35)
FO = [(-0.75, 0.05), (0.6, 0.2), (-0.3, -0.55), (0.35, -0.6), (1.0, -0.15)]
CCOL = ["#ef476f", "#118ab2", "#ffffff", "#9b5de5", "#264653"]

def room(e, t):
    # zemin (tahta) + yan duvarlar + ev duvari + korkuluk + cati + sehir
    bx(e, (0, -0.1, 0), (14.4, 0.2, 8.4), "#b08968", mat=1, spec=0.2, cast=False)
    for j in range(16):
        bx(e, (0, 0.01, -3.9 + 0.52 * j), (14.2, 0.02, 0.04), "#8a6a4a", cast=False)
    bx(e, (-7.15, 2.9, 0), (0.3, 5.8, 8.6), "#e8dccb", mat=2, cast=False)
    bx(e, (7.15, 2.9, 0), (0.3, 5.8, 8.6), "#e8dccb", mat=2, cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (0, 2.9, 4.15), (14.6, 5.8, 0.3), "#d9c6a8", mat=2, cast=False)
        bx(e, (3.6, 3.0, 3.95), (2.6, 4.4, 0.08), "#bfe3ff", emissive=0.4, cast=False)
    # korkuluk
    rb(e, (0, 2.25, -4.0), (14.4, 0.14, 0.18), "#2f3e46", spec=0.3)
    rb(e, (0, 0.3, -4.0), (14.4, 0.1, 0.12), "#2f3e46", spec=0.3)
    for k in range(17):
        cy(e, (-7.0 + 0.9 * k, 1.15, -4.0), (0.1, 2.2, 0.1), "#2f3e46", spec=0.3)
    # cati (tente): on kenar alcak, rengarenk seritli
    for k in range(8):
        col = "#e76f51" if k % 2 == 0 else "#fff3e0"
        e.draw("rbox", T(-6.3 + 1.8 * k, 5.0, 0.0) @ Rx(0.105) @ S(1.8, 0.12, 8.8), col, cast=False)
    rb(e, (0, 4.5, -4.35), (14.4, 0.5, 0.1), "#e76f51", cast=False)
    # sehir + bulutlar
    rng = np.random.default_rng(21)
    for k in range(14):
        h = 5 + 12 * rng.random(); x = -14 + 2.6 * k
        bx(e, (x, h / 2 - 1.0, -17 - 3 * rng.random()), (2.2, h, 2.0), ["#5b6b82", "#6c7d94", "#4a5a72"][k % 3], cast=False)
        for r in range(3):
            bx(e, (x, 1.5 + 2.8 * r, -15.9 - 3 * 0.0), (0.7, 0.5, 0.05), "#ffd98a", emissive=0.6, cast=False) if h > 5 + 3 * r + 3 else None
    for k in range(5):
        sp(e, (-12 + 7 * k, 17, -34), (11, 2.6, 4), "#5d6b7e", cast=False)
    # saksilar
    for (px, pz) in ((6.2, -3.3), (0.7, -3.4), (-3.0, -3.3)):
        cy(e, (px, 0.45, pz), (0.9, 0.9, 0.9), "#c1664a")
        for k in range(6):
            a = k * 1.05
            sp(e, (px + 0.35 * math.cos(a), 1.4 + 0.12 * (k % 2), pz + 0.35 * math.sin(a)), (0.6, 1.0, 0.5), "#3fa65b" if k % 2 else "#2f8f4a")
    rug_draw(e, t)
    # koltuk
    rb(e, (4.3, 0.55, -0.75), (3.7, 1.1, 1.5), "#d1495b", spec=0.15)
    rb(e, (4.3, 1.18, -0.75), (3.3, 0.2, 1.3), "#e5677a", spec=0.15)
    rb(e, (4.3, 1.45, 0.15), (3.7, 1.1, 0.4), "#d1495b", spec=0.15)
    for sx in (-1, 1):
        rb(e, (4.3 + sx * 1.95, 0.8, -0.6), (0.4, 1.6, 1.8), "#b83a4b", spec=0.15)
    rb(e, (5.6, 1.7, 0.1), (0.8, 0.7, 0.2), "#ffd166", spec=0.1); rb(e, (3.0, 1.7, 0.1), (0.8, 0.7, 0.2), "#118ab2", spec=0.1)
    TX, TZ = 4.3, -2.2
    cy(e, (TX, 2.15, TZ), (2.2, 0.12, 2.2), "#8c5a3a", spec=0.3)
    cy(e, (TX, 1.05, TZ), (0.3, 2.1, 0.3), "#5a3d2a")
    cy(e, (TX, 2.26, TZ), (0.9, 0.1, 0.9), "#ffffff", spec=0.5)
    cy(e, (TX + 0.55, 2.4, TZ - 0.3), (0.36, 0.34, 0.36), "#ffffff", spec=0.4)

def rain(e, t):
    rng = np.random.default_rng(5)
    n = int(80 * min(1.0, 0.25 + t / 1.4))
    for i in range(n):
        x = lerp(-5, 11, rng.random()); z = lerp(-11, -4.5, rng.random()); ph = rng.random()
        y = 10 - ((t * 11 + ph * 10) % 10.5)
        e.draw("box", T(x, y, z) @ S(0.03, 0.7, 0.03), "#e6f1ff", emissive=0.7, cast=False)

def shirt(e, p, s, rot, col):
    G = T(*p) @ Ry(rot) @ S(s, s, s)
    e.draw("rbox", G @ S(0.5, 0.09, 0.55), col, spec=0.05)
    for sg in (-1, 1):
        e.draw("rbox", G @ T(sg * 0.33, 0.0, 0.12) @ Ry(sg * 0.5) @ S(0.3, 0.08, 0.2), col, spec=0.05)

def cloth_state(i, t):
    tgt = V(PH1[0] + FO[i][0], 0.1, PH1[2] + 0.6 + FO[i][1])
    ts = t_snap + 0.04 + 0.08 * i
    ta = t_eat0 + 0.3 * i
    if t < ts: return "basket"
    if t < ts + 0.7:
        b0 = phone_state(ts)[0] + V(0, 0.35, 0)
        return ballistic(b0, tgt, seg(t, ts, ts + 0.7), 1.1), 1.0, t * 9
    if t < ta: return tgt, 1.0, i * 1.3
    if t < ta + 0.3:
        k = ease(seg(t, ta, ta + 0.3))
        return lerp_v(tgt, vac_state(t)[0] + V(0, 0.15, 0), k), 1 - 0.85 * k, i * 1.3
    return "gone"

def charge(t):
    n = 0
    for i in range(5):
        st = cloth_state(i, t)
        if isinstance(st, tuple) and t >= t_snap + 0.04 + 0.08 * i + 0.55: n += 1
    return n

def phone_state(t):
    if t < t_pull0: return PH0, 0.0, True
    if t < t_snap:
        u = seg(t, t_pull0, t_snap); return lerp_v(PH0, PH0 + V(-0.25, 0, 0.55), ease(u)), 0.2 * u, True
    p0 = PH0 + V(-0.25, 0, 0.55)
    if t < t_pull1:
        u = ease(seg(t, t_snap, t_pull1)); return lerp_v(p0, PH1, u), 0.2 + 0.8 * u, True
    return PH1, 1.0, True

def vac_state(t):
    yaw = math.atan2(-(VC[2] - VST[1]), VC[0] - VST[0])
    if t < t_v0: return V(VST[0], 0.26, VST[1]), math.pi, 0.0
    if t < t_touch:
        u = ease(seg(t, t_v0, t_touch)); return lerp_v(V(VST[0], 0.26, VST[1]), VC, u), yaw, 1.0
    sh = 0.05 * math.sin(t * 30) if t > T0(3, 1) else 0.0
    return VC + V(sh, 0, 0), yaw, (3.0 if t >= t_die else 1.0)

def vac_draw(e, t):
    p, yaw, mode = vac_state(t)
    b = 1.0 + 0.5 * ease(seg(t, T0(3, 1), t_die))
    G = T(*p) @ Ry(yaw) @ S(b, b, b)
    e.draw("cyl", G @ S(0.95, 0.24, 0.95), "#3b4252", spec=0.5)
    e.draw("cyl", G @ T(0, 0.125, 0) @ S(0.8, 0.04, 0.8), "#e5e9f0", spec=0.6)
    led = {0.0: "#ffcf33", 1.0: "#2dd4bf", 2.0: "#4ade80", 3.0: "#ff4d4d"}[mode]
    e.draw("cyl", G @ T(0, 0.15, 0) @ S(0.42, 0.03, 0.42), led, emissive=1.0, cast=False)
    e.draw("cyl", G @ T(-0.18, 0.2, 0) @ S(0.2, 0.1, 0.2), "#2b2f3a", spec=0.4)
    e.draw("rbox", G @ T(0.47, 0.0, 0) @ S(0.08, 0.14, 0.6), "#1c1f27", spec=0.2)
    # emilen camasir parcalari ustten gorunsun
    n_in = sum(1 for i in range(5) if cloth_state(i, t) == "gone")
    for i in range(n_in):
        e.draw("rbox", G @ T(-0.1 + 0.12 * i, 0.19 + 0.02 * i, 0.0) @ S(0.22, 0.05, 0.22), CCOL[i], cast=False)
cat_draw = lambda e, t: None
def cat_pos(t): return vac_state(t)[0], "sit"

def phone_draw(e, t):
    p, yaw, vis = phone_state(t)
    tl = 1.45 * ease(seg(t, t_snap, t_snap + 0.35))
    G = T(p[0], 0.33 * math.sin(tl), p[2]) @ Ry(yaw) @ Rz(tl) @ T(0, 0.3, 0)
    e.draw("cyl", G @ S(0.75, 0.6, 0.75), "#c9954f", spec=0.1)
    e.draw("cyl", G @ T(0, 0.3, 0) @ S(0.8, 0.05, 0.8), "#a87a3c", spec=0.1)
    for i in range(5):
        if cloth_state(i, t) == "basket":
            a = i * 1.25
            shirt(e, (0, 0.0, 0), 1.0, 0, "#000") if False else None
            e.draw("rbox", G @ T(0.14 * math.cos(a), 0.32 + 0.04 * i, 0.14 * math.sin(a)) @ Ry(a) @ S(0.42, 0.08, 0.42), CCOL[i], spec=0.05)
    for i in range(5):
        st = cloth_state(i, t)
        if isinstance(st, tuple): shirt(e, st[0] + V(0, 0.04, 0), st[1], st[2], CCOL[i])

def outlet_draw(e, t): pass
def wall_ring(e, t): pass
def clock_draw(e, t):
    rain(e, t); phone_draw(e, t); vac_draw(e, t)
    if t_die <= t < t_die + 0.9:
        _sp(e, t, t_die, vac_state(t)[0] + V(0, 0.6, 0), n=24, dur=0.9, seed=4, spd=2.4)
def rope_draw(e, t):
    if t < t_rope or t >= t_v0: return
    p0 = hand_pos(t); ph = phone_state(t)[0]; p1 = ph + V(0, 0.45, 0)
    pull = ease(seg(t, t_pull0 - 0.3, t_pull1)); sag = 0.55 * (1 - pull) + 0.08
    k = max(0.03, pop(t, t_rope, 0.3)); prev = p0
    for i in range(1, 17):
        u = i / 16.0
        p = lerp_v(p0, p1, u) + V(0, -sag * 4 * u * (1 - u), 0)
        if u <= k: line(e, prev, p, 0.025, "#e0b25a")
        prev = p

TITLES = ["SORUN: SU UZAKTA", "ÇÖZÜM 1: İP", "ÇÖZÜM 2: DRONE", "SORUN: MASA SU OLDU", "SONUÇ"]
SUBS = ["sular arabada, masa uzakta", "çekince araba devriliyor", "pervane rüzgârı suları savuruyor", "hemşire masası su oldu", "hemşire: ziyaret saati bitti!"]
def overlays(d, t, e):
    s_ = sc_of(t)
    vp = vac_state(t)[0]; pp = phone_state(t)[0]
    if s_ == 0:
        if T0(0, 0) + 0.2 < t < T0(0, 2) + 0.2:
            tag(d, e, pp + V(0, 0.9, 0), "SU ARABASI", t, T0(0, 0) + 0.3, off=(120, -200), col=(255, 190, 70), size=48)
        if t > T0(0, 2):
            bang(d, e, HEAD + V(0, 0.9, 0), t, T0(0, 2) + 0.3, off=(110, 0))
    elif s_ == 1:
        if t_rope < t < t_pull0 + 0.8:
            tag(d, e, hand_pos(t) + V(0, 0.1, 0), "İP", t, t_rope + 0.1, off=(40, -220), size=46)
        if t >= t_snap:
            bang(d, e, pp + V(0, 1.2, 0.2), t, t_snap + 0.05, off=(110, 0))
            readout(d, e, pp + V(0, 0.5, 0.3), "TEPSİ DEVRİLDİ", RED, t, t_snap + 0.2, off=(-30, 190), size=36)
    elif s_ == 2:
        if T0(2, 0) + 0.3 < t < T0(2, 1) + 0.8:
            tag(d, e, vp + V(0, 0.4, 0), "ROBOT SÜPÜRGE", t, T0(2, 0) + 0.4, off=(80, -250), size=44)
        if t_eat0 < t:
            readout(d, e, vp + V(0, 0.5, 0), "ÇAMAŞIR YUTTU", RED, t, t_eat0 + 0.1, off=(0, -180), size=36)
    elif s_ == 3:
        if t >= T0(3, 1):
            tag(d, e, vp + V(0, 0.7, 0), "ŞİŞTİ", t, T0(3, 1) + 0.1, off=(-60, -230), col=(255, 190, 70), size=48)
        if t >= t_die:
            bang(d, e, vp + V(0, 1.2, 0), t, t_die, off=(110, 0))
            readout(d, e, vp + V(0, 0.4, 0.3), "TIKANDI", RED, t, t_die + 0.15, off=(0, -190), size=36)
    else:
        if T0(4, 1) + 0.2 < t < T0(4, 1) + 1.7:
            tag(d, e, V(3.6, 4.6, -4.3), "ÇATI VARMIŞ", t, T0(4, 1) + 0.4, off=(0, 150), col=(80, 240, 160), size=50)
S1_, S2_, S3_, S4_ = scene_start[1], scene_start[2], scene_start[3], scene_start[4]
SHOTS[6] = (t_touch, wp_shot([(t_touch, (0.3, 2.7, 2.2), (1.9, 0.3, -0.7), 60), (T0(3, 0), (0.5, 2.4, 2.0), (1.9, 0.3, -0.5), 58)]))
SHOTS[7] = (T0(3, 0), wp_shot([(T0(3, 0), (0.6, 2.2, 1.9), (1.9, 0.4, -0.4), 58), (t_die, (1.0, 2.3, 2.1), (1.9, 0.45, -0.4), 54), (S4_ - 0.05, (1.0, 2.4, 2.2), (1.9, 0.5, -0.4), 52)]))
SHOTS[-2] = (S4_, wp_shot([(S4_, (5.8, 4.2, 2.8), (4.3, 2.3, -0.9), 54), (T0(4, 1), (5.2, 4.0, 1.8), (4.3, 2.4, -0.9), 52)]))
SHOTS[-1] = (T0(4, 1) - 0.05, wp_shot([(T0(4, 1) - 0.05, (4.9, 2.4, 3.0), (3.8, 3.4, -3.8), 60), (T0(4, 1) + 1.6, (4.4, 2.8, 3.1), (3.6, 3.9, -4.0), 62)]))
SHOTS.append((T0(4, 1) + 1.6, wp_shot([(T0(4, 1) + 1.6, (5.2, 4.0, 1.0), (4.3, 2.5, -1.2), 58), (TOTAL - 0.1, (4.8, 4.3, 0.9), (4.3, 2.5, -1.2), 64)])))
RUGX0, RUGX1 = 1.4, 7.2


# ===== Bolum 33 ozel: havuz basi, limonata tepsisi, ip, vantilator, komsunun havuzu =====
t_blow = T0(2, 2) + 0.3
t_hide = T1(3, 1)
t_die = T0(3, 2) + 0.1
FANP = V(1.2, 0.0, 1.5)
NG = V(1.6, 0.0, -7.0)
NLAND = [V(-1.4 + 0.7 * i, 0.17, (0.5, -0.4, 0.1, -0.6, 0.45)[i]) for i in range(5)]
WY = 0.1
def bed(e, t): pass
def rain(e, t): pass

def hexc(r, g, b):
    return "#%02x%02x%02x" % (int(max(0, min(255, r))), int(max(0, min(255, g))), int(max(0, min(255, b))))

def pool(e, c, w, d, col, t, ripple=True):
    """c=(x,z) merkez, w=x boyu, d=z boyu. Kenar tas, su yuzeyi y=WY."""
    cx, cz = c
    e.draw("box", T(cx, WY - 0.1, cz) @ S(w, 0.12, d), "#0b6fa8", cast=False)
    e.draw("box", T(cx, WY - 0.02, cz) @ S(w - 0.1, 0.04, d - 0.1), col, emissive=0.22, spec=0.8, cast=False)
    if ripple:
        for k in range(7):
            x = cx - w / 2 + 0.6 + (w - 1.2) * ((k * 0.37 + 0.12 * math.sin(t * 1.3 + k)) % 1.0)
            z = cz - d / 2 + 0.3 + (d - 0.6) * ((k * 0.61 + 0.08 * math.cos(t * 1.1 + k * 2)) % 1.0)
            e.draw("box", T(x, WY + 0.012, z) @ S(0.7, 0.01, 0.05), "#eaffff", emissive=0.5, alpha=0.6, cast=False)
    for sz in (-1, 1):
        rb(e, (cx, 0.07, cz + sz * (d / 2 + 0.17)), (w + 0.7, 0.16, 0.34), "#f1ece2", spec=0.25)
    for sx in (-1, 1):
        rb(e, (cx + sx * (w / 2 + 0.17), 0.07, cz), (0.34, 0.16, d), "#f1ece2", spec=0.25)

def room(e, t):
    e.draw("box", T(0, -0.1, -3) @ S(34, 0.2, 28), "#86d45e", mat=7, spec=0.0, cast=False)
    # tas patika
    for k in range(7):
        rb(e, (6.0 - 1.1 * k, 0.03, 2.6), (0.8, 0.05, 0.8), "#cfc7b6", cast=False)
    # cit (z=-4)
    for k in range(37):
        bx(e, (-7.2 + 0.4 * k, 0.95 + (0.12 if k % 3 == 0 else 0.0), -4.0), (0.34, 1.9 + (0.24 if k % 3 == 0 else 0.0), 0.1), "#c68b59", mat=0)
    bx(e, (0, 0.5, -3.93), (14.6, 0.14, 0.08), "#8a5a34", mat=0)
    bx(e, (0, 1.4, -3.93), (14.6, 0.14, 0.08), "#8a5a34", mat=0)
    for sx in (-1, 1):
        bx(e, (sx * 7.35, 1.0, 0.0), (0.9, 2.0, 9.0), "#2f8f4a", mat=0, cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (0, 2.9, 4.15), (14.6, 5.8, 0.3), "#e9d8c4", mat=0, cast=False)
        bx(e, (3.6, 2.0, 3.95), (1.8, 4.0, 0.08), "#7a4e2d", mat=0, cast=False)
        bx(e, (-3.0, 3.2, 3.95), (2.4, 1.8, 0.08), "#bfe3ff", emissive=0.4, cast=False)
        bx(e, (0, 5.9, 4.0), (15.0, 0.3, 1.2), "#a8442f", mat=0, cast=False)
    # komsu evi ve agaclar
    bx(e, (0, 3.5, -13.0), (24, 7.0, 0.4), "#d8b4a0", mat=0, cast=False)
    for k in range(3):
        bx(e, (-6 + 6 * k, 3.5, -12.75), (1.6, 1.6, 0.1), "#bfe3ff", emissive=0.3, cast=False)
    bx(e, (0, 7.2, -13.0), (25, 0.5, 1.6), "#8d3b2e", mat=0, cast=False)
    for (tx, tz, hh) in ((-6.0, -8.5, 4.2), (6.2, -9.0, 5.0)):
        cy(e, (tx, hh / 2, tz), (0.55, hh, 0.55), "#6b4a2d")
        sp(e, (tx, hh + 1.0, tz), (3.4, 3.0, 3.4), "#2f9e4f")
        sp(e, (tx + 0.8, hh + 0.5, tz + 0.4), (2.4, 2.0, 2.4), "#3fae5b")
    for k, (fx_, fz_, c_) in enumerate(((-5.5, 2.0, "#ef476f"), (-4.8, 3.0, "#ffd166"), (-6.0, 3.2, "#ffffff"), (6.0, 3.0, "#ef476f"))):
        cy(e, (fx_, 0.2, fz_), (0.06, 0.4, 0.06), "#2f8f4a")
        sp(e, (fx_, 0.45, fz_), (0.3, 0.3, 0.3), c_)
    # bizim havuz (uzun, sezlongun onunde)
    pool(e, (3.0, -2.7), 7.0, 2.2, "#35c0f2", t)
    # simit (kirmizi-beyaz) ve plaj topu
    for j in range(14):
        a_ = j * 2 * math.pi / 14
        sp(e, (5.4 + 0.62 * math.cos(a_), WY + 0.1, -3.0 + 0.62 * math.sin(a_)), (0.3, 0.26, 0.3), "#ff4d5a" if j % 2 else "#ffffff", spec=0.5)
    sp(e, (0.2 + 0.1 * math.sin(t * 0.8), WY + 0.32, -2.4), (0.6, 0.6, 0.6), "#ff8fa3", spec=0.6)
    # sezlong (kanepe geometrisi, farkli renk)
    rb(e, (4.3, 0.55, -0.75), (3.7, 1.1, 1.5), "#2a9d8f", spec=0.15)
    rb(e, (4.3, 1.18, -0.75), (3.3, 0.2, 1.3), "#f4f1de", spec=0.15)
    rb(e, (4.3, 1.45, 0.15), (3.7, 1.1, 0.4), "#2a9d8f", spec=0.15)
    for sx in (-1, 1):
        rb(e, (4.3 + sx * 1.95, 0.8, -0.6), (0.4, 1.6, 1.8), "#8a5a34", spec=0.15)
    rb(e, (5.6, 1.7, 0.1), (0.8, 0.7, 0.2), "#ffd166", spec=0.1); rb(e, (3.0, 1.7, 0.1), (0.8, 0.7, 0.2), "#e76f51", spec=0.1)

def coal_state(i, t):
    tgt = V(PH1[0] + FO[i][0], 0.12, PH1[2] + 0.6 + FO[i][1])
    ts = t_snap + 0.04 + 0.08 * i
    tb = t_blow + 0.14 * i
    land = NG + NLAND[i]
    if t < ts: return "bag"
    if t < ts + 0.7:
        b0 = phone_state(ts)[0] + V(0, 0.35, 0)
        return ballistic(b0, tgt, seg(t, ts, ts + 0.7), 1.1), t * 9
    if t < tb: return tgt, i * 1.3
    if t < tb + 1.3:
        return ballistic(tgt, land, seg(t, tb, tb + 1.3), 4.2), t * 11
    return "landed", land

def charge(t):
    n = 0
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and not isinstance(st[0], str):
            ts = t_snap + 0.04 + 0.08 * i; tb = t_blow + 0.14 * i
            if ts + 0.55 <= t < tb: n += 1
    return n

def phone_state(t):
    if t < t_pull0: return PH0, 0.0, True
    if t < t_snap:
        u = seg(t, t_pull0, t_snap); return lerp_v(PH0, PH0 + V(-0.25, 0, 0.55), ease(u)), 0.2 * u, True
    p0 = PH0 + V(-0.25, 0, 0.55)
    if t < t_pull1:
        u = ease(seg(t, t_snap, t_pull1)); return lerp_v(p0, PH1, u), 0.2 + 0.8 * u, True
    return PH1, 1.0, True

def coal_chunk(e, p, rot, s=1.0):
    e.draw("sphere", T(*p) @ Ry(rot) @ Rx(rot * 0.7) @ S(0.3 * s, 0.24 * s, 0.26 * s), "#ffe135", spec=0.45)
    e.draw("sphere", T(*(np.asarray(p) + V(0.15 * s, 0.0, 0.0))) @ S(0.07 * s, 0.07 * s, 0.07 * s), "#e0b800", cast=False)

def phone_draw(e, t):
    p, yaw, vis = phone_state(t)
    tl = 1.45 * ease(seg(t, t_snap, t_snap + 0.35))
    bob = 0.03 * math.sin(t * 3.0)
    G = T(p[0], WY + 0.06 + bob + 0.30 * math.sin(tl), p[2]) @ Ry(yaw) @ Rz(tl)
    e.draw("cyl", G @ S(1.25, 0.1, 1.25), "#f5f5f5", spec=0.4)
    e.draw("cyl", G @ T(0, 0.05, 0) @ S(1.1, 0.04, 1.1), "#ff9f1c", spec=0.3)
    # sürahi
    e.draw("cyl", G @ T(-0.28, 0.42, -0.12) @ S(0.42, 0.62, 0.42), "#fff3a0", spec=0.7, alpha=0.9)
    e.draw("cyl", G @ T(-0.28, 0.5, -0.12) @ S(0.34, 0.42, 0.34), "#ffe66d", emissive=0.25, cast=False)
    # samandira halkasi
    for j in range(12):
        a_ = j * math.pi * 2 / 12
        e.draw("sphere", G @ T(0.64 * math.cos(a_), -0.04, 0.64 * math.sin(a_)) @ S(0.2, 0.2, 0.2), "#ffffff" if j % 2 else "#4cc9f0", spec=0.5)
    for i in range(5):
        if coal_state(i, t) == "bag":
            coal_chunk(e, (G @ np.array([0.12 + 0.3 * math.cos(i * 1.3 + 0.5), 0.2 + 0.02 * i, 0.5 * math.sin(i * 1.3 + 0.5) * 0.7, 1.0]))[:3], i)
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and not isinstance(st[0], str):
            coal_chunk(e, st[0] + V(0, 0.05, 0), st[1])

def fan_on(t): return t_v0 <= t < S4_
def fan_draw(e, t):
    k = pop(t, t_v0 - 0.45, 0.4)
    if k <= 0.02: return
    s = min(1.0, k)
    G0 = T(*FANP) @ S(s, s, s)
    e.draw("cyl", G0 @ T(0, 0.06, 0) @ S(0.9, 0.12, 0.9), "#3b4252", spec=0.3)
    e.draw("cyl", G0 @ T(0, 0.95, 0) @ S(0.12, 1.8, 0.12), "#9aa5b1", spec=0.4)
    e.draw("cyl", G0 @ T(0, 1.9, 0) @ Rx(math.pi / 2) @ S(1.3, 0.24, 1.3), "#2b6cb0", spec=0.4)
    ang = t * 30 if fan_on(t) else 0.0
    for j in range(3):
        e.draw("rbox", G0 @ T(0, 1.9, -0.16) @ Rz(ang + j * 2.094) @ T(0.3, 0, 0) @ S(0.55, 0.2, 0.04), "#e2e8f0", spec=0.3)
    e.draw("cyl", G0 @ T(0, 1.9, -0.2) @ Rx(math.pi / 2) @ S(0.16, 0.1, 0.16), "#cbd5e1", spec=0.4)
    if fan_on(t):
        rng = np.random.default_rng(4)
        for j in range(14):
            x = FANP[0] + (rng.random() - 0.5) * 1.1
            y = 0.25 + rng.random() * 1.9
            z = FANP[2] - 0.7 - ((t * 8 + rng.random() * 6.0) % 6.0)
            e.draw("box", T(x, y, z) @ S(0.03, 0.03, 0.7), "#ffffff", emissive=0.5, alpha=0.55, cast=False)

def n_grill(e, t):
    c = NG
    k = ease(seg(t, t_die, t_die + 1.4))
    col = hexc(53 + (255 - 53) * k, 192 + (233 - 192) * k, 242 + (70 - 242) * k)
    pool(e, (c[0], c[2]), 6.0, 4.0, col, t)
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and isinstance(st[0], str):
            lp = st[1] + V(0, 0.1 * math.sin(t * 2.2 + i), 0)
            coal_chunk(e, lp, i + t * 0.4)
    if t >= t_die:
        kk = seg(t, t_die, t_die + 1.3)
        for j in range(9):
            a = j * 0.7 + 0.3
            x = c[0] + (0.5 + 1.6 * kk) * math.cos(a) * (0.6 + 0.4 * (j % 3) / 2)
            z = c[2] + (0.4 + 1.2 * kk) * math.sin(a)
            h = max(0.05, 2.2 * math.sin(math.pi * min(1.0, kk * 1.15)) * (0.55 + 0.45 * ((j * 5) % 3) / 2))
            e.draw("sphere", T(x, WY + h / 2, z) @ S(0.34, h, 0.34), "#fff3a0", emissive=0.4, alpha=0.75, cast=False)
        r = 0.4 + 5.5 * kk
        e.draw("cyl", T(c[0], WY + 0.02, c[2]) @ S(r, 0.02, r * 0.7), "#fffbd0", emissive=0.5, alpha=0.35 * (1 - kk), cast=False)
    # pipet (final)
    ks = pop(t, T0(4, 1) + 0.1, 0.45)
    if ks > 0.02:
        hh = 3.2 * ks
        x0 = c[0] + 0.9; z0 = c[2] + 0.2
        e.draw("rbox", T(x0, WY + hh / 2, z0) @ S(0.17, hh, 0.17), "#ff5d73", spec=0.4)
        for q in range(5):
            e.draw("rbox", T(x0, WY + hh * (0.15 + 0.2 * q), z0) @ S(0.19, 0.12 * ks, 0.19), "#ffffff", spec=0.4, cast=False)
        e.draw("rbox", T(x0 - 0.45 * ks, WY + hh, z0) @ S(1.0 * ks, 0.17, 0.17), "#ff5d73", spec=0.4)

def clock_draw(e, t):
    phone_draw(e, t); fan_draw(e, t); n_grill(e, t)
    if t_die <= t < t_die + 0.9:
        _sp(e, t, t_die, NG + V(0, 1.4, 0), n=18, dur=0.9, seed=4, spd=2.0)

TITLES = ["SORUN: SU UZAKTA", "ÇÖZÜM 1: İP", "ÇÖZÜM 2: DRONE", "SORUN: MASA SU OLDU", "SONUÇ"]
SUBS = ["sular arabada, masa uzakta", "çekince araba devriliyor", "pervane rüzgârı suları savuruyor", "hemşire masası su oldu", "hemşire: ziyaret saati bitti!"]
def overlays(d, t, e):
    s_ = sc_of(t)
    pp = phone_state(t)[0]
    if s_ == 0:
        if T0(0, 0) + 0.2 < t < T0(0, 2) + 0.2:
            tag(d, e, pp + V(0, 1.0, 0), "SU ARABASI", t, T0(0, 0) + 0.3, off=(120, -200), col=(255, 190, 70), size=44)
        if T0(0, 0) + 0.4 < t:
            readout(d, e, V(4.3, 2.3, -2.2), "KALKMAK YASAK", RED, t, T0(0, 0) + 0.4, off=(40, 230), size=34)
        if t > T0(0, 2):
            bang(d, e, HEAD + V(0, 0.9, 0), t, T0(0, 2) + 0.3, off=(110, 0))
    elif s_ == 1:
        if t_rope < t < t_pull0 + 0.8:
            tag(d, e, hand_pos(t) + V(0, 0.1, 0), "İP", t, t_rope + 0.1, off=(40, -220), size=46)
        if t >= t_snap:
            bang(d, e, pp + V(0, 1.3, 0.2), t, t_snap + 0.05, off=(110, 0))
            readout(d, e, pp + V(0, 0.5, 0.3), "TEPSİ DEVRİLDİ", RED, t, t_snap + 0.2, off=(-30, 190), size=36)
    elif s_ == 2:
        if T0(2, 0) + 0.3 < t < T0(2, 1) + 0.8:
            tag(d, e, FANP + V(0, 2.4, 0), "TRAMPOLİN", t, T0(2, 0) + 0.4, off=(120, -150), size=44)
        if t > t_blow + 0.1:
            st = coal_state(2, t)
            if isinstance(st, tuple) and not isinstance(st[0], str):
                readout(d, e, st[0], "SU UÇUYOR", RED, t, t_blow + 0.2, off=(0, -150), size=36)
    elif s_ == 3:
        tag(d, e, NG + V(0, 1.2, 0), "KANTİN TEZGÂHI", t, scene_start[3] + 0.3, off=(0, -170), col=(80, 240, 160), size=44)
        if t >= t_die:
            bang(d, e, NG + V(0, 2.6, 0), t, t_die, off=(120, 0))
            readout(d, e, NG + V(0, 1.4, 0.2), "MASA SU OLDU", RED, t, t_die + 0.15, off=(0, 170), size=36)
    else:
        if T0(4, 1) + 0.2 < t < T0(4, 1) + 1.7:
            tag(d, e, NG + V(0, 3.4, 0), "ZİYARET BİTTİ!", t, T0(4, 1) + 0.4, off=(0, -170), col=(255, 190, 70), size=48)
S1_, S2_, S3_, S4_ = scene_start[1], scene_start[2], scene_start[3], scene_start[4]
SHOTS = [
    (0.0, wp_shot([(0.0, (6.4, 4.7, 2.8), (4.3, 2.0, -1.0), 56), (T0(0, 1), (5.9, 4.4, 2.3), (4.0, 1.8, -1.2), 52)])),
    (T0(0, 1) - 0.05, wp_shot([(T0(0, 1), (0.5, 1.9, 0.6), (2.8, 0.5, -3.4), 62), (T0(0, 2), (0.6, 1.7, -0.3), (2.8, 0.5, -3.4), 58)])),
    (T0(0, 2) - 0.05, wp_shot([(T0(0, 2), (6.0, 4.0, 0.9), (4.3, 2.5, -0.9), 52), (S1_, (5.7, 4.1, 0.7), (4.3, 2.5, -0.9), 50)])),
    (S1_, wp_shot([(S1_, (0.5, 2.9, 1.6), (2.2, 0.2, -2.3), 66), (t_snap - 0.1, (0.5, 2.5, 0.8), (2.4, 0.2, -2.7), 62)])),
    (t_snap - 0.1, wp_shot([(t_snap - 0.1, (0.6, 1.9, -0.6), (2.8, 0.6, -3.6), 56), (t_snap + 0.9, (0.6, 2.0, -0.5), (2.3, 0.3, -2.6), 58), (S2_, (0.5, 2.6, 0.8), (2.0, 0.2, -1.8), 62)])),
    (S2_, wp_shot([(S2_, (-0.6, 4.3, 3.6), (1.8, 0.6, 0.2), 62), (t_blow, (-0.9, 4.4, 2.6), (1.7, 0.4, -0.6), 60)])),
    (t_blow, wp_shot([(t_blow, (-0.9, 4.2, 1.6), (1.8, 0.4, -1.2), 62), (t_blow + 1.2, (-0.4, 4.8, -0.8), (1.9, 1.6, -5.0), 64), (S3_, (0.4, 5.0, -1.8), (1.8, 0.8, -6.0), 62)])),
    (S3_, wp_shot([(S3_, (0.6, 5.0, -2.2), (1.6, 0.3, -7.0), 60), (t_die, (0.9, 5.1, -2.5), (1.6, 0.4, -7.0), 56), (S4_ - 0.05, (1.4, 5.0, -2.4), (1.6, 0.8, -7.0), 54)])),
    (S4_, wp_shot([(S4_, (5.8, 4.2, 2.8), (4.3, 2.3, -0.9), 54), (T0(4, 1), (5.2, 4.0, 1.8), (4.3, 2.4, -0.9), 52)])),
    (T0(4, 1) - 0.05, wp_shot([(T0(4, 1) - 0.05, (0.5, 5.0, -2.2), (1.6, 1.0, -7.0), 58), (T0(4, 1) + 1.6, (1.2, 5.0, -2.6), (1.6, 1.8, -7.0), 62)])),
    (T0(4, 1) + 1.6, wp_shot([(T0(4, 1) + 1.6, (5.2, 4.0, 1.0), (4.3, 2.5, -1.2), 58), (TOTAL - 0.1, (4.8, 4.3, 0.9), (4.3, 2.5, -1.2), 64)])),
]


# ===== Bolum 34 ozel: garaj, pizza kutusu, komsunun arabasi =====
NLAND = [V(-0.9 + 0.45 * i, 1.95, (0.3, -0.3, 0.1, -0.35, 0.25)[i]) for i in range(5)]
CARX, CARZ = 1.6, -7.0

def car(e, col):
    rb(e, (CARX, 0.55, CARZ), (4.4, 0.9, 2.0), col, spec=0.5)
    rb(e, (CARX - 0.2, 1.3, CARZ), (2.4, 0.8, 1.8), col, spec=0.5)
    for sz in (-1, 1):
        bx(e, (CARX - 0.2, 1.35, CARZ + sz * 0.91), (2.0, 0.45, 0.04), "#bfe3ff", mat=0, emissive=0.3, cast=False)
    for sx in (-1, 1):
        for sz in (-1, 1):
            e.draw("cyl", T(CARX + sx * 1.4, 0.35, CARZ + sz * 1.02) @ Rx(math.pi / 2) @ S(0.7, 0.25, 0.7), "#1b1d22")
            e.draw("cyl", T(CARX + sx * 1.4, 0.35, CARZ + sz * 1.14) @ Rx(math.pi / 2) @ S(0.3, 0.05, 0.3), "#c9ced6", spec=0.6)
    for sz in (-1, 1):
        sp(e, (CARX + 2.2, 0.62, CARZ + sz * 0.7), (0.3, 0.3, 0.3), "#fff6c2", emissive=0.6, cast=False)

def room(e, t):
    e.draw("box", T(0, -0.1, -3) @ S(34, 0.2, 28), "#7d838c", mat=0, spec=0.2, cast=False)
    for k in range(8):
        bx(e, (-6.0 + 1.7 * k, 0.012, 1.9), (0.9, 0.02, 0.14), "#f2c230", mat=0, cast=False)
    # ara duvar z=-4 (komsu garaj)
    bx(e, (0, 1.15, -4.0), (14.6, 2.3, 0.25), "#aab2bd", mat=5)
    bx(e, (-3.6, 1.55, -3.85), (4.2, 1.1, 0.06), "#d9a066", mat=0, cast=False)
    for k in range(7):
        bx(e, (-5.4 + 0.6 * k, 1.75 - 0.25 * (k % 2), -3.8), (0.1, 0.5 + 0.1 * (k % 3), 0.05), ("#d62828", "#2a9d8f", "#ffd166")[k % 3], mat=0, cast=False)
    for sx in (-1, 1):
        bx(e, (sx * 7.35, 2.2, -4.0), (0.3, 4.4, 16.0), "#b4bac4", mat=5, cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (0, 2.9, 4.15), (14.6, 5.8, 0.3), "#b4bac4", mat=5, cast=False)
        bx(e, (2.0, 2.0, 3.95), (5.0, 4.0, 0.08), "#9aa3ad", mat=0, cast=False)
        for k in range(8):
            bx(e, (2.0, 0.3 + 0.5 * k, 3.9), (5.0, 0.05, 0.04), "#7b8490", mat=0, cast=False)
        bx(e, (-4.6, 3.3, 3.95), (2.2, 1.4, 0.08), "#bfe3ff", mat=0, emissive=0.4, cast=False)
    # komsu garajin arka duvari
    bx(e, (0, 3.5, -13.0), (24, 7.0, 0.4), "#c4c9d1", mat=5, cast=False)
    bx(e, (CARX, 1.8, -12.75), (5.0, 3.6, 0.1), "#9aa3ad", mat=0, cast=False)
    for k in range(8):
        bx(e, (CARX, 0.3 + 0.45 * k, -12.68), (5.0, 0.05, 0.04), "#7b8490", mat=0, cast=False)
    # lastikler, alet kutusu, raf, boya kutulari
    for k in range(3):
        cy(e, (-6.3, 0.2 + 0.4 * k, 1.3), (1.0, 0.38, 1.0), "#25282e")
    rb(e, (-5.3, 0.4, -3.2), (1.2, 0.8, 0.7), "#d62828", spec=0.3)
    bx(e, (-6.9, 1.3, -1.2), (0.4, 0.1, 3.0), "#8a5a34", mat=0)
    bx(e, (-6.9, 2.1, -1.2), (0.4, 0.1, 3.0), "#8a5a34", mat=0)
    for k in range(5):
        cy(e, (-6.9, 1.5, -2.2 + 0.55 * k), (0.4, 0.4, 0.4), ("#ef476f", "#118ab2", "#ffd166", "#06d6a0", "#9b5de5")[k])
        cy(e, (-6.9, 2.3, -2.2 + 0.55 * k), (0.4, 0.4, 0.4), ("#ffd166", "#ef476f", "#06d6a0", "#118ab2", "#ffffff")[k])
    # is tezgahi
    bx(e, (-2.0, 0.95, -3.3), (2.4, 0.12, 0.8), "#c68b59", mat=0)
    for sx in (-1, 1):
        bx(e, (-2.0 + sx * 1.1, 0.45, -3.3), (0.1, 0.9, 0.7), "#6b4a2d", mat=0)
    # koltuk (sezlong geometrisi, kahverengi)
    rb(e, (4.3, 0.55, -0.75), (3.7, 1.1, 1.5), "#8d5a3b", spec=0.15)
    rb(e, (4.3, 1.18, -0.75), (3.3, 0.2, 1.3), "#e9d8b4", spec=0.15)
    rb(e, (4.3, 1.45, 0.15), (3.7, 1.1, 0.4), "#8d5a3b", spec=0.15)
    for sx in (-1, 1):
        rb(e, (4.3 + sx * 1.95, 0.8, -0.6), (0.4, 1.6, 1.8), "#6b3f26", spec=0.15)
    rb(e, (5.6, 1.7, 0.1), (0.8, 0.7, 0.2), "#ffd166", spec=0.1); rb(e, (3.0, 1.7, 0.1), (0.8, 0.7, 0.2), "#e76f51", spec=0.1)
    # komsunun arabasi
    k_ = ease(seg(t, t_die, t_die + 1.4))
    car(e, hexc(47 + (255 - 47) * k_, 111 + (196 - 111) * k_, 228 + (60 - 228) * k_))

def coal_chunk(e, p, rot, s=1.0):
    e.draw("cyl", T(*p) @ Ry(rot) @ Rx(0.25 * math.sin(rot * 2)) @ S(0.46 * s, 0.07 * s, 0.46 * s), "#f4a23a", spec=0.35)
    e.draw("cyl", T(*(np.asarray(p) + V(0, 0.045 * s, 0))) @ Ry(rot) @ S(0.36 * s, 0.03 * s, 0.36 * s), "#ffd24a", spec=0.5, cast=False)
    e.draw("sphere", T(*(np.asarray(p) + V(0.08 * s, 0.07 * s, 0.05 * s))) @ S(0.11 * s, 0.05 * s, 0.11 * s), "#c1272d", cast=False)
    e.draw("sphere", T(*(np.asarray(p) + V(-0.1 * s, 0.07 * s, -0.06 * s))) @ S(0.09 * s, 0.05 * s, 0.09 * s), "#c1272d", cast=False)

def phone_draw(e, t):
    p, yaw, vis = phone_state(t)
    tl = 1.45 * ease(seg(t, t_snap, t_snap + 0.35))
    bob = 0.03 * math.sin(t * 3.0)
    G = T(p[0], WY + 0.06 + bob + 0.30 * math.sin(tl), p[2]) @ Ry(yaw) @ Rz(tl)
    e.draw("box", G @ T(0, 0.08, 0) @ S(1.35, 0.16, 1.35), "#c9955c", spec=0.1)
    e.draw("box", G @ T(0, 0.17, 0) @ S(1.15, 0.03, 1.15), "#f6e7c8", spec=0.1, cast=False)
    e.draw("box", G @ T(0, 0.19, 0.69) @ S(0.8, 0.12, 0.04), "#d62828", cast=False)
    e.draw("box", G @ T(0.0, 0.42, -0.72) @ Rx(-0.5) @ S(1.35, 0.05, 0.9), "#d9a86c", spec=0.1)
    for i in range(5):
        if coal_state(i, t) == "bag":
            coal_chunk(e, (G @ np.array([-0.3 + 0.15 * i, 0.26 + 0.02 * i, 0.15 * math.sin(i * 2.0), 1.0]))[:3], i * 0.5 + 0.3, 0.8)
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and not isinstance(st[0], str):
            coal_chunk(e, st[0] + V(0, 0.05, 0), st[1])

def n_grill(e, t):
    c = NG
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and isinstance(st[0], str):
            coal_chunk(e, st[1], i * 0.9 + 0.2)
    if t >= t_die:
        kk = seg(t, t_die, t_die + 1.3)
        for j in range(9):
            a = j * 0.7 + 0.3
            x = c[0] + (0.5 + 1.8 * kk) * math.cos(a) * (0.6 + 0.4 * (j % 3) / 2)
            z = c[2] + (0.5 + 1.1 * kk) * math.sin(a)
            h = max(0.05, 1.8 * math.sin(math.pi * min(1.0, kk * 1.15)) * (0.55 + 0.45 * ((j * 5) % 3) / 2))
            e.draw("sphere", T(x, 1.0 + h / 2, z) @ S(0.34, h, 0.34), "#fff3a0", emissive=0.4, alpha=0.7, cast=False)
    ks = pop(t, T0(4, 1) + 0.1, 0.45)
    if ks > 0.02:
        e.draw("cyl", T(c[0], 3.0, c[2]) @ Rx(0.35) @ S(3.0 * ks, 0.16, 3.0 * ks), "#f4a23a", spec=0.3)
        e.draw("cyl", T(c[0], 3.09, c[2]) @ Rx(0.35) @ S(2.6 * ks, 0.05, 2.6 * ks), "#ffd24a", spec=0.5, cast=False)
        for q in range(7):
            a_ = q * 0.9
            e.draw("sphere", T(c[0] + 0.9 * ks * math.cos(a_) * (0.5 + 0.5 * (q % 2)), 3.18, c[2] + 0.8 * ks * math.sin(a_) * (0.5 + 0.5 * (q % 2))) @ S(0.3 * ks, 0.07, 0.3 * ks), "#c1272d", cast=False)


# ===== Bolum 35 ozel: ofis, rapor kutusu, patronun masasi =====
DESK_Y = 0.95
NLAND = [V(-0.9 + 0.45 * i, DESK_Y + 0.12, (0.3, -0.3, 0.1, -0.35, 0.25)[i]) for i in range(5)]
CARX, CARZ = 1.6, -7.0

def boss_desk(e, t):
    bx(e, (CARX, DESK_Y, CARZ), (4.6, 0.14, 2.0), "#8a5a34", mat=0, spec=0.2)
    for sx in (-1, 1):
        bx(e, (CARX + sx * 2.15, DESK_Y / 2, CARZ), (0.16, DESK_Y, 1.9), "#5e3b22", mat=0)
    bx(e, (CARX, DESK_Y / 2 + 0.1, CARZ - 0.9), (4.2, DESK_Y - 0.2, 0.1), "#5e3b22", mat=0)
    # monitor + klavye + kupa
    bx(e, (CARX - 1.0, DESK_Y + 0.75, CARZ - 0.6), (1.5, 0.9, 0.08), "#1b1f27", mat=0, spec=0.3)
    bx(e, (CARX - 1.0, DESK_Y + 0.75, CARZ - 0.55), (1.34, 0.76, 0.03), "#6ad1ff", mat=0, emissive=0.7, cast=False)
    cy(e, (CARX - 1.0, DESK_Y + 0.2, CARZ - 0.6), (0.14, 0.3, 0.14), "#9aa5b1")
    bx(e, (CARX - 1.0, DESK_Y + 0.09, CARZ - 0.1), (1.0, 0.04, 0.34), "#3b4252", mat=0)
    cy(e, (CARX + 1.4, DESK_Y + 0.17, CARZ - 0.3), (0.28, 0.3, 0.28), "#ef476f")
    # patronun koltugu
    rb(e, (CARX, 0.7, CARZ - 1.6), (1.3, 0.2, 1.1), "#1d2433", spec=0.3)
    rb(e, (CARX, 1.4, CARZ - 2.1), (1.3, 1.5, 0.22), "#1d2433", spec=0.3)
    cy(e, (CARX, 0.35, CARZ - 1.6), (0.14, 0.7, 0.14), "#9aa5b1")
    for a_ in range(5):
        th = a_ * 1.2566
        bx(e, (CARX + 0.45 * math.cos(th), 0.06, CARZ - 1.6 + 0.45 * math.sin(th)), (0.12, 0.06, 0.12), "#9aa5b1", mat=0)
    # masadaki rapor yigini (final)
    if t >= t_die:
        kk = seg(t, t_die, t_die + 1.1)
        for j in range(16):
            u = ease(seg(t, t_die + 0.05 * j, t_die + 0.05 * j + 0.5))
            if u <= 0.01: continue
            x = CARX + 1.8 * math.cos(j * 2.4) * (0.4 + 0.6 * ((j * 7) % 5) / 4)
            z = CARZ + 0.7 * math.sin(j * 1.7)
            y = DESK_Y + 0.1 + 0.025 * (j % 5) + 0.9 * (1 - u)
            e.draw("box", T(x, y, z) @ Ry(j * 0.9) @ S(0.55, 0.025, 0.72), "#fafafa", spec=0.2)

def room(e, t):
    e.draw("box", T(0, -0.1, -3) @ S(34, 0.2, 28), "#5f7c9c", mat=0, spec=0.1, cast=False)
    for k in range(9):
        for m in range(5):
            if (k + m) % 2 == 0:
                e.draw("box", T(-7.0 + 1.75 * k, 0.012, -4.0 + 2.0 * m) @ S(1.75, 0.02, 2.0), "#6a88aa", cast=False)
    # ara bolme z=-4 (cam bolme, gri-mavi)
    bx(e, (0, 1.15, -4.0), (14.6, 2.3, 0.25), "#8da2b8", mat=5)
    bx(e, (0, 2.34, -4.0), (14.6, 0.08, 0.3), "#5b6f86", mat=0)
    for k in range(6):
        bx(e, (-5.8 + 2.3 * k, 1.2, -3.86), (1.7, 1.3, 0.04), "#b9cbe0", mat=0, emissive=0.15, cast=False)
    # bolme uzerinde posterler/notlar
    for k in range(7):
        bx(e, (-5.4 + 1.8 * k, 1.9 - 0.12 * (k % 2), -3.8), (0.32, 0.4, 0.03), ("#ffd166", "#ef476f", "#80ed99")[k % 3], mat=0, cast=False)
    for sx in (-1, 1):
        bx(e, (sx * 7.35, 2.2, -4.0), (0.3, 4.4, 16.0), "#aab6c4", mat=5, cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (0, 2.9, 4.15), (14.6, 5.8, 0.3), "#aab6c4", mat=5, cast=False)
        bx(e, (-4.0, 3.3, 3.95), (4.2, 2.2, 0.08), "#bfe3ff", mat=0, emissive=0.45, cast=False)
        bx(e, (2.5, 2.3, 3.95), (1.8, 0.9, 0.08), "#ffffff", mat=0, cast=False)
    # arka duvar: buyuk pencereler (sehir)
    bx(e, (0, 3.5, -13.0), (24, 7.0, 0.4), "#c9d3de", mat=5, cast=False)
    for k in range(5):
        bx(e, (-8 + 4.0 * k, 3.6, -12.75), (3.2, 4.6, 0.1), "#9fd3ff", mat=0, emissive=0.55, cast=False)
        for q in range(3):
            bx(e, (-8 + 4.0 * k - 0.9 + 0.9 * q, 2.7 + 0.5 * (q % 2), -12.68), (0.6, 1.2 + 0.6 * (k % 3), 0.04), "#6f8fb3", mat=0, cast=False)
    # ofis esyalari
    for k in range(3):   # dosya dolabi
        bx(e, (-5.3 + 0.0, 0.55 + 1.0 * 0, -3.2), (1.2, 1.1, 0.7), "#98a3b0", mat=0, spec=0.3)
        bx(e, (-5.3, 0.3, -2.84), (1.0, 0.3, 0.03), "#6b7684", mat=0, cast=False)
        bx(e, (-5.3, 0.75, -2.84), (1.0, 0.3, 0.03), "#6b7684", mat=0, cast=False)
        break
    cy(e, (-6.3, 0.55, 1.3), (0.7, 1.1, 0.7), "#f4f6fa", spec=0.4)           # su sebili
    cy(e, (-6.3, 1.5, 1.3), (0.55, 0.8, 0.55), "#9fd8ff", spec=0.7, alpha=0.85)
    bx(e, (-6.9, 1.3, -1.2), (0.4, 0.1, 3.0), "#8a5a34", mat=0)
    bx(e, (-6.9, 2.1, -1.2), (0.4, 0.1, 3.0), "#8a5a34", mat=0)
    for k in range(5):  # klasorler
        bx(e, (-6.9, 1.6, -2.2 + 0.55 * k), (0.34, 0.5, 0.4), ("#ef476f", "#118ab2", "#ffd166", "#06d6a0", "#9b5de5")[k], mat=0)
        bx(e, (-6.9, 2.4, -2.2 + 0.55 * k), (0.34, 0.5, 0.4), ("#ffd166", "#ef476f", "#06d6a0", "#118ab2", "#ffffff")[k], mat=0)
    # yazici (tezgah)
    bx(e, (-2.0, 0.95, -3.3), (2.4, 0.12, 0.8), "#c68b59", mat=0)
    for sx in (-1, 1):
        bx(e, (-2.0 + sx * 1.1, 0.45, -3.3), (0.1, 0.9, 0.7), "#6b4a2d", mat=0)
    rb(e, (-2.0, 1.25, -3.3), (1.3, 0.5, 0.6), "#e5e9ef", spec=0.3)
    bx(e, (-2.0, 1.16, -3.0), (1.0, 0.04, 0.2), "#ffffff", mat=0, cast=False)
    # bitkiler
    for (px, pz) in ((6.4, -3.0), (-6.4, 3.0)):
        cy(e, (px, 0.3, pz), (0.5, 0.6, 0.5), "#c8553d")
        for k in range(6):
            a_ = k * 1.05
            sp(e, (px + 0.3 * math.cos(a_), 0.95 + 0.12 * (k % 2), pz + 0.3 * math.sin(a_)), (0.5, 0.9, 0.45), "#3fa65b" if k % 2 else "#2f8f4a")
    # koltuk
    rb(e, (4.3, 0.55, -0.75), (3.7, 1.1, 1.5), "#2f4b6e", spec=0.15)
    rb(e, (4.3, 1.18, -0.75), (3.3, 0.2, 1.3), "#d9e2ee", spec=0.15)
    rb(e, (4.3, 1.45, 0.15), (3.7, 1.1, 0.4), "#2f4b6e", spec=0.15)
    for sx in (-1, 1):
        rb(e, (4.3 + sx * 1.95, 0.8, -0.6), (0.4, 1.6, 1.8), "#243a56", spec=0.15)
    rb(e, (5.6, 1.7, 0.1), (0.8, 0.7, 0.2), "#ffd166", spec=0.1); rb(e, (3.0, 1.7, 0.1), (0.8, 0.7, 0.2), "#e76f51", spec=0.1)
    boss_desk(e, t)

def coal_chunk(e, p, rot, s=1.0):
    G = T(*p) @ Ry(rot) @ Rx(0.2 * math.sin(rot * 2))
    e.draw("box", G @ S(0.5 * s, 0.03 * s, 0.66 * s), "#fafafa", spec=0.2)
    for q in range(3):
        e.draw("box", G @ T(0.0, 0.02 * s, (-0.2 + 0.16 * q) * s) @ S(0.34 * s, 0.01 * s, 0.03 * s), "#4a6fa5", cast=False)
    e.draw("box", G @ T(0.14 * s, 0.02 * s, 0.24 * s) @ S(0.1 * s, 0.01 * s, 0.1 * s), "#d62828", cast=False)

def phone_draw(e, t):
    p, yaw, vis = phone_state(t)
    tl = 1.45 * ease(seg(t, t_snap, t_snap + 0.35))
    bob = 0.03 * math.sin(t * 3.0)
    G = T(p[0], WY + 0.06 + bob + 0.30 * math.sin(tl), p[2]) @ Ry(yaw) @ Rz(tl)
    e.draw("box", G @ T(0, 0.06, 0) @ S(1.35, 0.12, 1.35), "#c9955c", spec=0.1)
    for sx in (-1, 1):
        e.draw("box", G @ T(sx * 0.66, 0.2, 0) @ S(0.04, 0.3, 1.35), "#b8834a", spec=0.1)
        e.draw("box", G @ T(0, 0.2, sx * 0.66) @ S(1.35, 0.3, 0.04), "#b8834a", spec=0.1)
    e.draw("box", G @ T(0, 0.26, 0.68) @ S(0.7, 0.12, 0.02), "#d62828", cast=False)
    for i in range(5):
        if coal_state(i, t) == "bag":
            coal_chunk(e, (G @ np.array([-0.3 + 0.15 * i, 0.2 + 0.03 * i, 0.15 * math.sin(i * 2.0), 1.0]))[:3], i * 0.5 + 0.3, 0.8)
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and not isinstance(st[0], str):
            coal_chunk(e, st[0] + V(0, 0.05, 0), st[1])

def n_grill(e, t):
    c = V(CARX, 0.0, CARZ)
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and isinstance(st[0], str):
            coal_chunk(e, st[1], i * 0.9 + 0.2)
    if t >= t_die:
        kk = seg(t, t_die, t_die + 1.3)
        for j in range(9):
            a = j * 0.7 + 0.3
            x = c[0] + (0.5 + 1.8 * kk) * math.cos(a) * (0.6 + 0.4 * (j % 3) / 2)
            z = c[2] + (0.5 + 1.1 * kk) * math.sin(a)
            h = max(0.05, 1.8 * math.sin(math.pi * min(1.0, kk * 1.15)) * (0.55 + 0.45 * ((j * 5) % 3) / 2))
            e.draw("sphere", T(x, DESK_Y + 0.4 + h / 2, z) @ S(0.3, h, 0.3), "#ffffff", emissive=0.5, alpha=0.6, cast=False)
    ks = pop(t, T0(4, 1) + 0.1, 0.45)
    if ks > 0.02:
        ks = max(0.06, ks)
        M = T(c[0], 2.7, c[2]) @ Rx(0.35) @ S(0.62 * ks, 0.62 * ks, 0.62 * ks)
        e.draw("box", M @ S(2.6, 1.7, 0.1), "#ffffff", spec=0.3)
        for sx in (-1, 1):
            e.draw("box", M @ T(sx * 0.62, 0.42, 0.07) @ Rz(sx * 0.62) @ S(1.55, 0.08, 0.04), "#d62828", cast=False)
        e.draw("box", M @ T(0.0, -0.1, 0.07) @ S(1.2, 0.07, 0.04), "#4a6fa5", cast=False)


# ===== Bolum 36 ozel: sinema, misir kovasi, bufe tezgahi =====
DESK_Y = 0.95
NLAND = [V(-0.9 + 0.45 * i, DESK_Y + 0.2, (0.3, -0.3, 0.1, -0.35, 0.25)[i]) for i in range(5)]
CARX, CARZ = 1.6, -7.0

def popcorn_pile(e, p, rot, s=1.0, n=5):
    P = np.asarray(p, float)
    cols = ("#fff6d6", "#ffe08a", "#fffaf0", "#ffd45e", "#fff0b8")
    for q in range(n):
        a_ = rot * 0.7 + q * 2.4
        off = V(0.13 * s * math.cos(a_) * (0.5 + 0.5 * (q % 2)), 0.06 * s * (q % 3) * 0.7, 0.13 * s * math.sin(a_))
        e.draw("sphere", T(*(P + off)) @ S(0.2 * s, 0.17 * s, 0.2 * s), cols[q % 5], spec=0.15)
    e.draw("sphere", T(*(P + V(0.07 * s, 0.1 * s, 0.03 * s))) @ S(0.06 * s, 0.05 * s, 0.06 * s), "#e0a526", cast=False)

def snack_counter(e, t):
    bx(e, (CARX, DESK_Y, CARZ), (4.6, 0.14, 2.0), "#3a2a4d", mat=0, spec=0.3)
    for sx in (-1, 1):
        bx(e, (CARX + sx * 2.15, DESK_Y / 2, CARZ), (0.16, DESK_Y, 1.9), "#2a1d3a", mat=0)
    bx(e, (CARX, DESK_Y / 2 + 0.1, CARZ + 0.9), (4.2, DESK_Y - 0.2, 0.1), "#c1272d", mat=0)
    for k in range(7):
        bx(e, (CARX - 1.8 + 0.6 * k, DESK_Y / 2 + 0.1, CARZ + 0.96), (0.28, DESK_Y - 0.25, 0.03), "#ffffff", mat=0, cast=False)
    # misir makinesi (kirmizi kasa + cam kup)
    bx(e, (CARX - 1.2, DESK_Y + 0.35, CARZ - 0.1), (1.0, 0.55, 0.9), "#d62828", mat=0, spec=0.3)
    bx(e, (CARX - 1.2, DESK_Y + 1.05, CARZ - 0.1), (1.0, 0.9, 0.9), "#dff3ff", mat=0, spec=0.7, alpha=0.35)
    for q in range(7):
        sp(e, (CARX - 1.2 + 0.28 * math.cos(q * 1.9), DESK_Y + 0.8 + 0.12 * (q % 3), CARZ - 0.1 + 0.25 * math.sin(q * 1.9)), (0.22, 0.2, 0.22), "#fff3c4")
    cy(e, (CARX - 1.2, DESK_Y + 1.62, CARZ - 0.1), (0.5, 0.12, 0.5), "#ffd166")
    bx(e, (CARX + 1.4, DESK_Y + 0.2, CARZ - 0.2), (0.7, 0.3, 0.5), "#3b4252", mat=0)
    bx(e, (CARX + 1.4, DESK_Y + 0.4, CARZ - 0.1), (0.5, 0.18, 0.05), "#6ad1ff", mat=0, emissive=0.6, cast=False)
    # menu panosu
    bx(e, (CARX, 3.2, CARZ - 1.3), (4.8, 1.8, 0.1), "#120d1c", mat=0)
    for k in range(4):
        bx(e, (CARX - 1.7 + 1.1 * k, 3.45, CARZ - 1.22), (0.8, 0.2, 0.03), ("#ffd166", "#ef476f", "#80ed99", "#6ad1ff")[k], mat=0, emissive=0.7, cast=False)
        bx(e, (CARX - 1.7 + 1.1 * k, 2.95, CARZ - 1.22), (0.8, 0.5, 0.03), ("#ef476f", "#ffd166", "#6ad1ff", "#80ed99")[k], mat=0, emissive=0.5, cast=False)
    if t >= t_die:
        for j in range(18):
            u = ease(seg(t, t_die + 0.05 * j, t_die + 0.05 * j + 0.5))
            if u <= 0.01: continue
            x = CARX + 1.9 * math.cos(j * 2.4) * (0.4 + 0.6 * ((j * 7) % 5) / 4)
            z = CARZ + 0.7 * math.sin(j * 1.7)
            y = DESK_Y + 0.12 + 0.05 * (j % 5) + 0.9 * (1 - u)
            popcorn_pile(e, (x, y, z), j * 0.9, 1.0, 4)

def room(e, t):
    e.draw("box", T(0, -0.1, -3) @ S(34, 0.2, 28), "#7a1f2b", mat=0, spec=0.1, cast=False)
    for k in range(9):
        for m in range(5):
            if (k + m) % 2 == 0:
                e.draw("box", T(-7.0 + 1.75 * k, 0.012, -4.0 + 2.0 * m) @ S(1.75, 0.02, 2.0), "#8a2735", cast=False)
    # ara bolme z=-4: kadife perde + afisler
    bx(e, (0, 1.15, -4.0), (14.6, 2.3, 0.25), "#4b2a63", mat=5)
    bx(e, (0, 2.34, -4.0), (14.6, 0.08, 0.3), "#d4af37", mat=0, spec=0.5)
    for k in range(24):
        bx(e, (-7.0 + 0.6 * k, 1.1, -3.86), (0.3, 2.0, 0.05), "#5e3580" if k % 2 else "#3d1f52", mat=0, cast=False)
    for k in range(6):
        bx(e, (-5.6 + 2.2 * k, 1.5, -3.8), (0.9, 1.2, 0.04), ("#ffd166", "#ef476f", "#6ad1ff", "#80ed99", "#ff9f1c", "#b388ff")[k], mat=0, emissive=0.35, cast=False)
    for sx in (-1, 1):
        bx(e, (sx * 7.35, 2.2, -4.0), (0.3, 4.4, 16.0), "#3a1420", mat=5, cast=False)
        for k in range(5):
            bx(e, (sx * 7.15, 2.6, 1.2 - 2.6 * k), (0.12, 0.5, 0.3), "#ffd78a", mat=0, emissive=0.9, cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (0, 2.9, 4.15), (14.6, 5.8, 0.3), "#3a1420", mat=5, cast=False)
        bx(e, (-4.0, 3.3, 3.95), (3.0, 2.0, 0.08), "#ffd166", mat=0, emissive=0.5, cast=False)
        bx(e, (2.5, 3.3, 3.95), (3.0, 2.0, 0.08), "#6ad1ff", mat=0, emissive=0.5, cast=False)
    # arka duvar: buyuk perde (ekran) + kirmizi perdeler
    bx(e, (0, 3.5, -13.0), (24, 7.0, 0.4), "#2a1020", mat=5, cast=False)
    bx(e, (0, 3.8, -12.75), (13.0, 5.6, 0.1), "#f3f6ff", mat=0, emissive=0.55, cast=False)
    for sx in (-1, 1):
        for k in range(5):
            bx(e, (sx * (7.4 + 0.7 * k), 3.6, -12.65), (0.7, 6.8, 0.2), "#a3202e" if k % 2 else "#7d1722", mat=0, cast=False)
    # film karesi (ekranda hafif bir manzara)
    bx(e, (0, 2.6, -12.68), (13.0, 0.9, 0.03), "#9ec9ff", mat=0, emissive=0.4, cast=False)
    sp(e, (3.0, 5.0, -12.66), (1.4, 1.4, 0.05), "#fff0a8", emissive=0.8, cast=False)
    # sol taraf: poster standi, su sebili yerine kola makinesi
    bx(e, (-6.3, 1.2, 1.3), (0.9, 2.4, 0.7), "#d62828", mat=0, spec=0.4)
    bx(e, (-6.3, 1.6, 1.62), (0.7, 0.9, 0.03), "#fff3c4", mat=0, emissive=0.5, cast=False)
    cy(e, (-6.3, 0.5, 2.6), (0.7, 1.0, 0.7), "#9aa5b1", spec=0.5)
    bx(e, (-5.3, 0.55, -3.2), (1.2, 1.1, 0.7), "#4b2a63", mat=0)
    for k in range(5):
        bx(e, (-6.9, 1.6, -2.2 + 0.55 * k), (0.34, 0.5, 0.4), ("#ef476f", "#118ab2", "#ffd166", "#06d6a0", "#9b5de5")[k], mat=0, emissive=0.25)
    bx(e, (-6.9, 1.3, -1.2), (0.4, 0.1, 3.0), "#d4af37", mat=0, spec=0.4)
    # sag taraf bitki/ek koltuk sirasi (arka plan)
    for (px, pz) in ((6.4, -3.0), (-6.4, 3.0)):
        cy(e, (px, 0.3, pz), (0.5, 0.6, 0.5), "#c8553d")
        for k in range(6):
            a_ = k * 1.05
            sp(e, (px + 0.3 * math.cos(a_), 0.95 + 0.12 * (k % 2), pz + 0.3 * math.sin(a_)), (0.5, 0.9, 0.45), "#3fa65b" if k % 2 else "#2f8f4a")
    # bizim sinema koltugu (kirmizi kadife)
    rb(e, (4.3, 0.55, -0.75), (3.7, 1.1, 1.5), "#b3202f", spec=0.2)
    rb(e, (4.3, 1.18, -0.75), (3.3, 0.2, 1.3), "#d23a49", spec=0.2)
    rb(e, (4.3, 1.45, 0.15), (3.7, 1.1, 0.4), "#b3202f", spec=0.2)
    for sx in (-1, 1):
        rb(e, (4.3 + sx * 1.95, 0.8, -0.6), (0.4, 1.6, 1.8), "#7d1722", spec=0.2)
    cy(e, (6.1, 1.65, -0.6), (0.24, 0.3, 0.24), "#9aa5b1", spec=0.5)
    rb(e, (5.6, 1.7, 0.1), (0.8, 0.7, 0.2), "#ffd166", spec=0.1); rb(e, (3.0, 1.7, 0.1), (0.8, 0.7, 0.2), "#e76f51", spec=0.1)
    snack_counter(e, t)

def coal_chunk(e, p, rot, s=1.0):
    popcorn_pile(e, p, rot, 1.25 * s, 5)

def phone_draw(e, t):
    p, yaw, vis = phone_state(t)
    tl = 1.45 * ease(seg(t, t_snap, t_snap + 0.35))
    bob = 0.03 * math.sin(t * 3.0)
    G = T(p[0], WY + 0.06 + bob + 0.30 * math.sin(tl), p[2]) @ Ry(yaw) @ Rz(tl)
    e.draw("cyl", G @ T(0, 0.5, 0) @ S(0.95, 1.0, 0.95), "#d62828", spec=0.35)
    for q in range(8):
        a_ = q * math.pi / 4
        e.draw("box", G @ T(0.48 * math.cos(a_), 0.5, 0.48 * math.sin(a_)) @ Ry(-a_) @ S(0.03, 0.98, 0.16), "#ffffff", cast=False)
    e.draw("cyl", G @ T(0, 1.0, 0) @ S(1.02, 0.07, 1.02), "#ffffff", spec=0.3)
    for i in range(5):
        if coal_state(i, t) == "bag":
            coal_chunk(e, (G @ np.array([-0.3 + 0.15 * i, 1.12 + 0.03 * i, 0.15 * math.sin(i * 2.0), 1.0]))[:3], i * 0.5 + 0.3, 0.8)
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and not isinstance(st[0], str):
            coal_chunk(e, st[0] + V(0, 0.05, 0), st[1])

def n_grill(e, t):
    c = V(CARX, 0.0, CARZ)
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and isinstance(st[0], str):
            coal_chunk(e, st[1], i * 0.9 + 0.2)
    if t >= t_die:
        kk = seg(t, t_die, t_die + 1.3)
        for j in range(9):
            a = j * 0.7 + 0.3
            x = c[0] + (0.5 + 1.8 * kk) * math.cos(a) * (0.6 + 0.4 * (j % 3) / 2)
            z = c[2] + (0.5 + 1.1 * kk) * math.sin(a)
            h = max(0.05, 1.8 * math.sin(math.pi * min(1.0, kk * 1.15)) * (0.55 + 0.45 * ((j * 5) % 3) / 2))
            e.draw("sphere", T(x, DESK_Y + 0.4 + h / 2, z) @ S(0.3, h, 0.3), "#fff3c4", emissive=0.5, alpha=0.6, cast=False)
    ks = pop(t, T0(4, 1) + 0.1, 0.45)
    if ks > 0.02:
        ks = max(0.06, ks)
        M = T(c[0], 2.9, c[2]) @ Rx(0.2) @ S(ks, ks, ks)
        e.draw("cyl", M @ T(0, 0, 0) @ S(1.5, 1.7, 1.5), "#d62828", spec=0.35)
        for q in range(8):
            a_ = q * math.pi / 4
            e.draw("box", M @ T(0.75 * math.cos(a_), 0, 0.75 * math.sin(a_)) @ Ry(-a_) @ S(0.05, 1.68, 0.26), "#ffffff", cast=False)
        for q in range(9):
            a_ = q * 0.7
            e.draw("sphere", M @ T(0.4 * math.cos(a_) * (0.4 + 0.6 * (q % 2)), 0.95 + 0.12 * (q % 3), 0.4 * math.sin(a_) * (0.4 + 0.6 * (q % 2))) @ S(0.55, 0.5, 0.55), "#fff3c4" if q % 2 else "#ffe08a", spec=0.15)


# ===== Bolum 41 ozel: HASTANE, portakal suyu, drone, hemsire masasi =====
BOOKC = ("#e63946", "#4f9fd1", "#2a9d8f", "#e9c46a", "#457b9d", "#9b5de5", "#6a994e")
def can_at(e, p, rot, s=1.0, lab="#e63946"):
    """portakal suyu kutusu: turuncu karton + etiket + pipet"""
    P = np.asarray(p, float)
    M = T(*P) @ Ry(rot) @ Rz(rot * 0.5)
    e.draw("rbox", M @ T(0, 0.17 * s, 0) @ S(0.30 * s, 0.34 * s, 0.24 * s), "#ff9f1c", spec=0.3)
    e.draw("box", M @ T(0, 0.18 * s, 0.121 * s) @ S(0.22 * s, 0.16 * s, 0.01 * s), "#fff6d6", cast=False)
    e.draw("box", M @ T(0, 0.18 * s, 0.13 * s) @ S(0.12 * s, 0.07 * s, 0.01 * s), lab, cast=False)
    e.draw("box", M @ T(0, 0.35 * s, 0) @ S(0.16 * s, 0.03 * s, 0.14 * s), "#e07b00", cast=False)
    e.draw("box", M @ T(0.04 * s, 0.46 * s, 0) @ Rz(-0.2) @ S(0.02 * s, 0.22 * s, 0.02 * s), "#2a9d8f", cast=False)

def popcorn_pile(e, p, rot, s=1.0, n=3):
    P = np.asarray(p, float)
    for q in range(n):
        can_at(e, P + V(0.05 * (q % 2), 0.11 * q + 0.07, 0.0), rot * 0.3 + q * 0.5, 0.95 * s, BOOKC[(q + int(P[0] * 3)) % 7])

def snack_counter(e, t):
    # ogretmen masasi + elma + kure + yazi tahtasi
    bx(e, (CARX, DESK_Y, CARZ), (4.6, 0.14, 2.0), "#c0c4c9", mat=0, spec=0.6)
    for sx in (-1, 1):
        bx(e, (CARX + sx * 2.15, DESK_Y / 2, CARZ), (0.16, DESK_Y, 1.9), "#7f5539", mat=1)
    bx(e, (CARX, DESK_Y / 2 + 0.1, CARZ + 0.9), (4.2, DESK_Y - 0.2, 0.1), "#2b78b5", mat=0)
    for k in range(3):
        bx(e, (CARX - 1.3 + 1.3 * k, DESK_Y / 2 + 0.1, CARZ + 0.96), (1.0, DESK_Y - 0.35, 0.03), "#7f5539", mat=0, cast=False)
        bx(e, (CARX - 1.3 + 1.3 * k, DESK_Y / 2 + 0.2, CARZ + 0.99), (0.2, 0.06, 0.03), "#d4af37", mat=0, spec=0.7, cast=False)
    # kure (globe)
    cy(e, (CARX + 1.6, DESK_Y + 0.12, CARZ - 0.4), (0.4, 0.06, 0.4), "#555555", spec=0.5)
    cy(e, (CARX + 1.6, DESK_Y + 0.42, CARZ - 0.4), (0.06, 0.6, 0.06), "#555555", spec=0.5)
    sp(e, (CARX + 1.6, DESK_Y + 0.55, CARZ - 0.4), (0.8, 0.5, 0.8), "#4f9fd1", spec=0.5)
    sp(e, (CARX + 1.5, DESK_Y + 0.9, CARZ - 0.1), (0.35, 0.3, 0.25), "#80b918", spec=0.3)
    # elma
    sp(e, (CARX - 1.7, DESK_Y + 0.22, CARZ - 0.4), (0.3, 0.28, 0.3), "#d62828", spec=0.6)
    bx(e, (CARX - 1.7, DESK_Y + 0.42, CARZ - 0.4), (0.03, 0.12, 0.03), "#5b3a1e", mat=0, cast=False)
    # kalemlik
    cy(e, (CARX - 0.8, DESK_Y + 0.22, CARZ - 0.5), (0.3, 0.3, 0.3), "#4f9fd1")
    for k in range(3):
        bx(e, (CARX - 0.85 + 0.07 * k, DESK_Y + 0.5, CARZ - 0.5), (0.03, 0.3, 0.03), ("#e63946", "#2a9d8f", "#ffd166")[k], mat=0, cast=False)
    # yazi tahtasi (koyu yesil) + tebesir yazilari + cerceve
    bx(e, (CARX, 3.2, CARZ - 1.3), (5.4, 2.2, 0.1), "#2b2d42", mat=0)
    for sx in (-1, 1):
        bx(e, (CARX + sx * 2.72, 3.2, CARZ - 1.27), (0.1, 2.3, 0.1), "#7f5539", mat=1, cast=False)
    bx(e, (CARX, 4.33, CARZ - 1.27), (5.5, 0.1, 0.1), "#7f5539", mat=1, cast=False)
    bx(e, (CARX, 2.07, CARZ - 1.25), (5.5, 0.1, 0.18), "#7f5539", mat=1, cast=False)
    for k, (w_, y_) in enumerate(((2.6, 3.85), (1.8, 3.45), (3.1, 3.05), (1.2, 2.65))):
        bx(e, (CARX - 1.2 + w_ / 2 - 0.4, y_, CARZ - 1.2), (w_, 0.09, 0.02), "#f1faee", mat=0, emissive=0.35, cast=False)
    bx(e, (CARX + 1.6, 3.8, CARZ - 1.2), (0.7, 0.7, 0.02), "#ffd166", mat=0, emissive=0.35, cast=False)
    if t >= t_die:
        for j in range(18):
            u = ease(seg(t, t_die + 0.05 * j, t_die + 0.05 * j + 0.5))
            if u <= 0.01: continue
            x = CARX + 1.9 * math.cos(j * 2.4) * (0.4 + 0.6 * ((j * 7) % 5) / 4)
            z = CARZ + 0.7 * math.sin(j * 1.7)
            y = DESK_Y + 0.12 + 0.05 * (j % 5) + 0.9 * (1 - u)
            popcorn_pile(e, (x, y, z), j * 0.9, 1.0, 3)

LOCK = ("#3a6ea5", "#2a9d8f", "#e9c46a", "#2b78b5", "#6a994e", "#9b5de5")
def shelf_wall(e, cx, cz, w, h, axis, seed, face):
    """dolap/pano duvari (adi eski): renkli okul dolaplari + havalandirma + kol"""
    n = int(w / 0.9)
    for k in range(n):
        off = -w / 2 + 0.45 + k * 0.9
        col = LOCK[(k + seed) % 6]
        if axis == "x":
            pos = (cx + off, h * 0.45, cz + face * 0.2); sc = (0.82, h * 0.9, 0.4)
            hp = (cx + off + 0.25, h * 0.45, cz + face * 0.42); hs = (0.06, 0.3, 0.05)
            vp = (cx + off, h * 0.78, cz + face * 0.42); vs = (0.5, 0.2, 0.03)
        else:
            pos = (cx + face * 0.2, h * 0.45, cz + off); sc = (0.4, h * 0.9, 0.82)
            hp = (cx + face * 0.42, h * 0.45, cz + off + 0.25); hs = (0.05, 0.3, 0.06)
            vp = (cx + face * 0.42, h * 0.78, cz + off); vs = (0.03, 0.2, 0.5)
        bx(e, pos, sc, col, mat=0, cast=False)
        bx(e, hp, hs, "#d9d9d9", mat=0, spec=0.6, cast=False)
        bx(e, vp, vs, "#1b1b1b", mat=0, cast=False)

def room(e, t):
    # zemin: acik ahsap parke + mavi hali seridi
    e.draw("box", T(0, -0.1, -3) @ S(34, 0.2, 28), "#dbe9ee", mat=1, spec=0.2, cast=False)
    e.draw("box", T(1.2, 0.012, -3.2) @ S(12.5, 0.02, 10.0), "#4d8f94", cast=False)
    e.draw("box", T(1.2, 0.02, -3.2) @ S(11.7, 0.02, 9.2), "#6fb3b8", cast=False)
    # ara bolme z=-4: alcak dolap sirasi
    bx(e, (0, 1.15, -4.0), (14.6, 2.3, 0.4), "#3a7a82", mat=0)
    bx(e, (0, 2.34, -4.0), (14.9, 0.1, 0.55), "#9c6644", mat=1, spec=0.4)
    for k in range(13):
        bx(e, (-6.6 + 1.1 * k, 1.15, -3.78), (0.95, 2.1, 0.06), LOCK[k % 6], mat=0, cast=False)
        bx(e, (-6.6 + 1.1 * k + 0.32, 1.15, -3.72), (0.06, 0.4, 0.05), "#d9d9d9", mat=0, spec=0.6, cast=False)
        bx(e, (-6.6 + 1.1 * k, 1.85, -3.72), (0.5, 0.2, 0.03), "#1b1b1b", mat=0, cast=False)
    # yan duvarlar + dolaplar + pencere
    for sx in (-1, 1):
        bx(e, (sx * 7.35, 2.2, -4.0), (0.3, 4.4, 16.0), "#e6f2f0", mat=5, cast=False)
        shelf_wall(e, sx * 7.0, -4.0, 12.0, 2.6, "z", 11 + sx, -sx)
        for k in range(3):
            bx(e, (sx * 7.17, 3.5, 1.0 - 4.2 * k), (0.06, 1.2, 1.6), "#bde0fe", mat=0, emissive=0.8, cast=False)
            bx(e, (sx * 7.14, 3.5, 1.0 - 4.2 * k), (0.05, 1.2, 0.06), "#f1e8cf", mat=0, cast=False)
            bx(e, (sx * 7.14, 3.5, 1.0 - 4.2 * k), (0.05, 0.06, 1.6), "#f1e8cf", mat=0, cast=False)
    if ZEYE[0] < 3.6:
        bx(e, (0, 2.9, 4.15), (14.6, 5.8, 0.3), "#f1e8cf", mat=5, cast=False)
        bx(e, (-4.0, 3.3, 3.95), (3.0, 2.0, 0.08), "#ffd166", mat=0, emissive=0.5, cast=False)
        bx(e, (2.5, 3.3, 3.95), (3.0, 2.0, 0.08), "#6ad1ff", mat=0, emissive=0.5, cast=False)
    # arka duvar: pencereler + dunya haritasi + saat
    bx(e, (0, 3.5, -13.0), (24, 7.0, 0.4), "#e6f2f0", mat=5, cast=False)
    for k in range(3):
        bx(e, (-8.0 + 7.0 * k + (0 if k < 2 else 1.5), 3.6, -12.7), (2.6, 2.6, 0.08), "#bde0fe", mat=0, emissive=0.8, cast=False)
        bx(e, (-8.0 + 7.0 * k + (0 if k < 2 else 1.5), 3.6, -12.64), (0.07, 2.6, 0.05), "#f1e8cf", mat=0, cast=False)
        bx(e, (-8.0 + 7.0 * k + (0 if k < 2 else 1.5), 3.6, -12.64), (2.6, 0.07, 0.05), "#f1e8cf", mat=0, cast=False)
    bx(e, (5.2, 4.0, -12.6), (2.4, 1.5, 0.05), "#2a9d8f", mat=0, emissive=0.3, cast=False)
    for (qx, qy, qw, qh) in ((4.6, 4.2, 0.9, 0.5), (5.5, 3.8, 0.7, 0.6), (5.0, 3.5, 0.5, 0.2)):
        bx(e, (qx, qy, -12.57), (qw, qh, 0.04), "#e9c46a", mat=0, cast=False)
    cy(e, (8.6, 4.6, -12.5), (0.9, 0.08, 0.9), "#ffffff", spec=0.3)
    bx(e, (0.0, 4.6, -12.55), (1.7, 0.5, 0.05), "#e63946", mat=0, emissive=0.3, cast=False)
    bx(e, (0.0, 4.6, -12.55), (0.5, 1.7, 0.05), "#e63946", mat=0, emissive=0.3, cast=False)
    # sol on: kosedeki sira + cop kutusu + sirt cantasi
    for (qx, qz, qr) in ((-6.0, 2.2, 0.0), (-6.0, -0.6, 0.0)):
        bx(e, (qx, 0.85, qz), (1.3, 0.1, 0.9), "#d9a066", mat=1, spec=0.3)
        for sx in (-1, 1):
            for sz in (-1, 1):
                bx(e, (qx + sx * 0.55, 0.4, qz + sz * 0.35), (0.07, 0.8, 0.07), "#555d66", mat=0, spec=0.5)
        bx(e, (qx + 0.95, 0.5, qz), (0.7, 0.07, 0.7), "#3d5a80", mat=0)
        bx(e, (qx + 1.28, 0.8, qz), (0.07, 0.6, 0.7), "#3d5a80", mat=0)
    cy(e, (-6.4, 0.45, -2.2), (0.6, 0.9, 0.6), "#6b7280", spec=0.4)
    for (px, pz) in ((6.4, -3.0), (-6.4, 3.8)):
        cy(e, (px, 0.3, pz), (0.5, 0.6, 0.5), "#c8553d")
        for k in range(6):
            a_ = k * 1.05
            sp(e, (px + 0.3 * math.cos(a_), 0.95 + 0.12 * (k % 2), pz + 0.3 * math.sin(a_)), (0.5, 0.9, 0.45), "#3fa65b" if k % 2 else "#2f8f4a")
    # bizim puf koltuk (turuncu) + kucuk sira + lamba
    rb(e, (4.3, 0.55, -0.75), (3.7, 1.1, 1.5), "#4f9fd1", spec=0.3)
    rb(e, (4.3, 1.18, -0.75), (3.3, 0.2, 1.3), "#7fbbe3", spec=0.3)
    rb(e, (4.3, 1.45, 0.15), (3.7, 1.1, 0.4), "#4f9fd1", spec=0.3)
    for sx in (-1, 1):
        rb(e, (4.3 + sx * 1.95, 0.8, -0.6), (0.4, 1.6, 1.8), "#2b78b5", spec=0.3)
    cy(e, (6.1, 1.65, -0.6), (0.24, 0.3, 0.24), "#2a9d8f", spec=0.6)
    rb(e, (5.6, 1.7, 0.1), (0.8, 0.7, 0.2), "#ffd166", spec=0.1); rb(e, (3.0, 1.7, 0.1), (0.8, 0.7, 0.2), "#2b78b5", spec=0.1)
    snack_counter(e, t)

def coal_chunk(e, p, rot, s=1.0):
    can_at(e, p, rot, 1.0 * s, BOOKC[int(abs(p[0]) * 7 + abs(rot) * 3) % 7])

def phone_draw(e, t):
    """kitap arabasi (ahsap) + tekerlek"""
    p, yaw, vis = phone_state(t)
    tl = 1.45 * ease(seg(t, t_snap, t_snap + 0.35))
    bob = 0.03 * math.sin(t * 3.0)
    G = T(p[0], WY + 0.16 + bob + 0.30 * math.sin(tl), p[2]) @ Ry(yaw) @ Rz(tl)
    WD = "#9aa0a6"
    e.draw("rbox", G @ T(0, 0.04, 0) @ S(1.15, 0.08, 0.75), WD, spec=0.3)
    for sz in (-1, 1):
        e.draw("rbox", G @ T(0, 0.3, sz * 0.36) @ S(1.15, 0.5, 0.05), WD, spec=0.3)
    for sx in (-1, 1):
        e.draw("rbox", G @ T(sx * 0.55, 0.3, 0) @ S(0.05, 0.5, 0.75), WD, spec=0.3)
    for sx in (-1, 1):
        for sz in (-1, 1):
            e.draw("cyl", G @ T(sx * 0.45, -0.1, sz * 0.3) @ Rx(math.pi / 2) @ S(0.2, 0.06, 0.2), "#222831", spec=0.3)
    e.draw("rbox", G @ T(0, 0.78, 0) @ S(1.0, 0.07, 0.07), "#f4d35e", spec=0.6)
    for sx in (-1, 1):
        e.draw("rbox", G @ T(sx * 0.5, 0.52, 0) @ S(0.07, 0.5, 0.07), "#c9a227", spec=0.6)
    for i in range(5):
        if coal_state(i, t) == "bag":
            can_at(e, (G @ np.array([-0.38 + 0.19 * i, 0.3 + 0.02 * i, 0.12 * math.sin(i * 2.0), 1.0]))[:3], i * 0.5 + 0.3, 0.8, BOOKC[i % 7])
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and not isinstance(st[0], str):
            coal_chunk(e, st[0] + V(0, 0.05, 0), st[1])

def fan_draw(e, t):
    """drone (fan_draw adini korur): kalkar, rüzgar eser, sular savrulur"""
    k = pop(t, t_v0 - 0.45, 0.4)
    if k <= 0.02: return
    s = min(1.0, k)
    G0 = T(*FANP) @ S(s, s, s)
    hover = 1.15 + 0.07 * math.sin(t * 5.0)
    tilt = 0.0
    if t >= t_blow:
        dt = t - t_blow
        tilt = -0.38 * ease(seg(t, t_blow, t_blow + 0.15)) * math.exp(-3.5 * max(0.0, dt - 0.15))
    B = G0 @ T(0, hover, 0) @ Rz(tilt)
    e.draw("rbox", B @ S(1.0, 0.26, 1.0), "#2b2d42", spec=0.4)
    e.draw("rbox", B @ T(0, 0.15, 0) @ S(0.6, 0.12, 0.6), "#e63946", spec=0.5)
    e.draw("sphere", B @ T(0, -0.12, 0.5) @ S(0.22, 0.22, 0.22), "#111111", spec=0.8)
    e.draw("sphere", B @ T(0, -0.12, 0.6) @ S(0.08, 0.08, 0.06), "#6ad1ff", emissive=0.8, cast=False)
    for a_ in (math.pi / 4, -math.pi / 4):
        e.draw("rbox", B @ Ry(a_) @ S(2.5, 0.07, 0.11), "#444b55", spec=0.3)
    for cx_, cz_ in ((0.88, 0.88), (-0.88, 0.88), (0.88, -0.88), (-0.88, -0.88)):
        e.draw("cyl", B @ T(cx_, 0.06, cz_) @ S(0.22, 0.2, 0.22), "#1f2933", spec=0.4)
        ph = t * 38.0 + cx_ * 3 + cz_
        e.draw("rbox", B @ T(cx_, 0.2, cz_) @ Ry(ph) @ S(1.05, 0.02, 0.09), "#111111", cast=False)
        e.draw("rbox", B @ T(cx_, 0.2, cz_) @ Ry(ph + 1.57) @ S(1.05, 0.02, 0.09), "#111111", cast=False)
        e.draw("cyl", B @ T(cx_, 0.2, cz_) @ S(1.1, 0.01, 1.1), "#9ad1ff", alpha=0.22, cast=False)
    for sx in (-1, 1):
        e.draw("rbox", B @ T(sx * 0.45, -0.28, 0) @ S(0.06, 0.06, 0.8), "#444b55", spec=0.3)

def n_grill(e, t):
    c = V(CARX, 0.0, CARZ)
    for i in range(5):
        st = coal_state(i, t)
        if isinstance(st, tuple) and isinstance(st[0], str):
            coal_chunk(e, st[1], i * 0.9 + 0.2)
    if t >= t_die:
        kk = seg(t, t_die, t_die + 1.3)
        for j in range(9):
            a = j * 0.7 + 0.3
            x = c[0] + (0.5 + 1.8 * kk) * math.cos(a) * (0.6 + 0.4 * (j % 3) / 2)
            z = c[2] + (0.5 + 1.1 * kk) * math.sin(a)
            h = max(0.05, 1.6 * math.sin(math.pi * min(1.0, kk * 1.15)) * (0.55 + 0.45 * ((j * 5) % 3) / 2))
            e.draw("sphere", T(x, DESK_Y + 0.4 + h / 2, z) @ S(0.28, h, 0.28), "#fff6d6", emissive=0.5, alpha=0.5, cast=False)
    ks = pop(t, T0(4, 1) + 0.1, 0.45)
    if ks > 0.02:
        ks = max(0.06, ks)
        M = T(c[0], 2.9, c[2]) @ Rx(0.25) @ Ry(0.4) @ S(ks, ks, ks)
        e.draw("rbox", M @ T(0, 0.2, 0) @ S(1.5, 1.7, 1.2), "#ff9f1c", spec=0.3)
        e.draw("box", M @ T(0, 0.2, 0.61) @ S(1.1, 0.8, 0.03), "#fff6d6", cast=False)
        e.draw("box", M @ T(0, 0.2, 0.64) @ S(0.6, 0.35, 0.03), "#e63946", cast=False)
        e.draw("box", M @ T(0, 1.07, 0) @ S(0.8, 0.12, 0.7), "#e07b00", cast=False)
        e.draw("box", M @ T(0.2, 1.5, 0) @ Rz(-0.2) @ S(0.09, 0.9, 0.09), "#2a9d8f", cast=False)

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
put(fx, sfx_whoosh(1.6), T0(0, 0) + 0.1, 0.4)
put(fx, sfx_boing(), T0(0, 2) + 0.2, 0.5)
put(fx, sfx_whoosh(0.6), t_rope, 0.5)
put(fx, sfx_twang(), t_pull0, 0.6)
put(fx, sfx_slap(0.3), t_pull0 + 0.5, 0.5)
put(fx, sfx_thud(0.8), t_snap, 0.7)
put(fx, sfx_fan(S4_ - t_v0), t_v0, 0.6)
put(fx, sfx_bump(0.5), t_touch, 0.4)
put(fx, sfx_bump(0.3), t_die - 0.1, 0.5)
for _i in range(5):
    put(fx, sfx_pop(), t_blow + 0.14 * _i, 0.6); put(fx, sfx_slap(0.2), t_blow + 1.3 + 0.14 * _i, 0.4)
put(fx, sfx_whoosh(1.0), t_die, 0.7); put(fx, sfx_boing(), t_die + 0.2, 0.5)
put(fx, sfx_tada(), T0(4, 0) + 0.1, 0.7)
put(fx, sfx_ding(880, 0.5), T0(4, 1) + 0.2, 0.6)
put(fx, sfx_ding(660, 0.7), T0(4, 1) + 0.7, 0.6)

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
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=open("/tmp/hastane/ffmpeg.err", "w"))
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

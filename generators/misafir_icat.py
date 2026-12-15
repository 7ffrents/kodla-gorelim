"""Bolum 29 (3B, komedi, zincirleme): "Misafir 2 dakikaya kapida, ev copluk: kalkmadan nasil temizlersin?"
Zincir: robot supurge (yavas) -> halaya ip, hali kivrilir cop altina supurulur -> supurge halinin altinda kalir, zil -> gelen kargocuymus.
Oyun gibi gercek 3B: iki odali ev, her cekimde surekli hareket eden kamera. Karakter man3d.Man (CC0, calisma zamaninda indirilir).
Kullanim: python misafir_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png] [--stills t1,t2 onek]
Kisim: mutfak_icat.py dosyasindan python ile turetilmistir (mk_salon)."""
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
Path("/tmp/misafir").mkdir(exist_ok=True)
TMP = Path("/tmp/misafir_tts"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 29
RW, RH = (540, 960) if PREV else (1080, 1920)


SCRIPT = [
    ["Misafir *iki dakikaya* kapıda,", "ev *çöplük,* sen *kanepedesin.*", "Kalkmak? *Asla.*"],
    ["O zaman _robot süpürgeyi_ gönderirsin.", "Süpürge *koşar,* ama", "tek tek toplar, iş *bitmez.*"],
    ["O zaman _halıya_ ip bağlarsın.", "Çekince halı *kıvrılır,*", "çöpler *altına* süpürülür."],
    ["Ama süpürge de *altında* kaldı,", "halı *tümsek* oldu,", "ve *zil* çalıyor!"],
    ["Tebrikler! _Halının altına süpürmeyi_ icat ettin.", "Ama gelen *kargocuymuş.*", "Sen olsan ne icat ederdin? Yorumlara yaz."],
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

TITLES = ["SORUN: EV ÇÖPLÜK", "ÇÖZÜM 1: SÜPÜRGE", "ÇÖZÜM 2: HALI", "SORUN: SÜPÜRGE KAYIP", "SONUÇ"]
SUBS = ["misafir iki dakikaya kapıda", "tek tek topluyor, çok yavaş", "halının altına süpürüyoruz", "halı tümsek oldu, zil çalıyor", "gelen misafir değil, kargocuymuş"]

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
    nb = trash_count(t)
    col = (74, 222, 128) if nb == 0 else ((255, 190, 70) if nb < 7 else (255, 90, 90))
    d.rounded_rectangle((250, 290, 830, 372), 22, fill=(20, 24, 44), outline=col, width=5)
    center(d, 298, f"YERDEKİ ÇÖP: {nb}", fnt(50), col, x0=250, x1=830, stroke=2)
    overlays(d, t, e)
    caption(d, t)
    if t > TOTAL - 3.4:
        center(d, 1292, "YARIN 06:00 · BÖLÜM 30", fnt(50), (56, 189, 248), stroke=3)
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
    eng.begin(eye, tgt, fov, "#2a2438")
    eng.prog["fogd"].value = 60.0
    world(t)
    im = Image.fromarray(post(eng.end()))
    if PREV:
        im = im.resize((W, H), Image.LANCZOS)
    im = dark_fx(im, t, eng)
    return hud(im, t, eng)

# ===== Bolum 29 ozel: salon + halı + çöp + robot süpürge + kargo =====
MX = 4.3
MW = T(4.3, 0, -0.75) @ Ry(math.pi)
Mw_man = MW
HEAD = V(4.3, 2.6, -0.75)
def sparks(*a, **k): pass
def tv_draw(e, t): pass
DIRT = [(1.7, -1.9), (2.55, -1.8), (2.0, -2.7), (2.8, -2.9), (1.5, -1.2), (2.2, -0.9), (1.9, -3.3), (2.6, -2.3), (2.2, -1.5), (1.6, -2.4)]
PICK = [1, 8, 0, 5]          # supurgenin topladigi (sirayla)
RUGX0, RUGX1 = 1.4, 7.2
LXF = 3.1                    # halinin kivrilip durdugu x
t_v0 = T0(1, 0) + 0.5
t_vend = T0(2, 0) + 0.2
t_rope = T0(2, 0) + 0.9
t_pull0 = T0(2, 1) - 0.1
t_pull1 = T0(2, 2) + 1.1
def Lx(t): return RUGX0 + (LXF - RUGX0) * ease(seg(t, t_pull0, t_pull1))
def t_lx(x):
    tt = t_pull0
    while tt < t_pull1 and Lx(tt) < x: tt += 0.01
    return tt
# supurge: gezi noktalari
VST = (1.9, 0.6)
def pick_t(j): return t_v0 + 0.9 + (t_vend - t_v0 - 1.3) * (j + 1) / len(PICK)
VW = [(VST, t_v0)] + [(DIRT[PICK[j]], pick_t(j)) for j in range(len(PICK))]
VREST = V(1.9, 0.26, -1.25)
t_eat = t_lx(VREST[0] + 0.3)
GONE = {}
for k in range(len(DIRT)):
    if k in PICK: GONE[k] = pick_t(PICK.index(k))
    else: GONE[k] = t_lx(DIRT[k][0] + 0.15)
def trash_count(t): return sum(1 for k in range(len(DIRT)) if t < GONE[k])
def books_on_floor(t): return trash_count(t)
BUMP = [(3.2, 0.9), (4.2, 1.35), (5.3, 0.8), (6.2, 1.4), (5.0, 1.7), (3.6, 1.5), (4.6, 1.0)]
def bump_pos(t):
    u = max(0.0, t - t_eat - 0.15) * 0.55
    n = len(BUMP) - 1; u = min(u, n - 0.001)
    i = int(u); k = ease(u - i)
    return V(lerp(BUMP[i][0], BUMP[i + 1][0], k), 0.0, lerp(BUMP[i][1], BUMP[i + 1][1], k))
def vac_state(t):
    if t < t_v0: return V(VST[0], 0.26, VST[1]), math.pi, 0.0
    if t < pick_t(len(PICK) - 1) + 0.05:
        for j in range(len(VW) - 1):
            if t <= VW[j + 1][1]:
                (xa, za), ta = VW[j]; (xb, zb), tb = VW[j + 1]
                u = ease(seg(t, ta + 0.0, tb - 0.0))
                yaw = math.atan2(-(zb - za), xb - xa)
                return V(lerp(xa, xb, u), 0.26, lerp(za, zb, u)), yaw, 1.0
    if t < t_eat:
        last = DIRT[PICK[-1]]
        u = ease(seg(t, pick_t(len(PICK) - 1), pick_t(len(PICK) - 1) + 1.0))
        return V(lerp(last[0], VREST[0], u), 0.26, lerp(last[1], VREST[2], u)), math.pi + 0.3 * math.sin(t * 5), 2.0
    return VREST, math.pi, 3.0
def vac_draw(e, t):
    if t >= t_eat + 0.1: return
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
# ---- hali
def rug_draw(e, t):
    lx = Lx(t)
    r = max(0.08, (RUGX1 - lx) / (RUGX1 - RUGX0)); cx = (lx + RUGX1) / 2
    for (c, h, w, d_, col) in [("a", 0.04, 5.8, 5.0, "#2a9d8f"), ("b", 0.08, 5.2, 4.4, "#e9c46a"), ("c", 0.10, 4.4, 3.6, "#2a9d8f")]:
        cy(e, (cx, h + (0.0 if t < t_pull0 else 0.015 * (1 - r)), -0.6), (w * r, 0.05 if c == "a" else 0.02, d_), col, mat=3, spec=0.0, cast=False)
    pk = ease(seg(t, t_pull0, t_pull1))
    if pk > 0.02:
        dm = 0.62 * pk
        e.draw("cyl", T(lx + 0.15, dm / 2, -0.6) @ Rx(math.pi / 2) @ S(dm, 4.2 * min(1.0, pk * 2.5), dm), "#2a9d8f", mat=3, spec=0.1)
        e.draw("cyl", T(lx + 0.15, dm / 2, -0.6) @ Rx(math.pi / 2) @ S(dm * 0.7, 4.22 * min(1.0, pk * 2.5), dm * 0.7), "#e9c46a", mat=3, spec=0.1, cast=False)
    # supurge halinin altinda: tumsek
    if t >= t_eat + 0.1:
        bp = bump_pos(t); wob = 0.04 * math.sin(t * 17)
        e.draw("sphere", T(bp[0], 0.14 + wob, bp[2]) @ S(0.95, 0.34, 0.95), "#e9c46a", mat=3, spec=0.1)
        if t < T0(4, 1):
            e.draw("sphere", T(bp[0] + 0.0, 0.34 + wob, bp[2]) @ S(0.12, 0.05, 0.12), "#ff4d4d", emissive=1.0, cast=False)
# ---- cop
def trash(e, k, p, sc=1.0, y0=0.13):
    kind = k % 5; yaw = 0.7 * k
    G = T(p[0], y0, p[2]) @ Ry(yaw) @ S(sc, sc, sc)
    if kind == 0: e.draw("rbox", G @ T(0, 0.05, 0) @ S(0.4, 0.1, 0.2), "#ef476f", spec=0.1)
    elif kind == 1: e.draw("cyl", G @ T(0, 0.14, 0) @ S(0.2, 0.28, 0.2), "#8d99ae", spec=0.5)
    elif kind == 2:
        e.draw("rbox", G @ T(0, 0.05, 0) @ S(0.55, 0.1, 0.55), "#f4e3c1", spec=0.1); e.draw("rbox", G @ T(0, 0.11, 0) @ S(0.4, 0.02, 0.1), "#c1121f", cast=False)
    elif kind == 3: e.draw("rbox", G @ T(0, 0.05, 0) @ S(0.45, 0.09, 0.14), "#ffd166", spec=0.1)
    else: e.draw("rbox", G @ T(0, 0.04, 0) @ S(0.34, 0.07, 0.44), "#06d6a0", spec=0.3)
def dirt(e, t):
    for k, (x, z) in enumerate(DIRT):
        g = GONE[k]
        if t >= g + 0.3: continue
        if k in PICK and t >= g - 0.05:
            s = seg(t, g - 0.05, g + 0.25); vp = vac_state(t)[0]
            trash(e, k, V(lerp(x, vp[0], ease(s)), 0, lerp(z, vp[2], ease(s))), max(0.05, 1 - s), 0.13 + 0.25 * s)
            continue
        if k not in PICK and t >= g:
            s = seg(t, g, g + 0.3); trash(e, k, V(x + 0.3 * s, 0, z), max(0.05, 1 - s)); continue
        # halinin kivrimi ustune gelmesin
        trash(e, k, V(x, 0, z))
# ---- ip
def hand_pos(t):
    k = ease(seg(t, t_pull0 - 0.3, t_pull1))
    return V(3.95, 2.55, -1.2) + V(-0.15, -0.05, 0.1) * k
def rope_draw(e, t):
    if t < t_rope or t >= T0(3, 0): return
    p0 = hand_pos(t); p1 = V(Lx(t) + 0.2, 0.2, -1.2)
    pull = ease(seg(t, t_pull0 - 0.3, t_pull1)); sag = 0.55 * (1 - pull) + 0.08
    k = max(0.03, pop(t, t_rope, 0.3)); prev = p0
    for i in range(1, 17):
        u = i / 16.0
        p = lerp_v(p0, p1, u) + V(0, -sag * 4 * u * (1 - u), 0)
        if u <= k: line(e, prev, p, 0.025, "#e0b25a")
        prev = p
# ---- kargo kutusu
BOXP = V(6.3, 0.0, 1.35)
def box_draw(e, t):
    t0 = T0(4, 1) + 0.1
    if t < t0: return
    k = max(0.03, pop(t, t0, 0.45))
    G = T(BOXP[0], 0.36 * k, BOXP[2]) @ Ry(0.3) @ S(k, k, k)
    e.draw("rbox", G @ S(0.95, 0.72, 0.75), "#c8955a", spec=0.1)
    e.draw("rbox", G @ T(0, 0.37, 0) @ S(0.2, 0.02, 0.76), "#e8d9b0", cast=False)
    e.draw("rbox", G @ T(0.2, 0.1, 0.38) @ S(0.3, 0.2, 0.02), "#ffffff", cast=False)
def clock_draw(e, t):
    dirt(e, t); vac_draw(e, t); box_draw(e, t)
def blanket_draw(e, t): rope_draw(e, t)
def blanket_on(e, t): pass
def lamp_ang(t): return 0.0
def lamp_draw(e, t): pass
def darkness(t): return 0.0
def set_arms(t):
    TB_L = V(4.5, 2.45, -1.35); TB_R = V(3.95, 2.45, -1.35)
    L_t, R_t = TB_L, TB_R
    face = 0.1; eyes = 0.9; head = 0.0
    if t < scene_start[1]:
        face = -0.5; eyes = 1.0; head = 0.10 * math.sin(t * 3)
    elif t < scene_start[2]:
        face = 0.3; eyes = 1.2
    elif t < T0(3, 0):
        face = 0.5; eyes = 1.3
        if t >= t_rope - 0.2: R_t = hand_pos(t)
    elif t < scene_start[4]:
        face = -0.7; eyes = 1.5; head = 0.25 * math.sin(t * 14)
        L_t = V(4.6, 2.9, -0.9); R_t = V(4.0, 2.9, -0.9)
    else:
        face = 0.8; eyes = 0.7
    return dict(L=L_t, R=R_t, face=face, eyes=eyes, head=head)
def overlays(d, t, e):
    s_ = sc_of(t)
    vp = vac_state(t)[0]
    if s_ == 0:
        if T0(0, 1) + 0.1 < t < T0(0, 2) + 0.2:
            tag(d, e, V(2.2, 0.3, -2.0), "ÇÖP", t, T0(0, 1) + 0.2, off=(120, -240), col=(255, 190, 70), size=48)
        if t > T0(0, 2):
            bang(d, e, HEAD + V(0, 0.9, 0), t, T0(0, 2) + 0.3, off=(110, 0))
    elif s_ == 1:
        if T0(1, 0) + 0.4 < t < T0(1, 1) + 0.5:
            tag(d, e, vp + V(0, 0.4, 0), "ROBOT SÜPÜRGE", t, T0(1, 0) + 0.5, off=(80, -250), size=44)
        if T0(1, 2) < t < scene_start[2] + 0.5:
            readout(d, e, vp + V(0, 0.5, 0), "ÇOK YAVAŞ", RED, t, T0(1, 2), off=(0, -120), size=36)
    elif s_ == 2:
        if t_rope < t < t_pull0 + 0.8:
            tag(d, e, hand_pos(t) + V(0, 0.1, 0), "İP", t, t_rope + 0.1, off=(40, -220), size=46)
        if t >= T0(2, 1) + 0.3:
            tag(d, e, V(Lx(t) + 0.2, 0.3, -0.6), "HALI", t, T0(2, 1) + 0.3, off=(-60, -230), col=(80, 240, 160), size=44)
    elif s_ == 3:
        bp = bump_pos(t)
        if t >= t_eat:
            bang(d, e, bp + V(0, 0.8, 0), t, t_eat + 0.3, off=(110, 0))
            readout(d, e, bp + V(0, 0.4, 0), "SÜPÜRGE ALTINDA", RED, t, t_eat + 0.5, off=(0, -190), size=36)
    else:
        if T0(4, 0) < t < T0(4, 1):
            tag(d, e, V(3.2, 0.3, -1.5), "ÇÖP GİZLENDİ", t, T0(4, 0) + 0.2, off=(60, -230), col=(80, 240, 160), size=44)
        if t > T0(4, 1) + 0.3:
            tag(d, e, BOXP + V(0, 0.8, 0), "KARGO", t, T0(4, 1) + 0.4, off=(-30, -230), col=(255, 190, 70), size=50)
S1_, S2_, S3_, S4_ = scene_start[1], scene_start[2], scene_start[3], scene_start[4]
SHOTS = [
    (0.0, wp_shot([(0.0, (6.4, 4.7, 2.8), (4.3, 2.0, -1.0), 56), (T0(0, 1), (5.9, 4.4, 2.3), (4.0, 1.8, -1.2), 52)])),
    (T0(0, 1) - 0.05, wp_shot([(T0(0, 1), (0.6, 3.6, 2.5), (2.2, 0.2, -1.9), 62), (T0(0, 2), (1.0, 3.3, 2.0), (2.2, 0.2, -2.0), 56)])),
    (T0(0, 2) - 0.05, wp_shot([(T0(0, 2), (6.0, 4.0, 0.9), (4.3, 2.5, -0.9), 52), (S1_, (5.7, 4.1, 0.7), (4.3, 2.5, -0.9), 50)])),
    (S1_, wp_shot([(S1_, (0.5, 3.9, 2.7), (2.0, 0.2, -1.6), 64), (T0(1, 2), (0.9, 3.4, 2.1), (2.1, 0.2, -1.6), 60), (S2_, (1.1, 3.2, 1.8), (2.1, 0.2, -1.7), 56)])),
    (S2_, wp_shot([(S2_, (6.2, 4.1, 0.8), (4.0, 2.2, -1.2), 56), (t_pull0, (5.6, 3.9, 0.5), (3.9, 2.0, -1.2), 54)])),
    (t_pull0 - 0.05, wp_shot([(t_pull0 - 0.05, (0.6, 3.7, 2.6), (2.5, 0.2, -1.6), 62), (t_pull1, (1.0, 3.5, 2.2), (2.8, 0.2, -1.6), 58), (S3_, (1.3, 3.4, 2.2), (3.0, 0.2, -1.2), 56)])),
    (S3_, wp_shot([(S3_, (2.6, 3.6, 3.5), (4.4, 0.2, 0.8), 60), (T0(3, 2) - 0.1, (2.9, 3.3, 3.0), (4.8, 0.2, 1.0), 56)])),
    (T0(3, 2) - 0.1, wp_shot([(T0(3, 2) - 0.1, (6.0, 4.1, 1.0), (4.3, 2.5, -0.9), 54), (S4_, (5.9, 4.1, 0.9), (4.3, 2.5, -0.9), 52)])),
    (S4_, wp_shot([(S4_, (0.6, 3.6, 2.5), (2.4, 0.2, -1.9), 62), (T0(4, 1) - 0.1, (1.0, 3.4, 2.1), (2.4, 0.2, -1.9), 58)])),
    (T0(4, 1) - 0.1, wp_shot([(T0(4, 1) - 0.1, (3.2, 3.6, 3.7), (5.8, 0.4, 1.3), 58), (T0(4, 2) - 0.1, (3.6, 3.4, 3.4), (6.0, 0.4, 1.3), 54)])),
    (T0(4, 2) - 0.1, wp_shot([(T0(4, 2) - 0.1, (5.2, 4.2, 0.8), (4.3, 2.5, -1.2), 58), (TOTAL - 0.1, (4.8, 4.3, 0.9), (4.3, 2.5, -1.2), 64)])),
]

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
put(fx, sfx_fan(t_vend - t_v0), t_v0, 0.5)
for _j in range(len(PICK)): put(fx, sfx_pop(), pick_t(_j), 0.7)
put(fx, sfx_whoosh(0.6), t_rope, 0.5)
put(fx, sfx_twang(), t_pull0, 0.6)
put(fx, sfx_slap(0.3), t_pull0 + 0.3, 0.6)
put(fx, sfx_thud(0.8), t_pull1 - 0.3, 0.7)
put(fx, sfx_growl(2.0), t_eat, 0.6)
put(fx, sfx_ding(880), T0(3, 2) + 0.05, 0.6)
put(fx, sfx_ding(660), T0(3, 2) + 0.5, 0.6)
put(fx, sfx_tada(), T0(4, 0) + 0.1, 0.7)
put(fx, sfx_pop(), T0(4, 1) + 0.1, 0.8)
put(fx, sfx_ding(1320), T0(4, 1) + 0.6, 0.5)
put(fx, sfx_ding(990), T0(4, 2) + 0.2, 0.5)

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
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=open("/tmp/misafir/ffmpeg.err", "w"))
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

"""Bolum 13 (3B, komedi, zincirleme): "Sabah uyanamiyorsun: alarmi nasil icat edersin?"
Sablon: ikinci tekil kisi, her cozum yeni sorun dogurur (alarm uzakta -> kalkip geri yatar -> sensor -> kedi -> katapult).
Kelime kelime altyazi (kirmizi = sorun, turkuaz = cozum), turkuaz parca etiketleri, kirmizi unlem.
Kullanim: python uyanma_icat.py <cikti_klasoru> [--prev] [--still SANIYE cikti.png]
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
TMP = Path("/tmp/uyan"); TMP.mkdir(exist_ok=True)
W, H, FPS, SR = 1080, 1920, 30, 44100
BOLUM = 13
RW, RH = (540, 960) if PREV else (1080, 1920)

# ---------------- anlatim: *kirmizi* = sorun, _turkuaz_ = cozum ----------------
SCRIPT = [
    ["Sabah altıda *alarm* çalıyor.", "Elini uzatıp susturuyorsun.", "Gözünü açıyorsun: saat *öğlen on iki.* Patron *on yedi kez* aramış."],
    ["Alarmı odanın _öbür ucuna_ koyarsın.", "Ama *kalkıp susturur,* geri yatarsın.", "Hatta *uyurken yürümeyi* öğrenirsin."],
    ["O zaman yatağa _basınç sensörü_ koyarsın.", "Yatak boşalmadan alarm susmaz.", "Ama sen *yere yatıp* uyursun.", "Alarmı da *kedi* dinler."],
    ["O zaman yatağı _katapulta_ çevirirsin.", "Alarm çalınca seni _duşa_ fırlatır.", "Artık uyanıyorsun. Hem de *ıslak.*"],
    ["Tebrikler! _Uyku katapultunu_ icat ettin.", "Tek sorun: *kedi de* binmek istiyor.", "Sen olsan alarmı nereye koyardın? Yorumlara yaz."],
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

GAPS = {(1, 0): 0.6, (1, 1): 1.0, (1, 2): 0.4, (2, 3): 1.0, (3, 1): 0.5, (4, 1): 0.7}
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

# ---------------- sahne geometrisi ----------------
BED_X0, BED_X1, BED_Z = -5.3, -1.3, -0.7
MAT_Y = 0.85
NS_X, NS_Z = -6.1, -0.45          # komodin
DR_X, DR_Z = 3.5, -0.15           # sifonyer
SH_X, SH_Z = 6.9, -0.55           # dus kabini merkezi
ARM_X, ARM_Z = 0.4, -1.5          # koltuk (kedi)
FX = -2.55                        # yatarken ayak ucu x (pivot)
PIV_X = -3.1                      # katapult mafsali

eng = Engine(RW, RH)
import glbload  # noqa: E402
UP = "/mnt/user-data/uploads/"
def loadprop(key, path, size, axis=1, only=None, skip=None):
    parts = glbload.load_parts(path, only=only, skip=skip)
    lo, hi = glbload.bounds(parts); ext = hi - lo
    eng.add_mesh(key, parts, S(size / ext[axis]) @ T(-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2))
loadprop("cat", UP + "b3a82bf6-macdonald.glb", 1.5)
loadprop("armchair", UP + "b08c1e3c-studio_apartment_vray_baked_textures_included.glb", 1.6, only=["armchair_"])

def tod(t):
    """Gun saati (dakika) -> pencere gokyuzu rengi."""
    m = clock_min(t)
    k = max(0.0, min(1.0, (m - 330) / 400))
    c0 = np.array([255, 170, 120]); c1 = np.array([140, 210, 255])
    return tuple(int(v) for v in (c0 * (1 - k) + c1 * k))

# ---------------- saat / zaman cizelgesi ----------------
def clock_min(t):
    """Ekrandaki saat (dakika). Altida baslar; basarisiz denemede hizla ilerler."""
    s = sc_of(t)
    f = lambda a, b, tb0, tb1, v: lerp(a, b, ease(seg(v, tb0, tb1)))
    if s == 0: return f(360, 720, T0(0, 2) + 0.1, T0(0, 2) + 0.9, t)
    if s == 1: return f(360, 700, T0(1, 2) + 1.7, T0(1, 2) + 2.5, t)
    if s == 2: return f(360, 840, T0(2, 3) + 0.7, T0(2, 3) + 2.0, t)
    return 360.0

def clock_str(t):
    m = int(clock_min(t)); return f"{m // 60:02d}:{m % 60:02d}"

# ---------------- eylem durumu ----------------
def alarm_state(t):
    """Alarmin konumu, calma durumu."""
    s = sc_of(t)
    pos = np.array([NS_X + 0.0, 1.55, NS_Z + 0.15]); ring = False
    if s == 0:
        ring = T0(0, 0) < t < T0(0, 1) + 0.85
    elif s == 1:
        pos = np.array([DR_X - 0.25, 2.15, DR_Z + 0.2])
        if t < T0(1, 0) + 0.7:
            pos = np.array([NS_X, 1.55, NS_Z + 0.15])
        ring = T0(1, 1) - 0.1 < t < T0(1, 1) + 2.05
    elif s == 2:
        ring = (T0(2, 0) + 0.1 < t < T0(2, 2) + 0.5) or t > T0(2, 3) + 0.55
    elif s == 3:
        ring = T0(3, 1) + 0.2 < t < T0(3, 1) + 1.0
    elif s == 4:
        ring = T0(4, 1) + 1.3 < t < T0(4, 1) + 2.0
    return pos, ring

PHONE = np.array([NS_X + 0.35, 1.2, NS_Z + 0.35])

def man_state(t):
    """Adam: dict(M, legs, arms, head, face, eyes, lean, vis)"""
    s = sc_of(t)
    st = dict(M=None, legs=LEG0, arms=((0.0, 0.0), (0.0, 0.0)), head=0.0, face=0.04, eyes=1.0, lean=0.0, hip=1.0, vis=True, z=0.0)
    lying = lambda fx=FX, fy=MAT_Y + 0.33, fz=BED_Z: T(fx, fy, fz) @ Rz(math.pi / 2)
    apos, ring = alarm_state(t)
    breath = 0.012 * math.sin(t * 2.4)
    if s == 0:
        a0, a1, a2 = T0(0, 0), T0(0, 1), T0(0, 2)
        st["M"] = lying(); st["eyes"] = 0.1; st["face"] = 0.02; st["head"] = 0.04 * math.sin(t * 2.2)
        # kol: susturmaya uzanir
        k = ease(seg(t, a1 + 0.1, a1 + 0.65)) * (1 - ease(seg(t, a1 + 0.9, a1 + 1.5)))
        arm_rest = (0.0, 0.0)
        tgt = apos + np.array([0.0, 0.4, 0.5])
        st["arms"] = (("ik", tgt) if k > 0.02 else arm_rest, arm_rest)
        if k > 0.02:
            # elin hedefi: dinlenmeden alarma dogru
            sh = np.array([FX - 1.88, MAT_Y + 0.33, BED_Z + 0.36])
            rest = sh + np.array([0.78, 0.0, 0.0])
            st["arms"] = (("ik", rest * (1 - k) + tgt * k), arm_rest)
        if t > a2 + 0.05:
            st["eyes"] = 0.1 + 1.25 * ease(seg(t, a2 + 0.05, a2 + 0.3))
            st["face"] = 0.02 + 0.2 * ease(seg(t, a2 + 0.3, a2 + 0.6))
    elif s == 1:
        b0, b1, b2 = T0(1, 0), T0(1, 1), T0(1, 2)
        gx0 = NS_X + 0.5
        if t < b0 + 2.55:   # alarmi sifonyere goturur
            u = t - b0
            k = ease(seg(u, 0.65, 2.3))
            x = lerp(gx0, DR_X - 1.2, k) if u > 0.65 else gx0
            face_dir = -1 if u < 0.65 else 1
            M = T(x, 0, 0.75) @ (Ry(math.pi) if face_dir < 0 else np.eye(4))
            st["M"] = M; st["legs"] = walk_legs(u * 16) if 0.65 < u < 2.3 else LEG0
            st["lean"] = -0.12 if 0.65 < u < 2.3 else 0.0
            if u < 0.65:   # alarma uzanir (arkaya)
                st["arms"] = (("ik", np.array([NS_X, 1.75, NS_Z + 0.2])), ("ik", np.array([NS_X, 1.75, NS_Z + 0.2])))
            else:
                hand = np.array([x + 0.55, 1.9, 0.9 - 0.25]) if u < 2.3 else np.array([DR_X - 0.25, 2.1, DR_Z + 0.2])
                if u > 2.2:
                    hand = np.array([DR_X - 0.25, 2.15, DR_Z + 0.25])
                st["arms"] = (("ik", hand), ("ik", hand))
            st["face"] = 0.1; st["eyes"] = 0.35
        elif t < b1 + 0.45:   # yatakta uyuyor
            st["M"] = lying(); st["eyes"] = 0.1; st["face"] = 0.02
        elif t < b2:
            u = t - (b1 + 0.45)
            if u < 0.35:      # dracula gibi kalkar (ayaklar pivot)
                k = ease(u / 0.35)
                st["M"] = T(FX, lerp(MAT_Y + 0.33, MAT_Y, k), BED_Z) @ Rz(lerp(math.pi / 2, 0, k))
                st["eyes"] = 0.1; st["face"] = 0.02
            else:
                v = u - 0.35
                run_t = 1.15
                if v < run_t:    # sifonyere kosar (gozler yari kapali)
                    x = lerp(FX, DR_X - 1.2, ease(v / run_t)); y = MAT_Y if x < BED_X1 + 0.2 else max(0.0, MAT_Y * (1 - seg(x, BED_X1 + 0.2, BED_X1 + 0.7)))
                    st["M"] = T(x, y, 0.75 if x > BED_X1 + 0.3 else BED_Z) @ Rx(0.0)
                    st["legs"] = walk_legs(v * 18, 0.8); st["lean"] = -0.2; st["eyes"] = 0.3; st["face"] = 0.09
                    st["arms"] = ((0.2, 0.1), (0.2, 0.1))
                else:
                    w = v - run_t   # susturur (sille), geri doner
                    x = DR_X - 1.2
                    face = 1
                    if w < 0.25:
                        st["M"] = T(x, 0, 0.75); st["eyes"] = 0.3; st["face"] = 0.09
                        tgt = np.array([DR_X - 0.25, 2.15, DR_Z + 0.25])
                        st["arms"] = (("ik", tgt), ("ik", tgt))
                    else:
                        w2 = w - 0.25
                        back = 0.95
                        if w2 < back:
                            xx = lerp(DR_X - 1.2, BED_X1 - 0.1, ease(w2 / back))
                            st["M"] = T(xx, 0, 0.75) @ Ry(math.pi); st["legs"] = walk_legs(w2 * 18, 0.8); st["lean"] = -0.2
                            st["eyes"] = 0.15; st["face"] = 0.05; st["arms"] = ((0.2, 0.1), (0.2, 0.1))
                        else:
                            # yatagin ustune cikar, geriye devrilir
                            w3 = w2 - back
                            k = ease(seg(w3, 0.0, 0.35))
                            st["M"] = T(FX, lerp(MAT_Y, MAT_Y + 0.33, k), BED_Z) @ Rz(lerp(0, math.pi / 2, k))
                            st["eyes"] = 0.1; st["face"] = 0.02
        else:
            # b2: uyurken yurur: kollar one, gozler kapali, sifonyere kadar
            u = t - b2
            k = 1.0
            if u < 0.4:
                kk = ease(u / 0.4)
                st["M"] = T(FX, lerp(MAT_Y + 0.33, MAT_Y, kk), BED_Z) @ Rz(lerp(math.pi / 2, 0, kk))
            else:
                v = u - 0.4
                dur = 1.6
                x = lerp(FX, DR_X - 1.05, ease(v / dur))
                yy = MAT_Y if x < BED_X1 + 0.2 else max(0.0, MAT_Y * (1 - seg(x, BED_X1 + 0.2, BED_X1 + 0.7)))
                zz = BED_Z if x < BED_X1 + 0.2 else lerp(BED_Z, 0.5, seg(x, BED_X1 + 0.2, BED_X1 + 1.0))
                walking = v < dur
                # dresere dayanip uyur
                lean = -0.1 if walking else -0.1 - 0.45 * ease((v - dur) / 0.5)
                st["M"] = T(x, yy, zz) @ Ry(0.0)
                st["legs"] = walk_legs(v * 11, 0.45) if walking else LEG0
                st["lean"] = lean
                st["head"] = -0.15 - (0.25 * ease((v - dur) / 0.5) if not walking else 0.0)
                st["arms"] = ((1.55, 1.55), (1.55, 1.55))
            st["eyes"] = 0.1; st["face"] = 0.03
    elif s == 2:
        c0, c1, c2, c3 = T0(2, 0), T0(2, 1), T0(2, 2), T0(2, 3)
        st["M"] = lying(); st["eyes"] = 0.1; st["face"] = 0.02
        if t > c1 + 0.9 and t < c1 + 1.6:     # yastigi yuzune basar (kol)
            pass
        if t >= c2 + 0.1:
            # yataktan yuvarlanip yere duser
            k = ease(seg(t, c2 + 0.1, c2 + 0.95))
            roll = 2 * math.pi * k
            y = lerp(MAT_Y + 0.33, 0.33, k * k)
            z = lerp(BED_Z, 1.45, k)
            st["M"] = T(FX, y, z) @ Rx(roll) @ Rz(math.pi / 2)
            st["eyes"] = 0.1
        if t < c2 + 0.1:
            st["arms"] = ((0.0, 0.0), (0.0, 0.0))
    elif s == 3:
        d0, d1, d2 = T0(3, 0), T0(3, 1), T0(3, 2)
        tr = T0(3, 1) + 0.85       # firlatma ani
        P = plank_matrix(t)
        base = P @ T(FX, MAT_Y + 0.33, BED_Z) @ Rz(math.pi / 2)
        st["M"] = base; st["eyes"] = 0.1; st["face"] = 0.02
        if t > tr + 0.08:
            fl = 1.15
            k = (t - (tr + 0.08)) / fl
            p0 = (PIV_X + 2.6, 2.4, BED_Z); p1 = (SH_X - 0.1, 1.6 + 0.25, SH_Z + 0.2)
            if k < 1.0:
                pc = ballistic(p0, p1, k, 3.0)
                rot = math.pi / 2 - (math.pi / 2 + 2 * math.pi) * ease(k * 1.0)
                st["M"] = T(*pc) @ Rz(rot) @ T(0, -1.6, 0)
                st["eyes"] = 1.2; st["face"] = 0.24
                st["legs"] = ((0.6, 0.3), (0.2, 0.9)); st["arms"] = ((2.6, 2.4), (2.4, 2.2))
            else:
                # dusta
                st["M"] = T(SH_X - 0.1, 0.25, SH_Z + 0.2)
                ww = t - (tr + 0.08 + fl)
                st["eyes"] = 1.1 if ww < 1.5 else 0.85
                st["face"] = 0.2 if ww < 1.2 else 0.05
                sh = math.sin(ww * 18) * 0.2 * max(0.0, 1 - ww)
                st["arms"] = ((2.4 + sh, 2.0), (2.2 - sh, 2.0)) if ww < 0.9 else ((0.3, 0.1), (0.3, 0.1))
                st["head"] = 0.0
    else:
        e0, e1, e2 = T0(4, 0), T0(4, 1), T0(4, 2)
        st["M"] = T(SH_X - 0.1, 0.25, SH_Z + 0.2)
        cheer = 0.2 * math.sin(t * 9) if t < e1 else 0.0
        if t < e1 - 0.1:
            st["arms"] = ((2.7 + cheer, 2.7 + cheer), (2.7 - cheer, 2.7 - cheer)); st["face"] = 0.2; st["eyes"] = 1.1
        else:
            st["arms"] = ((0.15, 0.05), (0.15, 0.05)); st["face"] = 0.04; st["eyes"] = 0.9
            if t > e1 + 2.3:
                st["face"] = 0.02; st["eyes"] = 0.45
    return st

def plank_matrix(t):
    """Yatak tablasi (D sahnesi): mafsal etrafinda doner."""
    if sc_of(t) == 3:
        tr = T0(3, 1) + 0.85
        th = 0.62 * ease(seg(t, tr, tr + 0.09))
        th -= 0.0 * seg(t, tr + 0.3, tr + 1.0)
        if t > tr + 0.1:
            th = 0.62 - 0.07 * abs(math.sin((t - tr) * 9)) * math.exp(-(t - tr) * 2)
    elif sc_of(t) == 4:
        tr = T0(4, 1) + 1.45
        th = 0.62 * ease(seg(t, tr, tr + 0.09))
        if t > tr + 0.1:
            th = 0.62 - 0.07 * abs(math.sin((t - tr) * 9)) * math.exp(-(t - tr) * 2)
        th = th * (1 - 0.0)
    else:
        th = 0.0
    return T(PIV_X, MAT_Y, BED_Z) @ Rz(th) @ T(-PIV_X, -MAT_Y, -BED_Z)

def cat_state(t):
    """Kedi: dict(M, vis, scale)"""
    s = sc_of(t)
    home = np.array([ARM_X, 0.95, ARM_Z])
    M = T(*home) @ Ry(0.9); vis = True; sc = 0.62
    if s <= 1:
        M = T(ARM_X, 0.92, ARM_Z) @ Ry(0.75)   # koltukta izler
    elif s == 2:
        c3 = T0(2, 3)
        if t < c3 + 0.1:
            M = T(ARM_X, 0.92, ARM_Z) @ Ry(0.75)
        else:
            k = (t - (c3 + 0.1)) / 0.7
            land = np.array([BED_X1 - 1.6, MAT_Y + 0.12, BED_Z + 0.1])
            if k < 1:
                p = ballistic((ARM_X, 0.92, ARM_Z), tuple(land), k, 1.4)
                M = T(*p) @ Ry(math.pi * 0.5 + 0.5 * math.sin(k * 3))
            else:
                M = T(*land) @ Ry(-0.9 + 0.3 * math.sin(t * 2.0))
    elif s == 3:
        M = T(ARM_X, 0.92, ARM_Z) @ Ry(0.75)
    else:
        e1 = T0(4, 1); e2 = T0(4, 2)
        tr = e1 + 1.45
        if t < e1 + 0.3:
            M = T(ARM_X, 0.92, ARM_Z) @ Ry(0.75)
        elif t < tr:
            # tablaya kosar / zipla
            k = ease(seg(t, e1 + 0.3, e1 + 1.0))
            p = ballistic((ARM_X, 0.92, ARM_Z), (PIV_X + 2.45, MAT_Y + 0.1, BED_Z), k, 0.9)
            M = T(*p) @ Ry(math.pi * 0.5 * (1 - k) + 0.75 * k - 0.0)
            P = plank_matrix(t)
            M = P @ M if k >= 1 else M
        else:
            P = plank_matrix(t)
            kk = (t - (tr + 0.08)) / 1.0
            if t < tr + 0.08:
                M = P @ T(PIV_X + 2.45, MAT_Y + 0.1, BED_Z) @ Ry(0.5)
            elif kk < 1.0:
                pc = ballistic((PIV_X + 2.7, 2.2, BED_Z), (SH_X - 0.1, 3.55, SH_Z + 0.2), kk, 3.0)
                M = T(*pc) @ Rz(-kk * 4 * math.pi) @ Ry(0.5)
            else:
                pc = np.array([SH_X - 0.1, 3.55, SH_Z + 0.2])   # adamin kafasi
                M = T(*pc) @ Ry(0.6 + 0.0)
    return dict(M=M, vis=vis, sc=sc)

# ---------------- cizim: nesneler ----------------
RINGS = []
def draw_rings(e):
    for M, t in RINGS:
        for i in range(3):
            ph = (t * 2.2 + i / 3.0) % 1.0
            e.draw("torus", M @ Rx(math.pi / 2) @ S(1.4 + 2.6 * ph, 0.4, 1.4 + 2.6 * ph), "#ffe066", 0.9, 0.55 * (1 - ph), False)
    RINGS.clear()

def alarm_clock(e, pos, t, ring, minutes, G=None, sc=1.0):
    sh = 0.07 * math.sin(t * 70) if ring else 0.0
    M = T(*pos) @ Rz(sh) @ S(sc)
    body = "#e63946"
    e.draw("rbox", M @ S(1.0, 0.95, 0.5), body, spec=0.5)
    e.draw("cyl", M @ T(0, 0, 0.26) @ Rx(math.pi / 2) @ S(0.82, 0.05, 0.82), "#fff8e7", spec=0.2)
    # saat isaretleri
    for k in range(12):
        a = k * math.pi / 6
        e.draw("box", M @ T(0.33 * math.sin(a), 0.33 * math.cos(a), 0.3) @ Rz(-a) @ S(0.03, 0.08 if k % 3 == 0 else 0.04, 0.02), "#222222", cast=False)
    hr = (minutes / 60.0) % 12 * (math.pi / 6); mn = (minutes % 60) * (math.pi / 30)
    e.draw("box", M @ T(0, 0, 0.31) @ Rz(-hr) @ T(0, 0.12, 0) @ S(0.05, 0.28, 0.02), "#111111", cast=False)
    e.draw("box", M @ T(0, 0, 0.32) @ Rz(-mn) @ T(0, 0.18, 0) @ S(0.03, 0.4, 0.02), "#111111", cast=False)
    e.draw("sphere", M @ T(0, 0, 0.33) @ S(0.06), "#111111", cast=False)
    for sx in (-1, 1):   # canlar
        e.draw("sphere", M @ T(0.28 * sx, 0.52, 0) @ S(0.3, 0.2, 0.3), "#ffd166", spec=0.7)
        e.draw("cyl", M @ T(0.4 * sx, -0.5, 0.0) @ Rz(0.5 * sx) @ S(0.08, 0.2, 0.08), "#2a2a2a")
    ham = 0.08 * math.sin(t * 70) if ring else 0.0
    e.draw("box", M @ T(0, 0.62, 0) @ Rz(ham) @ S(0.04, 0.2, 0.04), "#444444")
    if ring:
        RINGS.append((M @ T(0, 0, 0.1), t))

def phone(e, t, buzz):
    sh = 0.03 * math.sin(t * 60) if buzz else 0.0
    e.draw("rbox", T(*PHONE) @ Rz(sh) @ S(0.5, 0.08, 0.9) @ Ry(0.2), "#1b1f2a", spec=0.5)
    e.draw("rbox", T(PHONE[0], PHONE[1] + 0.045, PHONE[2]) @ Ry(0.2) @ S(0.44, 0.02, 0.8), "#ff4d4d" if buzz else "#2a6fdb", 0.8, cast=False)

def room(e, t):
    sky = tod(t)
    e.draw("rbox", T(0.5, -0.2, 8) @ S(44, 0.4, 40), "#b98a5e", mat=1, spec=0.25)
    e.draw("rbox", T(0.5, 3.9, -2.55) @ S(24, 8.2, 0.2), "#7fa6d6", mat=2, spec=0.05)
    e.draw("rbox", T(0.5, 0.26, -2.4) @ S(24, 0.5, 0.14), "#f4efe6", spec=0.2)
    # hali
    e.draw("cyl", T(-1.0, 0.045, 0.3) @ S(7.5, 0.09, 3.6), "#c84b4b", mat=3, spec=0.0)
    e.draw("cyl", T(-1.0, 0.095, 0.3) @ S(7.1, 0.02, 3.2), "#e07a5f", mat=3, spec=0.0, cast=False)
    # pencere (yatagin ustu)
    wx, wy = -3.1, 4.9
    e.draw("rbox", T(wx, wy, -2.4) @ S(3.2, 2.9, 0.14), "#f4efe6")
    e.draw("box", T(wx, wy, -2.3) @ S(2.8, 2.5, 0.03), sky, 0.95)
    e.draw("box", T(wx, wy, -2.28) @ S(0.07, 2.5, 0.05), "#f4efe6")
    e.draw("box", T(wx, wy, -2.28) @ S(2.8, 0.07, 0.05), "#f4efe6")
    m = clock_min(t); sunk = max(0.0, min(1.0, (m - 330) / 400))
    e.draw("sphere", T(wx - 0.5 + 1.0 * sunk, wy - 0.7 + 0.9 * sunk, -2.25) @ S(0.55, 0.55, 0.1), "#fff3b0", 1.0, cast=False)
    # tablo + saksi
    e.draw("rbox", T(1.6, 4.5, -2.4) @ S(1.7, 1.3, 0.09), "#fff7e6")
    e.draw("sphere", T(1.6, 4.55, -2.33) @ S(0.8, 0.7, 0.06), "#06d6a0"); e.draw("rbox", T(1.6, 4.1, -2.33) @ S(1.1, 0.15, 0.05), "#ffd166")
    qx = 8.3
    e.draw("cyl", T(qx, 0.4, -1.8) @ S(0.8, 0.8, 0.8), "#c1664a")
    for k in range(5):
        a = k * 1.256
        e.draw("sphere", T(qx + 0.3 * math.cos(a), 1.3 + 0.1 * (k % 2), -1.8 + 0.3 * math.sin(a)) @ S(0.55, 0.8, 0.45), "#3fa65b" if k % 2 else "#2f8f4a")

def furniture(e, t):
    # komodin
    e.draw("rbox", T(NS_X, 0.55, NS_Z) @ S(1.0, 1.1, 0.9), "#a9794f", spec=0.3)
    e.draw("rbox", T(NS_X, 0.8, NS_Z + 0.46) @ S(0.8, 0.3, 0.03), "#7a5336")
    e.draw("rbox", T(NS_X, 0.35, NS_Z + 0.46) @ S(0.8, 0.3, 0.03), "#7a5336")
    e.draw("sphere", T(NS_X, 0.8, NS_Z + 0.5) @ S(0.1), "#ffd166"); e.draw("sphere", T(NS_X, 0.35, NS_Z + 0.5) @ S(0.1), "#ffd166")
    # sifonyer
    e.draw("rbox", T(DR_X, 0.85, DR_Z) @ S(2.6, 1.7, 0.9), "#a9794f", spec=0.3)
    for k in range(3):
        e.draw("rbox", T(DR_X, 0.3 + 0.55 * k, DR_Z + 0.46) @ S(2.3, 0.45, 0.03), "#7a5336")
        e.draw("sphere", T(DR_X, 0.3 + 0.55 * k, DR_Z + 0.5) @ S(0.1), "#ffd166")
    e.draw("rbox", T(DR_X + 0.6, 2.05, DR_Z) @ S(0.8, 0.7, 0.1), "#1e272c")   # kucuk ayna
    e.draw("box", T(DR_X + 0.6, 2.05, DR_Z + 0.06) @ S(0.7, 0.6, 0.02), "#bfe6ff", 0.9)
    # koltuk
    eng.draw_mesh("armchair", T(ARM_X, 0, ARM_Z) @ Ry(0.75))

def bed(e, t, G, show_blanket, show_pad, show_cat_hint=False):
    # sabit kisim
    e.draw("rbox", T((BED_X0 + BED_X1) / 2, 0.38, BED_Z) @ S(BED_X1 - BED_X0, 0.5, 1.8), "#8a5a3c", spec=0.3)
    e.draw("rbox", T(BED_X0 - 0.12, 1.5, BED_Z) @ S(0.24, 2.2, 1.9), "#7a4b30", spec=0.3)
    e.draw("rbox", T(BED_X1 + 0.1, 0.85, BED_Z) @ S(0.2, 1.2, 1.9), "#7a4b30", spec=0.3)
    for xx in (BED_X0, BED_X1):
        for zz in (BED_Z - 0.8, BED_Z + 0.8):
            e.draw("cyl", T(xx + (0.15 if xx == BED_X0 else -0.15), 0.07, zz) @ S(0.2, 0.2, 0.2), "#5a3a26")
    # hareketli kisim (G donusumu)
    L = BED_X1 - BED_X0
    e.draw("rbox", G @ T((BED_X0 + BED_X1) / 2, MAT_Y - 0.22, BED_Z) @ S(L - 0.1, 0.42, 1.7), "#9ad1f5", spec=0.15)
    e.draw("rbox", G @ T(BED_X0 + 0.65, MAT_Y + 0.07, BED_Z) @ S(1.0, 0.22, 1.1), "#ffffff", spec=0.2)   # yastik
    if show_blanket:
        e.draw("rbox", G @ T(-2.95, MAT_Y + 0.46, BED_Z) @ S(1.6, 0.46, 1.8), "#f4a261", spec=0.15)
        e.draw("rbox", G @ T(-2.95, MAT_Y + 0.72, BED_Z) @ S(1.5, 0.08, 1.3), "#e76f51", spec=0.15, cast=False)
    if show_pad:
        e.draw("rbox", G @ T(-3.35, MAT_Y + 0.0, BED_Z) @ S(2.9, 0.1, 1.45), "#2de2d2", 0.25, spec=0.4)
        e.draw("rbox", G @ T(-3.35, MAT_Y + 0.05, BED_Z) @ S(2.7, 0.03, 1.25), "#1aa79b", cast=False)

def led_state(t):
    """Basinc sensoru: True = yatak dolu."""
    s = sc_of(t)
    if s == 2:
        c2, c3 = T0(2, 2), T0(2, 3)
        if t < c2 + 0.5: return True
        if t < c3 + 0.5: return False
        return True
    return False

def sensor_box(e, t):
    full = led_state(t)
    e.draw("rbox", T(NS_X - 0.25, 1.35, NS_Z + 0.2) @ S(0.4, 0.4, 0.4), "#37474f", spec=0.4)
    col = "#ff3b3b" if full else "#31ff7a"
    e.draw("sphere", T(NS_X - 0.25, 1.62, NS_Z + 0.25) @ S(0.14), col, 1.0, cast=False)
    # kablo (sensor -> kutu)
    pts = [(NS_X - 0.25, 1.2, NS_Z + 0.3), (NS_X - 0.9 + 0.7, 0.9, BED_Z + 0.85), (BED_X0 + 0.5, 0.95, BED_Z + 0.85), (-4.0, MAT_Y + 0.04, BED_Z + 0.5)]
    pts = [(NS_X + 0.35, 1.2, NS_Z + 0.3), (NS_X + 0.6, 0.95, BED_Z + 0.7), (BED_X0 + 0.2, 0.9, BED_Z + 0.9), (-4.5, MAT_Y + 0.05, BED_Z + 0.6)]
    for a, b in zip(pts[:-1], pts[1:]):
        line(e, a, b, 0.035, "#2de2d2", 0.3)

def catapult_parts(e, t, k_show, G, spring_len):
    """Katapult parcalari: mafsal direGi, yay, tetik teli."""
    e.draw("rbox", T(PIV_X, 0.35, BED_Z - 0.0) @ S(0.5, 0.9, 1.9) @ S(k_show), "#d4a373", spec=0.3)
    e.draw("rbox", T(PIV_X, 0.8, BED_Z) @ Rz(0.0) @ S(0.25, 0.25, 2.1) @ S(k_show), "#bc6c25", spec=0.4)
    # yay: ince halkalar
    n = 9
    x_s = PIV_X + 2.2
    for i in range(n):
        yy = 0.28 + (spring_len * i / (n - 1))
        e.draw("torus", T(x_s, yy, BED_Z) @ S(0.75 * k_show, 0.9 * k_show, 0.75 * k_show), "#cfd8dc", spec=0.7)
    e.draw("cyl", T(x_s, 0.15, BED_Z) @ S(1.0 * k_show, 0.18, 1.0 * k_show), "#546e7a")
    # tetik kutu
    e.draw("rbox", T(x_s + 0.1, 0.25, BED_Z + 0.75) @ S(0.5, 0.4, 0.4) @ S(k_show), "#e63946", spec=0.4)

def shower(e, t, water):
    cx, cz = SH_X, SH_Z
    e.draw("rbox", T(cx, 0.12, cz) @ S(2.4, 0.26, 2.6), "#e8f4f8", spec=0.5)
    e.draw("box", T(cx + 1.2, 2.5, cz) @ S(0.06, 5.0, 2.6), "#cfeaf2", 0.0, 0.22, False, cast=False)
    e.draw("box", T(cx, 2.5, cz + 1.3) @ S(2.4, 5.0, 0.06), "#cfeaf2", 0.0, 0.18, False, cast=False)
    e.draw("rbox", T(cx - 1.2, 2.5, cz) @ S(0.1, 5.2, 2.7), "#9fb4c0", spec=0.2)
    e.draw("rbox", T(cx, 5.1, cz - 1.3) @ S(2.5, 0.1, 0.1), "#9fb4c0")
    e.draw("rbox", T(cx - 0.2, 4.35, cz - 1.25) @ S(0.12, 1.4, 0.12), "#cfd8dc", spec=0.6)   # boru
    e.draw("sphere", T(cx - 0.2, 4.2, cz - 0.9) @ S(0.9, 0.18, 0.9), "#cfd8dc", spec=0.7)     # basi
    e.draw("rbox", T(cx - 0.2, 4.2, cz - 1.0) @ S(0.15, 0.15, 0.5), "#cfd8dc", spec=0.6)
    if water > 0.01:
        rng = np.random.default_rng(7)
        for i in range(70):
            px = (rng.random() - 0.5) * 1.3; pz = (rng.random() - 0.5) * 1.1; ph = rng.random()
            yy = 4.1 - ((t * 5.5 + ph) % 1.0) * 3.9
            e.draw("box", T(cx - 0.2 + px, yy, cz - 0.9 + pz + 0.6) @ S(0.03, 0.28, 0.03), "#8fd8ff", 0.5, 0.8 * water, False, cast=False)

def confetti(e, t, t0):
    if t < t0: return
    rng = np.random.default_rng(11)
    cols = ["#ef476f", "#ffd166", "#06d6a0", "#118ab2", "#ff9f1c"]
    for i in range(70):
        x = lerp(-6.0, 8.0, rng.random()); ph = rng.random(); sp = 1.4 + rng.random()
        y = 7.5 - ((t - t0) * sp + ph * 6.0) % 7.6
        if y < 0.1: continue
        e.draw("box", T(x, y, -0.8 + rng.random() * 1.6) @ Rx(t * 3 + i) @ Rz(t * 4 + i) @ S(0.16, 0.02, 0.1), cols[i % 5], 0.0, cast=False)

def zzz(e, t, base, scale=1.0, n=3):
    for k in range(n):
        pp = (t * 0.55 + k / n) % 1.0
        e.draw("sphere", T(base[0] + 0.5 * pp, base[1] + 1.4 * pp, base[2] + 0.2) @ S((0.12 + 0.2 * pp) * scale), "#ffffff", 0.6, 0.85 * (1 - pp), False)

def world(t):
    s = sc_of(t)
    room(eng, t)
    furniture(eng, t)
    apos, ring = alarm_state(t)
    minutes = clock_min(t)
    # yatak
    G = plank_matrix(t)
    bed(eng, t, G, show_blanket=(s <= 1), show_pad=(s == 2))
    if s == 3 or s == 4:
        # katapult kuruluyor
        k = pop(t, T0(3, 0) + 0.25, 0.5) if s == 3 else 1.0
        tr = (T0(3, 1) + 0.85) if s == 3 else (T0(4, 1) + 1.45)
        spring = lerp(0.35, 1.5, ease(seg(t, tr, tr + 0.09)))
        if s == 4 and t < T0(4, 1) + 1.3:
            spring = 0.35
        if s == 3 and t < tr:
            spring = 0.35
        if k > 0.01:
            catapult_parts(eng, t, k, G, spring)
    if s == 2:
        sensor_box(eng, t)
    # alarm
    alarm_clock(eng, apos, t, ring, minutes, sc=0.62)
    # telefon (S0 son)
    if s == 0 and t > T0(0, 2):
        phone(eng, t, True)
    elif s == 0 or s == 1:
        phone(eng, t, False)
    # adam
    st = man_state(t)
    if "--stand" in sys.argv: st["M"] = T(-3.5, 0, 0.5)
    if st["vis"]:
        person(eng, st["M"], st["hip"], st["lean"], st["head"], st["legs"], st["arms"], face=st["face"], eyes=st["eyes"], t=t)
    # kedi
    cs = cat_state(t)
    if cs["vis"]:
        eng.draw_mesh("cat", cs["M"] @ S(cs["sc"]))
    # dus
    water = 0.0
    if s == 3 and t > T0(3, 1) + 0.85 + 1.2: water = 1.0
    if s == 4: water = 1.0
    shower(eng, t, water)
    # z z z
    if s == 0 and t < T0(0, 2) + 0.2: zzz(eng, t, (-4.9, 2.2, BED_Z + 0.2))
    if s == 1 and (t < T0(1, 1) + 0.45 or T0(1, 2) + 2.2 < t): zzz(eng, t, (DR_X - 0.9, 3.3, DR_Z + 0.4) if t > T0(1, 2) else (-4.9, 2.3, BED_Z + 0.2))
    if s == 1 and T0(1, 2) + 0.4 < t < T0(1, 2) + 2.3: zzz(eng, t, (st["M"][0, 3] - 0.2, 3.4, 0.9), 0.8, 2)
    if s == 2 and t > T0(2, 2) + 1.1: zzz(eng, t, (FX - 2.4, 1.2, 1.45))
    if s == 2 and T0(2, 0) + 0.2 < t < T0(2, 2): zzz(eng, t, (-4.9, 2.3, BED_Z + 0.2))
    if s == 3 and t < T0(3, 1) + 0.85: zzz(eng, t, (-4.9, 2.3, BED_Z + 0.2))
    if s == 4:
        confetti(eng, t, T0(4, 0) + 0.2)
    draw_rings(eng)

# ---------------- kamera ----------------
def V(*a): return np.array(a, float)
# her cumle icin (eye, target, fov); gecis ~0.5 sn; sonra yavas itme
def follow_man(t):
    x = max(-4.2, min(3.6, float(man_state(t)["M"][0, 3])))
    return (V(x + 0.3, 3.0, 10.8), V(x + 0.6, 1.7, 0.0), 46)

def follow_flight(t, tr=None, x0=-0.6):
    tr = T0(3, 1) + 0.85 if tr is None else tr
    x = lerp(x0, 5.6, ease(seg(t, tr - 0.1, tr + 1.3)))
    return (V(x + 0.5, 3.8, 14.5), V(x + 0.5, 2.6, 0.0), 46)

def cam_e0(t):
    x = lerp(-0.2, 5.0, ease(seg(t, T0(4, 0) + 0.9, T0(4, 0) + 1.9)))
    return (V(x + 0.5, 3.8, 14.5), V(x + 0.5, 2.4, 0.0), 46)

def cam_e1(t):
    return follow_flight(t, T0(4, 1) + 1.45, 0.4)

KEYS = {
    (0, 0): (V(-3.9, 3.6, 13.5), V(-3.9, 1.6, -0.5), 46),
    (0, 1): (V(-5.2, 2.9, 8.5), V(-5.0, 1.7, -0.4), 42),
    (0, 2): (V(-4.9, 3.0, 8.8), V(-4.9, 1.8, -0.4), 42),
    (1, 0): follow_man,
    (1, 1): follow_man,
    (1, 2): follow_man,
    (2, 0): (V(-3.9, 3.4, 11.5), V(-3.9, 1.5, -0.5), 46),
    (2, 1): (V(-5.3, 3.0, 8.5), V(-5.2, 1.6, -0.4), 42),
    (2, 2): (V(-3.6, 3.6, 11.5), V(-3.6, 1.1, 0.4), 46),
    (2, 3): (V(-3.4, 3.8, 11.5), V(-3.2, 1.5, 0.0), 46),
    (3, 0): (V(-1.5, 3.6, 15.5), V(-1.0, 1.8, -0.3), 46),
    (3, 1): follow_flight,
    (3, 2): (V(6.8, 3.2, 9.0), V(6.8, 2.4, -0.3), 40),
    (4, 0): cam_e0,
    (4, 1): cam_e1,
    (4, 2): (V(6.8, 3.2, 9.5), V(6.8, 2.8, -0.2), 40),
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
    kv = KEYS[cur]
    e, g, f = kv(t) if callable(kv) else kv
    t0 = T0(*cur)
    u = t - t0
    if i > 0:
        pk = KEYS[ORDER[i - 1]]
        pe, pg, pf = pk(t) if callable(pk) else pk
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

TITLES = ["SORUN: UYANAMIYORSUN", "ÇÖZÜM 1: UZAK ALARM", "ÇÖZÜM 2: SENSÖR", "ÇÖZÜM 3: KATAPULT", "SONUÇ"]
SUBS = ["alarm çalıyor, sen duymuyorsun", "alarm 5 adım uzakta", "yatak boşalmadan susmaz", "alarm çalınca ateş!", "uyku katapultu"]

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

def hud(img, t, e):
    si = sc_of(t)
    band = Image.new("RGBA", (W, 400), (10, 12, 26, 140))
    img.paste(band, (0, 0), band)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((270, 36, 810, 92), 28, fill=(30, 41, 80), outline=AMBER, width=3)
    center(d, 46, f"KODLA GÖRELİM · BÖLÜM {BOLUM}", fnt(31), AMBER)
    center(d, 112, TITLES[si], fnt(70), INK, stroke=3)
    center(d, 206, SUBS[si], fnt(38), AMBER, stroke=2)
    # saat cipi
    ok = (si >= 4 or (si == 3 and t > T0(3, 1) + 0.85 + 1.2))
    cm = clock_min(t)
    col = (74, 222, 128) if ok else ((255, 100, 100) if cm > 365 else (255, 255, 255))
    d.rounded_rectangle((330, 290, 750, 372), 22, fill=(20, 24, 44), outline=col, width=5)
    center(d, 298, f"SAAT {clock_str(t)}" + ("  ✔" if ok else ""), fnt(54), col, x0=330, x1=750, stroke=2)
    # dunyaya bagli etiketler
    overlays(d, t, e)
    caption(d, t)
    if t > TOTAL - 3.6:
        center(d, 575, "YARIN 06:00 · BÖLÜM 14", fnt(50), (56, 189, 248), stroke=3)
    return img

def overlays(d, t, e):
    s = sc_of(t)
    apos, ring = alarm_state(t)
    if s == 0:
        if ring and t < T0(0, 1):
            bang(d, e, apos + V(0, 0.9, 0), t, T0(0, 0) + 0.3)
        if t > T0(0, 2) + 0.35:
            bang(d, e, PHONE + V(0, 0.2, 0), t, T0(0, 2) + 1.0, off=(40, -90))
            readout(d, e, PHONE, "17 CEVAPSIZ ARAMA", RED, t, T0(0, 2) + 1.2, off=(200, -330), size=38)
    elif s == 1:
        if t > T0(1, 0) + 1.9:
            tag(d, e, V(DR_X - 0.4, 2.3, DR_Z + 0.4), "ALARM: 5 ADIM", t, T0(1, 0) + 1.95, off=(-60, -230))
        if ring and t > T0(1, 1):
            bang(d, e, apos + V(0, 0.9, 0), t, T0(1, 1) + 0.1)
    elif s == 2:
        tag(d, e, V(-3.9, MAT_Y + 0.1, BED_Z + 0.5), "BASINÇ SENSÖRÜ", t, T0(2, 0) + 0.3, off=(60, -340))
        full = led_state(t)
        txt = "YATAK: DOLU" if full else "YATAK: BOŞ"
        colr = (255, 90, 90) if full else (74, 222, 128)
        readout(d, e, V(NS_X - 0.25, 1.7, NS_Z + 0.25), txt, colr, t, T0(2, 0) + 0.6, off=(130, -140), size=34)
        if t > T0(2, 3) + 0.6:
            tag(d, e, V(BED_X1 - 1.6, MAT_Y + 0.9, BED_Z + 0.1), "KEDİ: 4 KG", t, T0(2, 3) + 0.9, off=(0, -230))
            bang(d, e, V(BED_X1 - 1.6, MAT_Y + 1.4, BED_Z + 0.1), t, T0(2, 3) + 1.1, off=(130, -40))
    elif s == 3:
        tag(d, e, V(PIV_X + 2.0, MAT_Y + 0.0, BED_Z + 0.9), "KATAPULT", t, T0(3, 0) + 0.5, off=(-20, -260))
        tag(d, e, V(PIV_X + 2.2, 0.7, BED_Z + 0.2), "YAY", t, T0(3, 0) + 1.0, off=(120, 140), size=40)
        if T0(3, 1) + 1.0 < t < T0(3, 2) - 0.1:
            tag(d, e, V(SH_X, 4.4, SH_Z - 0.9), "DUŞ", t, T0(3, 1) + 1.0, off=(-120, -90), size=40)
        if t > T0(3, 2) + 0.2:
            readout(d, e, V(SH_X - 0.1, 3.6, SH_Z + 0.2), "ISLAK: %100", (143, 216, 255), t, T0(3, 2) + 0.3, off=(-150, -140))
    elif s == 4:
        if t < T0(4, 1) + 0.2:
            tag(d, e, V(PIV_X + 2.0, MAT_Y + 0.0, BED_Z + 0.9), "UYKU KATAPULTU", t, T0(4, 0) + 0.2, off=(-20, -260), size=50)
        if T0(4, 1) + 0.3 < t < T0(4, 1) + 1.5:
            bang(d, e, V(PIV_X + 2.45, MAT_Y + 1.2, BED_Z), t, T0(4, 1) + 0.5)
        if t > T0(4, 2) + 0.0:
            readout(d, e, V(SH_X - 0.1, 5.0, SH_Z + 0.2), "KEDİ: %100 ISLAK", (255, 90, 90), t, T0(4, 2) + 0.2, off=(-130, -30))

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
put(fx, sfx_alarm(1.9), T0(0, 0) + 0.15, 0.8)
put(fx, sfx_slap(), T0(0, 1) + 0.7, 0.8)
put(fx, sfx_ding(440), T0(0, 2) + 1.0, 0.6)
put(fx, sfx_ding(880), T0(1, 0) + 2.0, 0.6)
put(fx, sfx_alarm(2.0), T0(1, 1) - 0.1, 0.7)
put(fx, sfx_slap(), T0(1, 1) + 2.0, 0.8)
put(fx, sfx_alarm(2.2), T0(2, 0) + 0.1, 0.7)
put(fx, sfx_boing(), T0(2, 2) + 0.9, 0.7)
put(fx, sfx_meow(), T0(2, 3) + 0.7, 0.7)
put(fx, sfx_alarm(2.0), T0(2, 3) + 0.6, 0.7)
put(fx, sfx_ding(660), T0(3, 0) + 0.35, 0.6)
put(fx, sfx_alarm(0.8), T0(3, 1) + 0.2, 0.7)
put(fx, sfx_twang(), T0(3, 1) + 0.85, 0.9)
put(fx, sfx_splash(), T0(3, 1) + 0.85 + 1.23, 0.9)
put(fx, sfx_tada(), T0(4, 0) + 0.15, 0.7)
put(fx, sfx_alarm(0.8), T0(4, 1) + 1.3, 0.7)
put(fx, sfx_twang(), T0(4, 1) + 1.45, 0.9)
put(fx, sfx_meow(0.7), T0(4, 1) + 1.5, 0.7)
put(fx, sfx_splash(), T0(4, 1) + 1.45 + 1.1, 0.8)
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
